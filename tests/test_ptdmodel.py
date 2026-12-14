# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused CPU tests for Parametric Trajectory Distillation.

Two toy students cover both output layouts: a unimodal token network whose rows read ``(patch, C)`` and an
audio-video network whose rows read ``(C,)`` on a composite schedule with a warped audio clock.
"""

import copy
import importlib
from types import SimpleNamespace

import pytest
import torch

from fastgen.callbacks.carry import CARRY_OUTPUT_KEY
from fastgen.configs.config import BaseCheckpointerConfig
from fastgen.configs.instantiate import LazyCall as L, instantiate
from fastgen.configs.methods.config_ptd import LossConfig, ModelConfig, create_config
from fastgen.methods.model import FastGenModel
import fastgen.methods.trajectory_matching.ptd as ptd_module
from fastgen.methods.trajectory_matching.ptd import PTDModel, curve_basis
from fastgen.networks.MiniMaxH3.network_ptd import PTD_SPEC_MINIMAX_H3, MiniMaxH3PTD
from fastgen.networks.Wan.network_ptd import PTD_SPEC_WAN, WanPTD
from fastgen.networks.lora_utils import SharedBaseTeacher
from fastgen.networks.network import FastGenNetwork
from fastgen.networks.noise_schedule import CompositeNoiseSchedule, StudentGridConfig
from fastgen.networks.utils.ptd_mixin import (
    HopLoRALinear,
    HopRef,
    PTDCurveHead,
    PTDMixin,
    PTDOutputProj,
    PTDSpec,
    _wrap_linears,
    make_ptd,
)
from fastgen.utils.checkpointer import Checkpointer
from fastgen.utils.global_vars import set_temp_global_vars
from fastgen.utils.guidance import GuidanceConfig
from fastgen.utils.module import load_module_state_dict, validate_module_roots
from fastgen.utils.tensor import expand_like
from fastgen.utils.tree_utils import per_modality, randn_like
from tests.model_utils import _explicit_grid

PATCH = 2
GRID = [0.999, 0.9, 0.6, 0.0]


class _ToyTokenNet(FastGenNetwork):
    """``[B, C, L]`` states read as ``L / PATCH`` tokens of ``PATCH * C`` features: one trunk layer, then the
    output projection, whose rows read ``(patch, C)``."""

    def __init__(self, student_grid_cfg=None, channels=2, hidden=5, bias=True):
        super().__init__(net_pred_type="flow", schedule_type="rf", student_grid_cfg=student_grid_cfg)
        self.out_channels = channels
        self.blocks = torch.nn.ModuleList([torch.nn.ModuleDict({"mix": torch.nn.Linear(PATCH * channels, hidden)})])
        self.proj_out = torch.nn.Linear(hidden, PATCH * channels, bias=bias)

    def forward(
        self, x_t, t, condition=None, fwd_pred_type=None, apply_output_conditioning=True, output_dtype="same", **kwargs
    ):
        del kwargs
        tokens = x_t.unflatten(2, (-1, PATCH)).permute(0, 2, 3, 1).flatten(2)
        features = torch.tanh(self.blocks[0]["mix"](tokens) + expand_like(t.to(tokens.dtype), tokens))
        rows = self.proj_out(features)
        out = rows.unflatten(2, (PATCH, -1)).permute(0, 3, 1, 2).flatten(2)
        return self.transform_output(out, x_t, t, condition, fwd_pred_type, output_dtype, apply_output_conditioning)


class _ToyAVNet(FastGenNetwork):
    """Audio-video network on a composite schedule: one shared trunk layer and one projection per modality,
    whose rows read ``(C,)``."""

    def __init__(self, student_grid_cfg=None, channels=2, hidden=5):
        super().__init__(net_pred_type="flow", schedule_type="rf", student_grid_cfg=student_grid_cfg)
        self.noise_scheduler = CompositeNoiseSchedule(
            schedules={
                "video": {"name": "rf", "student_grid_cfg": student_grid_cfg},
                "audio": {"name": "shifted_rf", "shift": 0.25, "student_grid_cfg": student_grid_cfg},
            },
            primary_key="video",
        )
        self.blocks = torch.nn.ModuleList([torch.nn.ModuleDict({"mix": torch.nn.Linear(channels, hidden)})])
        self.proj_out = torch.nn.Linear(hidden, channels)
        self.audio_proj_out = torch.nn.Linear(hidden, channels)

    def forward(
        self, x_t, t, condition=None, fwd_pred_type=None, apply_output_conditioning=True, output_dtype="same", **kwargs
    ):
        del kwargs
        out = {}
        for key, projection in (("video", self.proj_out), ("audio", self.audio_proj_out)):
            tokens = x_t[key].transpose(1, 2)
            features = torch.tanh(self.blocks[0]["mix"](tokens) + expand_like(t.to(tokens.dtype), tokens))
            out[key] = projection(features).transpose(1, 2)
        return self.transform_output(out, x_t, t, condition, fwd_pred_type, output_dtype, apply_output_conditioning)


_ToyPTD = make_ptd(
    _ToyTokenNet,
    PTDSpec(
        final_linear="proj_out",
        channel_layout="patch_major",
        out_channels_path="out_channels",
        lora_roots=("blocks",),
        lora_targets=("mix",),
    ),
)
_ToyAVPTD = make_ptd(
    _ToyAVNet,
    PTDSpec(
        final_linear={"video": "proj_out", "audio": "audio_proj_out"},
        channel_layout="channel_major",
        lora_roots=("blocks",),
        lora_targets=("mix",),
    ),
)


def _randomize_adapters(net):
    """Attach curvature heads, and move every adapter and head off its initial value, so that the hops differ
    from the base and each other."""
    curve_head = net.init_curve_head()
    with torch.no_grad():
        for name, parameter in net.named_parameters():
            if net._is_adapter_tensor(name):
                parameter.copy_(0.3 * torch.randn_like(parameter))
        for parameter in curve_head.parameters():
            parameter.copy_(0.3 * torch.randn_like(parameter))
    return net


def _curve_head(net):
    """The curvature heads attached to ``net``."""
    projections = net.ptd_output_projections
    return (next(iter(projections.values())) if isinstance(projections, dict) else projections).curve_head


def _toy(kind="token", curve_terms=3, grid=GRID, **net_kwargs):
    torch.manual_seed(0)
    cls = _ToyPTD if kind == "token" else _ToyAVPTD
    net = cls(student_grid_cfg=_explicit_grid(grid), lora_rank=2, curve_terms=curve_terms, **net_kwargs)
    return _randomize_adapters(net)


def _state(kind="token", batch_size=2):
    if kind == "token":
        return torch.randn(batch_size, 2, 3 * PATCH)
    return {"video": torch.randn(batch_size, 2, 4), "audio": torch.randn(batch_size, 2, 3)}


class _Harness(PTDModel):
    def _get_outputs(self, gen_data, **kwargs):
        return {"gen_rand_train": gen_data}


def _model(net, sample_type="ode", **loss_overrides):
    model = object.__new__(_Harness)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(
        loss_config=LossConfig(**loss_overrides),
        student_sample_type=sample_type,
        guidance_cfg=GuidanceConfig(),
        teacher=None,
        load_student_weights=True,
        pretrained_student_net_path=None,
        inference=False,
    )
    model.net = net
    model.curve_head = _curve_head(net)
    model.teacher = SharedBaseTeacher(net)
    model.use_ema = []
    model.precision = torch.float32
    model.precision_amp_infer = None
    model.device = torch.device("cpu")
    model.input_shape = per_modality(lambda x: list(x.shape[1:]), _state("token" if isinstance(net, _ToyPTD) else "av"))
    model._inner_statistics, model._march_logged = {}, False
    return model


def _record_reads(model):
    """Record the ``(time, flow)`` of every teacher read of ``model``."""
    reads = []
    teacher_flow = model._teacher_flow

    def recording(x_t, t, condition, neg_condition):
        flow = teacher_flow(x_t, t, condition, neg_condition)
        reads.append((t, flow))
        return flow

    model._teacher_flow = recording
    return reads


# ---------------------------------------------------------------------------
# Per-hop modules
# ---------------------------------------------------------------------------


def test_hop_lora_starts_as_the_base_layer_and_routes_by_hop():
    torch.manual_seed(0)
    base = torch.nn.Linear(4, 3)
    ref = HopRef(3)
    layer = HopLoRALinear(base, rank=2, hop_ref=ref)
    x = torch.randn(5, 4)
    assert torch.equal(layer(x), base(x))
    assert layer.weight is base.weight and layer.in_features == 4 and layer.out_features == 3

    with torch.no_grad():
        for lora_b in layer.lora_B:
            lora_b.weight.normal_()
    outputs = []
    for hop in range(3):
        ref.hop = hop
        outputs.append(layer(x))
        expected = base(x) + layer.lora_B[hop](layer.lora_A[hop](x))
        torch.testing.assert_close(outputs[-1], expected)
    assert not torch.allclose(outputs[0], outputs[1])

    ref.enabled = False
    assert torch.equal(layer(x), base(x))


def test_only_the_active_hop_is_part_of_a_forward(monkeypatch):
    ref = HopRef(2)
    base = torch.nn.Linear(4, 3)
    layer = HopLoRALinear(base, rank=2, hop_ref=ref)
    head = PTDCurveHead({None: (4, 6, True)}, num_hops=2)
    assert not any(parameter.any() for parameter in head.parameters())
    x = torch.randn(5, 4)
    (layer(x).sum() + head(x, ref.hop).sum()).backward()

    heads = head.heads[PTDCurveHead.UNIMODAL]
    assert layer.lora_B[0].weight.grad is not None and heads[0].weight.grad.abs().sum() > 0
    for idle in (layer.lora_A[1].weight, layer.lora_B[1].weight, heads[1].weight, heads[1].bias):
        assert idle.grad is None
    assert head.head(1) is heads[1]

    # A head takes its input in the dtype that its weight has once its own forward hooks have run: FSDP
    # materializes the compute weight of a head that is a group of its own only then.
    heads[0].register_forward_pre_hook(lambda module, args: module.to(torch.float64) and None)
    assert head(x, 0).dtype == torch.float64

    # Autocast runs the head in its dtype: an input that is at least as wide is not rounded to the weight's.
    received = []
    monkeypatch.setattr(torch.nn.Linear, "forward", lambda self, features: received.append(features.dtype))
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda device_type: True)
    for autocast_dtype, expected in ((torch.float64, torch.float64), (torch.bfloat16, torch.float32)):
        monkeypatch.setattr(torch, "get_autocast_dtype", lambda device_type: autocast_dtype)
        heads[1](x.double())
        assert received.pop() == expected


@pytest.mark.parametrize(("channel_layout", "patch_factor"), [("patch_major", 2), ("channel_major", 1)])
def test_output_projection_training_read_orders_coefficients_then_mean_velocity(channel_layout, patch_factor):
    channels, terms = 3, 2
    base = torch.nn.Linear(4, patch_factor * channels)
    ref = HopRef(2)
    projection = PTDOutputProj(base, ref, terms, patch_factor, channel_layout)
    x = torch.randn(5, 4)
    ref.hop = 1
    mean_velocity = projection(x)
    assert torch.equal(mean_velocity, base(x))

    # The training read needs the curvature heads, which stay outside the projection's modules and state.
    ref.curve = True
    with pytest.raises(RuntimeError, match="init_curve_head"):
        projection(x)
    curve_head = PTDCurveHead({None: (4, patch_factor * channels * terms, True)}, num_hops=2)
    projection.attach_curve_head(curve_head)
    with torch.no_grad():
        for parameter in curve_head.parameters():
            parameter.normal_()
    assert not any(module is curve_head for module in projection.modules())
    assert not any("curve_head" in name or "heads" in name for name in projection.state_dict())
    rows = projection(x)
    coefficients = curve_head.heads[PTDCurveHead.UNIMODAL][1](x)
    if channel_layout == "patch_major":
        fields = rows.unflatten(-1, (patch_factor, terms + 1, channels))
        assert torch.equal(fields[:, :, terms], mean_velocity.unflatten(-1, (patch_factor, channels)))
        assert torch.equal(fields[:, :, :terms], coefficients.unflatten(-1, (patch_factor, terms, channels)))
    else:
        fields = rows.unflatten(-1, (terms + 1, channels))
        assert torch.equal(fields[:, terms], mean_velocity)
        assert torch.equal(fields[:, :terms], coefficients.unflatten(-1, (terms, channels)))

    ref.enabled = False
    assert torch.equal(projection(x), base(x))


# ---------------------------------------------------------------------------
# Network wrapper
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["token", "av"])
def test_make_ptd_trains_only_adapters_and_keeps_the_curvature_heads_outside(kind):
    net = _toy(kind)
    assert isinstance(net, PTDMixin) and net.ptd_hops == len(GRID) - 1 and net.curve_terms == 3
    assert isinstance(net.blocks[0]["mix"], HopLoRALinear)
    trainable = {name for name, parameter in net.named_parameters() if parameter.requires_grad}
    assert trainable and trainable == set(net.adapter_state_dict())
    assert all("lora_" in name for name in trainable)

    # The curvature heads are a root of their own: no module or tensor of the network.
    curve_head = _curve_head(net)
    validate_module_roots({"net": net, "curve_head": curve_head})
    outputs = ("video", "audio") if kind == "av" else (PTDCurveHead.UNIMODAL,)
    names = {f"heads.{output}.{hop}.{field}" for output in outputs for hop in range(3) for field in ("weight", "bias")}
    assert set(curve_head.state_dict()) == names
    rows = (PATCH if kind == "token" else 1) * 2 * net.curve_terms
    assert all(heads[0].weight.shape == (rows, 5) for heads in curve_head.heads.values())

    net.requires_grad_(False)
    assert not any(parameter.requires_grad for parameter in net.parameters())
    net.requires_grad_(True)
    assert {name for name, parameter in net.named_parameters() if parameter.requires_grad} == trainable


@pytest.mark.parametrize("kind", ["token", "av"])
def test_disabled_adapters_reproduce_the_base_network(kind):
    net = _toy(kind)
    base_cls = _ToyTokenNet if kind == "token" else _ToyAVNet
    base = base_cls(student_grid_cfg=_explicit_grid(GRID))
    state = {name: tensor for name, tensor in net.state_dict().items() if not net._is_adapter_tensor(name)}
    base.load_state_dict({name.replace(".base.", ".").replace(".main.", "."): tensor for name, tensor in state.items()})

    x, t = _state(kind), torch.full((2,), 0.9, dtype=net.noise_scheduler.t_precision)
    with net.adapters_disabled():
        teacher = net(x, t)
    expected = base(x, t)
    per_modality(lambda actual, reference: torch.testing.assert_close(actual, reference), teacher, expected)
    student = net(x, t, hop=1)
    differs = per_modality(lambda actual, reference: not torch.allclose(actual, reference), student, expected)
    assert all(differs.values()) if kind == "av" else differs
    per_modality(
        lambda actual, reference: torch.testing.assert_close(actual, reference),
        SharedBaseTeacher(net)(x, t),
        expected,
    )


@pytest.mark.parametrize("kind", ["token", "av"])
def test_a_base_checkpoint_loads_into_the_frozen_base(kind):
    net = _toy(kind)
    adapters = {name: tensor.clone() for name, tensor in net.adapter_state_dict().items()}
    torch.manual_seed(1)
    base = (_ToyTokenNet if kind == "token" else _ToyAVNet)(student_grid_cfg=_explicit_grid(GRID))

    # The un-wrapped layers of the base network land in the frozen base of their wrappers.
    load_info = load_module_state_dict(net, base.state_dict(), strict=False, require_any=True)
    assert not load_info.unexpected_keys and set(load_info.missing_keys) == set(adapters)
    x, t = _state(kind), torch.full((2,), 0.9, dtype=net.noise_scheduler.t_precision)
    with net.adapters_disabled():
        per_modality(lambda actual, reference: torch.testing.assert_close(actual, reference), net(x, t), base(x, t))
    assert all(torch.equal(tensor, adapters[name]) for name, tensor in net.adapter_state_dict().items())

    # A PTD checkpoint still loads strictly.
    net.load_state_dict(_toy(kind).state_dict())
    assert all(torch.equal(tensor, adapters[name]) for name, tensor in net.adapter_state_dict().items())


def test_the_number_of_experts_ignores_the_process_wide_step_override():
    with set_temp_global_vars({"STUDENT_STEPS": 2}):
        net = _ToyPTD(student_grid_cfg=StudentGridConfig(steps=3), lora_rank=2, curve_terms=2)
        assert net.noise_scheduler.default_student_steps == 2
    heads = net.init_curve_head().heads[PTDCurveHead.UNIMODAL]
    assert net.ptd_hops == 3 == len(net.blocks[0]["mix"].lora_A) == len(heads)


def test_teacher_reads_leave_the_routing_of_the_student_forward_in_place():
    net = _toy()
    x, t = _state(), torch.full((2,), 0.9, dtype=net.noise_scheduler.t_precision)
    net(x, t, hop=2, curve=True)
    with net.adapters_disabled():
        net(x, t)
    ref = net._hop_ref
    assert (ref.hop, ref.curve, ref.enabled) == (2, True, True)


def test_forward_validates_hop_and_returns_coefficients_then_mean_velocity():
    net = _toy()
    x, t = _state(), torch.full((2,), 0.9, dtype=net.noise_scheduler.t_precision)
    for hop in (None, -1, 3, True):
        with pytest.raises(ValueError, match="requires hop"):
            net(x, t, hop=hop)
    with pytest.raises(TypeError, match="native flows"):
        net(x, t, hop=0, curve=True, fwd_pred_type="x0")

    read = net(x, t, hop=2, curve=True)
    assert read.shape == (2, net.curve_terms + 1, *x.shape[1:])
    assert torch.equal(read[:, net.curve_terms], net(x, t, hop=2))
    assert not torch.equal(net(x, t, hop=1), net(x, t, hop=2))
    # Single-time predictions support every prediction type.
    x0 = net(x, t, hop=2, fwd_pred_type="x0")
    torch.testing.assert_close(x0, net.noise_scheduler.flow_to_x0(x, read[:, net.curve_terms], t))

    # A network without curvature heads samples, and only its training read needs them.
    bare = _ToyPTD(student_grid_cfg=_explicit_grid(GRID), lora_rank=2, curve_terms=3)
    bare.load_state_dict(net.state_dict())
    assert torch.equal(bare(x, t, hop=2), net(x, t, hop=2))
    with pytest.raises(RuntimeError, match="init_curve_head"):
        bare(x, t, hop=2, curve=True)


def test_hop_forward_never_applies_output_conditioning():
    class _PinnedTokenNet(_ToyTokenNet):
        def _condition_output(self, prediction, x_t, t, condition, fwd_pred_type, **context):
            return torch.zeros_like(prediction)

    torch.manual_seed(0)
    cls = make_ptd(_PinnedTokenNet, _ToyPTD.PTD_SPEC)
    net = _randomize_adapters(cls(student_grid_cfg=_explicit_grid(GRID), lora_rank=2, curve_terms=3))
    x, t = _state(), torch.full((2,), 0.9, dtype=net.noise_scheduler.t_precision)

    # The sampling read is the mean velocity of the training read: neither is constrained.
    mean_velocity = net(x, t, hop=1)
    assert mean_velocity.any()
    assert torch.equal(mean_velocity, net(x, t, hop=1, curve=True)[:, net.curve_terms])
    with pytest.raises(NotImplementedError, match="output conditioning"):
        net(x, t, hop=1, apply_output_conditioning=True)
    # The base model keeps its constraint.
    with net.adapters_disabled():
        assert not net(x, t).any()


def test_make_ptd_rejects_networks_it_cannot_adapt():
    with pytest.raises(TypeError, match="FastGenNetwork"):
        make_ptd(torch.nn.Linear, PTD_SPEC_WAN)
    with pytest.raises(ValueError, match="out_channels_path"):
        PTDSpec(final_linear="proj_out", channel_layout="patch_major", lora_roots=("blocks",), lora_targets=("mix",))
    unmatched = make_ptd(
        _ToyAVNet,
        PTDSpec(final_linear="proj_out", channel_layout="channel_major", lora_roots=("blocks",), lora_targets=("x",)),
    )
    with pytest.raises(ValueError, match="matched no nn.Linear"):
        unmatched(student_grid_cfg=_explicit_grid(GRID))

    class _VideoOnlyNet(_ToyAVNet):
        modalities = ("video",)

    audio_spec = PTDSpec(
        final_linear={"audio": "audio_proj_out"},
        channel_layout="channel_major",
        lora_roots=("blocks",),
        lora_targets=("mix",),
    )
    with pytest.raises(ValueError, match="named no output projection"):
        make_ptd(_VideoOnlyNet, audio_spec)(student_grid_cfg=_explicit_grid(GRID))
    for kwargs in ({"lora_rank": 0}, {"curve_terms": 9}):
        with pytest.raises(ValueError):
            _ToyPTD(student_grid_cfg=_explicit_grid(GRID), **kwargs)


def test_wan_and_minimax_h3_specs_match_their_transformers():
    from diffusers.models.transformers import MiniMaxH3Transformer3DModel
    from diffusers.models.transformers.transformer_wan import WanTransformer3DModel

    assert WanPTD.PTD_SPEC is PTD_SPEC_WAN and MiniMaxH3PTD.PTD_SPEC is PTD_SPEC_MINIMAX_H3
    ref = HopRef(2)

    def wrap(linear):
        return HopLoRALinear(linear, 2, ref)

    wan = WanTransformer3DModel(
        patch_size=(1, 2, 2),
        num_attention_heads=2,
        attention_head_dim=8,
        in_channels=4,
        out_channels=4,
        text_dim=8,
        freq_dim=16,
        ffn_dim=16,
        num_layers=2,
        cross_attn_norm=True,
        qk_norm="rms_norm_across_heads",
        eps=1e-6,
        rope_max_seq_len=32,
    )
    # Self- and cross-attention q/k/v/o and both feed-forward projections of each block.
    assert _wrap_linears(wan.blocks, PTD_SPEC_WAN.lora_targets, wrap) == 10 * len(wan.blocks)
    assert isinstance(wan.proj_out, torch.nn.Linear)

    h3 = MiniMaxH3Transformer3DModel(
        num_attention_heads=2,
        attention_head_dim=6,
        hidden_size=12,
        num_layers=1,
        num_refiner_layers=1,
        ffn_dim=24,
        in_channels=2,
        audio_in_channels=2,
        patch_size=(1, 1, 1),
        text_dim=8,
        freq_dim=8,
        time_embed_hidden_dim=12,
        time_embed_dim=6,
        rope_freq_dim=1,
    )
    # Attention q/k/v/o and both feed-forward projections of each transformer and token-refiner block.
    assert _wrap_linears(h3.transformer_blocks, PTD_SPEC_MINIMAX_H3.lora_targets, wrap) == 6 * len(
        h3.transformer_blocks
    )
    assert _wrap_linears(h3.token_refiner, PTD_SPEC_MINIMAX_H3.lora_targets, wrap) == 6
    assert isinstance(h3.proj_out, torch.nn.Linear) and isinstance(h3.audio_proj_out, torch.nn.Linear)


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("curve_terms", [1, 2, 8])
def test_curve_basis_vanishes_at_both_ends_and_differentiates_to_its_slopes(curve_terms):
    dt = torch.tensor([-0.3, -0.05], dtype=torch.float64)
    for end in (0.0, 1.0):
        offsets, _ = curve_basis(torch.full((2,), end, dtype=torch.float64), dt, curve_terms)
        assert not offsets.any()

    tau = torch.tensor([0.2, 0.7], dtype=torch.float64, requires_grad=True)
    offsets, slopes = curve_basis(tau, dt, curve_terms)
    assert offsets.shape == slopes.shape == (2, curve_terms)
    for term in range(curve_terms):
        (gradient,) = torch.autograd.grad(offsets[:, term].sum(), tau, retain_graph=True)
        # The velocity is the time derivative of the position: d/dt = (1 / dt) d/dtau.
        torch.testing.assert_close(gradient / dt, slopes[:, term])
    # The first term is the parabola through both ends.
    torch.testing.assert_close(offsets[:, 0], dt * tau * (tau - 1))


@pytest.mark.parametrize("kind", ["token", "av"])
def test_loss_is_the_two_read_least_squares_with_routed_gradients(kind):
    net = _toy(kind)
    model = _model(net, inner_steps=0, modality_lossnorm=False)
    reads = _record_reads(model)
    state, hop = _state(kind), 1
    grid = net.noise_scheduler.student_grid(net.ptd_hops)
    t_start, hop_length = grid[hop].expand(2), grid[hop + 1] - grid[hop]

    loss_map, x0_approx, next_state = model._compute_loss(state, hop, grid, None, None)
    loss_map["total_loss"].backward()
    assert len(reads) == 2 and (reads[0][0] != reads[1][0]).all()

    prediction = net(state, t_start, hop=hop, curve=True)
    slopes = [curve_basis((t - t_start) / hop_length, hop_length, net.curve_terms)[1] for t, _ in reads]
    halves = sorted(float((t[0] - t_start[0]) / hop_length) for t, _ in reads)
    assert 0.0 <= halves[0] <= 0.5 <= halves[1] <= 1.0

    def combine(weights, coefficients):
        return (weights.view(*weights.shape, *([1] * (coefficients.dim() - 2))).float() * coefficients).sum(1)

    plain, deviation_only = 0.0, 0.0
    for key in ("video", "audio") if kind == "av" else (None,):
        fields = prediction if key is None else prediction[key]
        coefficients, mean_velocity = fields[:, : net.curve_terms], fields[:, net.curve_terms]
        flows = [flow if key is None else flow[key] for _, flow in reads]
        residuals = [mean_velocity + combine(s, coefficients) - flow for s, flow in zip(slopes, flows)]
        plain = plain + 0.5 * sum(r.pow(2).mean() for r in residuals)
        mean_residual = 0.5 * (residuals[0] + residuals[1])
        deviation_only = deviation_only + 0.5 * sum((r - mean_residual).pow(2).mean() for r in residuals)
    torch.testing.assert_close(loss_map["total_loss"], plain, check_dtype=False)

    # The coefficients learn from the deviation equation alone, unlike under the plain least squares.
    head = model.curve_head.heads[PTDCurveHead.UNIMODAL if kind == "token" else "audio"][hop].weight
    (routed,) = torch.autograd.grad(deviation_only, head, retain_graph=True)
    (unrouted,) = torch.autograd.grad(plain, head)
    torch.testing.assert_close(head.grad, routed)
    assert not torch.allclose(routed, unrouted)

    velocity = per_modality(lambda p: p[:, net.curve_terms].detach(), prediction)
    per_modality(
        lambda actual, x, v: torch.testing.assert_close(actual, x + float(hop_length) * v), next_state, state, velocity
    )
    per_modality(torch.testing.assert_close, x0_approx, net.noise_scheduler.flow_to_x0(state, velocity, t_start))
    suffix = f"hop{hop}_h_loss"
    assert set(loss_map) >= ({suffix, f"hop{hop}_curve_expl"} if kind == "token" else {f"audio_{suffix}"})


def test_modality_lossnorm_weighs_every_modality_equally():
    net = _toy("av")
    model = _model(net, inner_steps=0, modality_lossnorm=True)
    loss_map, _, _ = model._compute_loss(_state("av"), 0, net.noise_scheduler.student_grid(net.ptd_hops), None, None)
    torch.testing.assert_close(loss_map["total_loss"], torch.tensor(2.0), check_dtype=False)
    assert loss_map["total_loss"].requires_grad


@pytest.mark.parametrize("shift", [None, 6.0])
def test_march_nodes_are_uniform_under_the_shift_and_end_on_the_hop(shift):
    net = _toy()
    model = _model(net, march_steps=4, march_shift=shift)
    grid = net.noise_scheduler.student_grid(net.ptd_hops)
    nodes = model._march_nodes(grid[-2], grid[-1])
    assert nodes.dtype == grid.dtype and len(nodes) == 5
    assert nodes[0] == grid[-2] and nodes[-1] == 0
    uniform = nodes if shift is None else net.noise_scheduler.shift_t(nodes, shift=1.0 / shift)
    torch.testing.assert_close(uniform.diff(), uniform.diff()[:1].expand(4))
    if shift is not None:
        # Denser near the start of the hop.
        assert (nodes.diff().abs().diff() > 0).all()


@pytest.mark.parametrize("kind", ["token", "av"])
def test_last_hop_regresses_the_teacher_march(kind):
    net = _toy(kind)
    model = _model(net, march_steps=3, march_shift=None, inner_steps=2, modality_lossnorm=False)
    reads = _record_reads(model)
    state, hop = _state(kind), net.ptd_hops - 1
    grid = net.noise_scheduler.student_grid(net.ptd_hops)

    loss_map, _, next_state = model._compute_loss(state, hop, grid, None, None)
    assert next_state is None and len(reads) == 3 and not model._inner_statistics
    torch.testing.assert_close(torch.stack([t[0] for t, _ in reads]), model._march_nodes(grid[hop], grid[hop + 1])[:-1])

    # The march ends on the teacher's clean prediction at its last node.
    scheduler = net.noise_scheduler
    end = state
    nodes = model._march_nodes(grid[hop], grid[hop + 1])
    for (t, flow), t_next in zip(reads, nodes[1:]):
        end = scheduler.step(end, flow, t, t_next, pred_type="flow", sample_type="ode")
    target = per_modality(lambda x_end, x: (x_end - x) / float(grid[hop + 1] - grid[hop]), end, state)
    velocity = per_modality(lambda p: p[:, net.curve_terms], net(state, grid[hop].expand(2), hop=hop, curve=True))
    expected = sum(per_modality(torch.nn.functional.mse_loss, velocity, target).values()) if kind == "av" else None
    if kind == "token":
        expected = torch.nn.functional.mse_loss(velocity, target)
    torch.testing.assert_close(loss_map["total_loss"], expected, check_dtype=False)
    assert not any("curve_expl" in name for name in loss_map)

    # Without the march, the last hop is read like every other hop.
    model.config.loss_config.march_last_hop = False
    reads.clear()
    loss_map, _, _ = model._compute_loss(state, hop, grid, None, None)
    assert len(reads) == 2 and any("curve_expl" in name for name in loss_map)


@pytest.mark.parametrize("kind", ["token", "av"])
def test_transition_ode_is_euler_and_sde_keeps_the_clean_end_of_the_chord(kind):
    net = _toy(kind)
    state = _state(kind)
    velocity = per_modality(torch.randn_like, state)
    t = torch.full((2,), 0.9, dtype=net.noise_scheduler.t_precision)
    t_next = torch.full((2,), 0.6, dtype=net.noise_scheduler.t_precision)
    scheduler = net.noise_scheduler

    euler = _model(net, "ode")._transition(net, state, velocity, t, t_next)
    per_modality(lambda actual, x, v: torch.testing.assert_close(actual, x - 0.3 * v), euler, state, velocity)

    model = _model(net, "sde")
    torch.manual_seed(7)
    renoised = model._transition(net, state, velocity, t, t_next)

    # The two ends of the hop, x and x - 0.3 v, lie on one noise path of each modality; its clean sample is
    # x - sigma(t) (t - t') / (sigma(t) - sigma(t')) v on that modality's own clock.
    def clean_end(x, v, s, s_next):
        return x - expand_like(s * 0.3 / (s - s_next), x).float() * v

    x0 = per_modality(clean_end, state, velocity, scheduler.sigma(t), scheduler.sigma(t_next))
    per_modality(
        lambda actual, reference: torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-6),
        x0,
        scheduler.points_to_x0(state, euler, t, t_next),
    )
    # Where the noise level is the shared time, this is the mean velocity read as the flow at the hop's
    # start, x - t v. On a warped clock the two differ: the mean velocity of a hop is not that flow.
    start_flow = scheduler.flow_to_x0(state, velocity, t)
    if kind == "token":
        torch.testing.assert_close(x0, start_flow, rtol=1e-5, atol=1e-6)
    else:
        torch.testing.assert_close(x0["video"], start_flow["video"], rtol=1e-5, atol=1e-6)
        assert not torch.allclose(x0["audio"], start_flow["audio"])

    # The noise of the next node is drawn afresh onto that endpoint.
    torch.manual_seed(7)
    noise = randn_like(x0)

    def check(actual, clean, eps, a, s, x, v):
        expected = expand_like(a, clean).float() * clean + expand_like(s, clean).float() * eps
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        assert not torch.allclose(actual, x - 0.3 * v)
        assert actual.dtype == x.dtype

    per_modality(check, renoised, x0, noise, scheduler.alpha(t_next), scheduler.sigma(t_next), state, velocity)
    again = model._transition(net, state, velocity, t, t_next)
    differs = per_modality(lambda first, second: not torch.equal(first, second), renoised, again)
    assert all(differs.values()) if kind == "av" else differs

    # The last hop always ends on the Euler step.
    clean = model._transition(net, state, velocity, t, torch.zeros_like(t))
    per_modality(lambda actual, x, v: torch.testing.assert_close(actual, x - 0.9 * v), clean, state, velocity)


@pytest.mark.parametrize("kind", ["token", "av"])
def test_transitions_follow_a_straight_noise_path_on_every_clock(kind):
    """From the exact mean velocity of a hop of ``x(t) = alpha(t) x0 + sigma(t) eps``, the Euler step lands
    on the path and the re-noised transition on its clean sample, also on the warped audio clock."""
    net = _toy(kind)
    scheduler = net.noise_scheduler
    x0 = _state(kind)
    eps = per_modality(torch.randn_like, x0)
    t = torch.full((2,), 0.947, dtype=scheduler.t_precision)
    t_next = torch.full((2,), 0.857, dtype=scheduler.t_precision)
    start, end = scheduler.forward_process(x0, eps, t), scheduler.forward_process(x0, eps, t_next)
    mean_velocity = per_modality(lambda x_end, x_start: (x_end - x_start) / (0.857 - 0.947), end, start)

    def close(actual, reference):
        per_modality(lambda a, b: torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4), actual, reference)

    close(_model(net, "ode")._transition(net, start, mean_velocity, t, t_next), end)

    model = _model(net, "sde")
    torch.manual_seed(3)
    renoised = model._transition(net, start, mean_velocity, t, t_next)
    torch.manual_seed(3)
    close(renoised, scheduler.forward_process(x0, randn_like(x0), t_next))


# ---------------------------------------------------------------------------
# Rollout
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sample_type", ["ode", "sde"])
def test_training_is_lockstep_and_carries_the_end_of_the_hop(monkeypatch, sample_type):
    net = _toy()
    model = _model(net, sample_type, inner_steps=0, march_steps=2)
    # A fixed draw for the re-noised transitions, so that training and sampling can be compared.
    monkeypatch.setattr(ptd_module, "randn_like", lambda x: per_modality(lambda v: torch.full_like(v, 0.5), x))
    num_hops = net.ptd_hops
    grid = net.noise_scheduler.student_grid(num_hops)
    data = {"idx": [0, 1], "condition": torch.zeros(2, 1)}
    carried = None
    for iteration in range(1, 2 * num_hops + 1):
        hop = (iteration - 1) % num_hops
        batch = dict(data) if carried is None else {**data, **carried}
        state = batch.get("state_carried")
        loss_map, outputs = model.single_train_step(batch, iteration)
        assert int(loss_map["hop"]) == hop
        carried = outputs[CARRY_OUTPUT_KEY]
        if hop == num_hops - 1:
            assert carried == {"step_carried": num_hops}
            continue
        assert carried["step_carried"] == hop + 1 and carried["condition"] is batch["condition"]
        assert not carried["state_carried"].requires_grad
        if state is not None:
            velocity = net(state, grid[hop].expand(2), hop=hop)
            euler = state + float(grid[hop + 1] - grid[hop]) * velocity
            if sample_type == "ode":
                torch.testing.assert_close(carried["state_carried"], euler)
            else:
                assert not torch.allclose(carried["state_carried"], euler)
            # Training carries the state that sampling produces from the same state.
            with torch.no_grad():
                sampled = model._advance_student_step(net, state, hop, grid, condition=batch["condition"])
            torch.testing.assert_close(carried["state_carried"], sampled)

    # An empty carry mid-phase walks a fresh trajectory to the hop that the iteration trains.
    hops = []
    handle = net.register_forward_hook(lambda module, args, output: hops.append(module._hop_ref.hop))
    try:
        loss_map, _ = model.single_train_step(dict(data), 3)
    finally:
        handle.remove()
    assert int(loss_map["hop"]) == 2 and hops[:3] == [0, 1, 2]

    # Validation passes run without gradients and start on the first hop.
    with torch.no_grad():
        loss_map, _ = model.single_train_step(dict(data), 3)
    assert int(loss_map["hop"]) == 0


@pytest.mark.parametrize("sample_type", ["ode", "sde"])
def test_sampling_uses_the_expert_that_owns_each_interval(sample_type):
    torch.manual_seed(0)
    net = _randomize_adapters(_ToyPTD(student_grid_cfg=StudentGridConfig(steps=3), lora_rank=2, curve_terms=2))
    model = _model(net, sample_type)
    noise = _state()
    hops = []
    handle = net.register_forward_hook(lambda module, args, output: hops.append(module._hop_ref.hop))
    try:
        sample = model.generator_fn(net, noise)
        assert hops == [0, 1, 2] and sample.shape == noise.shape and sample.dtype == noise.dtype
    finally:
        handle.remove()

    if sample_type == "ode":
        grid = net.noise_scheduler.student_grid()
        expected = net.noise_scheduler.latents(noise, t_init=grid[0])
        with torch.no_grad():
            for hop in range(3):
                expected = expected + float(grid[hop + 1] - grid[hop]) * net(expected, grid[hop].expand(2), hop=hop)
        torch.testing.assert_close(sample, expected)
        assert torch.equal(sample, model.generator_fn(net, noise))
    else:
        assert not torch.equal(sample, model.generator_fn(net, noise))


def test_sampling_takes_one_step_per_expert_and_rejects_other_step_counts():
    torch.manual_seed(0)
    # Two experts on unequal parts of a four-interval base grid.
    grid_cfg = StudentGridConfig(
        steps=2, grid_type="explicit", grid_kwargs={"timesteps": [0.999, 0.9, 0.6, 0.3, 0.0], "indices": {2: [0, 1, 4]}}
    )
    net = _randomize_adapters(_ToyPTD(student_grid_cfg=grid_cfg, lora_rank=2, curve_terms=2))
    assert net.ptd_hops == 2
    model = _model(net, "ode")
    steps = []
    handle = net.register_forward_hook(
        lambda module, args, output: steps.append((module._hop_ref.hop, round(float(args[1][0]), 3)))
    )
    try:
        model.generator_fn(net, _state())
        assert steps == [(0, 0.999), (1, 0.9)]
        # No expert is trained for the intervals of another step count.
        for student_steps in (1, 4):
            steps.clear()
            with set_temp_global_vars({"STUDENT_STEPS": student_steps}):
                with pytest.raises(ValueError, match="one step per expert"):
                    model.generator_fn(net, _state())
            assert not steps
    finally:
        handle.remove()


# ---------------------------------------------------------------------------
# Optimization
# ---------------------------------------------------------------------------

LR, INNER_LR, BETAS = 1e-2, 3e-2, (0.9, 0.99)


def _with_optimizers(model):
    """Give the harness the optimizers, schedulers and scaler that ``optimizers_schedulers_step`` drives."""
    net_parameters = [parameter for parameter in model.net.parameters() if parameter.requires_grad]
    for name, parameters in (("net", net_parameters), ("curve_head", list(model.curve_head.parameters()))):
        optimizer = torch.optim.Adam(parameters, lr=LR, betas=BETAS)
        setattr(model, f"{name}_optimizer", optimizer)
        setattr(model, f"{name}_lr_scheduler", torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0))
    if model.config.loss_config.inner_steps > 0:
        model.curve_head_inner_optimizer = torch.optim.Adam(model.curve_head.parameters(), lr=INNER_LR, betas=BETAS)
    model.grad_scaler = torch.amp.GradScaler(enabled=False)
    return net_parameters + list(model.curve_head.parameters())


def test_idle_hops_take_the_optimizer_step_with_a_zero_gradient():
    net = _toy()
    model = _model(net, inner_steps=0)
    parameters = _with_optimizers(model)
    grid = net.noise_scheduler.student_grid(net.ptd_hops)
    layer = net.blocks[0]["mix"]
    heads = model.curve_head.heads[PTDCurveHead.UNIMODAL]

    # The first hop is trained; the experts of the other hops have no gradient until the optimizer step.
    model._compute_loss(_state(), 0, grid, None, None)[0]["total_loss"].backward()
    assert layer.lora_B[0].weight.grad.any() and heads[0].weight.grad.any()
    assert all(pair[hop].weight.grad is None for hop in (1, 2) for pair in (layer.lora_A, layer.lora_B, heads))
    model.optimizers_schedulers_step(1)
    assert all(parameter.grad is not None for parameter in parameters)
    assert not layer.lora_B[1].weight.grad.any() and not heads[2].weight.grad.any()

    # With its zero gradient, the first expert keeps moving on its momentum while the second hop is trained.
    model.optimizers_zero_grad(2)
    before = layer.lora_B[0].weight.detach().clone(), heads[0].weight.detach().clone()
    model._compute_loss(_state(), 1, grid, None, None)[0]["total_loss"].backward()
    assert layer.lora_B[0].weight.grad is None and heads[0].weight.grad is None
    model.optimizers_schedulers_step(2)
    assert not layer.lora_B[0].weight.grad.any() and not heads[0].weight.grad.any()
    assert not torch.equal(layer.lora_B[0].weight, before[0]) and not torch.equal(heads[0].weight, before[1])

    # The gradients of a trained hop are left as they are.
    model.optimizers_zero_grad(3)
    model._compute_loss(_state(), 2, grid, None, None)[0]["total_loss"].backward()
    trained = layer.lora_B[2].weight.grad.clone()
    model.optimizers_schedulers_step(3)
    assert trained.any() and torch.equal(layer.lora_B[2].weight.grad, trained)


@pytest.mark.parametrize(("kind", "bias"), [("token", True), ("av", True), ("token", False)])
def test_inner_loop_takes_optimizer_steps_on_the_deviation_equation(kind, bias):
    inner_steps = 3
    net = _toy(kind) if bias else _toy(kind, bias=False)
    model = _model(net, inner_steps=inner_steps, modality_lossnorm=False)
    _with_optimizers(model)
    reads = _record_reads(model)
    state, hop = _state(kind), 1
    grid = net.noise_scheduler.student_grid(net.ptd_hops)
    t_start, hop_length = grid[hop].expand(2), grid[hop + 1] - grid[hop]
    projections = model._output_projections()
    heads = {key: model.curve_head.head(hop, key) for key in projections}
    assert all((head.bias is not None) == bias for head in heads.values())
    everything = {name: parameter.detach().clone() for name, parameter in model.curve_head.named_parameters()}
    initial = {key: [parameter.detach().clone() for parameter in head.parameters()] for key, head in heads.items()}

    # Two accumulation rounds on the same hop; the heads then hold the gradient of the iteration's loss.
    for _ in range(2):
        (model._compute_loss(state, hop, grid, None, None)[0]["total_loss"] / 2).backward()
    assert set(model._inner_statistics) == {(hop, key) for key in projections}
    assert all(len(rounds) == 2 for rounds in model._inner_statistics.values())
    assert all(projection.captured is None and not projection.capture for projection in projections.values())
    model._inner_loop_step(iteration=1)
    assert not model._inner_statistics
    assert all(parameter.grad is None for parameter in model.curve_head.parameters())
    updated = {key: [parameter.detach().clone() for parameter in head.parameters()] for key, head in heads.items()}

    # Only the heads of the trained hop move, and only they have a state in the inner optimizer.
    trained = {id(parameter) for head in heads.values() for parameter in head.parameters()}
    state_of = model.curve_head_inner_optimizer.state
    for name, parameter in model.curve_head.named_parameters():
        if id(parameter) in trained:
            assert int(state_of[parameter]["step"]) == inner_steps
        else:
            assert torch.equal(parameter.detach(), everything[name]) and parameter not in state_of
    assert not model.curve_head_optimizer.state

    # Reference: Adam on the summed squared deviation residual per token, through the network itself.
    with torch.no_grad():
        for key, head in heads.items():
            for parameter, value in zip(head.parameters(), initial[key]):
                parameter.copy_(value)
    rounds = [reads[:2], reads[2:]]
    parameters = [parameter for head in heads.values() for parameter in head.parameters()]
    optimizer = torch.optim.Adam(parameters, lr=INNER_LR, betas=BETAS, eps=1e-8)
    for _ in range(inner_steps):
        optimizer.zero_grad()
        prediction = net(state, t_start, hop=hop, curve=True)
        loss = 0.0
        for key in projections:
            coefficients = (prediction if key is None else prediction[key])[:, : net.curve_terms]
            tokens = coefficients[:, 0, 0].numel() // (PATCH if kind == "token" else 1)
            for pair in rounds:
                slopes = [curve_basis((t - t_start) / hop_length, hop_length, net.curve_terms)[1] for t, _ in pair]
                flows = [flow if key is None else flow[key] for _, flow in pair]
                mean_slopes, mean_flow = 0.5 * (slopes[0] + slopes[1]), 0.5 * (flows[0] + flows[1])
                for read_slopes, flow in zip(slopes, flows):
                    weights = (read_slopes - mean_slopes).float()
                    weights = weights.view(*weights.shape, *([1] * (coefficients.dim() - 2)))
                    residual = (weights * coefficients).sum(1) - (flow - mean_flow)
                    loss = loss + residual.pow(2).sum() / (2 * tokens)
        loss.backward()
        optimizer.step()

    for key, head in heads.items():
        assert not torch.allclose(updated[key][0], initial[key][0])
        for value, parameter in zip(updated[key], head.parameters()):
            torch.testing.assert_close(value, parameter.detach(), rtol=1e-3, atol=1e-5)


def test_inner_loop_runs_after_the_optimizer_step_and_skips_validation_and_the_march(monkeypatch):
    net = _toy()
    model = _model(net, inner_steps=1, march_steps=2)
    grid = net.noise_scheduler.student_grid(net.ptd_hops)
    with torch.no_grad():
        model._compute_loss(_state(), 0, grid, None, None)
    # The marched hop has no curvature target.
    model._compute_loss(_state(), net.ptd_hops - 1, grid, None, None)
    assert not model._inner_statistics

    calls = []
    monkeypatch.setattr(
        "fastgen.methods.model.FastGenModel.optimizers_schedulers_step", lambda self, iteration: calls.append("step")
    )
    monkeypatch.setattr(PTDModel, "_inner_loop_step", lambda self, iteration: calls.append("inner"))
    monkeypatch.setattr(PTDModel, "get_optimizers", lambda self, iteration: [])
    model.optimizers_schedulers_step(1)
    assert calls == ["step"]
    model._compute_loss(_state(), 0, grid, None, None)
    model.optimizers_schedulers_step(2)
    assert calls == ["step", "step", "inner"]


def _built_model(inner_steps=2, **model_overrides):
    """A ``PTDModel`` built from its config on the toy network and prepared for training, as the trainer does."""
    config = create_config().model
    config.net = L(_ToyPTD)(lora_rank=2, curve_terms=3)
    config.student_grid_cfg = _explicit_grid(GRID)
    config.device = "cpu"
    config.pretrained_model_path = None
    config.input_shape = [2, 3 * PATCH]
    config.loss_config.inner_steps = inner_steps
    config.loss_config.march_steps = 2
    config.net_optimizer.lr = LR
    config.net_optimizer.betas = BETAS
    config.net_optimizer.weight_decay = 0.0
    config.net_scheduler.warm_up_steps = [0]
    for name, value in model_overrides.items():
        setattr(config, name, value)
    torch.manual_seed(0)
    model = PTDModel(config)
    model.on_train_begin()
    model.init_optimizers()
    return model


def _train(model, iterations, start=0, carried=None):
    """Run the trainer's step: backward, the joint clip, the optimizer step, and the carry to the next hop."""
    clip = instantiate(create_config().trainer.callbacks.grad_clip)
    data = {"idx": [0, 1], "condition": torch.zeros(2, 1)}
    for iteration in range(start + 1, start + iterations + 1):
        torch.manual_seed(iteration)
        loss_map, outputs = model.single_train_step(dict(data) if carried is None else {**data, **carried}, iteration)
        loss_map["total_loss"].backward()
        clip.on_optimizer_step_begin(model, iteration)
        model.optimizers_schedulers_step(iteration)
        model.optimizers_zero_grad(iteration)
        carried = outputs[CARRY_OUTPUT_KEY]
    return carried


def test_sharded_checkpoints_find_the_root_of_the_inner_optimizer():
    from fastgen.utils.checkpointer import _optimizer_root

    roots = torch.nn.ModuleDict({"net": torch.nn.Linear(1, 1), "curve_head": torch.nn.Linear(1, 1)})
    assert _optimizer_root(roots, "net") is roots["net"]
    assert _optimizer_root(roots, "curve_head") is _optimizer_root(roots, "curve_head_inner") is roots["curve_head"]
    with pytest.raises(KeyError, match="names no model root"):
        _optimizer_root(roots, "network")


def test_curvature_heads_are_a_model_root_that_trains_and_resumes(tmp_path):
    model = _built_model()
    assert isinstance(model.curve_head, PTDCurveHead) and _curve_head(model.net) is model.curve_head
    assert list(model.model_dict) == ["net", "curve_head"] and set(model.module_dict) == {"net", "curve_head"}
    assert set(model.scheduler_dict) == {"net", "curve_head"}
    # The inner steps have an optimizer of their own, which exists only with them.
    assert set(model.optimizer_dict) == {"net", "curve_head", "curve_head_inner"}
    assert model.curve_head_inner_optimizer.defaults["betas"] == (0.9, 0.99)
    assert set(_built_model(inner_steps=0).optimizer_dict) == {"net", "curve_head"}
    assert model.curve_head.training and all(p.requires_grad for p in model.curve_head.parameters())
    # The heads follow the network's optimizer and scheduler unless they are given their own.
    assert model.curve_head_optimizer.defaults == model.net_optimizer.defaults
    assert len(model.curve_head_optimizer.param_groups[0]["params"]) == 2 * model.net.ptd_hops
    own = copy.deepcopy(create_config().model.net_optimizer)
    own.lr = 3e-3
    assert _built_model(curve_head_optimizer=own).curve_head_optimizer.defaults["lr"] == 3e-3

    # Six iterations visit every hop twice; the heads of the hops with a curvature target move.
    carried = _train(model, 6)
    heads = model.curve_head.heads[PTDCurveHead.UNIMODAL]
    assert heads[0].weight.any() and heads[1].weight.any() and not heads[2].weight.any()
    assert [int(model.curve_head_optimizer.state[head.weight]["step"]) for head in heads] == [6, 6, 6]
    # Two inner steps on each of the two visits of a hop with a curvature target.
    inner = model.curve_head_inner_optimizer.state
    assert [int(inner[head.weight]["step"]) for head in heads[:2]] == [4, 4] and heads[2].weight not in inner

    # A checkpoint holds the heads next to the network, with their optimizer, and none of them in the network.
    checkpointer = Checkpointer(BaseCheckpointerConfig(save_dir=str(tmp_path)))
    path = checkpointer.save(
        model.model_dict,
        optimizer_dict=model.optimizer_dict,
        scheduler_dict=model.scheduler_dict,
        grad_scaler=model.grad_scaler,
        iteration=6,
    )
    state = torch.load(path, weights_only=False)
    assert set(state["model"]) == {"net", "curve_head"}
    assert set(state["optimizer"]) == {"net", "curve_head", "curve_head_inner"}
    assert set(state["model"]["curve_head"]) == set(model.curve_head.state_dict())
    assert not any("heads" in name for name in state["model"]["net"])

    # Sampling needs no heads: the network's state loads into a network without them.
    sampler = _ToyPTD(student_grid_cfg=_explicit_grid(GRID), lora_rank=2, curve_terms=3)
    sampler.load_state_dict(state["model"]["net"])
    noise = _state()
    torch.manual_seed(5)
    expected = model.generator_fn(model.net, noise)
    torch.manual_seed(5)
    assert torch.equal(model.generator_fn(sampler, noise), expected)

    # A resumed run continues the heads and their optimizer: it ends where the uninterrupted run ends.
    resumed = _built_model()
    iteration = checkpointer.load(
        resumed.model_dict,
        optimizer_dict=resumed.optimizer_dict,
        scheduler_dict=resumed.scheduler_dict,
        grad_scaler=resumed.grad_scaler,
        path=path,
    )
    assert iteration == 6
    _train(model, 3, start=6, carried=carried)
    _train(resumed, 3, start=6, carried=copy.deepcopy(carried))
    for name in ("net", "curve_head"):
        continued, restored = model.model_dict[name].state_dict(), resumed.model_dict[name].state_dict()
        assert continued.keys() == restored.keys()
        assert all(torch.equal(continued[key], restored[key]) for key in continued)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def test_build_model_requires_a_ptd_network_and_uses_its_base_as_the_teacher(monkeypatch):
    monkeypatch.setattr(FastGenModel, "build_model", lambda self: None)
    monkeypatch.setattr(FastGenModel, "load_student_weights_and_ema", lambda self: None)
    model = _model(_toy())
    del model.teacher, model.curve_head
    model.build_model()
    assert isinstance(model.teacher, SharedBaseTeacher) and model.teacher.base_net is model.net
    # Training reads the curvature heads, which the method owns; sampling builds none.
    assert isinstance(model.curve_head, PTDCurveHead) and _curve_head(model.net) is model.curve_head
    assert list(model.model_dict) == ["net", "curve_head"]
    del model.curve_head
    model.config.inference = True
    model.build_model()
    assert not hasattr(model, "curve_head") and list(model.model_dict) == ["net"]
    model.config.inference = False

    # A student checkpoint would replace the trunk that is the teacher.
    model.config.pretrained_student_net_path = "student.pth"
    with pytest.raises(ValueError, match="explicit separate teacher"):
        model.build_model()
    model.config.pretrained_student_net_path = None

    model.net = _ToyTokenNet(student_grid_cfg=_explicit_grid(GRID))
    with pytest.raises(TypeError, match="requires a PTD network"):
        model.build_model()


def test_ptd_method_config_defaults_to_the_unified_recipe():
    config = ModelConfig()
    assert config.student_sample_type == "sde"
    assert config.loss_config.march_last_hop and config.loss_config.inner_steps == 0
    assert config.curve_head_optimizer is None and config.curve_head_scheduler is None
    callbacks = create_config().trainer.callbacks
    # One clip norm over the adapters and the curvature heads.
    assert list(callbacks.grad_clip.model_key) == ["net", "curve_head"] and "carry" in callbacks

    for field, value, message in (
        ("march_steps", 0, "march_steps"),
        ("inner_steps", -1, "inner_steps"),
        ("march_shift", 0.0, "march_shift"),
    ):
        config = ModelConfig()
        setattr(config.loss_config, field, value)
        with pytest.raises(ValueError, match=message):
            PTDModel(config)

    config = ModelConfig()
    config.student_sample_type = "ddpm"
    with pytest.raises(ValueError, match="student_sample_type"):
        PTDModel(config)


@pytest.mark.parametrize(
    ("module_name", "target", "steps", "lora_rank", "march_steps", "inner_steps", "max_iter", "save_ckpt_iter"),
    [
        ("fastgen.configs.experiments.WanT2V.config_ptd", WanPTD, 4, 128, 8, 0, 96, 32),
        ("fastgen.configs.experiments.WanT2V.config_ptd_14b", WanPTD, 4, 512, 8, 0, 96, 32),
        ("fastgen.configs.experiments.MiniMaxH3.config_ptd", MiniMaxH3PTD, 4, 128, 8, 4, 100, 25),
        ("fastgen.configs.experiments.MiniMaxH3.config_ptd_6step", MiniMaxH3PTD, 6, 128, 6, 4, 150, 25),
    ],
)
def test_checked_in_ptd_recipes_share_one_recipe(
    module_name, target, steps, lora_rank, march_steps, inner_steps, max_iter, save_ckpt_iter
):
    config = importlib.import_module(module_name).create_config()
    model = config.model
    assert model.net._target_ is target and model.teacher is None and "teacher" not in model.extra_fsdp_modules
    assert model.net.lora_rank == lora_rank and model.net.curve_terms == 8
    grid = model.student_grid_cfg
    assert grid.steps == steps and grid.grid_type == "explicit"
    timesteps = grid.grid_kwargs["timesteps"]
    assert len(timesteps) == steps + 1 and timesteps[0] == 0.999 and timesteps[-1] == 0.0
    assert model.student_sample_type == "sde"
    assert model.loss_config.march_last_hop and model.loss_config.march_steps == march_steps
    assert model.loss_config.march_shift is not None and model.loss_config.inner_steps == inner_steps
    assert model.net_optimizer.lr == 1e-4 and tuple(model.net_optimizer.betas) == (0.9, 0.99)
    assert (model.precision, model.precision_model, model.precision_opt) == ("float32", "bfloat16", "float32")
    assert "carry" in config.trainer.callbacks and "ema" not in config.trainer.callbacks
    # The curvature heads follow the network's optimizer and share its clip norm.
    assert model.curve_head_optimizer is None and model.curve_head_scheduler is None
    assert list(config.trainer.callbacks.grad_clip.model_key) == ["net", "curve_head"]
    assert config.trainer.callbacks.grad_clip.grad_norm == 1
    assert config.trainer.max_iter == max_iter and config.trainer.save_ckpt_iter == save_ckpt_iter
    assert config.trainer.fsdp
