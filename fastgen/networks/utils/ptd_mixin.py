# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parametric Trajectory Distillation (PTD) network wrapper.

``make_ptd`` turns a rectified-flow ``FastGenNetwork`` whose final output layer
is an ``nn.Linear`` into a PTD student; a small ``PTDSpec`` supplies the
architecture-specific details (which ``nn.Linear`` layers get an adapter, where
the output projection lives and how its features are laid out)::

    WanPTD = make_ptd(
        Wan,
        PTDSpec(
            final_linear="transformer.proj_out",
            channel_layout="patch_major",
            out_channels_path="transformer.config.out_channels",
            lora_roots=("transformer.blocks",),
            lora_targets=("to_q", "to_k", "to_v", "to_out.0", "ffn.net.0.proj", "ffn.net.2"),
        ),
        module=__name__,
    )
    net = WanPTD(student_grid_cfg=..., model_id_or_local_path=...)

A PTD student takes one step per interval ("hop") of its student grid and owns
one adapter set per hop on a frozen trunk:

* ``HopLoRALinear``: a frozen ``nn.Linear`` plus one LoRA pair per hop.
* ``PTDOutputProj``: replaces an output projection. A per-hop LoRA on the frozen
  projection predicts the hop's mean velocity ``h``.

All of them read the active hop from one ``HopRef`` that ``forward(hop=...)``
sets. With the adapters disabled (``adapters_disabled``) the network is the
unmodified base model, so the same trunk serves as the teacher through
``SharedBaseTeacher``. Adapter state keeps one layout for every architecture
(``lora_A.<hop>``, ``lora_B.<hop>``).

The training read additionally predicts ``curve_terms`` curvature coefficients
per hop. Their heads are no part of the network: sampling never reads them, so
they are a root of their own (``PTDCurveHead``, with the state layout
``heads.<output>.<hop>``) that ``init_curve_head`` creates and attaches to the
output projections, and that the method optimizes and checkpoints next to the
network, like the fake score of a distribution-matching method.
"""

import contextlib
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple, Union

import torch
from torch import nn

from fastgen.networks.lora_utils import LoRAMixin
from fastgen.networks.module import FastGenModule
from fastgen.networks.utils.final_linear import FinalLinearSpec, make_variant
from fastgen.utils.basic_utils import nested_get, nested_set
from fastgen.utils.tree_utils import DICT_TYPES, per_modality
import fastgen.utils.logging_utils as logger


class HopRef:
    """Routing state shared by every hop module of one network."""

    def __init__(self, num_hops: int):
        self.num_hops = num_hops
        # Active hop expert.
        self.hop = 0
        # Training read: curvature coefficients and mean velocity; otherwise the mean velocity alone.
        self.curve = False
        # False selects the base model: adapters off and the original output projections.
        self.enabled = True


def _adopt_base_keys(state_dict: Dict[str, Any], prefix: str, base: str) -> None:
    """Move the ``weight`` / ``bias`` that the un-wrapped ``nn.Linear`` has under *prefix* to the frozen base
    layer at ``prefix + base``, so a checkpoint of the base network loads into its PTD variant."""
    for name in ("weight", "bias"):
        if prefix + name in state_dict and prefix + base + name not in state_dict:
            state_dict[prefix + base + name] = state_dict.pop(prefix + name)


class HopLoRALinear(nn.Module):
    """A frozen ``nn.Linear`` with one LoRA pair per hop: ``y = W x + b + B_hop A_hop x``.

    ``A`` is drawn from ``N(0, 1 / rank^2)`` and ``B`` starts at zero, so every hop starts as the base layer.
    Only the pair of the active hop is part of a forward.
    """

    def __init__(self, base: nn.Linear, rank: int, hop_ref: HopRef):
        super().__init__()
        self.base = base
        self.hop_ref = hop_ref
        factory = dict(dtype=base.weight.dtype, device=base.weight.device)
        self.lora_A = nn.ModuleList(
            nn.Linear(base.in_features, rank, bias=False, **factory) for _ in range(hop_ref.num_hops)
        )
        self.lora_B = nn.ModuleList(
            nn.Linear(rank, base.out_features, bias=False, **factory) for _ in range(hop_ref.num_hops)
        )
        # Meta tensors receive rank 0's values during preparation.
        if not base.weight.is_meta:
            for lora_a, lora_b in zip(self.lora_A, self.lora_B):
                nn.init.normal_(lora_a.weight, std=1.0 / rank)
                nn.init.zeros_(lora_b.weight)

    # Callers that read the wrapped layer's attributes see the frozen base.
    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.base.bias

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Load the un-wrapped layer of a base checkpoint into the frozen base; leave a PTD checkpoint unchanged."""
        _adopt_base_keys(state_dict, prefix, "base.")
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        ref = self.hop_ref
        if not ref.enabled:
            return y
        lora_a, lora_b = self.lora_A[ref.hop], self.lora_B[ref.hop]
        return y + lora_b(lora_a(x.to(lora_a.weight.dtype))).to(y.dtype)


class _CurveHeadLinear(nn.Linear):
    """A linear head that takes its input in the dtype of its weight, or in a wider autocast dtype."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Read the dtype inside the head: under FSDP, a head that is a group of its own only holds its
        # compute weight from its own forward hook on.
        dtype = self.weight.dtype
        if torch.is_autocast_enabled(x.device.type):
            # Autocast runs the product in its dtype, so rounding the input below it would only lose
            # precision, e.g. where a network runs its output projection under FP32 autocast.
            dtype = torch.promote_types(dtype, torch.get_autocast_dtype(x.device.type))
        return super().forward(x.to(dtype))


class PTDCurveHead(FastGenModule):
    """The curvature heads of a PTD student: per output projection and hop, one zero-initialized linear head
    that maps the final features to the hop's curvature coefficients.

    Only the training read uses them, so they are a root of their own next to the network, like the fake
    score of a distribution-matching method: the method optimizes them with an optimizer of their own and
    checkpoints them under their own name, and the network's state holds what sampling needs.
    ``PTDMixin.init_curve_head`` creates them for a network and attaches them to its output projections.
    """

    # Name of the sole output projection of a unimodal network.
    UNIMODAL = "output"

    # Dtype that the heads compute in; ``None`` follows the model's precision. A network that computes its
    # output projections in another dtype sets it on the heads it creates, so that they read the same
    # features in the same precision.
    pinned_precision_model: Optional[torch.dtype] = None

    def __init__(self, features: Mapping[Optional[str], Tuple[int, int, bool]], num_hops: int):
        """
        Args:
            features: ``(in_features, out_features, bias)`` of the heads of every output projection, by
                modality; the sole key is ``None`` for a unimodal network.
            num_hops: Number of hops; each has heads of its own.
        """
        super().__init__()
        self.heads = nn.ModuleDict(
            {
                self.UNIMODAL if key is None else key: nn.ModuleList(
                    _CurveHeadLinear(in_features, out_features, bias=bias) for _ in range(num_hops)
                )
                for key, (in_features, out_features, bias) in features.items()
            }
        )
        for parameter in self.parameters():
            nn.init.zeros_(parameter)

    @property
    def precision_model(self) -> Optional[torch.dtype]:
        pinned = self.pinned_precision_model
        return super().precision_model if pinned is None else pinned

    def head(self, hop: int, key: Optional[str] = None) -> nn.Linear:
        """The head of ``hop`` on the output projection ``key``."""
        return self.heads[self.UNIMODAL if key is None else key][hop]

    def forward(self, features: torch.Tensor, hop: int, key: Optional[str] = None) -> torch.Tensor:
        """The curvature coefficients of ``hop`` from the final ``features`` of the output projection ``key``."""
        return self.head(hop, key)(features)


class PTDOutputProj(nn.Module):
    """Output projection of a PTD student.

    ``main`` is the frozen projection with a per-hop LoRA of full rank, i.e. an exact dense per-hop delta, and
    predicts the mean velocity ``h`` of the hop. The training read adds the curvature coefficients of the
    attached ``curve_head``, which is held by reference and never registered: its parameters belong to
    their own root (``PTDCurveHead``). The head axis is inserted immediately before the channel axis, as
    for PDD (``CHANNEL_LAYOUTS``), so the unpatchified channel axis of the training read is
    ``(curve_terms + 1, C)``: the coefficients, then ``h``.

    With ``capture`` set, the training read keeps the heads' input and output in ``captured``, from which
    the method builds the least-squares statistics of its inner loop without another forward pass.
    """

    def __init__(
        self,
        base: nn.Linear,
        hop_ref: HopRef,
        curve_terms: int,
        patch_factor: int,
        channel_layout: str,
        key: Optional[str] = None,
    ):
        super().__init__()
        self.hop_ref = hop_ref
        self.curve_terms = curve_terms
        self.patch_factor = patch_factor
        self.channel_layout = channel_layout
        # The modality of this projection in a multimodal network, which names its heads.
        self.key = key
        self.main = HopLoRALinear(base, base.out_features, hop_ref)
        self.capture = False
        self.captured: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self.attach_curve_head(None)

    def attach_curve_head(self, curve_head: Optional[PTDCurveHead]) -> None:
        """Set the heads that the training read takes its curvature coefficients from."""
        # Bypass Module registration: the heads' parameters must not become the network's.
        object.__setattr__(self, "curve_head", curve_head)

    @property
    def weight(self) -> torch.Tensor:
        return self.main.weight

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.main.bias

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Load the un-wrapped projection of a base checkpoint into the frozen base; leave a PTD checkpoint
        unchanged."""
        _adopt_base_keys(state_dict, prefix, "main.base.")
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ref = self.hop_ref
        if not (ref.enabled and ref.curve):
            return self.main(x)
        if self.curve_head is None:
            raise RuntimeError(
                "The PTD training read needs the curvature heads; create them with the network's init_curve_head()."
            )
        terms = self.curve_terms
        mean_velocity = self.main(x)
        coefficients = self.curve_head(x, ref.hop, self.key)
        if self.capture:
            self.captured = (x.detach(), coefficients)
        coefficients = coefficients.to(mean_velocity.dtype)
        if self.channel_layout == "channel_major":
            mean_velocity = mean_velocity.unsqueeze(-2)
            coefficients = coefficients.unflatten(-1, (terms, -1))
            return torch.cat([coefficients, mean_velocity], dim=-2).flatten(-2)
        mean_velocity = mean_velocity.unflatten(-1, (self.patch_factor, 1, -1))
        coefficients = coefficients.unflatten(-1, (self.patch_factor, terms, -1))
        return torch.cat([coefficients, mean_velocity], dim=-2).flatten(-3)


@dataclass(kw_only=True)
class PTDSpec(FinalLinearSpec):
    """Per-architecture description of the layers PTD adapts: the final linear layer(s) of
    ``FinalLinearSpec`` and the ``nn.Linear`` layers that get a per-hop LoRA.

    Args:
        lora_roots: Dotted paths to the modules searched for LoRA targets.
        lora_targets: Suffixes of the qualified names, relative to a root, of the ``nn.Linear`` layers that
            get a per-hop LoRA.

    ``out_channels_path`` is required for ``"patch_major"``.
    """

    lora_roots: Tuple[str, ...]
    lora_targets: Tuple[str, ...]

    def __post_init__(self):
        super().__post_init__()
        for key in self.final_linears:
            layout = self.resolve(self.channel_layout, key)
            if layout == "patch_major" and self.resolve(self.out_channels_path, key) is None:
                raise ValueError("patch_major layout needs out_channels_path")


def _wrap_linears(root: nn.Module, targets: Sequence[str], wrap: Callable[[nn.Linear], nn.Module]) -> int:
    """Replace every ``nn.Linear`` under *root* whose qualified name ends with one of *targets*."""
    num_wrapped = 0
    for name, module in list(root.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if not any(name == target or name.endswith(f".{target}") for target in targets):
            continue
        nested_set(root, name, wrap(module), separator=".")
        num_wrapped += 1
    return num_wrapped


class PTDMixin(LoRAMixin):
    """Mixin that turns a rectified-flow ``FastGenNetwork`` into a PTD student.

    Combine with a base network via ``make_ptd``. The student has one hop expert per interval of its
    default student grid. Only the adapters train; the trunk stays the base model and, with the adapters
    disabled, is the teacher. The curvature heads of the training read live outside the network, see
    ``init_curve_head``.

    The adapter policy is ``LoRAMixin``'s (trainability, adapter-only state, frozen base in
    ``precision_model``), over the per-hop adapters, which exist from construction and are plain modules
    instead of PEFT layers.
    """

    # Set by ``make_ptd``; may also be passed as ``ptd_spec=`` to ``__init__``.
    PTD_SPEC: Optional[PTDSpec] = None

    def __init__(
        self,
        *args,
        lora_rank: int = 128,
        curve_terms: int = 8,
        ptd_spec: Optional[PTDSpec] = None,
        **kwargs,
    ):
        """Build the base network, then add the per-hop adapters and output projections.

        Args:
            lora_rank: Rank of the per-hop LoRA on every target layer.
            curve_terms: Number of curvature coefficients per hop, ``K`` in ``1..8``.
        """
        if not isinstance(lora_rank, int) or isinstance(lora_rank, bool) or lora_rank < 1:
            raise ValueError(f"lora_rank must be a positive int, got {lora_rank!r}")
        if not isinstance(curve_terms, int) or isinstance(curve_terms, bool) or not 1 <= curve_terms <= 8:
            raise ValueError(f"curve_terms must be an int in [1, 8], got {curve_terms!r}")

        # Build the underlying network first (mixin precedes the base in MRO).
        super().__init__(*args, **kwargs)

        spec = ptd_spec if ptd_spec is not None else type(self).PTD_SPEC
        if spec is None:
            raise ValueError(
                "PTDMixin requires a PTDSpec. Build the class via make_ptd(base, spec) "
                "or pass ptd_spec=... to the constructor."
            )
        if self.net_pred_type != "flow":
            raise ValueError(f"PTD heads predict a flow, got net_pred_type={self.net_pred_type!r}")

        # The configured grid rather than ``default_student_steps``: the process-wide ``STUDENT_STEPS``
        # override never changes the number of experts, and PTD rejects sampling with another step count.
        hops = self.noise_scheduler.student_grid_cfg.steps
        if not isinstance(hops, int) or isinstance(hops, bool) or hops < 1:
            raise ValueError(f"student_grid_cfg.steps must be a positive int, got {hops!r}")
        self.ptd_hops = hops
        self.curve_terms = curve_terms
        self._hop_ref = HopRef(self.ptd_hops)

        num_wrapped = 0
        for root_path in spec.lora_roots:
            num_wrapped += _wrap_linears(
                nested_get(self, root_path, separator="."),
                spec.lora_targets,
                lambda linear: HopLoRALinear(linear, lora_rank, self._hop_ref),
            )
        if num_wrapped == 0:
            raise ValueError(
                f"PTDSpec matched no nn.Linear in {type(self).__name__} "
                f"(roots {spec.lora_roots}, targets {spec.lora_targets})."
            )

        output_paths = spec.enabled_final_linears(self)
        for key, path in output_paths.items():
            base = nested_get(self, path, separator=".")
            if not isinstance(base, nn.Linear):
                raise TypeError(f"PTD final layer at '{path}' must be nn.Linear, got {type(base).__name__}.")
            layout = spec.resolve(spec.channel_layout, key)
            projection = PTDOutputProj(
                base, self._hop_ref, curve_terms, spec.patch_factor(self, key, base), layout, key=key
            )
            nested_set(self, path, projection, separator=".")
        if not output_paths:
            raise ValueError(
                f"PTDSpec named no output projection for {type(self).__name__} "
                f"(spec paths {sorted(spec.final_linears.values())}, "
                f"enabled modalities {getattr(self, 'modalities', None)})."
            )
        # Paths rather than modules: storing the layers again would register them twice.
        self._ptd_output_paths: Union[str, Dict[str, str]] = spec.like_spec(output_paths)

        self.requires_grad_(True)
        logger.info(
            f"[PTD] {type(self).__name__}: {self.ptd_hops} hops, rank-{lora_rank} LoRA on {num_wrapped} layers "
            f"and on {len(output_paths)} output projection(s), {curve_terms} curvature terms"
        )

    @property
    def ptd_output_projections(self) -> Union[PTDOutputProj, Dict[str, PTDOutputProj]]:
        """The output projection(s), preserving the spec's unimodal or multimodal structure."""
        return per_modality(lambda path: nested_get(self, path, separator="."), self._ptd_output_paths)

    def init_curve_head(self) -> PTDCurveHead:
        """Create the curvature heads of the training read and attach them to the output projections.

        The heads are a root of their own, outside this network's modules and state: the caller owns the
        returned module and prepares, optimizes, and checkpoints it. Sampling needs no heads.
        """
        projections = self.ptd_output_projections
        projections = dict(projections) if isinstance(projections, DICT_TYPES) else {None: projections}
        features = {
            key: (
                projection.main.in_features,
                projection.main.out_features * self.curve_terms,
                projection.bias is not None,
            )
            for key, projection in projections.items()
        }
        curve_head = PTDCurveHead(features, self.ptd_hops)
        for projection in projections.values():
            projection.attach_curve_head(curve_head)
        return curve_head

    @property
    def lora_enabled(self) -> bool:
        """The per-hop adapters exist from construction."""
        return True

    @contextlib.contextmanager
    def adapters_disabled(self):
        """Run the block as the base model: adapters off and the original output projections."""
        ref = self._hop_ref
        enabled = ref.enabled
        ref.enabled = False
        try:
            yield
        finally:
            ref.enabled = enabled

    def forward(
        self,
        x_t: Any,
        t: torch.Tensor,
        condition: Optional[Any] = None,
        hop: Optional[int] = None,
        curve: bool = False,
        **fwd_kwargs,
    ) -> Any:
        """Run the expert of ``hop``, or the base model inside ``adapters_disabled``.

        ``curve=False`` returns the hop's mean velocity and converts it like a single-time prediction, so
        every ``fwd_pred_type`` applies. ``curve=True`` is the training read and returns, per modality,
        ``[batch, curve_terms + 1, C, ...]``: the curvature coefficients, then the mean velocity, as native
        flows; it accepts no ``fwd_pred_type`` and needs the heads of ``init_curve_head``. Neither read applies the base network's output conditioning,
        which is defined on single-time predictions: training and sampling carry the same unconstrained
        state, as in PDD. The base model inside ``adapters_disabled`` keeps it.
        """
        ref = self._hop_ref
        if not ref.enabled:
            return super().forward(x_t, t, condition, **fwd_kwargs)
        if not isinstance(hop, int) or isinstance(hop, bool) or not 0 <= hop < self.ptd_hops:
            raise ValueError(f"PTD forward requires hop as an int in [0, {self.ptd_hops - 1}], got {hop!r}")
        if fwd_kwargs.get("apply_output_conditioning", False):
            raise NotImplementedError(
                "PTD forward does not apply output conditioning: the base network's constraint acts on "
                "single-time predictions, not on the mean velocity of a hop"
            )
        fwd_kwargs["apply_output_conditioning"] = False
        # The routing stays set after the call: activation-checkpoint recomputation replays the forward with it.
        ref.hop = hop
        ref.curve = curve
        if not curve:
            return super().forward(x_t, t, condition, **fwd_kwargs)
        if "fwd_pred_type" in fwd_kwargs:
            raise TypeError("The PTD training read returns native flows")
        output = super().forward(x_t, t, condition, **fwd_kwargs)
        if not isinstance(output, (torch.Tensor, dict)):
            raise TypeError(f"The PTD training read needs a tensor or per-modality dict, got {type(output).__name__}")
        return per_modality(lambda out: out.unflatten(1, (self.curve_terms + 1, -1)), output)


def make_ptd(
    base_cls: type,
    spec: PTDSpec,
    name: Optional[str] = None,
    mixin_cls: type = PTDMixin,
    module: Optional[str] = None,
) -> type:
    """Create a PTD variant of ``base_cls`` bound to ``spec``.

    The result takes the base network arguments plus optional ``lora_rank=`` and ``curve_terms=``.
    Module-level wrappers should pass ``module=__name__`` so the generated class is importable as a
    network ``_target_`` from the module where it is bound.
    """
    return make_variant(base_cls, mixin_cls, {"PTD_SPEC": spec}, "PTD", name, module)
