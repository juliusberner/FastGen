# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The final linear layer(s) of a network, as the output-head mixins describe and replace them.

``FinalLinearSpec`` names the ``nn.Linear`` output projection(s) of an architecture and the layout of their
rows; ``PDDSpec`` and ``PTDSpec`` build on it. ``make_variant`` binds a mixin and its spec to a base network
class.
"""

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Union

from torch import nn

from fastgen.networks.network import FastGenNetwork
from fastgen.utils.basic_utils import nested_get


# Supported output-channel layouts of a final linear whose rows gain a head axis.
#   - "patch_major":   base rows are laid out as (patch, C); heads are inserted
#                       between them  -> (patch, heads, C).
#   - "channel_major": base rows are laid out as (C, patch); heads are inserted
#                       before the channel axis -> (heads, C, patch).
# In both cases the rule is: the head axis is inserted immediately *before* the
# channel axis so that, after the architecture's own unpatchify/unpack, the
# output channel dim reads ``(heads, C)`` and can be split with
# ``output.unflatten(channel_dim, (num_heads, -1))``.
CHANNEL_LAYOUTS = ("patch_major", "channel_major")


@dataclass
class FinalLinearSpec:
    """Per-architecture description of the final linear layer(s).

    Every field accepts a single value (unimodal network, tensor output) or a
    ``{modality: value}`` mapping (one output projection per modality, dict
    output); single values broadcast across a mapping-valued ``final_linear``.

    Args:
        final_linear: Dotted attribute path to the final ``nn.Linear`` from
            the network instance (e.g. ``"transformer.proj_out"``), or
            ``{modality: path}`` for a multimodal network.
        channel_layout: Axis order of the base network's output features:
            ``"patch_major"`` (patch axis before channel) or
            ``"channel_major"`` (channel before patch). Determines how
            a head axis is interleaved so the output channel axis reads
            ``(heads, C)``. Required, because ``patch_major`` additionally
            needs ``out_channels`` while ``channel_major`` needs nothing.
        out_channels_path: Optional dotted path to the latent channel count
            ``C`` (e.g. ``"transformer.config.out_channels"``). Used only for
            ``patch_major``.
    """

    final_linear: Union[str, Mapping[str, str]]
    channel_layout: Union[str, Mapping[str, str]]
    out_channels_path: Optional[Union[str, Mapping[str, str]]] = None

    def __post_init__(self):
        for key in self.final_linears:
            layout = self.resolve(self.channel_layout, key)
            if layout not in CHANNEL_LAYOUTS:
                raise ValueError(
                    f"channel_layout must be one of {CHANNEL_LAYOUTS}, got {layout!r}"
                    + (f" for modality {key!r}" if key is not None else "")
                )

    @property
    def final_linears(self) -> Dict[Optional[str], str]:
        """``{modality: path}``; the sole key is ``None`` for a unimodal spec."""
        if isinstance(self.final_linear, str):
            return {None: self.final_linear}
        return dict(self.final_linear)

    @staticmethod
    def resolve(value: Any, key: Optional[str]) -> Any:
        """Read a per-modality spec field for *key*, or broadcast a single value."""
        if key is not None and isinstance(value, Mapping):
            return value.get(key)
        return value

    def enabled_final_linears(self, net: nn.Module) -> Dict[Optional[str], str]:
        """``final_linears`` restricted to the modalities that *net* enables through its ``modalities``
        attribute; a network without that attribute enables all of them."""
        enabled = getattr(net, "modalities", None)
        return {
            key: path for key, path in self.final_linears.items() if key is None or enabled is None or key in enabled
        }

    def patch_factor(
        self, net: nn.Module, key: Optional[str], linear: nn.Linear, out_channels: Optional[int] = None
    ) -> int:
        """Number of output features of *linear* per latent channel, which a head axis is placed behind.

        ``channel_major`` puts the head axis outermost and needs no patch grouping (1). ``patch_major``
        needs the latent channel count: *out_channels*, or else the value at ``out_channels_path``.
        """
        if self.resolve(self.channel_layout, key) == "channel_major":
            return 1
        out_channels_path = self.resolve(self.out_channels_path, key)
        if out_channels is None and out_channels_path is not None:
            out_channels = nested_get(net, out_channels_path, separator=".")
        if out_channels is None:
            raise ValueError(
                f"patch_major layout needs out_channels: pass it at init or set "
                f"out_channels_path in the spec (final_linear='{self.final_linears[key]}')."
            )
        if linear.out_features % out_channels != 0:
            raise ValueError(f"out_features={linear.out_features} is not divisible by out_channels={out_channels}.")
        return linear.out_features // out_channels

    def like_spec(self, values: Mapping[Optional[str], Any]) -> Any:
        """*values* by modality in the structure of ``final_linear``: the sole value for a unimodal spec,
        the ``{modality: value}`` dict otherwise."""
        return values[None] if isinstance(self.final_linear, str) else dict(values)


def make_variant(
    base_cls: type,
    mixin_cls: type,
    namespace: Dict[str, Any],
    label: str,
    name: Optional[str] = None,
    module: Optional[str] = None,
) -> type:
    """Create the *label* variant of ``base_cls``: ``mixin_cls`` in front of it, with the class attributes
    of *namespace*.

    The class is named ``name`` or ``<base><label>``. ``module`` becomes its ``__module__``, so that the
    class is importable as a network ``_target_`` from the module where it is bound.
    """
    if not issubclass(base_cls, FastGenNetwork):
        raise TypeError(f"{label} can only wrap a FastGenNetwork, got {base_cls.__name__}")
    if not isinstance(mixin_cls, type):
        raise TypeError(f"mixin_cls must be a class, got {type(mixin_cls).__name__}")
    if module is not None and not isinstance(module, str):
        raise TypeError(f"module must be a string or None, got {type(module).__name__}")
    namespace = dict(namespace)
    if module is not None:
        namespace["__module__"] = module
    return type(name or f"{base_cls.__name__}{label}", (mixin_cls, base_cls), namespace)
