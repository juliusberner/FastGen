# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


from typing import Optional

import attrs
from omegaconf import DictConfig

from fastgen.callbacks.carry import CarryCallback
from fastgen.configs.instantiate import LazyCall as L
from fastgen.configs.config import (
    BaseModelConfig,
    BaseConfig,
)
from fastgen.configs.callbacks import BASE_CALLBACKS
from fastgen.configs.callbacks import GradClip_CALLBACK
from fastgen.configs.opt import get_optimizer
from fastgen.methods import PTDModel


@attrs.define
class LossConfig:
    """Config for the losses in PTD"""

    # on the last hop, regress the mean velocity of a teacher Euler march from the carried state
    # instead of the two teacher reads on the student's path
    march_last_hop: bool = True
    # number of teacher Euler steps of the march
    march_steps: int = 8
    # exponential time shift under which the march nodes are uniform; None spaces them uniformly in time
    march_shift: float | None = None
    # steps of curve_head_inner_optimizer on the curvature heads of the trained hop after every optimizer
    # step, each on the exact gradient of the batch's deviation equation at the heads' current weights
    # (0 disables them); their float32 least-squares statistics need IEEE matmuls, the default
    # trainer.tf32_matmul=False
    inner_steps: int = 0
    # multimodal networks: divide each modality's loss by its own detached value
    modality_lossnorm: bool = True


@attrs.define
class ModelConfig(BaseModelConfig):
    # Hop transition in training and sampling: "ode" takes the Euler step; "sde" keeps the clean end of
    # the hop's chord and draws the noise of the next node afresh, at every transition but the last.
    student_sample_type: str = "sde"
    # Optimizer and scheduler of the curvature heads, the model root "curve_head" next to the network;
    # None follows net_optimizer and net_scheduler.
    curve_head_optimizer: Optional[DictConfig] = None
    curve_head_scheduler: Optional[DictConfig] = None
    # Optimizer of the loss_config.inner_steps, with a state of its own next to curve_head_optimizer.
    curve_head_inner_optimizer: DictConfig = attrs.field(
        factory=lambda: L(get_optimizer)(
            model=None, optim_type="adam", lr=1e-4, weight_decay=0.0, betas=(0.9, 0.99), eps=1e-8
        )
    )
    # config for losses
    loss_config: LossConfig = attrs.field(factory=LossConfig)


@attrs.define
class Config(BaseConfig):
    model: ModelConfig = attrs.field(factory=ModelConfig)
    model_class: DictConfig = attrs.field(factory=lambda: L(PTDModel)(config=None))


def create_config():
    config = Config()

    # trainer
    config.trainer.callbacks = DictConfig(
        {
            **GradClip_CALLBACK,
            **BASE_CALLBACKS,
        }
    )
    # One clip norm over the network's adapters and the curvature heads, which train on one loss.
    config.trainer.callbacks.grad_clip.model_key = ["net", "curve_head"]
    # PTD rollouts are lockstep: the end of a hop is the next iteration's input.
    config.trainer.callbacks.carry = L(CarryCallback)()
    config.trainer.tf32_conv = False
    config.trainer.fp16_reduced_precision_reduction = False

    # The teacher is the student's trunk with the adapters off, so there is no separate teacher to shard.
    config.model.extra_fsdp_modules = []

    return config
