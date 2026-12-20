"""Token and sequence score centering (arXiv:2609.20807 and arXiv:2612.02448).

The sampler distribution is fixed data. Both the importance weights and the
head residual must be detached: differentiating either changes the estimator.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import torch

from miles.backends.training_utils.loss.hub.score_centering.importance_sampling import importance_sampling
from miles.backends.training_utils.loss.hub.score_centering.masks import (
    drop_inactive_nan,
    head_probs,
    sanitize_head_log_probs,
    scored_log_probs,
)

if TYPE_CHECKING:
    from miles.backends.training_utils.loss.hub.response_layout import ResponseLayout


@dataclass(frozen=True)
class ScoreCenteringInputs:
    """Sample tensors are [tokens]. Head tensors and mask are [tokens, candidates].

    Sequence MIS requires a layout to identify response boundaries, even for a single response.
    """

    train_log_probs: torch.Tensor
    train_head_log_probs: torch.Tensor
    rollout_log_probs: torch.Tensor
    rollout_head_log_probs: torch.Tensor
    head_mask: torch.Tensor
    advantages: torch.Tensor
    mode: str = "none"
    tis_clip: float = 2.0
    mis_low: float = 0.5
    mis_high: float = 5.0
    seq_mis_low: float = 0.9997
    seq_mis_high: float = 1.0004
    eps: float = 1e-6
    rollout_max_response_len: int | None = None
    layout: ResponseLayout | None = None

    def __post_init__(self) -> None:
        if (
            self.train_log_probs.ndim != 1
            or self.rollout_log_probs.shape != self.train_log_probs.shape
            or self.advantages.shape != self.train_log_probs.shape
            or self.train_head_log_probs.ndim != 2
            or self.train_head_log_probs.shape[0] != self.train_log_probs.shape[0]
            or self.rollout_head_log_probs.shape != self.train_head_log_probs.shape
            or self.head_mask.shape != self.train_head_log_probs.shape
        ):
            raise ValueError("Score-centering sample tensors must be [tokens] and head tensors [tokens, candidates]")


@dataclass(frozen=True)
class ScoreCenteringMetrics:
    """Detached per-token diagnostics before the training loss reducer."""

    correction: torch.Tensor
    train_head_mass: torch.Tensor
    rollout_head_mass: torch.Tensor
    tail_ratio: torch.Tensor
    importance_weight: torch.Tensor

    def as_log_dict(self) -> dict[str, torch.Tensor]:
        """Map existing log names to the tensors without copying their storage."""
        return {
            f"sc_{field.name}": getattr(self, field.name) for field in fields(self)
        }  # config-access-exempt: metric field name comes from dataclasses.fields on this record


def score_centering_loss(inputs: ScoreCenteringInputs) -> tuple[torch.Tensor, ScoreCenteringMetrics]:
    """Return unreduced token losses and detached token metrics.

    Inputs have shape [tokens], except head tensors/mask [tokens, candidates].
    Missing head slots have a false mask. Cancellation is exact for a full
    distribution and approximate when the true tail differs from the modeled,
    rescaled trainer tail.
    """
    sampling = importance_sampling(
        inputs.mode,
        tis_clip=inputs.tis_clip,
        mis_low=inputs.mis_low,
        mis_high=inputs.mis_high,
        seq_mis_low=inputs.seq_mis_low,
        seq_mis_high=inputs.seq_mis_high,
        rollout_max_response_len=inputs.rollout_max_response_len,
    )
    active = inputs.advantages.detach() != 0
    train_head = sanitize_head_log_probs(inputs.train_head_log_probs, inputs.head_mask, active)
    rollout_head = sanitize_head_log_probs(inputs.rollout_head_log_probs, inputs.head_mask, active)
    with torch.no_grad():
        p, q = head_probs(train_head, inputs.head_mask), head_probs(rollout_head, inputs.head_mask)
        p_mass, q_mass = p.sum(-1), q.sum(-1)
        p_tail = (1 - p_mass).clamp_min(inputs.eps)
        q_tail = (1 - q_mass).clamp_min(inputs.eps)
        rho = q_tail / p_tail
        sample_log_ratio = drop_inactive_nan(inputs.train_log_probs - inputs.rollout_log_probs, active, 0.0)
        head_log_ratio = train_head - rollout_head
        weight, head_mass, alpha = sampling.weights(
            sample_log_ratio=sample_log_ratio,
            head_log_ratio=head_log_ratio,
            p=p,
            q=q,
            rho=rho,
            q_tail=q_tail,
            advantages=inputs.advantages,
            active=active,
            layout=inputs.layout,
        )
        residual = head_mass - alpha[:, None] * p
    correction = (residual * scored_log_probs(train_head, residual)).sum(-1)
    loss = -inputs.advantages.detach() * (weight * scored_log_probs(inputs.train_log_probs, weight) - correction)
    return loss, ScoreCenteringMetrics(
        correction=correction.detach(),
        train_head_mass=p_mass,
        rollout_head_mass=q_mass,
        tail_ratio=rho,
        importance_weight=weight,
    )
