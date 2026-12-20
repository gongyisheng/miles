"""Token and sequence importance sampling for score centering.

Every strategy returns the sample weight [N], weighted head mass [N, K]
and tail scale alpha [N] together. The estimator combines the last two as
head_mass - alpha * p (arXiv:2609.20807, Eq. 12).

Sequence MIS (arXiv:2612.02448) scans each response once for the stopped
sample weight and the prefix state. The local rank uses that state to score
each head candidate and the aggregate tail.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from miles.backends.training_utils.loss.hub.response_layout import ResponseLayout


class TokenSampling(ABC):
    """Apply f to token ratios independently. The tail uses alpha = rho * f(1 / rho)."""

    @abstractmethod
    def sample_weight(self, log_ratio: torch.Tensor) -> torch.Tensor: ...

    @abstractmethod
    def head_mass(self, p: torch.Tensor, q: torch.Tensor, log_ratio: torch.Tensor) -> torch.Tensor: ...

    @abstractmethod
    def tail_scale(self, rho: torch.Tensor, dtype: torch.dtype) -> torch.Tensor: ...

    def weights(
        self,
        *,
        sample_log_ratio: torch.Tensor,
        head_log_ratio: torch.Tensor,
        p: torch.Tensor,
        q: torch.Tensor,
        rho: torch.Tensor,
        q_tail: torch.Tensor,
        advantages: torch.Tensor,
        active: torch.Tensor,
        layout: ResponseLayout | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.sample_weight(sample_log_ratio),
            self.head_mass(p, q, head_log_ratio),
            self.tail_scale(rho, p.dtype),
        )


@dataclass(frozen=True)
class NoImportanceSampling(TokenSampling):
    """Vanilla score centering: f(r) = 1."""

    def head_mass(self, p: torch.Tensor, q: torch.Tensor, log_ratio: torch.Tensor) -> torch.Tensor:
        return q

    def tail_scale(self, rho: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return rho

    def sample_weight(self, log_ratio: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(log_ratio)


@dataclass(frozen=True)
class TruncatedImportanceSampling(TokenSampling):
    """Truncated importance sampling (TIS): f(r) = min(r, clip)."""

    clip: float

    def head_mass(self, p: torch.Tensor, q: torch.Tensor, log_ratio: torch.Tensor) -> torch.Tensor:
        # q * min(p/q, c), including q=0, without 0 * inf.
        return torch.minimum(p, self.clip * q)

    def tail_scale(self, rho: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return (self.clip * rho).clamp_max(1)

    def sample_weight(self, log_ratio: torch.Tensor) -> torch.Tensor:
        if torch.isnan(log_ratio).any():
            raise ValueError("Score-centering importance log-ratio contains NaN")
        return log_ratio.clamp(max=math.log(self.clip)).exp()


@dataclass(frozen=True)
class MaskedImportanceSampling(TokenSampling):
    """Masked importance sampling (MIS): f(r) = r for low <= r <= high, else 0."""

    low: float
    high: float

    def _inside(self, log_ratio: torch.Tensor) -> torch.Tensor:
        """Whether low <= r <= high, tested on log(r)."""
        return (log_ratio >= math.log(self.low)) & (log_ratio <= math.log(self.high))

    def head_mass(self, p: torch.Tensor, q: torch.Tensor, log_ratio: torch.Tensor) -> torch.Tensor:
        return torch.where(self._inside(log_ratio), p, 0.0)

    def tail_scale(self, rho: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return ((rho >= 1 / self.high) & (rho <= 1 / self.low)).to(dtype)

    def sample_weight(self, log_ratio: torch.Tensor) -> torch.Tensor:
        if torch.isnan(log_ratio).any():
            raise ValueError("Score-centering importance log-ratio contains NaN")
        return torch.where(self._inside(log_ratio), log_ratio.clamp(max=math.log(self.high)).exp(), 0.0)


@dataclass(frozen=True)
class SequenceMaskedImportanceSampling:
    """GSPO + SeqSC (Algorithm 1). Stop and mask at the first crossing of the widened band."""

    rollout_max_response_len: int
    low: float
    high: float

    def weights(
        self,
        *,
        sample_log_ratio: torch.Tensor,
        head_log_ratio: torch.Tensor,
        p: torch.Tensor,
        q: torch.Tensor,
        rho: torch.Tensor,
        q_tail: torch.Tensor,
        advantages: torch.Tensor,
        active: torch.Tensor,
        layout: ResponseLayout | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Scan each response once and evaluate the head and tail candidates locally."""
        assert layout is not None, "seq_mis requires a response layout to identify response boundaries"
        tail_log_ratio = -torch.where(rho > 0, rho, 1.0).log()
        rows, (scaled, log_mu, negative) = self.prepare(
            sample_log_ratio=sample_log_ratio,
            candidate_lr=torch.cat((head_log_ratio.masked_fill(q == 0, 0.0), tail_log_ratio[:, None]), -1),
            q=torch.cat((q, q_tail[:, None]), -1),
            advantages=advantages,
            active=active,
        )
        local_state = layout.local_rows([self.scan(response) for response in layout.full_responses(rows)])

        previous, width, reached, weight = local_state.unbind(-1)
        candidate = previous[:, None] + scaled - log_mu[:, None]
        # At the crossing the sampled score vanishes but in-band alternatives still contribute.
        valid = reached[:, None].bool() & self._inside(candidate, width[:, None], negative[:, None])
        candidates = candidate.masked_fill(~valid, -torch.inf).exp().masked_fill(~active[:, None], 0)
        return weight.masked_fill(~active, 0), q * candidates[:, :-1], rho * candidates[:, -1]

    def _inside(self, log_ratio: torch.Tensor, width: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
        """One-sided PPO band with the paper's dual clip on negative rollouts."""
        return torch.where(
            negative,
            (log_ratio >= math.log(self.low) - width) & (log_ratio <= math.log(3.0)),
            log_ratio <= math.log(self.high) + width,
        )

    def scan(self, rows: torch.Tensor) -> torch.Tensor:
        """Return log M before each token, band width, reach indicator and realized weight."""
        if not len(rows):
            return rows
        step, variance, active, negative = rows.unbind(-1)
        count = active.cumsum(0)
        if len(rows) > self.rollout_max_response_len and count[-1] > self.rollout_max_response_len:
            raise ValueError("GSPO + SeqSC needs --rollout-max-response-len to cover all trained tokens across turns")
        remaining = (self.rollout_max_response_len - count).clamp_min(0)
        width = (remaining * variance.cumsum(0) / count.clamp_min(1)).sqrt() / self.rollout_max_response_len
        log_m = step.cumsum(0)
        inside = self._inside(log_m, width, negative.bool()) | ~active.bool()
        kept = inside.to(rows.dtype).cumprod(0)
        reached = torch.cat((kept.new_ones(1), kept[:-1]))
        # The crossing ratio still weights every strictly earlier token (Eq. 9).
        stopped = log_m.gather(0, kept.sum(dtype=torch.long).clamp_max(len(rows) - 1).reshape(1))
        weight = torch.where(kept.bool(), stopped, -torch.inf).exp()
        previous = torch.cat((log_m.new_zeros(1), log_m[:-1]))
        return torch.stack((previous, width, reached, weight), -1)

    def prepare(
        self,
        *,
        sample_log_ratio: torch.Tensor,
        candidate_lr: torch.Tensor,
        q: torch.Tensor,
        advantages: torch.Tensor,
        active: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Prepare four statistics per token for the prefix scan.

        ``sample_log_ratio`` uses the exact logged probability even outside the head.
        The last column of ``candidate_lr`` and ``q`` represents the entire unlogged tail.
        """
        negative = advantages < 0
        scaled = candidate_lr / self.rollout_max_response_len
        # Sum q * (r**a - 1) to retain small normalizer shifts when a = 1/L is tiny.
        # For positive shifts factor out q * r**a to avoid exponentiating a large ratio.
        log_terms = q.log() + scaled
        delta = torch.where(
            scaled > 0,
            -log_terms.exp() * (-scaled.clamp_min(0)).expm1(),
            q * scaled.clamp_max(0).expm1(),
        ).sum(-1)
        # If the policies barely overlap, delta can round to -1. Sum in log space there.
        log_mu = torch.where(delta > -0.5, delta.log1p(), torch.logsumexp(log_terms, -1))
        # Only the variance needs a finite log ratio for an exactly zero trainer probability.
        finite_lr = candidate_lr.masked_fill(candidate_lr.isneginf(), math.log(torch.finfo(q.dtype).tiny))
        mean = (q * finite_lr).sum(-1, keepdim=True)
        variance = (q * (finite_lr - mean).square()).sum(-1)
        step = torch.where(active, sample_log_ratio / self.rollout_max_response_len - log_mu, 0.0)
        rows = torch.stack((step, variance.masked_fill(~active, 0), active, negative), -1)
        return rows, (scaled, log_mu, negative)


def importance_sampling(
    mode: str,
    *,
    tis_clip: float = 2.0,
    mis_low: float = 0.5,
    mis_high: float = 5.0,
    seq_mis_low: float = 0.9997,
    seq_mis_high: float = 1.0004,
    rollout_max_response_len: int | None = None,
) -> TokenSampling | SequenceMaskedImportanceSampling:
    """Build the token or sequence weighting rule for the selected mode."""
    if mode == "none":
        return NoImportanceSampling()
    if mode == "tis":
        if not math.isfinite(tis_clip) or tis_clip <= 0:
            raise ValueError("Score-centering TIS clip must be positive and finite")
        return TruncatedImportanceSampling(clip=tis_clip)
    if mode == "mis":
        if not math.isfinite(mis_low) or not math.isfinite(mis_high) or not 0 < mis_low <= mis_high:
            raise ValueError("Score-centering MIS bounds must be finite with 0 < low <= high")
        return MaskedImportanceSampling(low=mis_low, high=mis_high)
    if mode == "seq_mis":
        if rollout_max_response_len is None or rollout_max_response_len <= 0:
            raise ValueError("seq_mis requires a positive rollout_max_response_len")
        if not 0 < seq_mis_low <= 1 <= seq_mis_high or not math.isfinite(seq_mis_high):
            raise ValueError("Score-centering sequence MIS bounds must be finite with 0 < low <= 1 <= high")
        return SequenceMaskedImportanceSampling(
            rollout_max_response_len=rollout_max_response_len, low=seq_mis_low, high=seq_mis_high
        )
    raise ValueError(f"Unknown score-centering importance weighting: {mode}")


def importance_weights(
    log_ratio: torch.Tensor,
    mode: str,
    *,
    tis_clip: float = 2.0,
    mis_low: float = 0.5,
    mis_high: float = 5.0,
) -> torch.Tensor:
    """Evaluate token-level weights without exponentiating unbounded ratios."""
    sampling = importance_sampling(mode, tis_clip=tis_clip, mis_low=mis_low, mis_high=mis_high)
    assert isinstance(sampling, TokenSampling)  # Sequence modes require a rollout length.
    return sampling.sample_weight(log_ratio)
