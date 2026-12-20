"""Check SeqSC (arXiv:2612.02448v1) against a dense vocabulary and exact rollout enumeration."""

import itertools
import math
from unittest.mock import Mock

import pytest
import torch
from tests.fast.fixtures.score_centering_fixtures import SINGLE_RESPONSE_LAYOUT

from miles.backends.training_utils.loss.hub.score_centering import ScoreCenteringInputs, score_centering_loss
from miles.backends.training_utils.loss.hub.score_centering.importance_sampling import (
    SequenceMaskedImportanceSampling,
    importance_sampling,
)


def test_importance_sampling_builds_sequence_masking_with_its_own_bounds():
    sampling = importance_sampling("seq_mis", rollout_max_response_len=32, seq_mis_low=0.9, seq_mis_high=1.2)
    assert sampling == SequenceMaskedImportanceSampling(rollout_max_response_len=32, low=0.9, high=1.2)


@pytest.mark.parametrize("length", [None, 0, -1])
def test_sequence_masking_requires_a_positive_length(length):
    with pytest.raises(ValueError, match="rollout_max_response_len"):
        importance_sampling("seq_mis", rollout_max_response_len=length)


@pytest.mark.parametrize("low,high", [(0, 1), (1.1, 1.2), (0.5, 0.9), (1, math.inf)])
def test_sequence_masking_rejects_invalid_bounds(low, high):
    with pytest.raises(ValueError, match="bounds"):
        importance_sampling("seq_mis", rollout_max_response_len=32, seq_mis_low=low, seq_mis_high=high)


def _loss(
    logp, q, tokens, advantage, *, mode="seq_mis", rollout_max_response_len, k, layout=SINGLE_RESPONSE_LAYOUT, **bounds
):
    head, ids = q.topk(k, dim=-1)
    return score_centering_loss(
        ScoreCenteringInputs(
            train_log_probs=logp.gather(1, tokens[:, None]).squeeze(1),
            rollout_log_probs=q.gather(1, tokens[:, None]).squeeze(1).log(),
            train_head_log_probs=logp.gather(1, ids),
            rollout_head_log_probs=head.log(),
            head_mask=torch.ones_like(ids, dtype=torch.bool),
            advantages=advantage,
            mode=mode,
            rollout_max_response_len=rollout_max_response_len,
            layout=layout,
            **bounds,
        )
    )


def _dense_reference(logp, q, tokens, advantage, *, rollout_max_response_len, k, seq_mis_low, seq_mis_high):
    """Apply the stop-and-mask rule directly, including every unlogged token in the sum."""
    p = logp.detach().exp()
    modeled = q.clone()
    if k < q.size(1):
        head, ids = q.topk(k, dim=-1)
        tail = 1 - p.gather(1, ids).sum(-1)
        modeled = p * ((1 - head.sum(-1)) / tail)[:, None]
        modeled.scatter_(1, ids, head)
    m = 1.0
    variance, count = 0.0, 0
    correction = torch.zeros_like(q)
    sample_factors = torch.zeros_like(advantage)
    for t, token in enumerate(tokens):
        if not advantage[t]:
            continue
        count += 1
        ratio = p[t] / modeled[t]
        sampled = p[t, token] / q[t, token]
        mu = (modeled[t] * ratio ** (1 / rollout_max_response_len)).sum()
        variance += (modeled[t] * ratio.log().square()).sum() - (modeled[t] * ratio.log()).sum().square()
        width = math.sqrt((rollout_max_response_len - count) * variance / count) / rollout_max_response_len
        low, high = (seq_mis_low * math.exp(-width), 3.0) if advantage[t] < 0 else (0, seq_mis_high * math.exp(width))
        candidates = m * ratio ** (1 / rollout_max_response_len) / mu
        candidates[(candidates < low) | (candidates > high)] = 0
        correction[t] = modeled[t] * candidates
        m = m * sampled ** (1 / rollout_max_response_len) / mu
        if not low <= m <= high:
            break
        sample_factors[t] = 1
    weight = m * sample_factors
    loss = -advantage * (weight * logp.gather(1, tokens[:, None]).squeeze(1) - (correction * logp).sum(-1))
    return loss, weight


def test_seq_mis_requires_layout_even_for_a_single_response():
    q = torch.full((1, 2), 0.5)
    with pytest.raises(AssertionError, match="seq_mis requires a response layout"):
        _loss(q.log(), q, torch.tensor([0]), torch.ones(1), rollout_max_response_len=1, k=2, layout=None)


@pytest.mark.parametrize("mode", ["none", "tis", "mis", "seq_mis"])
def test_tail_ratio_floors_zero_and_tiny_sampler_mass(mode):
    eps = 1e-4
    p = torch.tensor([[0.5, 0.5, 0.0], [0.25, 0.25, 0.5]], dtype=torch.float64)
    q = p.new_tensor([[0.5, 0.5, 0.0], [0.5, 0.5 - eps / 2, eps / 2]])
    _, metrics = _loss(
        p.log(), q, torch.tensor([0, 0]), p.new_ones(2), mode=mode, rollout_max_response_len=2, k=2, eps=eps
    )
    torch.testing.assert_close(metrics.tail_ratio, p.new_tensor([1.0, eps / 0.5]))


@pytest.mark.parametrize("mode", ["none", "tis", "mis", "seq_mis"])
def test_only_seq_mis_gathers_once_and_resets_at_response_boundaries(mode):
    # The first response crosses the bound. The next nonempty response is on policy.
    layout = Mock()
    layout.full_responses.side_effect = lambda rows: rows.split([1, 0, 2])
    layout.local_rows.side_effect = torch.cat
    p = torch.tensor([[0.9, 0.1], [0.5, 0.5], [0.5, 0.5]])
    q = torch.tensor([[0.1, 0.9], [0.5, 0.5], [0.5, 0.5]])
    _, metrics = _loss(
        p.log(),
        q,
        torch.tensor([0, 1, 0]),
        torch.ones(3),
        mode=mode,
        rollout_max_response_len=2,
        k=2,
        layout=layout,
    )
    expected_calls = 1 if mode == "seq_mis" else 0
    assert layout.full_responses.call_count == layout.local_rows.call_count == expected_calls
    torch.testing.assert_close(metrics.importance_weight[1:], torch.ones(2))
    if mode == "seq_mis":
        assert metrics.importance_weight[0] == 0
        assert layout.full_responses.call_args.args[0].shape == (3, 4)


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("k", [2, 5])
@pytest.mark.parametrize("low,high", [(0.9997, 1.0004), (0.75, 1.3)])
def test_seqsc_matches_dense_gradient(low, high, sign, k):
    rng = torch.Generator().manual_seed(942)
    for _ in range(4):
        logits = torch.randn(6, 5, generator=rng, dtype=torch.float64, requires_grad=True)
        logp = logits.log_softmax(-1)
        q = torch.randn(6, 5, generator=rng, dtype=torch.float64).softmax(-1)
        tokens = q.argmax(-1)
        tokens[2:4] = q[2:4].argmin(-1)  # exact sampled q even outside the head
        advantage = sign * torch.tensor([1.0, 0, 1, 1, 0, 1], dtype=logp.dtype)
        options = dict(rollout_max_response_len=7, k=k, seq_mis_low=low, seq_mis_high=high)
        expected, weights = _dense_reference(logp, q, tokens, advantage, **options)
        expected_grad = torch.autograd.grad(expected.sum(), logits, retain_graph=True)[0]
        loss, metrics = _loss(logp, q.requires_grad_(), tokens, advantage.requires_grad_(), **options)
        loss.sum().backward()
        torch.testing.assert_close(metrics.importance_weight, weights, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(logits.grad, expected_grad, atol=1e-12, rtol=1e-12)
        assert q.grad is None and advantage.grad is None
        assert all(not x.requires_grad for x in metrics.as_log_dict().values())


@pytest.mark.parametrize("sign", [-1, 1])
def test_seqsc_constant_advantage_zero_drift_at_every_prefix(sign):
    # Appendix A.3. One trainable logit vector per prefix of a ternary tree.
    rng = torch.Generator().manual_seed(123)
    logits = torch.randn(13, 3, generator=rng, dtype=torch.float64, requires_grad=True)
    policy = logits.log_softmax(-1)
    sampler = torch.randn(13, 3, generator=rng, dtype=torch.float64).softmax(-1)
    expected = 0.0
    for a, b, c in itertools.product(range(3), repeat=3):
        prefixes = [0, 1 + a, 4 + 3 * a + b]
        tokens = torch.tensor([a, b, c])
        probability = sampler[prefixes, tokens].prod()
        loss, _ = _loss(
            policy[prefixes],
            sampler[prefixes],
            tokens,
            logits.new_full((3,), sign),
            rollout_max_response_len=3,
            k=3,
        )
        expected = expected + probability * loss.sum()
    gradient = torch.autograd.grad(expected, logits)[0]
    torch.testing.assert_close(gradient, torch.zeros_like(gradient), atol=1e-12, rtol=0)


def test_gspo_crossing_masks_sample_but_retains_candidate_correction():
    p = torch.tensor([[0.9, 0.1], [0.6, 0.4]], dtype=torch.float64)
    q = torch.tensor([[0.1, 0.9], [0.5, 0.5]], dtype=torch.float64)
    logp = p.log().requires_grad_()
    loss, metrics = _loss(logp, q, torch.tensor([0, 1]), p.new_ones(2), rollout_max_response_len=2, k=2)
    assert torch.count_nonzero(metrics.importance_weight) == 0
    assert loss[0] != 0 and loss[1] == 0
    loss.sum().backward()
    assert logp.grad[0, 1] != 0 and torch.count_nonzero(logp.grad[1]) == 0


@pytest.mark.parametrize("sign,token,bounds", [(1, 0, {"seq_mis_high": 1.25}), (-1, 1, {"seq_mis_low": 0.75})])
def test_seq_mis_bound_changes_the_crossing_for_its_advantage_sign(sign, token, bounds):
    # With one step the normalizer is one and the band has zero extra width.
    p = torch.tensor([[0.6, 0.4]], dtype=torch.float64)
    q = torch.full_like(p, 0.5)
    inputs = (p.log(), q, torch.tensor([token]), p.new_tensor([sign]))
    _, default = _loss(*inputs, rollout_max_response_len=1, k=2)
    _, widened = _loss(*inputs, rollout_max_response_len=1, k=2, **bounds)
    assert default.importance_weight.item() == 0
    torch.testing.assert_close(widened.importance_weight, p[:, token] / q[:, token])


def test_gspo_rollout_max_response_len_counts_trained_tokens_across_turns():
    q = torch.full((4, 2), 0.5)
    tokens = torch.zeros(4, dtype=torch.long)
    advantage = torch.tensor([1.0, 0, 0, 1])
    loss, metrics = _loss(q.log(), q, tokens, advantage, rollout_max_response_len=2, k=2)
    torch.testing.assert_close(metrics.importance_weight, advantage)
    assert loss.isfinite().all()
    with pytest.raises(ValueError, match="across turns"):
        _loss(q.log(), q, tokens, advantage, rollout_max_response_len=1, k=2)


def test_gspo_normalization_preserves_small_shifts_for_long_responses():
    # The per-step log normalizer here is smaller than float32 epsilon.
    rollout_max_response_len = 1024
    p = torch.tensor([0.505, 0.495], dtype=torch.float64)
    q = torch.full_like(p, 0.5)
    tokens = torch.arange(rollout_max_response_len) % 2
    _, metrics = _loss(
        p.float().log().expand(rollout_max_response_len, -1),
        q.float().expand(rollout_max_response_len, -1),
        tokens,
        torch.ones(rollout_max_response_len),
        rollout_max_response_len=rollout_max_response_len,
        k=2,
    )
    factors = (p / q) ** (1 / rollout_max_response_len)
    expected = (factors[tokens] / (q * factors).sum()).prod()
    torch.testing.assert_close(
        metrics.importance_weight, expected.float().expand(rollout_max_response_len), atol=2e-7, rtol=0
    )


def test_seqsc_padding_and_zero_advantage_are_inert():
    logp = torch.tensor([[0.0, -torch.inf], [torch.nan, 0.0], [0.0, -torch.inf]], requires_grad=True)
    logq = torch.tensor([[0.0, -torch.inf], [torch.nan, torch.nan], [0.0, -torch.inf]])
    loss, metrics = score_centering_loss(
        ScoreCenteringInputs(
            logp[:, 0],
            logp,
            logq[:, 0],
            logq,
            torch.tensor([[True, False], [False, False], [True, False]]),
            torch.tensor([-1.0, 0, -1.0]),
            mode="seq_mis",
            rollout_max_response_len=2,
            layout=SINGLE_RESPONSE_LAYOUT,
        )
    )
    loss.sum().backward()
    assert torch.isfinite(loss).all() and torch.isfinite(logp.grad).all()
    assert all(torch.isfinite(value).all() for value in metrics.as_log_dict().values())
    torch.testing.assert_close(metrics.importance_weight, torch.tensor([1.0, 0, 1.0]))
    assert logp.grad[1].eq(0).all()
