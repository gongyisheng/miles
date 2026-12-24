"""CPU tests for per-rollout and per-prompt loss denominators.

Covers:
- the rollout-side precomputation in ``convert_samples_to_train_data``;
- ``get_sum_of_sample_mean(denominators=...)`` — legacy per-sample mean when
  ``None``, per-rollout token-weighted mean with precomputed denominators, and
  the strict no-op equivalence between the two when 1 rollout = 1 sample;
- ``aggregate_train_losses(num_rollouts=...)`` per-rollout-mean reduction.
"""

from __future__ import annotations

import math

import pytest
import torch
from tests.fast.backends.training_utils.loss.loss_test_utils import make_parallel_state
from tests.fast.ray.rollout.conftest import make_args, make_sample
from tests.fast.train_parallel_config_utils import make_train_parallel_config

from miles.backends.training_utils.data.context_parallel import get_sum_of_sample_mean
from miles.backends.training_utils.data.rollout import step_prompt_count
from miles.backends.training_utils.metrics import log_utils
from miles.ray.rollout.rollout_data_conversion import postprocess_rollout_data
from miles.ray.rollout.train_data_conversion import convert_samples_to_train_data, split_train_data_by_dp


@pytest.fixture(autouse=True)
def _parallel_state():
    make_parallel_state()


def _convert(samples):
    return convert_samples_to_train_data(
        make_args(rewards_normalization=False),
        samples,
        metadata={},
        custom_convert_samples_to_train_data_func=None,
        custom_reward_post_process_func=None,
    )


class TestRolloutMaskSumsPrecompute:
    def test_defaults_to_per_sample_mask_sums(self):
        samples = [make_sample(index=i, response_length=n) for i, n in enumerate((2, 3, 4))]
        out = _convert(samples)
        assert out["rollout_mask_sums"] == [2, 3, 4]

    def test_compact_siblings_share_whole_rollout_total(self):
        samples = [make_sample(index=i, response_length=n) for i, n in enumerate((2, 3, 4))]
        # samples 0 and 1 come from the same rollout execution
        samples[0].rollout_id = samples[1].rollout_id = 0
        out = _convert(samples)
        assert out["rollout_mask_sums"] == [5, 5, 4]

    def test_masked_out_tokens_excluded(self):
        s = make_sample(index=0, response_length=4)
        s.loss_mask = [1, 0, 1, 0]
        out = _convert([s])
        assert out["rollout_mask_sums"] == [2]


class TestDenominators:
    def _masks(self, lens):
        return [torch.ones(n, dtype=torch.int) for n in lens]

    def test_none_matches_legacy_per_sample_mean(self):
        lens = [2, 3]
        x = torch.tensor([1.0, 3.0, 2.0, 2.0, 5.0])
        som = get_sum_of_sample_mean(list(lens), list(lens), self._masks(lens))
        # sample means: (1+3)/2 = 2, (2+2+5)/3 = 3
        assert math.isclose(som(x).item(), 5.0)

    def test_rollout_denoms_give_token_weighted_rollout_mean(self):
        lens = [2, 3]
        x = torch.tensor([1.0, 3.0, 2.0, 2.0, 5.0])
        # both samples belong to one rollout with 5 mask tokens total
        denoms = torch.tensor([5.0, 5.0])
        som = get_sum_of_sample_mean(list(lens), list(lens), self._masks(lens), denominators=denoms)
        # (1+3)/5 + (2+2+5)/5 = 13/5 — one token-weighted mean for the rollout
        assert math.isclose(som(x).item(), 13.0 / 5, rel_tol=1e-6)

    def test_per_sample_denominators_equal_legacy(self):
        """1 rollout = 1 sample: rollout_mask_sums equals each mask's own sum -> strict no-op."""
        lens = [2, 3, 4]
        x = torch.randn(sum(lens))
        masks = self._masks(lens)
        legacy = get_sum_of_sample_mean(list(lens), list(lens), masks)
        denoms = torch.tensor([float(n) for n in lens])
        new = get_sum_of_sample_mean(list(lens), list(lens), masks, denominators=denoms)
        assert torch.allclose(legacy(x), new(x))


class TestPromptMean:
    def test_rejects_replay_without_prompt_counts(self):
        with pytest.raises(ValueError, match="prompt counts"):
            step_prompt_count(make_args(loss_aggregation_level="prompt"), {"num_rollouts": [2]}, 0)

    def test_interleaved_compact_rollouts_and_masked_prompt(self):
        args = make_args(loss_aggregation_level="prompt", global_batch_size=4, micro_batch_size=1)
        samples = [
            make_sample(index=0, group_index=7, rollout_id=10, loss_mask=[1, 0, 0, 1]),
            make_sample(index=1, group_index=8, rollout_id=20, response_length=3),
            make_sample(index=2, group_index=7, rollout_id=10, response_length=1),
            make_sample(index=3, group_index=7, rollout_id=11, response_length=5),
            make_sample(index=4, group_index=9, rollout_id=30, remove_sample=True),
        ]
        data = convert_samples_to_train_data(args, samples, {}, None, None)
        assert data["rollout_mask_sums"] == [3, 3, 3, 5, 0]
        assert data["prompt_mask_sums"] == [8, 3, 8, 8, 0]
        config = make_train_parallel_config(supports_precomputed_schedule=True)
        (shard,) = split_train_data_by_dp(args, data, config)
        assert shard["num_prompts"] == [2]
        assert shard["num_rollouts"] == [4]
        assert shard["prompt_mask_sums"] == [data["prompt_mask_sums"][i] for i in shard["partition"]]

    @pytest.mark.parametrize("scheduled", [True, False])
    def test_global_counts_follow_steps_across_ranks(self, scheduled):
        args = make_args(loss_aggregation_level="prompt", global_batch_size=4, micro_batch_size=1, balance_data=True)
        samples = [make_sample(index=i, response_length=i + 1) for i in range(8)]
        data = convert_samples_to_train_data(args, samples, {"prompt_group_sizes": [1, 3, 4]}, None, None)
        config = make_train_parallel_config(dp_size=2, supports_precomputed_schedule=scheduled)
        for shard in split_train_data_by_dp(args, data, config):
            assert shard["num_prompts"] == [2, 1]
            assert shard["prompt_mask_sums"] == [data["prompt_mask_sums"][i] for i in shard["partition"]]
            assert all(i < 4 for i in shard["partition"][:2])
            assert all(i >= 4 for i in shard["partition"][2:])

    @pytest.mark.parametrize("scheduled", [True, False])
    def test_omitted_zero_advantage_rows_still_count(self, scheduled):
        args = make_args(
            loss_aggregation_level="prompt",
            global_batch_size=4,
            use_dynamic_batch_size=True,
            max_tokens_per_gpu=64,
            sample_without_loss_has_no_gradient=True,
            zero_advantage_has_no_gradient=True,
            rewards_normalization=False,
        )
        samples = [make_sample(index=i, group_index=i // 2, reward=float(i == 0)) for i in range(4)]
        data = convert_samples_to_train_data(args, samples, {}, None, None)
        config = make_train_parallel_config(supports_precomputed_schedule=scheduled)
        (shard,) = split_train_data_by_dp(args, data, config)
        assert shard["sample_indices"] == [0]
        assert shard["prompt_mask_sums"] == [8]
        assert shard["num_prompts"] == [2]

    @pytest.mark.parametrize("scheduled", [True, False])
    def test_rejects_split_prompt(self, scheduled):
        args = make_args(loss_aggregation_level="prompt", global_batch_size=2, micro_batch_size=1)
        samples = [make_sample(index=i, group_index=i % 2) for i in range(4)]
        data = convert_samples_to_train_data(args, samples, {}, None, None)
        config = make_train_parallel_config(supports_precomputed_schedule=scheduled)
        with pytest.raises(ValueError, match="complete prompts"):
            split_train_data_by_dp(args, data, config)
        with pytest.raises(ValueError, match="trim part"):
            postprocess_rollout_data(args, samples[:3], config)

    def test_incomplete_batch_without_prompt_identity_is_ambiguous(self):
        args = make_args(loss_aggregation_level="prompt")
        with pytest.raises(ValueError, match="cannot infer prompt boundaries"):
            convert_samples_to_train_data(args, [make_sample(group_index=None)], {}, None, None)

    def test_positional_groups_survive_whole_prompt_trimming(self):
        args = make_args(
            loss_aggregation_level="prompt", rollout_batch_size=3, n_samples_per_prompt=2, global_batch_size=4
        )
        samples = [make_sample(index=i, group_index=None, response_length=i + 1) for i in range(6)]
        kept, metadata = postprocess_rollout_data(args, samples, make_train_parallel_config())
        data = convert_samples_to_train_data(args, kept, metadata, None, None)
        assert data["prompt_mask_sums"] == [3, 3, 7, 7]


class TestAggregateTrainLossesNumRollouts:
    @pytest.fixture(autouse=True)
    def _no_allreduce(self, monkeypatch):
        monkeypatch.setattr(log_utils.MultiPGUtil, "all_reduce", staticmethod(lambda *a, **k: None))

    def _mb(self, num_samples, values):
        return {"keys": list(values.keys()), "values": torch.tensor([num_samples, *values.values()])}

    def test_num_rollouts_overrides_sample_count(self):
        losses = [self._mb(2, {"loss": 2.0}), self._mb(2, {"loss": 6.0})]
        out = log_utils.aggregate_train_losses(losses, num_rollouts=4)
        assert math.isclose(out["loss"], 2.0)

    def test_legacy_reduction_without_divisor(self):
        losses = [self._mb(2, {"loss": 2.0}), self._mb(2, {"loss": 6.0})]
        out = log_utils.aggregate_train_losses(losses)
        assert math.isclose(out["loss"], 2.0)

    def test_prompt_mean_does_not_rescale_sequence_diagnostics(self):
        losses = [
            {**self._mb(2, {"loss": x, "ess_ratio": 2.0, "opsm_clipfrac": 1.0}), "num_prompts": 2} for x in (1.0, 6.0)
        ]
        assert log_utils.aggregate_train_losses(losses, num_rollouts=4) == {
            "loss": 3.5,
            "ess_ratio": 1.0,
            "opsm_clipfrac": 0.5,
        }
