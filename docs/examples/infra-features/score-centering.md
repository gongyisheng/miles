---
title: "Score Centering"
description: "Center off-policy policy gradients using the sampler's top-k probabilities, with optional TIS or MIS weights."
# Generated from examples/infra_features/score_centering/README.md by scripts/tools/sync_example_docs.py. Edit that README, not this file.
---
Correct off-policy score drift using the sampler's top-k probabilities, with optional truncated or masked importance weights.

This implements [Score Centering Stabilizes Off-policy Reinforcement Learning](https://arxiv.org/abs/2609.20807), including the efficient top-k approximation in Appendix A.

## Enable it

Add these arguments to an existing text-only GRPO training recipe:

```bash
--loss-type score_centering \
--advantage-estimator grpo \
--rollout-top-logprobs-num 128 \
--score-centering-is none \
--rollout-temperature 1.0 \
--rollout-top-p 1.0 \
--rollout-top-k -1 \
--use-rollout-logprobs \
--disable-grpo-std-normalization \
--calculate-per-token-loss
```

Selecting `--loss-type score_centering` automatically enables `--sglang-enable-fp32-lm-head` for rollouts. This avoids rounding LM-head logits to lower precision before computing sampling probabilities. It can increase serving compute and memory costs, depending on the SGLang version.

Keep reward mean subtraction enabled. Disabling standard-deviation normalization gives the paper's group-centered rewards. This is a separate REINFORCE-style loss: PPO clipping parameters do not apply. Existing batch size and update scheduling still control how many updates consume a rollout batch; choose them explicitly when reproducing an experiment.

Choose `--score-centering-is tis` for weights clipped at `--score-centering-tis-clip` (default 2). Choose `mis` to retain ratios in `[--score-centering-mis-low, --score-centering-mis-high]` (defaults 0.5 and 5), setting other weights to zero. These weights are centered together with the score. Use these options instead of `--use-tis` or a custom TIS function.

The existing entropy and reference-KL loss options remain available. They are separate regularizers; the score-centering identity applies to the policy-gradient term.
With filtered sampling, sampling-support replay rules prohibit reference KL; entropy is computed over the recorded support.
The loss keeps full-vocabulary actor scores for reference KL, matching the reference forward even if called directly with replayed candidates. This does not remove the startup restriction above.
Reference-KL tokens with non-finite probabilities or absolute log-probability ratios above 40 are excluded before exponentiation to keep gradients finite. With unbiased KL, this also applies to the train/rollout ratio. `train/kl_invalid_fraction` reports the excluded fraction.

Training logs include `train/train_rollout_logprob_abs_diff` and `train/train_rollout_kl`. The latter uses the same masked, sampled-token k3 estimator of KL(rollout || train) as the policy loss. It is a detached diagnostic and is emitted even when reference-KL regularization is disabled.

## How it works

When the rollout distribution differs from the current trainer, even a constant reward can produce an unwanted average policy update. Score centering subtracts the expected weighted score under the rollout distribution.

Let `p` be the current trainer distribution, `q` the distribution that actually sampled the token, `H` the stored candidates, `A` the detached advantage, and `f` the selected importance-weight function. The implementation computes:

```text
rho   = max(1 - sum(q[H]), 1e-6) / max(1 - sum(p[H]), 1e-6)
alpha = rho * f(1 / rho)
loss  = -A * (stop_gradient(f(p[token] / q[token])) * log(p[token])
             - sum(stop_gradient(q[H] * f(p[H] / q[H]) - alpha * p[H]) * log(p[H])))
```

Outside `H`, the approximation models `q` as `rho * p`. The sampled token always uses its recorded `q[token]`, including when it is outside `H`. All weights and correction coefficients are detached. Full-distribution centering cancels the expected constant-reward gradient; the top-k version approximates the true tail and does not guarantee exact cancellation for an arbitrary tail.

`--rollout-top-logprobs-num K` plays a different role in the two sampling modes:

- **Unfiltered sampling** (`--rollout-top-p 1.0 --rollout-top-k -1`): Miles automatically uses `selected` mode. The sampler draws from the full vocabulary, so Miles records only its top `K` tokens as `H` and the tail model covers the rest. `K` is a real truncation and must be set; a larger `K` leaves less to the tail model.
- **Filtered sampling** (top-p/top-k): Miles automatically uses `support` mode when candidate recording is enabled. The sampler draws only from the realized support, and Miles records that whole support with its post-filter probabilities. `H` is then the full sampling distribution and nothing is approximated. `K` only sizes the arrays: it must be at least `--rollout-top-k` and hold the realized support, which cutoff ties can make larger; a larger support fails validation. The trainer renormalizes its log probabilities over the same support.

SGLang reports three kinds of log probability:

| SGLang field | Distribution | Filtered | Sums to 1 on the support |
| --- | --- | --- | --- |
| `output_token_sampling_logprobs` (selected or support mode) | `q'`: renormalized after top-k/top-p filtering | yes | yes |
| `output_token_logprobs`, `output_top_logprobs` | `p_T = softmax(logits / T)` over the full vocabulary | no | no, less than 1 under filtering |
| `output_token_logprobs`, `output_top_logprobs` with `SGLANG_RETURN_ORIGINAL_LOGPROB=1` | `log_softmax(logits)`, without the temperature | no | — |

The first row is the sampler under filtering and the second the sampler without filtering. Miles-managed rollout workers set `SGLANG_RETURN_ORIGINAL_LOGPROB=0`, so the third row does not occur. Each configuration reads:

| Configuration | Sampling-support replay (`append_sampling_metadata`) | Candidates (`append_rollout_topk_logprobs`) | SGLang source |
| --- | --- | --- | --- |
| Sampling-support replay only (`--rollout-top-logprobs-num 0`) | stores the support; returns the sampled-token log probability | nothing (`K = 0`) | the flat sampling-mask arrays |
| Score centering, unfiltered | not called (no `return_sampling_mask`) | stores the top `K` candidates | the flat `output_top_logprobs` arrays |
| Score centering, filtered | stores the support; picks the sampled-token log probability from its row | stores `[n, K]`: the same support IDs with their row log probabilities | both read the same flat sampling-mask arrays |

For support replay without reference KL, the trainer gathers only sampled and support logits, normalizes over that support, and saves activations proportional to the candidate count rather than the vocabulary size. Other paths retain full-vocabulary normalization, reducing normalization scalars and selected logits across tensor-parallel ranks. It excludes padded vocabulary entries and computes probabilities in float32 for BF16/FP16 models. `--log-probs-chunk-size` controls the temporary computation size; `--recompute-loss-function` can trade computation for saved activations. No full vocabulary is gathered across ranks.

On Megatron with filtered sampling, `--log-probs-backend fused_lm_head` projects the final hidden states onto the sampled and support token weights directly. This avoids forming the full-vocabulary logits. Unfiltered top-k recording needs the trainer tail mass and uses the regular logits path.

The selective projection accumulates dot products and both gradients in FP32. Megatron DDP adds each token's output-weight gradient directly to its FP32 main gradient, including when the input and output weights are tied. Use `--accumulate-allreduce-grads-in-fp32` for this path.

## Rollout and data contract

Native SGLang generation, the legacy rollout path, and both session-server versions request candidate probabilities at generation time when `--rollout-top-logprobs-num` is positive. Miles derives the logprob mode at startup from `--rollout-top-p` and `--rollout-top-k`. On these training requests, the configured count and derived mode override any client-supplied `top_logprobs`, `top_logprobs_num`, or `sampling_logprobs_mode`. A count of zero disables candidate recording without requesting support-wide probabilities. Training requests ask for the unfiltered candidates as base64 `[n, K]` arrays (`output_top_logprobs_{val,idx}_flat_b64`) and for the sampling support as base64 flat arrays (`output_token_sampling_mask_flat_b64`, `output_token_sampling_mask_row_lengths_b64`, `output_token_sampling_logprobs_flat_b64`) instead of nested rows; Miles rejects nested rows. Each `Sample` carries:

- `rollout_topk_token_ids`: int32 array shaped `[response_length, k]`.
- `rollout_topk_log_probs`: float32 array of the same shape.
- `rollout_log_probs`: the actual sampled-token log probabilities.

Evaluation requests skip this collection and may use independent sampling settings, including greedy decoding. The built-in agentic producer marks evaluation sessions when creating them; custom session clients should create them with `POST /sessions` with JSON body `{"evaluation": true}`.

Unused candidate slots and non-trained observation rows contain token ID `-1` and log probability `-inf`. Tool-observation masks, multi-turn merging, retries, trailing-token trimming, and truncation preserve row alignment. Session serialization retains both arrays. For score centering in support mode, training batches share the recorded support IDs when every sample has exactly the same candidate order and prefix padding. A per-row candidate count preserves observation rows and masked generated rows; any mismatch keeps the original arrays for the whole batch. The trainer reconstructs only its context-parallel rows. The source Samples and session payloads still retain both representations.

Custom rollout producers must supply these fields with probabilities from the actual generation call and no repeated non-negative token ID in a row. Conversion always rejects missing candidate IDs, candidate log probabilities, or sampled-token log probabilities, including from custom producers. With `--ci-test`, Miles also validates the complete sample before training, rejecting duplicate candidates, sampling-support mismatches, and disagreeing sampled/candidate probabilities. This full-sample validation is skipped in normal training because sorting and support matching are expensive on long responses. Support-mode samples that carry an output store plan carry no candidate arrays, so neither check covers candidates there: the trainer builds them from the stored sampling mask, and sampled-token log probabilities stay required. Rescoring old rollouts with newer weights is not a substitute. With the feature disabled, requests and the session wire format remain unchanged.

## Supported configurations and limits

- The shared loss is wired into Megatron and FSDP. Candidate selection supports tensor parallelism, packed (`thd`) and padded (`bshd`) zigzag context parallelism, and packed all-gather context parallelism.
- Sampling requires a fixed positive temperature and `min_p=0` on every call. Filtered sampling, including top-p filtering, automatically uses support mode and requires a positive `top_k`, for example `--rollout-top-p 0.9 --rollout-top-k 64 --rollout-top-logprobs-num 128`. Global filtered rollout settings automatically enable sampling-support replay; per-request overrides are checked when each request is built. See the [sampling-support replay guide](/advanced/sampling-support-replay) for its request and server requirements.
- Filtered sampling requires SGLang with support log probabilities (SGLang PR [#40932](https://github.com/sgl-project/sglang/pull/40932), included in the `sglang-miles` branch by [#41047](https://github.com/sgl-project/sglang/pull/41047), merge commit [`ae04cb14046896b6d453758c5769d639deedd353`](https://github.com/sgl-project/sglang/commit/ae04cb14046896b6d453758c5769d639deedd353) or a descendant containing it). External servers must set `SGLANG_RETURN_ORIGINAL_LOGPROB=0` like Miles-managed workers. OpenAI session responses must expose the SGLang fields above in `choices[0].meta_info`; a generic OpenAI-compatible server without that metadata is insufficient.
- The SGLang router must include [sgl-router-for-miles #21](https://github.com/radixark/sgl-router-for-miles/pull/21) (`df2c790`; see `Git Commit` in `smg --version-verbose`), which raises the chat `top_logprobs` limit from 20 to 128 and forwards `sampling_logprobs_mode`.
- Flat candidate transport requires SGLang PR [#42890](https://github.com/sgl-project/sglang/pull/42890), included in the `sglang-miles` branch by [#42838](https://github.com/sgl-project/sglang/pull/42838), and flat support transport requires SGLang PR [#50126](https://github.com/sgl-project/sglang/pull/50126) (`return_flat_raw_sampling_mask`). A router must forward these request fields: [sgl-router-for-miles #24](https://github.com/radixark/sgl-router-for-miles/pull/24) does for chat candidates, and [#32](https://github.com/radixark/sgl-router-for-miles/pull/32) for `/generate` candidates and the sampling masks on both endpoints. Without them, SGLang returns nested rows, which Miles rejects.
- Constrained/custom sampling, speculative decoding, true-on-policy mode, OPD, multi-LoRA/Tinker losses, sequence masking, custom policy-loss reducers, custom train-data converters, and logprob recomputation via prefill are rejected. Multimodal token expansion is not supported. The initial advantage estimator is GRPO.
- Retaining `k=128` uses about 1 KiB per response position for the two arrays, before transport overhead. Eligible support-mode training batches replace the duplicate ID array with one int32 count per response position, saving `4 * (k - 1)` bytes per position in training transport and storage. Source Samples and session payloads keep the original storage cost. Larger `k` improves the unfiltered tail approximation at additional storage and compute cost.

## Metrics and verification

Compare full-vocabulary, per-position, and block-local vocabulary projections on a single GPU with a local Qwen3-4B checkpoint.

```bash
torchrun --standalone --nproc-per-node=1 tests/manual/bench_score_centering_lm_head.py /models/Qwen3-4B \
    --tokens 4096 --support 128 --compare-vocab-union --vocab-block-rows 4 8 16 32 64 128 256 512 1024 2048
```

Block sizes count consecutive response positions. The benchmark forms the union of the primary and support token IDs within each block and projects its hidden rows onto that vocabulary. The SC loss still normalizes each position over its own recorded support. The trainer uses the per-position projection.

Time a single long sequence through the full language model with layer activation checkpointing.

```bash
torchrun --standalone --nproc-per-node=1 tests/manual/bench_score_centering_long_context.py /models/Qwen3.8-27B \
    --lengths 32768 65536 --recompute --keys dense indexed block1024 union --warm 1 --repeat 3
```

The benchmark prints complete model forward and backward time, peak allocated GPU memory, and the SC loss. It builds the replay's full-vocabulary top-k in tiles outside the timed step. If the dense run exhausts GPU memory, it tries the native dense projection with the SC loss split over 4,096 rows, then a full-vocabulary projection tiled over 4,096 rows. When the combined block weight matrices exceed device memory, it also times the same block-local vocabularies one block at a time (the `stream` result). The log identifies each measured backend. For large runs on one GPU, `--act-offload` stores layer checkpoints on the CPU and `--grad-offload` moves completed parameter gradients to CPU FP32 buffers. These transfers are included in the timings.

If the MLP runs out of memory during layer recomputation, pass `--mlp-chunks 16 --checkpoint-mlp-chunks` to split it along the token dimension and recompute each chunk during backward. The benchmark can also move large tensors saved during recomputation to CPU with `--offload-recomputed`. Use the same memory settings for the candidate and baseline. `--trace-oom` prints the failing allocation's call stack. A nonfinite SC loss invalidates the run.

#### Single-H200 results

Each measurement covers the model forward, filtered-support SC loss and full backward on one causal sequence, with a fixed top-128 replay. Throughput gain is the median full-vocabulary time divided by the median per-position time, minus one. Rollout and the optimizer step are outside the timing window.

| Sequence | Qwen3-4B throughput gain | Qwen3.8-27B full vocab → per-position, seconds | Qwen3.8-27B throughput gain |
|---:|---:|---:|---:|
| 2K | +3.89% | 0.798 → 0.777 | +2.69% |
| 4K | +5.82% | 1.519 → 1.479 | +2.70% |
| 8K | +5.18% | 3.022 → 2.942 | +2.74% |
| 32K | +2.29% | 13.423 → 13.081 | +2.62% |
| 64K | +1.64% | 31.264 → 30.629 | +2.07% |
| 128K | +1.23% | 178.791 → 175.914 | +1.64% |
| 256K | +0.45% | Nonfinite hidden states | — |

The 4B 2K–8K runs used 31 timed iterations. The 4B 256K and 27B 128K runs used two, and the remaining successful runs used three. The baseline uses a native full-vocabulary GEMM where it fits, and tiles the full vocabulary over positions for 4B at 128K–256K and 27B at 64K–128K. The 27B 128K comparison offloads layer checkpoints and gradients to the CPU on both paths. The 4B runs above its native 40,960-token window extend positions with the checkpoint's RoPE frequencies for timing.

At 27B 256K, layer checkpointing plus CPU offload exhausted HBM. Additional MLP chunk checkpointing let backward finish, but the loss was NaN. An independent backbone-only forward first observed nonfinite values at the input to decoder layer 6's GatedDeltaNet output projection when sampling positions throughout each layer. A complete scan found nonfinite hidden states at 130,431 of the 262,143 prediction positions before the LM head.

Training logs include `sc_correction`, `sc_train_head_mass`, `sc_rollout_head_mass`, `sc_tail_ratio`, `sc_importance_weight`, `train_rollout_kl`, and `train_rollout_logprob_abs_diff`, under the usual `train/` namespace. Small head mass means more of the distribution is approximated by the tail model. Large tail ratios indicate a substantial mismatch in remaining mass.
For filtered sampling, the head covers the full support, so both head masses and the tail ratio should be approximately one.

The numerical tests compare gradients against an independent dense-distribution oracle for all three weighting modes, including sampled tokens outside the head, constant rewards, and tiny tails. Pipeline tests exercise real native/session producers, serialization, data-parallel splitting, masks, advantage computation, regularization, and checkpointed loss scaling. Run the focused tests in the repository's test environment:

```bash
python -m pytest tests/fast/backends/training_utils/test_score_centering.py \
    tests/fast/backends/training_utils/test_score_centering_pipeline.py \
    tests/fast/backends/training_utils/test_score_centering_filtered.py \
    tests/fast/backends/training_utils/test_score_centering_support.py
python -m pytest \
    tests/fast/backends/training_utils/test_score_centering_distributed.py
MILES_TEST_CUDA_DISTRIBUTED=1 python -m pytest \
    tests/fast/backends/training_utils/test_score_centering_distributed.py
```

The distributed tests use four CPU/Gloo processes or four CUDA/NCCL processes (TP=2, CP=2), all four context layouts and all weighting modes, compact support replay with reference KL on and off, plus BF16 selected-probability gradients. Support-scoring tests check saved tensor shapes and float32/64/BF16 gradients against a dense oracle. The independent dense-gradient oracle also runs on CUDA when available. These are correctness tests, not a reproduction of the paper's GPU training results.

For a real SGLang server, also run the opt-in protocol probe:

```bash
MILES_LIVE_SCORE_CENTERING_ENDPOINT=http://127.0.0.1:30000 \
MILES_LIVE_SCORE_CENTERING_MODEL=/path/to/model \
MILES_LIVE_SCORE_CENTERING_SERVED_MODEL=your-served-model \
python -m pytest --confcutdir=tests/manual tests/manual/test_score_centering_live.py
```

Set `SGLANG_RETURN_ORIGINAL_LOGPROB=0` on the server before starting it. The probe checks unfiltered native and OpenAI response metadata using the production candidate collector and validator, and checks temperature scaling at 0.7, 1.0 and 1.3. It warms the shared prompt first so that cached and uncached prefills do not confound the temperature comparison. Set `MILES_LIVE_SCORE_CENTERING_ARTIFACT_DIR` to keep the raw responses.
