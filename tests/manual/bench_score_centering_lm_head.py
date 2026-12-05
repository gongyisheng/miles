"""Compare the full-model Megatron training forward/backward on one GPU and a local HF checkpoint.

torchrun --standalone --nproc-per-node=1 tests/manual/bench_score_centering_lm_head.py /models/Qwen3-4B --tokens 4096

Replays one fixed teacher-forced sequence and its filtered top-k support. No optimizer or rollout is timed.
Add --compare-vocab-union for one GEMM over the whole union, or --vocab-block-rows 8 32 128 for per-block unions.
"""

import argparse
import statistics
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from megatron.core import parallel_state
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import model_parallel_cuda_manual_seed
from tests.fast.backends.training_utils.loss.loss_test_utils import make_parallel_state
from tests.fast.fixtures.score_centering_fixtures import _args
from tests.manual.score_centering_block_gemm import project_block_vocab
from transformers import AutoTokenizer

from miles.backends.megatron_utils.lm_head import lm_head_forward_kwargs
from miles.backends.training_utils.loss.hub.score_centering_loss import score_centering_loss_function
from miles.utils.megatron_bridge_utils import load_auto_bridge


def _load_model(checkpoint, *, sequence_length=None, recompute=False, mlp_chunks=1):
    bridge = load_auto_bridge(checkpoint)
    provider = bridge.to_megatron_provider(load_weights=False)
    provider.params_dtype = torch.bfloat16
    provider.bf16 = True
    provider.mlp_chunks_for_training = mlp_chunks
    provider.gradient_accumulation_fusion = False  # standalone module without Megatron DDP's main_grad buffers
    provider.hidden_dropout = provider.attention_dropout = 0.0
    provider._pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    if sequence_length is not None:
        provider.seq_length = max(sequence_length, provider.seq_length)
    if recompute:
        provider.recompute_granularity = "full"
        provider.recompute_method = "uniform"
        provider.recompute_num_layers = 1
    # The SC objective scores the next token with the language model.
    provider.mtp_num_layers = None
    provider.finalize()
    # Qwen3.8's VL provider forwards both stage flags verbatim to its language model.
    wrapper = provider.provide(pre_process=True, post_process=True).to("cuda", dtype=torch.bfloat16)
    bridge.load_hf_weights([wrapper])
    model = getattr(wrapper, "language_model", wrapper)
    assert model.pre_process and model.post_process and model.embedding is not None and model.output_layer is not None
    model.train()
    model.role = "actor"
    return model, provider.vocab_size


@torch.no_grad()
def _make_replay(opts, model, vocab, *, tile_rows=0):
    tokenizer = AutoTokenizer.from_pretrained(opts.checkpoint)
    text = (Path(opts.checkpoint) / "README.md").read_text()
    pattern = tokenizer.encode(text, add_special_tokens=False)
    tokens = torch.tensor((pattern * (opts.tokens // len(pattern) + 1))[: opts.tokens], device="cuda")
    positions = torch.arange(opts.tokens, device="cuda").unsqueeze(0)
    if model.position_embedding_type == "mrope":
        # All three position axes are identical for a text-only input.
        positions = positions.unsqueeze(0).expand(3, -1, -1).contiguous()
    inputs = dict(input_ids=tokens.unsqueeze(0), position_ids=positions, attention_mask=None)
    if tile_rows:
        kwargs, head = lm_head_forward_kwargs(SimpleNamespace(log_probs_backend="fused_lm_head"), [model])
        hidden = model(**inputs, **kwargs)[0, :-1]
        chunks = [head.project(chunk)[:, :vocab].topk(opts.support) for chunk in hidden.split(tile_rows)]
        values = torch.cat([chunk.values for chunk in chunks])
        support = torch.cat([chunk.indices for chunk in chunks])
    else:
        logits = model(**inputs)[0, :-1, :vocab]
        values, support = logits.topk(opts.support)
        del logits
    # A fixed behavior distribution different from the trainer. Train only on in-support targets.
    log_q = (values.float() / 1.15).log_softmax(-1)
    matches = support == tokens[1:, None]
    active = matches.any(-1)
    rollout_logp = log_q.gather(1, matches.long().argmax(-1, keepdim=True)).squeeze(1)
    advantages = active.float()  # one sequence from a group with positive advantage
    batch = {
        "unconcat_tokens": [tokens],
        "total_lengths": [len(tokens)],
        "response_lengths": [len(active)],
        "loss_masks": [active],
        "rollout_log_probs": [rollout_logp],
        "advantages": [advantages],
        "rollout_topk_token_ids": [support.cpu()],
        "rollout_topk_log_probs": [log_q.cpu()],
    }
    args = _args(
        vocab_size=vocab,
        use_sampling_support_replay=True,
        rollout_temperature=1.0,
        rollout_top_logprobs_num=opts.support,
        log_probs_chunk_size=-1,
    )

    return inputs, batch, args


def _step(backend, *, model, inputs, batch, args, loss_ready=None, forward_context=None, backward_context=None):
    active = batch["loss_masks"][0]
    model.zero_grad(set_to_none=True)
    use_head = backend != "torch"
    kwargs, head = lm_head_forward_kwargs(
        SimpleNamespace(log_probs_backend="fused_lm_head" if use_head else "torch"), [model]
    )
    with forward_context if forward_context is not None else nullcontext():
        output = model(**inputs, **kwargs)
    if backend == "fp32_reference":
        # Round the FP32 projection to the model's output dtype. Keep GEMM accumulation fp32 in both directions.
        weight = head.output_weight if head.output_weight is not None else head.output_layer.weight
        output = torch.nn.functional.linear(output.float(), weight.float()).to(output.dtype)
        if head.scale_logits is not None:
            output = head.scale_logits(output)
        head = None
    elif callable(backend):
        head = SimpleNamespace(project_selected=partial(backend, head))
    elif backend == "vocab_union" or isinstance(backend, int):
        block_rows = None if backend == "vocab_union" else backend
        head = SimpleNamespace(project_selected=partial(project_block_vocab, head, block_rows))
    data = batch if head is None else dict(batch, lm_head=head)
    loss, _ = score_centering_loss_function(args, data, output, lambda x: (x * active).sum() / active.sum())
    if loss_ready is not None:
        loss_ready.record()
    with backward_context if backward_context is not None else nullcontext():
        loss.backward()
    return loss.detach()


def _snapshot(model):
    return {name: p.grad.detach().cpu() for name, p in model.named_parameters() if p.grad is not None}


def _compare(model, reference):
    min_cos, max_rel = 1.0, 0.0
    worst = ""
    diff_sq = ref_sq = 0.0
    compared = set()
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        compared.add(name)
        ref = reference[name].to(device=param.device, dtype=torch.float32).flatten()
        actual = param.grad.float().flatten()
        norm = ref.norm().item()
        if norm:
            delta = (actual - ref).norm().item()
            relative = delta / norm
            diff_sq += delta**2
            ref_sq += norm**2
            if relative > max_rel:
                worst = name
            cosine = torch.nn.functional.cosine_similarity(actual, ref, dim=0).item()
            min_cos, max_rel = min(cosine, min_cos), max(relative, max_rel)
        else:
            assert not actual.count_nonzero(), name
    assert compared == reference.keys() and compared
    print(
        f"params={len(compared)} min_cos={min_cos:.7f} max_rel={max_rel:.7f} "
        f"max_rel_param={worst} global_rel={(diff_sq/ref_sq)**0.5:.7f}",
        flush=True,
    )
    return (diff_sq / ref_sq) ** 0.5


def _verify(opts, model, step, active, vocab_backends=()):
    torch.backends.cuda.matmul.allow_tf32 = False
    gold_loss = step("fp32_reference")
    gold = _snapshot(model)
    dense_loss = step("torch")
    print("dense vs fp32 head", flush=True)
    dense_error = _compare(model, gold)
    dense = _snapshot(model)
    loss = step("fused_lm_head")
    print("selected vs fp32 head", flush=True)
    selected_error = _compare(model, gold)
    print("selected vs dense", flush=True)
    pair_error = _compare(model, dense)
    print(
        f"tokens={opts.tokens} active={active.sum().item()} support={opts.support} "
        f"dense_loss={dense_loss.item():.8g} selected_loss={loss.item():.8g} fp32_head_loss={gold_loss.item():.8g}",
        flush=True,
    )
    torch.testing.assert_close(loss, dense_loss, rtol=0.005, atol=0.0005)
    # Compare the BF16 implementation against the measured BF16 dense baseline's error on the same graph.
    assert selected_error <= max(0.002, 1.5 * dense_error) and pair_error < 0.02
    for backend in vocab_backends:
        union_loss = step(backend)
        print(f"vocab union {backend} vs dense, union_loss={union_loss.item():.8g}", flush=True)
        torch.testing.assert_close(union_loss, dense_loss, rtol=0.005, atol=0.0005)
        assert _compare(model, dense) < 0.02


def _measure(opts, model, step, backends=("torch", "fused_lm_head")):
    times = {key: [] for key in backends}
    forward = {key: [] for key in times}
    backward = {key: [] for key in times}
    peaks = {key: [] for key in times}
    head_forward = {key: [] for key in times}
    head_backward = {key: [] for key in times}
    hidden_ready, loss_ready, hidden_grad_ready = (torch.cuda.Event(enable_timing=True) for _ in range(3))

    def mark_decoder_output(module, inputs, hidden):
        # Bound the head and the SC objective inside the same full-model step as the wall-time measurement.
        hidden_ready.record()
        hidden.register_hook(lambda grad: hidden_grad_ready.record())

    hook = model.decoder.register_forward_hook(mark_decoder_output)
    for i in range(opts.warmup + opts.iterations):
        offset = i % len(backends)
        order = backends[offset:] + backends[:offset]
        for backend in reversed(order) if len(backends) > 2 and (i // len(backends)) % 2 else order:
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            step(backend, loss_ready=loss_ready)
            end.record()
            torch.cuda.synchronize()
            if i >= opts.warmup:
                times[backend].append(start.elapsed_time(end))
                forward[backend].append(start.elapsed_time(loss_ready))
                backward[backend].append(loss_ready.elapsed_time(end))
                peaks[backend].append(torch.cuda.max_memory_allocated() / 2**30)
                head_forward[backend].append(hidden_ready.elapsed_time(loss_ready))
                head_backward[backend].append(loss_ready.elapsed_time(hidden_grad_ready))
    hook.remove()
    for backend in times:
        print(
            f"{backend}: median_ms={statistics.median(times[backend]):.2f} peak_GiB={max(peaks[backend]):.2f} "
            f"model_fwd_ms={statistics.median(forward[backend]):.2f} "
            f"model_bwd_ms={statistics.median(backward[backend]):.2f} "
            f"head_and_loss_fwd_ms={statistics.median(head_forward[backend]):.2f} "
            f"head_and_loss_bwd_ms={statistics.median(head_backward[backend]):.2f} "
            f"timings_ms={[round(t, 2) for t in times[backend]]}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--support", type=int, default=128)
    parser.add_argument("--iterations", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--recompute", action="store_true", help="Checkpoint every decoder layer during training.")
    parser.add_argument(
        "--replay-tile-rows", type=int, default=0, help="Build the replay's full-vocab top-k a tile at a time."
    )
    parser.add_argument("--compare-vocab-union", action="store_true")
    parser.add_argument("--vocab-block-rows", type=int, nargs="+", default=[])
    opts = parser.parse_args()
    if opts.replay_tile_rows < 0:
        parser.error("--replay-tile-rows must be nonnegative")
    if any(size < 1 for size in opts.vocab_block_rows):
        parser.error("--vocab-block-rows must be positive")
    dist.init_process_group("nccl")
    assert dist.get_world_size() == 1
    torch.cuda.set_device(0)
    parallel_state.initialize_model_parallel()
    model_parallel_cuda_manual_seed(42)
    make_parallel_state()
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    model, vocab = _load_model(opts.checkpoint, sequence_length=opts.tokens, recompute=opts.recompute)
    inputs, batch, args = _make_replay(opts, model, vocab, tile_rows=opts.replay_tile_rows)
    step = partial(_step, model=model, inputs=inputs, batch=batch, args=args)
    vocab_backends = tuple(dict.fromkeys(opts.vocab_block_rows))
    if opts.compare_vocab_union:
        vocab_backends += ("vocab_union",)
    if vocab_backends:
        targets = inputs["input_ids"][0, 1:, None].cpu()
        ids = torch.cat((targets, batch["rollout_topk_token_ids"][0]), dim=1)
        for backend in vocab_backends:
            size = len(ids) if backend == "vocab_union" else backend
            widths = [chunk.unique().numel() for chunk in ids.split(size)]
            print(
                f"block={size} groups={len(widths)} mean_vocab={statistics.mean(widths):.1f} max_vocab={max(widths)}"
            )
    _verify(opts, model, step, batch["loss_masks"][0], vocab_backends)
    _measure(opts, model, step, ("torch", *vocab_backends, "fused_lm_head"))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
