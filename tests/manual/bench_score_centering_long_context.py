"""Time whole-model SC forward and backward for one long causal sequence on a single GPU.

torchrun --standalone --nproc-per-node=1 tests/manual/bench_score_centering_long_context.py \
    /models/Qwen3.8-27B --lengths 32768 --recompute --keys dense indexed block1024 union
"""

import argparse
import copy
import gc
import math
import random
import statistics
import traceback
from contextlib import nullcontext
from functools import partial, wraps
from types import SimpleNamespace

import torch
import torch.distributed as dist
from megatron.core import parallel_state
from megatron.core.tensor_parallel import model_parallel_cuda_manual_seed
from tests.fast.backends.training_utils.loss.loss_test_utils import make_parallel_state
from tests.manual.bench_score_centering_lm_head import _load_model, _make_replay, _step
from tests.manual.score_centering_tiled_vocab import project_tiled_vocab
from torch.utils.checkpoint import checkpoint

_BACKENDS = {
    "dense": "torch",
    "dense_chunked": "torch",
    "dense_tiled": partial(project_tiled_vocab, tile_rows=4096, block_vocab=False),
    "indexed": "fused_lm_head",
    "union": "vocab_union",
}
_DENSE_FALLBACKS = {"dense": "dense_chunked", "dense_chunked": "dense_tiled"}


def _backend(key):
    if key in _BACKENDS:
        return _BACKENDS[key]
    for prefix in ("block", "stream"):
        value = key.removeprefix(prefix)
        if value != key and value.isdecimal() and int(value) > 0:
            rows = int(value)
            return rows if prefix == "block" else partial(project_tiled_vocab, tile_rows=rows, block_vocab=True)
    raise ValueError(f"Unknown projection {key!r}")


def _offload_checkpoints(length, width):
    # Only offload the saved per-layer residual stream. Other activations and weights keep their device.
    def pack(tensor):
        offload = tensor.ndim == 3 and tensor.shape[-1] == width and tensor.numel() == length * width
        return offload, tensor.detach().cpu() if offload else tensor.detach()

    def unpack(saved):
        offloaded, tensor = saved
        return tensor.cuda() if offloaded else tensor

    return torch.autograd.graph.saved_tensors_hooks(pack, unpack)


def _checkpoint_mlp_chunks(model):
    # Megatron calls the same MLP once per sequence chunk. During layer recomputation, retaining
    # every chunk's SwiGLU inputs until backward can exhaust HBM even though each chunk fits.
    def wrap(forward):
        @wraps(forward)
        def run(*args, **kwargs):
            if not torch.is_grad_enabled():
                return forward(*args, **kwargs)
            return checkpoint(forward, *args, use_reentrant=False, **kwargs)

        return run

    for layer in model.decoder.layers:
        layer.mlp.forward = wrap(layer.mlp.forward)


def _offload_recomputed(parameter_storage):
    def pack(tensor):
        offload = (
            tensor.is_cuda
            and tensor.numel() * tensor.element_size() >= 32 * 1024**2
            and tensor.untyped_storage().data_ptr() not in parameter_storage
        )
        return offload, tensor.detach().cpu() if offload else tensor.detach()

    return torch.autograd.graph.saved_tensors_hooks(pack, lambda saved: saved[1].cuda() if saved[0] else saved[1])


def _offload_gradients(model):
    buffers = {}
    seen = set()

    def move_grad(param):
        if param.grad is None:
            return
        if param not in buffers:
            buffers[param] = torch.empty(param.shape, dtype=torch.float32, device="cpu")
        if param in seen:
            buffers[param].add_(param.grad.detach().to(device="cpu", dtype=torch.float32))
        else:
            buffers[param].copy_(param.grad.detach())
            seen.add(param)
        param.grad = None

    for param in model.parameters():
        if param.requires_grad:
            param.register_post_accumulate_grad_hook(move_grad)
    return seen


def _measure_one(key, model, inputs, batch, args, offload, parameter_storage):
    model.zero_grad(set_to_none=True)
    if key == "dense_chunked":
        args = copy.copy(args)
        args.log_probs_chunk_size = 4096
    length = inputs["input_ids"].size(1)
    context = _offload_checkpoints(length, model.config.hidden_size) if offload else nullcontext()
    start, loss_ready, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start.record()
    loss = _step(
        _backend(key),
        model=model,
        inputs=inputs,
        batch=batch,
        args=args,
        loss_ready=loss_ready,
        forward_context=context,
        backward_context=_offload_recomputed(parameter_storage) if parameter_storage is not None else None,
    )
    end.record()
    end.synchronize()
    return (
        start.elapsed_time(loss_ready),
        loss_ready.elapsed_time(end),
        start.elapsed_time(end),
        torch.cuda.max_memory_allocated() / 2**30,
        loss.item(),
    )


def _run_length(opts, model, vocab, length, grad_seen, parameter_storage):
    replay = SimpleNamespace(checkpoint=opts.checkpoint, tokens=length, support=opts.support)
    inputs, batch, args = _make_replay(replay, model, vocab, tile_rows=512)
    unique = batch["rollout_topk_token_ids"][0].cuda().unique().numel()
    print("REPLAY", length, "active", int(batch["loss_masks"][0].sum()), "unique", unique, flush=True)
    keys = list(dict.fromkeys(opts.keys))
    times = {key: [] for key in keys}
    failed = set()
    reference = None
    for iteration in range(opts.warm + opts.repeat):
        order = keys.copy()
        random.Random(33 + iteration).shuffle(order)
        if iteration == 0 and "dense" in order:
            order.remove("dense")
            order.insert(0, "dense")
        for key in order:
            if key in failed:
                continue
            if grad_seen is not None:
                grad_seen.clear()
            try:
                row = _measure_one(key, model, inputs, batch, args, opts.act_offload, parameter_storage)
            except RuntimeError as exc:
                msg = str(exc)
                if not isinstance(exc, torch.OutOfMemoryError) and not any(
                    text in msg.lower()
                    for text in ("out of memory", "cuda_error_out_of_memory", "cublas_status_alloc_failed")
                ):
                    raise
                print("OOM", length, key, msg.splitlines()[0], flush=True)
                if opts.trace_oom:
                    traceback.print_exc()
                failed.add(key)
            if key in failed:
                model.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                fallback = "stream" + key[5:] if key.startswith("block") else _DENSE_FALLBACKS.get(key)
                if fallback is not None and fallback not in times:
                    keys.append(fallback)
                    times[fallback] = []
                    order.append(fallback)
                continue
            if reference is None:
                reference = row[-1]
            if not math.isfinite(row[-1]) or not math.isclose(row[-1], reference, rel_tol=0.006, abs_tol=0.003):
                raise ValueError(f"SC loss for {key} was {row[-1]}, reference was {reference}")
            print("PASS", length, key, iteration, *(round(x, 5) for x in row), flush=True)
            if iteration >= opts.warm:
                times[key].append(row)
    for key, rows in times.items():
        if rows:
            medians = [round(statistics.median(x), 5) for x in zip(*rows, strict=True)]
            print("SUMMARY", length, key, len(rows), *medians, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--lengths", type=int, nargs="+", required=True)
    parser.add_argument("--support", type=int, default=128)
    parser.add_argument("--keys", nargs="+", default=["dense", "indexed", "block1024", "union"])
    parser.add_argument("--warm", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument(
        "--mlp-chunks", type=int, default=1, help="Split each pointwise training MLP along its token dimension."
    )
    parser.add_argument(
        "--checkpoint-mlp-chunks", action="store_true", help="Recompute each MLP chunk independently during backward."
    )
    parser.add_argument(
        "--offload-recomputed",
        action="store_true",
        help="Move large activations saved during layer recomputation to the CPU.",
    )
    parser.add_argument("--trace-oom", action="store_true", help="Print the call stack for an allocation failure.")
    parser.add_argument("--act-offload", action="store_true", help="Store layer checkpoints on the CPU.")
    parser.add_argument(
        "--grad-offload", action="store_true", help="Move completed parameter gradients to FP32 CPU buffers."
    )
    opts = parser.parse_args()
    if opts.mlp_chunks < 1:
        parser.error("--mlp-chunks must be positive")
    if min(opts.lengths) < 2 or opts.support < 1 or opts.warm < 0 or opts.repeat < 1:
        parser.error("lengths must be >=2, support and repeat positive, and warm nonnegative")
    for key in opts.keys:
        try:
            _backend(key)
        except ValueError as exc:
            parser.error(str(exc))
    print("OPTIONS", vars(opts), flush=True)
    print("SUMMARY_FIELDS length backend repeats forward_ms backward_ms total_ms peak_GiB loss", flush=True)
    dist.init_process_group("nccl")
    assert dist.get_world_size() == 1
    torch.cuda.set_device(0)
    parallel_state.initialize_model_parallel()
    model_parallel_cuda_manual_seed(42)
    make_parallel_state()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    model, vocab = _load_model(
        opts.checkpoint, sequence_length=max(opts.lengths), recompute=opts.recompute, mlp_chunks=opts.mlp_chunks
    )
    print("MODEL", type(model).__name__, sum(p.numel() for p in model.parameters()), "params", flush=True)
    if opts.checkpoint_mlp_chunks:
        _checkpoint_mlp_chunks(model)
    parameter_storage = (
        {p.untyped_storage().data_ptr() for p in model.parameters()} if opts.offload_recomputed else None
    )
    grad_seen = _offload_gradients(model) if opts.grad_offload else None
    for length in opts.lengths:
        _run_length(opts, model, vocab, length, grad_seen, parameter_storage)
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
