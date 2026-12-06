"""CUDA linear projection at per-row vocabulary IDs without an [N, K, H] weight gather."""

import torch
import triton
import triton.language as tl


@triton.jit
def _selected_forward(
    H, W, IDS, Y, K: tl.constexpr, D: tl.constexpr, V: tl.constexpr, BK: tl.constexpr, BD: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1) * BK + tl.arange(0, BK)
    d = tl.arange(0, BD)
    ids = tl.load(IDS + row * K + k, k < K, other=-1).to(tl.int64)
    valid = (ids >= 0) & (ids < V)
    h = tl.load(H + row * D + d, d < D, other=0).to(tl.float32)
    w = tl.load(W + ids[:, None] * D + d[None, :], valid[:, None] & (d[None, :] < D), other=0).to(tl.float32)
    tl.store(Y + row * K + k, tl.sum(w * h[None, :], axis=1), k < K)


@triton.jit
def _selected_hidden_grad(
    W,
    IDS,
    DY,
    DH,
    K: tl.constexpr,
    D: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    dh = tl.full((BD,), 0, tl.float32)
    for start in range(tl.cdiv(K, BK)):
        k = start * BK + tl.arange(0, BK)
        ids = tl.load(IDS + row * K + k, k < K, other=-1).to(tl.int64)
        valid = (ids >= 0) & (ids < V)
        g = tl.load(DY + row * K + k, valid, other=0).to(tl.float32)
        offset = ids[:, None] * D + d[None, :]
        mask = valid[:, None] & (d[None, :] < D)
        w = tl.load(W + offset, mask, other=0).to(tl.float32)
        dh += tl.sum(w * g[:, None], axis=0)
    tl.store(DH + row * D + d, dh, d < D)


@triton.jit
def _selected_weight_grad(
    H,
    DY,
    OFFSETS,
    POSITIONS,
    DW,
    K: tl.constexpr,
    D: tl.constexpr,
    BR: tl.constexpr,
    BD: tl.constexpr,
    ADD_TO_MAIN: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    start = tl.load(OFFSETS + token)
    end = tl.load(OFFSETS + token + 1)
    dw = tl.full((BD,), 0, tl.float32)
    for block in range(start, end, BR):
        indices = block + tl.arange(0, BR)
        positions = tl.load(POSITIONS + indices, indices < end, other=0)
        h = tl.load(H + (positions // K)[:, None] * D + d[None, :], (indices < end)[:, None] & (d < D)[None, :], 0)
        g = tl.load(DY + positions, indices < end, other=0)
        dw += tl.sum(h.to(tl.float32) * g.to(tl.float32)[:, None], axis=0)
    if ADD_TO_MAIN:
        # Other uses of a tied weight and other microbatches share this FP32 buffer.
        if start < end:
            tl.atomic_add(DW + token * D + d, dw, d < D, sem="relaxed")
    else:
        tl.store(DW + token * D + d, dw, d < D)


class _SelectedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, ids, main_grad):
        hidden, weight, ids = hidden.contiguous(), weight.contiguous(), ids.contiguous()
        rows, width = ids.shape
        vocab, dim = weight.shape
        scores = hidden.new_empty((rows, width))
        if rows and width:
            _selected_forward[(rows, triton.cdiv(width, 8))](
                hidden, weight, ids, scores, width, dim, vocab, 8, triton.next_power_of_2(dim)
            )
        ctx.save_for_backward(hidden, weight, ids)
        # Megatron reuses this accumulator across forwards and microbatches.
        ctx.main_grad = main_grad
        return scores

    @staticmethod
    def backward(ctx, grad):
        hidden, weight, ids = ctx.saved_tensors
        rows, width = ids.shape
        vocab, dim = weight.shape
        grad_h = grad_w = None
        if not rows or not width:
            return (
                torch.zeros_like(hidden) if ctx.needs_input_grad[0] else None,
                torch.zeros_like(weight) if ctx.needs_input_grad[1] else None,
                None,
                None,
            )
        grad = grad.contiguous()
        if ctx.needs_input_grad[0]:
            grad_h = torch.empty_like(hidden)
            # Keep the candidate reduction layout: changing its addition order can change the
            # BF16 gradient passed back through the decoder.
            _selected_hidden_grad[(rows, triton.cdiv(dim, 128))](weight, ids, grad, grad_h, width, dim, vocab, 16, 128)
        if ctx.needs_input_grad[1]:
            # Adjacent insertion points delimit every occurrence of a local token.
            # Padding and IDs from other TP shards lie outside these intervals.
            sorted_ids, positions = torch.sort(ids.reshape(-1), stable=True)
            offsets = torch.searchsorted(sorted_ids, torch.arange(vocab + 1, device=ids.device))
            dest = ctx.main_grad if ctx.main_grad is not None else torch.empty_like(weight)
            bd = min(4096, triton.next_power_of_2(dim))
            _selected_weight_grad[(vocab, triton.cdiv(dim, bd))](
                hidden, grad, offsets, positions, dest, width, dim, 8, bd, ctx.main_grad is not None
            )
            # Keep the ordinary DDP leaf hook and the embedding's gradient for a tied weight.
            # The projection's contribution is already in main_grad.
            grad_w = weight.new_zeros(()).expand_as(weight) if ctx.main_grad is not None else dest
        return grad_h, grad_w, None, None


def selected_linear(
    hidden: torch.Tensor, weight: torch.Tensor, ids: torch.Tensor, *, main_grad: torch.Tensor | None = None
) -> torch.Tensor:
    """Dot each hidden row with its selected weight rows. IDs outside this TP shard contribute zero."""
    if main_grad is not None and (
        main_grad.dtype != torch.float32
        or main_grad.shape != weight.shape
        or not main_grad.is_contiguous()
        or main_grad.device != weight.device
    ):
        raise ValueError(
            "Selected LM head needs a contiguous FP32 main_grad matching its weight. "
            "Use --accumulate-allreduce-grads-in-fp32."
        )
    return _SelectedLinear.apply(hidden, weight, ids, main_grad)
