"""Single-GPU benchmark of one selective-vocabulary GEMM per group of consecutive response positions."""

import torch
import torch.nn.functional as F


class _BlockVocabGEMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, ids, block_rows):
        rows, dim = hidden.shape
        vocab = weight.size(0)
        groups = (rows + block_rows - 1) // block_rows
        block = torch.arange(rows, device=ids.device) // block_rows
        valid = (ids >= 0) & (ids < vocab)
        # The same token in two blocks gets two weight rows. Key zero within a block is padding.
        stride = vocab + 1
        keys = block[:, None] * stride + (ids + 1).masked_fill(~valid, 0)
        distinct, inverse = torch.unique(keys, return_inverse=True)
        offsets = torch.searchsorted(distinct, torch.arange(groups + 1, device=ids.device) * stride)
        width = (int(offsets.diff().max()) + 7) // 8 * 8
        slot = torch.arange(width, device=ids.device)
        # A rectangular batched GEMM pads the shorter vocabularies with their own last column.
        source = torch.minimum(offsets[:-1, None] + slot, offsets[1:, None] - 1)
        tokens = distinct[source] % stride - 1
        columns = inverse - offsets[block, None]
        weights = weight.index_select(0, tokens.clamp_min(0).flatten()).view(groups, width, dim)
        hidden_blocks = F.pad(hidden, (0, 0, 0, groups * block_rows - rows)).view(groups, block_rows, dim)
        gemm_rows = (block_rows + 7) // 8 * 8
        if gemm_rows != block_rows:
            hidden_blocks = F.pad(hidden_blocks, (0, 0, 0, gemm_rows - block_rows))
        logits = torch.bmm(hidden_blocks, weights.transpose(1, 2))
        position = block * gemm_rows + torch.arange(rows, device=ids.device) % block_rows
        selected = logits.view(-1, width)[position[:, None], columns]
        ctx.save_for_backward(hidden_blocks, weights, tokens, columns, valid)
        ctx.vocab = vocab
        ctx.block_rows = block_rows
        ctx.distinct_count = distinct.numel()
        return selected.masked_fill(~valid, 0)

    @staticmethod
    def backward(ctx, grad):
        hidden, weights, tokens, columns, valid = ctx.saved_tensors
        groups, width, dim = weights.shape
        rows, block_rows = len(columns), ctx.block_rows
        grad = grad.masked_fill(~valid, 0)
        # The benchmark generates unique support IDs. Merge the potentially repeated primary in FP32.
        primary, support = columns[:, :1], columns[:, 1:]
        support_grad = grad[:, 1:].float() + (support == primary) * grad[:, :1].float()
        packed = grad.new_zeros((groups * block_rows, width))
        packed[:rows].scatter_(1, primary, grad[:, :1])
        packed[:rows].scatter_(1, support, support_grad.to(grad.dtype))
        packed = packed.view(groups, block_rows, width)
        if hidden.size(1) != block_rows:
            packed = F.pad(packed, (0, 0, 0, hidden.size(1) - block_rows))
        grad_h = torch.bmm(packed, weights)[:, :block_rows].reshape(-1, dim)[:rows]
        # Each block contributes a partial gradient to a shared vocabulary row. Keep these in FP32.
        partials = torch.bmm(packed.transpose(1, 2), hidden, out_dtype=torch.float32)
        destinations = tokens.masked_fill(tokens < 0, ctx.vocab)
        if groups == 1:
            grad_w = weights.new_zeros((ctx.vocab + 1, dim))
            count = ctx.distinct_count
            grad_w.index_copy_(0, destinations[0, :count], partials[0, :count].to(weights.dtype))
        else:
            grad_w = torch.zeros((ctx.vocab + 1, dim), device=weights.device, dtype=torch.float32)
            grad_w.index_add_(0, destinations.flatten(), partials.reshape(-1, dim))
        return grad_h, grad_w[: ctx.vocab].to(weights.dtype), None, None


def project_block_vocab(head, block_rows, hidden, ids):
    weight = head.output_weight if head.output_weight is not None else head.output_layer.weight
    scores = _BlockVocabGEMM.apply(hidden, weight, ids, min(block_rows or len(hidden), len(hidden)))
    if head.output_layer.bias is not None:
        valid = (ids >= 0) & (ids < weight.size(0))
        bias = head.output_layer.bias.float()[ids.clamp(0, weight.size(0) - 1)]
        scores = (scores.float() + bias.masked_fill(~valid, 0)).to(hidden.dtype)
    return head.scale_logits(scores) if head.scale_logits is not None else scores
