"""Single-GPU references which keep one tile of full- or block-vocabulary logits in memory."""

import torch


def _weight_rows(weight, ids, block_vocab):
    if not block_vocab:
        return weight, ids, None
    tokens, columns = torch.unique(ids, return_inverse=True)
    # Align this block's matrix independently. The extra columns receive zero gradient.
    padding = tokens[-1:].expand(-len(tokens) % 8)
    weights = weight.index_select(0, torch.cat((tokens, padding)))
    return weights, columns, tokens


class _TiledVocabProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, ids, tile_rows, block_vocab):
        ctx.save_for_backward(hidden, weight, ids)
        ctx.tile_rows = tile_rows
        ctx.block_vocab = block_vocab
        selected = hidden.new_empty(ids.shape)
        for start in range(0, len(hidden), tile_rows):
            rows = slice(start, start + tile_rows)
            weights, columns, _ = _weight_rows(weight, ids[rows], block_vocab)
            selected[rows] = (hidden[rows] @ weights.T).gather(1, columns)
        return selected

    @staticmethod
    def backward(ctx, grad):
        hidden, weight, ids = ctx.saved_tensors
        grad_hidden = torch.empty_like(hidden)
        grad_weight = torch.zeros_like(weight, dtype=torch.float32)
        for start in range(0, len(hidden), ctx.tile_rows):
            rows = slice(start, start + ctx.tile_rows)
            weights, columns, tokens = _weight_rows(weight, ids[rows], ctx.block_vocab)
            primary, support = columns[:, :1], columns[:, 1:]
            upstream = grad[rows]
            # Each row was built with topk. The primary may also appear once in its support.
            support_grad = upstream[:, 1:].float() + (primary == support) * upstream[:, :1].float()
            tile_grad = upstream.new_zeros((len(primary), len(weights)))
            tile_grad.scatter_(1, primary, upstream[:, :1])
            tile_grad.scatter_(1, support, support_grad.to(upstream.dtype))
            grad_hidden[rows] = tile_grad @ weights
            partial = torch.mm(tile_grad.T, hidden[rows], out_dtype=torch.float32)
            if tokens is None:
                grad_weight.add_(partial)
            else:
                grad_weight.index_add_(0, tokens, partial[: len(tokens)])
            del partial, tile_grad, weights
        return grad_hidden, grad_weight.to(weight.dtype), None, None, None


def project_tiled_vocab(head, hidden, ids, *, tile_rows, block_vocab):
    weight = head.output_weight if head.output_weight is not None else head.output_layer.weight
    scores = _TiledVocabProjection.apply(hidden, weight, ids, tile_rows, block_vocab)
    if head.output_layer.bias is not None:
        scores = (scores.float() + head.output_layer.bias.float()[ids]).to(hidden.dtype)
    return head.scale_logits(scores) if head.scale_logits is not None else scores
