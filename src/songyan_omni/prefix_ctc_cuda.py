"""Forward-backward for the prefix-dependent CTC lattice on CUDA."""
import torch
import triton
import triton.language as tl


@triton.jit
def _logadd(a, b):
    return tl.maximum(a, b) + tl.log(1. + tl.exp(-tl.abs(a - b)))


@triton.jit
def _lattice(scores, allow, times, sizes, storage, grad, losses,
             duration, width, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    left = tl.maximum(col - 1, 0)
    right = tl.minimum(col + 1, BLOCK - 1)
    size = tl.load(sizes + row).to(tl.int32)
    steps = tl.load(times + row).to(tl.int32)
    ok = col <= size
    can = tl.load(allow + row * width + col, mask=ok, other=0).to(tl.int1)
    i = (row * duration) * width + col
    neg = -1.0e30
    b = tl.where(col == 0, 0., neg)
    n = tl.full((BLOCK,), neg, tl.float32)
    for t in range(0, steps):
        index = i + t * width
        tl.store(storage + 2 * index, b, mask=ok)
        tl.store(storage + 2 * index + 1, n, mask=ok)
        skip = tl.load(scores + 3 * index, mask=ok, other=neg)
        ext = tl.load(scores + 3 * index + 1, mask=col < size, other=neg)
        rep = tl.load(scores + 3 * index + 2, mask=ok, other=neg)
        emit = _logadd(b, tl.where(can, n, neg)) + ext
        jump = tl.where(col > 0, tl.gather(emit, left, axis=0), neg)
        b = _logadd(b, n) + skip
        n = _logadd(n + rep, jump)
    total = tl.max(tl.where(col == size, _logadd(b, n), neg), axis=0)
    tl.store(losses + row, -total)
    finish_b = tl.where(col == size, 0., neg)
    finish_n = tl.where(col == size, 0., neg)
    for j in range(0, steps):
        index = i + (steps - j - 1) * width
        pre_b = tl.load(storage + 2 * index, mask=ok, other=neg)
        pre_n = tl.load(storage + 2 * index + 1, mask=ok, other=neg)
        stay = tl.load(scores + 3 * index, mask=ok, other=neg) + finish_b
        advance = tl.load(scores + 3 * index + 1, mask=col < size, other=neg) + tl.gather(finish_n, right, axis=0)
        same = tl.load(scores + 3 * index + 2, mask=ok, other=neg) + finish_n
        tl.store(grad + 3 * index, -tl.exp(_logadd(pre_b, pre_n) + stay - total), mask=ok)
        available = _logadd(pre_b, tl.where(can, pre_n, neg))
        tl.store(grad + 3 * index + 1, -tl.exp(available + advance - total), mask=ok)
        tl.store(grad + 3 * index + 2, -tl.exp(pre_n + same - total), mask=ok)
        finish_b = _logadd(stay, advance)
        finish_n = _logadd(_logadd(stay, same), tl.where(can, advance, neg))


class _Marginal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, allow, frames, lengths):
        batch, duration, width, _ = scores.shape
        storage = scores.new_empty(batch, duration, width, 2)
        grad = torch.zeros_like(scores)
        losses = scores.new_empty(batch)
        block = triton.next_power_of_2(width)
        _lattice[(batch,)](scores, allow, frames, lengths, storage, grad, losses,
                           duration, width, BLOCK=block, num_warps=1 if block <= 128 else 4)
        ctx.save_for_backward(grad)
        return losses

    @staticmethod
    def backward(ctx, grad_out):
        return ctx.saved_tensors[0] * grad_out[:, None, None, None], None, None, None


def marginal(scores, allow, frames, lengths):
    return _Marginal.apply(scores.contiguous().float(), allow.contiguous(), frames.contiguous(), lengths.contiguous())
