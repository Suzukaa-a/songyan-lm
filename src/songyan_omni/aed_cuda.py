"""CUDA operations for FireRed fake quantization. Imported only for fused training."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _row8_kernel(x, out, width: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    column = tl.arange(0, block)
    values = tl.load(x + row * width + column, column < width, 0.).to(tl.float32)
    peak = tl.max(tl.abs(values), 0)
    # Match torch scalar division and reciprocal before rounding to nearest even.
    scale = tl.where(peak > 1.e-8, peak * (1. / 127.), 1.)
    code = libdevice.rint(values * tl.div_rn(1., scale))
    tl.store(out + row * width + column, tl.clamp(code, -127., 127.) * scale, column < width)


class _Row8(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        width = x.size(-1)
        rows = x.contiguous().view(-1, width)
        out = torch.empty_like(rows)
        block = triton.next_power_of_2(width)
        _row8_kernel[(len(rows),)](rows, out, width, block,
                                    num_warps=4 if block <= 2048 else 8)
        return out.view_as(x)

    @staticmethod
    def backward(ctx, gradient):
        return gradient


def row8(x):
    return _Row8.apply(x)
