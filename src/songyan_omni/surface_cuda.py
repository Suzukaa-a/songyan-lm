"""GPU forward-backward for a batch of CTC graphs with distinct sets of wordpieces."""

from functools import lru_cache

import numpy as np
import torch


_SOURCE = r"""
constexpr float absent = -1.0e30f;

__device__ float reduce_edges(const float* values, const int *bounds, const int *edges, int k) {
    int start = bounds[k], end = bounds[k+1];
    float best = absent;
    for (int i = start; i < end; ++i)
        best = fmaxf(best, values[edges[i]]);
    if (best < -1.0e25f) return absent;
    float mass = 0;
    for (int i = start; i < end; ++i)
        mass += __expf(values[edges[i]] - best);
    return best + __logf(mass);
}

extern "C" __global__ void surface(const float* scores, const int* shapes,
        const int* to_first, const int* to_list, const int* from_first, const int* from_list,
        int steps, int width, float* store, float* gradient, float* losses) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int base = shapes[4*row], size = shapes[4*row+1];
    const int finish = shapes[4*row+2], n = shapes[4*row+3];
    const int offset = row*steps*width;
    extern __shared__ float state[];
    float *prev = state, *next = state+width;
    __shared__ float total;
    for (int j = tid; j < size; j += blockDim.x)
        prev[j] = j == 0 ? 0.0f : absent;
    __syncthreads();
    for (int t = 0; t < n; ++t) {
        const int k = offset+t*width;
        for (int j = tid; j < size; j += blockDim.x) {
            float a = reduce_edges(prev, to_first, to_list, base+j)+scores[k+j];
            store[k+j] = a;
            next[j] = a;
        }
        __syncthreads();
        float *tmp = prev; prev = next; next = tmp;
    }
    if (tid == 0) {
        total = reduce_edges(prev, to_first, to_list, base+finish);
        losses[row] = total < -1.0e25f ? __int_as_float(0x7f800000) : -total;
    }
    __syncthreads();
    if (total < -1.0e25f) return;
    // The predecessors of the final blank are precisely the accepting states.
    for (int j = tid; j < size; j += blockDim.x) prev[j] = absent;
    __syncthreads();
    for (int p = to_first[base+finish]+tid; p < to_first[base+finish+1]; p += blockDim.x)
        prev[to_list[p]] = 0.0f;
    __syncthreads();
    for (int t = n-1; t >= 0; --t) {
        const int k = offset+t*width;
        for (int j = tid; j < size; j += blockDim.x) {
            gradient[k+j] = -__expf(store[k+j]+prev[j]-total);
            next[j] = prev[j]+scores[k+j];
        }
        __syncthreads();
        if (t != 0) {
            for (int j = tid; j < size; j += blockDim.x)
                prev[j] = reduce_edges(next, from_first, from_list, base+j);
            __syncthreads();
        }
    }
}
"""


@lru_cache(maxsize=1)
def _compiled():
    import cupy
    return cupy.RawKernel(_SOURCE, "surface")


def _pack(graphs, lengths, device):
    shape, pred, succ = [], [], []
    for graph, n in zip(graphs, lengths, strict=True):
        shape.append([len(pred), len(graph.labels), graph.end, n])
        pred.extend(graph.predecessors)
        succ.extend(graph.successors())

    def adjacency(lists):
        limits, rows = [0], []
        for items in lists:
            rows.extend(items)
            limits.append(len(rows))
        return limits, rows

    data = (shape, *adjacency(pred), *adjacency(succ))
    return [torch.as_tensor(np.asarray(x, dtype=np.int32), device=device) for x in data]


class _Surface(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, sizes, graphs):
        import cupy as cp

        batch, duration, width = scores.shape
        shape, *edges = _pack(graphs, sizes, scores.device)
        pred = torch.empty_like(scores)
        grad = torch.zeros_like(scores)
        result = scores.new_empty(batch)
        block = min(256, max(32, ((width+31)//32)*32))
        if width*8 > 48*1024:
            raise ValueError("Transcript too large for one shared-memory graph")
        with cp.cuda.Device(scores.device.index), cp.cuda.ExternalStream(torch.cuda.current_stream(scores.device).cuda_stream):
            args = [cp.from_dlpack(t.detach()) for t in [scores, shape, *edges]]
            args.extend([np.int32(duration), np.int32(width)])
            args.extend(cp.from_dlpack(t) for t in (pred, grad, result))
            _compiled()((batch,), (block,), tuple(args), shared_mem=width*8)
        ctx.save_for_backward(grad)
        return result

    @staticmethod
    def backward(ctx, gradient):
        return ctx.saved_tensors[0]*gradient[:, None, None], None, None


def marginal(scores, sizes, graphs):
    return _Surface.apply(scores.contiguous().float(), sizes, graphs)

