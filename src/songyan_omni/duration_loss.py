"""Token-and-duration loss for the English expert. Xu et al., ICML 2023, equations 7–9."""

from functools import lru_cache

import numpy as np
import torch
from torch.nn import functional as F


_SOURCE = r"""
constexpr float absent = -1.0e30f;
__device__ float add(float a, float b) {
    return fmaxf(a, b) + __logf(1.0f+__expf(-fabsf(a-b)));
}

extern "C" __global__ void tdt(const float* scores, const int* times, const int* labels,
                               int frames, int stride, float* state, float* gradient, float* loss) {
    int row = blockIdx.x;
    int n = times[row], m = labels[row];
    scores += row*frames*stride*7;
    gradient += row*frames*stride*7;
    state += row*(frames+1)*stride;

    // Even a zero-duration token moves one diagonal forward.
    for (int k = 0; k <= n+m; ++k) {
        for (int u = threadIdx.x; u <= m; u += blockDim.x) {
            int t = k-u;
            if (t < 0 || t > n) continue;
            int i = t*stride+u;
            float a = k == 0 ? 0.0f : absent;
            #pragma unroll
            for (int d = 0; d <= 4; ++d) {
                if (t < d || t-d >= n) continue;
                int j = i-d*stride;
                if (d != 0)
                    a = add(a, state[j]+scores[j*7]+scores[j*7+2+d]);
                if (u > 0)
                    a = add(a, state[j-1]+scores[(j-1)*7+1]+scores[(j-1)*7+2+d]);
            }
            state[i] = a;
        }
        __syncthreads();
    }
    __shared__ float z;
    if (threadIdx.x == 0) {
        z = state[n*stride+m];
        loss[row] = -z;
    }
    __syncthreads();

    // Replace alpha with beta after accumulating each state's edge posteriors.
    for (int k = n+m; k >= 0; --k) {
        for (int u = threadIdx.x; u <= m; u += blockDim.x) {
            int t = k-u;
            if (t < 0 || t > n) continue;
            int i = t*stride+u;
            if (t == n) {
                state[i] = u == m ? 0.0f : absent;
                continue;
            }
            float a = state[i]-z;
            float b = absent, blank = 0, emit = 0;
            const float* p = scores+i*7;
            float* g = gradient+i*7;
            #pragma unroll
            for (int d = 0; d <= 4; ++d) {
                if (t+d > n) continue;
                int j = i+d*stride;
                float duration = 0;
                if (d != 0) {
                    float v = p[0]+p[2+d]+state[j];
                    b = add(b, v);
                    float weight = __expf(a+v);
                    duration += weight;
                    blank += weight;
                }
                if (u < m) {
                    float v = p[1]+p[2+d]+state[j+1];
                    b = add(b, v);
                    float weight = __expf(a+v);
                    duration += weight;
                    emit += weight;
                }
                g[2+d] = -duration;
            }
            g[0] = -blank;
            g[1] = -emit;
            state[i] = b;
        }
        __syncthreads();
    }
}
"""


@lru_cache(maxsize=1)
def _compiled():
    import cupy
    return cupy.RawKernel(_SOURCE, "tdt")


class _Duration(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, lengths, sizes):
        import cupy as cp
        batch, frames, width, _ = scores.shape
        state = scores.new_empty(batch, frames+1, width)
        grad = torch.zeros_like(scores)
        losses = scores.new_empty(batch)
        threads = min(256, ((width+31)//32)*32)
        with cp.cuda.Device(scores.device.index), cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            data = [cp.from_dlpack(x.detach()) for x in (scores, lengths, sizes)]
            data.extend([np.int32(frames), np.int32(width)])
            data.extend(cp.from_dlpack(x) for x in (state, grad, losses))
            _compiled()((batch,), (threads,), tuple(data))
        ctx.save_for_backward(grad)
        return losses

    @staticmethod
    def backward(ctx, weights):
        return ctx.saved_tensors[0]*weights[:, None, None, None], None, None


def marginal(scores, lengths, sizes):
    """The last axis holds log probabilities for blank, next token and durations 0 to 4."""
    def integers(x):
        return x.to(device=scores.device, dtype=torch.int32).contiguous()
    return _Duration.apply(scores.contiguous().float(), integers(lengths), integers(sizes))


def edge_scores(logits, targets, sigma=.02):
    blank = logits.size(-1)-6
    token = F.log_softmax(logits[..., :blank+1], dim=-1, dtype=torch.float32)
    duration = F.log_softmax(logits[..., blank+1:], dim=-1, dtype=torch.float32)
    gold = token.gather(-1, targets[:, None, :, None].expand(-1, token.size(1), -1, 1))
    return torch.cat((token[..., blank:blank+1]-sigma, gold-sigma, duration), -1)


def sequence_costs(model, encoded, lengths, targets, sizes):
    """Keep the vocabulary softmax live for only a slice of frames, even for long recordings."""
    from torch.utils.checkpoint import checkpoint
    blank = model.config.blank_token_id
    decoder = model.decoder
    start = F.pad(targets, (1, 0), value=blank)
    gold = F.pad(targets, (0, 1), value=blank)
    embedding = decoder.embedding(start)
    if decoder.lstm.batch_first:
        predicted = decoder.lstm(embedding)[0]
    else:
        predicted = decoder.lstm(embedding.transpose(0, 1))[0].transpose(0, 1)
    history = decoder.decoder_projector(predicted)

    def part(frames):
        joint = F.relu(frames[:, :, None]+history[:, None])
        return edge_scores(model.joint.head(joint), gold)

    projection = model.encoder_projector(encoded)
    pieces = [checkpoint(part, x, use_reentrant=False) for x in projection.split(48, dim=1)]
    return marginal(torch.cat(pieces, dim=1), lengths, sizes)


def normalized_loss(total, sizes):
    costs = total/sizes.to(total.device)
    # Limit the influence of uncertain public captions without changing the loss on clean speech.
    weights = 1.5/costs.detach().clamp_min(1.5)
    return (costs*weights).mean()


def objective(model, encoded, lengths, targets, sizes):
    return normalized_loss(sequence_costs(model,encoded,lengths,targets,sizes),sizes)


def lexical_margin(gold, rival, sizes):
    # Compare total path probability on the same recording. Very large
    # contrary margins are often a sign of a caption/audio mismatch.
    delta = gold-rival
    keep = (gold.detach()/sizes.to(gold.device)<.85) & (delta.detach().abs()<12.)
    return (F.softplus(1.+delta)*keep).sum()/keep.sum().clamp_min(1), keep

