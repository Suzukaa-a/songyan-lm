"""Duration and cyclic repetition constraints for acoustic decoding only."""

import torch

from .tokenizer import EOS_ID


def speech_limits(waves):
    # Leave headroom for spelled names and byte fallback, particularly in short clips.
    return [8 + (14 * len(wave) + 15999) // 16000 for wave in waves]


class SpeechGuard:
    """Suppress a sixth identical cycle, leaving all other continuations available."""

    def __init__(self, device):
        periods = torch.arange(1, 13, device=device)[:, None]
        earlier = torch.arange(48, device=device)
        self.lags = periods + earlier
        self.recent = earlier
        self.skip = earlier >= 4 * periods
        self.periods = periods[:, 0]

    def apply(self, logits, history, last, count, limits):
        recent = history.index_select(1, (last - self.recent).clamp_min(0))
        past = history.index_select(1, (last - self.lags.flatten()).clamp_min(0))
        matches = (past.view(-1, 12, 48).eq(recent[:, None]) | self.skip).all(-1)
        matches = matches & (count >= 5 * self.periods)
        ids = recent.index_select(1, self.periods - 1)
        # Slot zero is padding and never a valid output.
        logits.scatter_(1, ids.masked_fill(~matches, 0), -torch.inf)
        capped = count >= limits
        logits.masked_fill_(capped[:, None], -torch.inf)
        logits[:, EOS_ID].masked_fill_(capped, 0.)
        return logits
