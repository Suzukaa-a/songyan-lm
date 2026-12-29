"""Fixed speech-channel conditions for paired mobile recognition experiments."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .train_utils import _fft_convolve_rir, _prepare_causal_rir


def _read(path):
    # Stage 3 stored arrays, not tensors. Only accept its NumPy FP16 objects.
    from numpy._core.multiarray import _reconstruct
    with torch.serialization.safe_globals([np.ndarray, np.dtype, type(np.dtype("float16")), _reconstruct]):
        return torch.load(path, map_location="cpu", weights_only=True)


def partitions(split):
    # The old bank appended MUSAN speech after all ambient noise. Taking the
    # last 15% alone would measure only interference from another speaker.
    return {
        "train": (slice(0, 539), slice(0, 320), slice(400, 452)),
        "dev": (slice(539, 654), slice(320, 360), slice(452, 467)),
        "test": (slice(654, 770), slice(360, 400), slice(467, 550)),
    }[split]


@dataclass
class MobileChannel:
    rooms: list
    ambient: list
    competing: list

    @classmethod
    def load(cls, path: Path, split: str):
        archive = path/"training.pt"
        if archive.is_file():
            if split != "train":
                raise ValueError("The training archive excludes development and test sounds")
            arrays = torch.load(archive, map_location="cpu", weights_only=True)
            return cls(**{name: [t.numpy() for t in rows] for name, rows in arrays.items()})
        responses = _read(path/"rirs_16k_fp16.pt")
        signals = _read(path/"musan_noises_16k_fp16.pt")
        if (len(responses), len(signals)) != (770, 550):
            raise ValueError("Use the original stage 3 room and MUSAN banks")
        room, noise, voice = partitions(split)
        rirs = [_prepare_causal_rir(x) for x in responses[room]]
        if any(x is None for x in rirs):
            raise ValueError("A room impulse response has no usable direct path")
        return cls(rirs, signals[noise], signals[voice])

    @classmethod
    def pack_training(cls, path: Path, out: Path):
        # Keep only the training partition, in its original sampling order.
        # A tensor copy excludes neighbouring samples from a shared backing array.
        bank = cls.load(path, "train")
        data = {key: [torch.tensor(x) for x in rows] for key, rows in vars(bank).items()}
        out.mkdir(parents=True, exist_ok=True)
        torch.save(data, out/"training.pt")

    def mix(self, wave, rng, *, competing, snr_db, wet=.75, other=None):
        response = self.rooms[rng.integers(len(self.rooms))]
        speech = _fft_convolve_rir(wave, response, wet_mix=wet, prealigned=True)
        bank = self.competing if competing else self.ambient
        source = other if other is not None else bank[rng.integers(len(bank))]
        if len(source) >= len(speech):
            start = rng.integers(len(source)-len(speech)+1)
            background = source[start:start+len(speech)].astype(np.float32)
        else:
            offset = rng.integers(len(source))
            background = np.resize(np.roll(source, offset), len(speech)).astype(np.float32)
        power = np.mean(background**2)
        if power < 1.e-12:
            raise ValueError("No sound in selected MUSAN excerpt")
        gain = np.sqrt(np.mean(speech**2) / power) * 10.**(-snr_db/20.)
        out = speech + np.float32(gain)*background
        return out / np.float32(max(1., np.abs(out).max() / .98))

    def interference_batch(self, waves, seed, step):
        """Label the corruption itself, independently of the foreground language."""
        rng = np.random.default_rng([seed, step, 569])
        labels = rng.choice(4, size=len(waves), p=[.35, .15, .15, .35])
        output = []
        for index, (wave, label) in enumerate(zip(waves, labels, strict=True)):
            if label == 0:
                output.append(wave)
                continue
            wet = rng.uniform(.25, .9)
            if label == 1:
                room = self.rooms[rng.integers(len(self.rooms))]
                output.append(_fft_convolve_rir(wave, room, wet_mix=wet, prealigned=True))
                continue
            # Include speech with the same language and recording conditions.
            # Otherwise the classifier can learn the recording collection.
            other = None
            if label == 3 and len(waves) > 1 and rng.random() < .5:
                j = (index + rng.integers(1, len(waves))) % len(waves)
                if np.mean(waves[j]**2) >= 1.e-12:
                    other = waves[j]
            output.append(self.mix(wave, rng, competing=label == 3, wet=wet,
                                   snr_db=rng.uniform(5., 17.), other=other))
        return output, labels.tolist()

    def augment(self, waves, seed, step, *, foreground=False, peers=False):
        # The source order and clean reference remain identical to the control.
        rng = np.random.default_rng([seed, step])
        partners = np.random.default_rng([seed, step, 1859]) if peers else None
        result = []
        for i, w in enumerate(waves):
            if rng.random() < .5:
                result.append(w)
                continue
            voice = rng.random() < (.85 if foreground else .35)
            snr = rng.uniform(6, 16) if foreground and voice else rng.uniform(8 if voice else 5, 22)
            other = None
            if voice and partners is not None and partners.random() < .65:
                # Use another utterance from the same duration and language pool.
                # Pad short ones so a brief reply never loops like a recording.
                j = (i + partners.integers(1, len(waves))) % len(waves)
                clip = waves[j]
                if len(clip) > len(w):
                    start = partners.integers(len(clip) - len(w) + 1)
                    clip = clip[start:start+len(w)]
                elif len(clip) < len(w):
                    gap = len(w) - len(clip)
                    start = partners.integers(gap + 1)
                    clip = np.pad(clip, (start, gap-start))
                if np.mean(clip**2) >= 1.e-12:
                    other = clip
            result.append(self.mix(w, rng, competing=voice, snr_db=snr,
                                   wet=rng.uniform(.35, .85), other=other))
        return result


def join_turns(waves, texts, seed, step, *, rooms=None):
    """Present consecutive labelled turns at different levels on the same microphone."""
    rng = np.random.default_rng([seed, step, 113])
    output, labels = [], []
    start = 0
    while start < len(waves):
        end = start + 1
        samples = len(waves[start])
        offsets = [0]
        # Keep whole turns and leave room for a natural pause. A negative
        # offset is a brief overlap at a speaker change, never a cropped word.
        while end < len(waves) and end-start < 5:
            gap = int(rng.integers(-1920, 6401))
            offset = samples + max(gap, -min(len(waves[end]), len(waves[end-1]))//4)
            if offset + len(waves[end]) > 32*16000:
                break
            offsets.append(offset)
            samples = offset + len(waves[end])
            end += 1
        if end == start+1:
            output.append(waves[start])
            labels.append(texts[start])
        else:
            joined = np.zeros(samples, dtype=np.float32)
            if rooms is not None:
                # A distant foreground speaker and unrelated background speech
                # need different labels. Retain every foreground word, even
                # when it is substantially quieter than the previous turn.
                seats = [rooms[rng.integers(len(rooms))] for _ in range(2)]
                near = rng.integers(2)
                distance = rng.uniform(5., 15.)
            for j, (x, offset) in enumerate(zip(waves[start:end], offsets, strict=True)):
                level = rng.uniform(-29., -20.)
                if rooms is not None:
                    far = j % 2 != near
                    level = rng.uniform(-24., -20.) - (distance if far else 0.)
                    x = _fft_convolve_rir(x, seats[j % 2], wet_mix=.85 if far else .5, prealigned=True)
                rms = np.sqrt(np.mean(x*x))
                gain = min(4., 10.**(level/20.) / max(1.e-5, float(rms)))
                joined[offset:offset+len(x)] += x*np.float32(gain)
            joined /= np.float32(max(1., np.abs(joined).max()/.98))
            output.append(joined)
            parts = [s.strip() for s in texts[start:end]]
            labels.append("".join(s if j == len(parts)-1 or s.endswith(("。", "！", "？", "!", "?", "."))
                                  else s+"。" for j,s in enumerate(parts)))
        start = end
    return output, labels
