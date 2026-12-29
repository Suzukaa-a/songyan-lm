"""Length-bucketed typing and full-utterance minibatches for the shared decoder."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
import json
import multiprocessing as mp
from pathlib import Path
import random
import re

import numpy as np
import torch

from .data_utils import decode_audio_bytes_16k, tokenize_for_mer
from .tokenizer import BOS_ID, BYTE_OFFSET, IME_CTX_ID, IME_HZ_ID, IME_PY_ID, LAYOUT_TOKEN, PHONETIC_START
from .train_utils import extract_hotwords_from_text


def keyboard_prompt(tok, layout, keys):
    return [BOS_ID, IME_CTX_ID, IME_PY_ID, LAYOUT_TOKEN[layout], *tok.encode_keys(keys), IME_HZ_ID]


def recode_example(tokens, start, original, target):
    """Change text pieces without moving the supervised boundary or changing phonetic IDs."""
    def convert(seq):
        result, buf = [], bytearray()
        for item in seq:
            idx = int(item)
            if BYTE_OFFSET <= idx < PHONETIC_START:
                buf.extend(original.id_to_bytes[idx])
            else:
                if buf:
                    result.extend(target.encode_bytes(bytes(buf)))
                    buf.clear()
                result.append(idx)
        if buf:
            result.extend(target.encode_bytes(bytes(buf)))
        return result

    if start >= 5 and tokens[3] in LAYOUT_TOKEN.values() and tokens[start-1] == IME_HZ_ID:
        keys = original.decode(tokens[4:start-1])
        prefix = [*map(int, tokens[:4]), *target.encode_keys(keys), IME_HZ_ID]
    else:
        prefix = convert(tokens[:start])
    return prefix + convert(tokens[start:]), len(prefix)


def collate_text(rows, device):
    width = max(len(seq) - 1 for seq, _ in rows)
    x = np.zeros((len(rows), width), dtype=np.int64)
    y = np.full_like(x, -100)
    for b, (seq, start) in enumerate(rows):
        n = len(seq) - 1
        x[b, :n] = seq[:-1]
        y[b, start - 1:n] = seq[start:]
    indices = np.flatnonzero(y.reshape(-1) >= 0)
    return tuple(torch.from_numpy(a).to(device) for a in (x, indices, y.reshape(-1)[indices]))


class TypingStream:
    # Fractions before bucketing, expressed in examples rather than tokens.
    SHARE = {"cmn": .30, "csw": .09, "slang": .03, "en": .04, "yue": .03, "jp": .01,
             "py": .22, "full_pinyin": .16, "flypy": .12}

    EXTENDED = {"cmn": .20, "csw": .08, "slang": .025, "en": .11, "yue": .035, "jp": .01,
                "py": .18, "full_pinyin": .15, "flypy": .115, "mix_keys": .04, "long_keys": .055}

    def __init__(self, root: Path, seed=763, token_limit=8192, mix_key_share=None, retokenize=None):
        self.retokenize = retokenize
        self.token_limit = token_limit
        self.rng = np.random.default_rng(seed)
        self.seq = np.memmap(root / "ids.u16", dtype="<u2", mode="r")
        self.index = np.memmap(root / "index.u32", dtype="<u4", mode="r").reshape(-1, 4)
        info = json.loads((root / "typing.json").read_text())
        self.shares = self.EXTENDED if "extension" in info else self.SHARE
        if mix_key_share is not None:
            if "mix_keys" not in self.shares or not 0 < mix_key_share < 1:
                raise ValueError("Mixed key sampling requires extended data and a share between 0 and 1")
            scale = (1 - mix_key_share) / (1 - self.shares["mix_keys"])
            self.shares = {k: mix_key_share if k == "mix_keys" else scale * v
                           for k, v in self.shares.items()}
        self.ids = {k: np.flatnonzero(self.index[:, 3] == info["groups"][k]) for k in self.shares}
        self.names = {v: k for k, v in info["groups"].items()}
        self.pending = []
        self.counts = Counter()

    def draw_rows(self, batch_size: int):
        if not self.pending:
            counts = self.rng.multinomial(batch_size * 12, list(self.shares.values()))
            idx = []
            for (name, table), n in zip(self.ids.items(), counts, strict=True):
                idx.append(self.rng.choice(table, n))
            picked = self.index[np.concatenate(idx)]
            lens = picked[:, 1] + self.rng.integers(0, 6, size=len(picked))
            for block in np.split(picked[lens.argsort()], 12):
                limit = max(1, self.token_limit // int(block[:, 1].max()))
                self.pending.extend(block[i:i+limit] for i in range(0, len(block), limit))
            self.rng.shuffle(self.pending)
        rows = self.pending.pop()
        names = [self.names[g] for g in rows[:, 3].tolist()]
        self.counts.update(names)
        return rows, names

    def batch(self, batch_size: int, device, *, with_groups=False):
        rows, names = self.draw_rows(batch_size)
        examples = [(self.seq[a:a+n], start) for a, n, start, _ in rows.tolist()]
        if self.retokenize:
            examples = [recode_example(seq, start, *self.retokenize) for seq, start in examples]
        batch = collate_text(examples, device)
        return (*batch, names) if with_groups else batch


def read_record(root: Path, rec):
    with (root / "real_shards" / rec["tar"]).open("rb", buffering=0) as archive:
        archive.seek(rec["offset"])
        raw = archive.read(rec["size"])
    wav = decode_audio_bytes_16k(raw)
    if wav is None or abs(len(wav) / 16000 - rec.get("recording_duration", rec["duration"])) > .25:
        raise ValueError(f"Bad audio or label duration: {rec['tar']} {rec['member']}")
    if "span" in rec or "turn" in rec:
        a, b = rec["turn"] if "turn" in rec else rec["span"]
        # Duration metadata rounds to 0.1 ms. Check the boundary against the actual PCM.
        if not 0 <= a < b <= len(wav):
            raise ValueError(f"Out-of-range training span: {rec['member']}")
        return wav[a:b]
    return wav


def _unpack(args):
    root, items, seed, noise = args
    rng = np.random.default_rng(seed)
    waves, labels, languages = [], [], []
    for recs in items:
        if not recs:
            count = int(rng.uniform(.5, 7) * 16000)
            wave = np.zeros(count, np.float32)
            if rng.random() < .75:
                wave = rng.standard_normal(count, dtype=np.float32) * np.float32(10 ** rng.uniform(-4, -1))
            waves.append(wave)
            languages.append("silence")
            labels.append("")
            continue
        parts = [read_record(root, r) for r in recs]
        wave = parts[0]
        for part in parts[1:]:
            gap = np.zeros(int(16000 * rng.uniform(.1, .42)), np.float32)
            wave = np.concatenate((wave, gap, part))
        if noise and rng.random() < noise:
            gain = np.float32(np.sqrt(np.mean(wave**2)) * 10 ** (-rng.uniform(7, 25) / 20))
            wave = wave + gain * rng.standard_normal(len(wave), dtype=np.float32)
        lang = next(r["lang"] for r in recs if "span" not in r)
        sep = " " if lang == "en" else ""
        waves.append(wave)
        labels.append(sep.join(r["text"] for r in recs))
        languages.append(lang)
    return waves, labels, languages


def bucket(r):
    if r["is_csw"]:
        return "csw"
    if r["is_regional"] and r["lang"] == "cmn":
        return "regional_cmn"
    return r["lang"]


def csw_profile(text):
    units = tokenize_for_mer(text)
    letters = "".join("e" if re.search("[a-z]", w) else "-" for w in units)
    words = letters.count("e")
    dense = "ee" in letters and .07 * len(units) <= words < .35 * len(units)
    return len(units), words, dense


def stratify_sources(pools, weights, desired):
    """Keep the relative source weights within each language, even for mixed manifests."""
    groups, raw = defaultdict(list), {}
    mass = Counter()
    for source, prob in weights.items():
        counts = Counter()
        for r in pools[source]:
            k = bucket(r)
            groups[source, k].append(r)
            counts[k] += 1
        for k, n in counts.items():
            raw[source, k] = prob * n / len(pools[source])
            mass[k] += raw[source, k]
    if set(desired) != set(mass) or not all(v > 0 for v in desired.values()):
        raise ValueError(f"Specify a positive training share for each speech group: {sorted(mass)}")
    probs = [raw[s, k] * desired[k] / mass[k] for s, k in groups]
    return groups, probs


def load_phrases(path, pools):
    # Rejoin offsets only against this run's train split. A refreshed index may retire recordings.
    eligible = {r["member"]: r for pool in pools.values() for r in pool
                if r["source"] == "fsicoli/common_voice_22_0:en" and r["lang"] == "en"}
    phrases = []
    with path.open() as f:
        for row in map(json.loads, f):
            r = eligible.get(row["member"])
            if r is None:
                continue
            a, b = row["start"], row["end"]
            if row["text"] not in r["text"]:
                raise ValueError(f"Invalid training span for {row['member']}")
            phrases.append(dict(r, text=row["text"], span=(a, b)))
    if not phrases:
        raise ValueError("No matched phrases in this training split")
    return phrases


def splice(parts, dur, bank, rng, limit):
    if any(bucket(r) != "cmn" or re.search("[a-zA-Z]", r["text"]) for r in parts):
        return dur
    phrase = rng.choice(bank)
    a, b = phrase["span"]
    extended = dur + .42 + (b - a) / 16000
    if extended <= limit:
        pos = rng.randint(1, len(parts)-1) if len(parts) > 1 else rng.randrange(2)
        parts.insert(pos, phrase)
        return extended
    return dur


def switch_window(row, bounds):
    """Mark the region whose language matters without clipping its audio or shortening its text."""
    a, b = bounds["start"], bounds["end"]
    lo, hi = bounds["left"], bounds["right"]
    if (row["member"] != bounds["member"] or not row["is_csw"] or row.get("is_synth")
            or not 0 <= a < b <= bounds["samples"] or not 0 <= lo < hi <= len(row["text"])):
        raise ValueError("The bilingual window index does not match the speech corpus")
    text = row["text"][lo:hi]
    return dict(row, focus=(a, b), focus_mix=csw_profile(text))


class SwitchWindows:
    """Draw short real passages separately from long uninterrupted English runs."""

    def __init__(self, index, seed):
        self.pending = {r["row"]:r for r in map(json.loads, index.open())}
        self.rng = random.Random(seed)
        self.pools = [[], []]
        self.position = [0, 0]

    def collect(self, idx, row):
        meta = self.pending.pop(idx, None)
        if meta:
            window = switch_window(row, meta)
            text = row["text"][meta["left"]:meta["right"]]
            continuous = bool(re.search(r"[A-Za-z]{2,}[ ,，-]+[A-Za-z]{2,}", text))
            self.pools[int(continuous)].append(window)

    def ready(self):
        if self.pending or not all(self.pools):
            raise ValueError("Use a complete training index with both isolated words and English phrases")
        for pool in self.pools:
            self.rng.shuffle(pool)
        print("Bilingual passages (single, phrase)", *map(len, self.pools))

    def draw(self):
        k = self.rng.randrange(2)
        pool = self.pools[k]
        if self.position[k] == len(pool):
            self.rng.shuffle(pool)
            self.position[k] = 0
        i = self.position[k]
        self.position[k] += 1
        return pool[i]


class MixedSpeechSupplement:
    """Replace only Mandarin-English segments, preserving the clean sampler and its random state."""

    def __init__(self, manifest, rate, seed):
        self.rng = random.Random(seed)
        self.rate, self.pending = rate, defaultdict(list)
        self.pools = defaultdict(list)
        for row in map(json.loads, manifest.open()):
            if not row["is_synth"] or not row["is_csw"] or row["lang"] != "cmn":
                raise ValueError("Expected verified mixed Mandarin and English prompts")
            row["mix"] = csw_profile(row["text"])
            self.pools[int(row["duration"])].append(row)
        if not self.pools:
            raise ValueError("No mixed speech in the selected supplement")

    def replace(self, parts, limit):
        total = sum(p["duration"] for p in parts) + .42 * (len(parts)-1)
        for i, record in enumerate(parts):
            if not record["is_csw"] or record["lang"] != "cmn":
                continue
            # Never swap out the naturally occurring multi-word English runs.
            if record["mix"][2] or self.rng.random() >= self.rate:
                continue
            # Use similar duration so neither padding nor the amount of speech changes greatly.
            key = min(self.pools, key=lambda s: abs(s+.5-record["duration"]))
            if abs(key+.5-record["duration"]) > 1.5:
                continue
            if not self.pending[key]:
                self.pending[key] = self.pools[key].copy()
                self.rng.shuffle(self.pending[key])
            addition = self.pending[key][-1]["duration"] - record["duration"]
            if total + addition <= limit:
                parts[i] = dict(self.pending[key].pop(), anchor_text=record["text"])
                total += addition


class AlternateReadings:
    """Rotate recorded voices within an existing training sentence and language source."""

    def __init__(self, manifest, seed):
        self.pool = defaultdict(list)
        self.cursor = Counter()
        self.rng = random.Random(seed)
        for r in map(json.loads, manifest.open()):
            self.pool[r["source"], r["text"]].append(r)
        if not self.pool:
            raise ValueError("No alternate voices in the selected manifest")
        for choices in self.pool.values():
            self.rng.shuffle(choices)

    def replace(self, parts, limit):
        total = sum(r["duration"] for r in parts) + .42 * (len(parts)-1)
        for i, row in enumerate(parts):
            if "span" in row:
                continue
            key = row["source"], row["text"]
            choices = self.pool.get(key)
            if not choices:
                continue
            # Include the original among alternatives, without drawing a new sentence.
            slot = self.cursor[key]
            if slot == len(choices):
                self.rng.shuffle(choices)
                self.cursor[key] = 0
                continue
            self.cursor[key] = slot + 1
            other = choices[slot]
            delta = other["duration"] - row["duration"]
            if abs(delta) <= 1.75 and total + delta <= limit:
                parts[i] = dict(row, **other, alternate=True)
                total += delta


def vary_boundaries(wave, seconds, limit_seconds, rng):
    """Keep all speech samples and vary the amount of silence around them."""
    room = min(round(16000*seconds), round(16000*limit_seconds) - len(wave))
    if room <= 0:
        return wave
    placement = rng.randrange(4)
    if not placement:
        return wave
    extra = rng.randint(1, room)
    left = extra if placement == 1 else 0 if placement == 2 else rng.randint(0, extra)
    return np.pad(wave, (left, extra-left))


class SpeechStream:
    """Choose records centrally so variable worker latency cannot alter sampling shares."""

    def __init__(self, root, batch_size, *, seed=984, workers=10, silence=.05, concat=.14,
                 hotwords=.15, noise=0.0, limit_seconds=35.0, dense_csw=0.0, long_form=0.,
                 speech_shares=None, phrase_bank=None, splice_rate=0., supplement=None, supplement_rate=0.,
                 alternates=None, edge_jitter=0., switch_windows=None, window_rate=.75, unpack=_unpack,
                 eligible=None):
        self.root, self.rng = root, random.Random(seed)
        self.workers, self.batch_size = workers, batch_size
        self.silence, self.concat, self.noise, self.limit_seconds = silence, concat, noise, limit_seconds
        self.hotwords = hotwords
        self.long_form = long_form
        self.edge_jitter = edge_jitter
        self.edge_rng = random.Random(seed + 1643)
        self.pending, self.future = [], deque()
        self.unpack = unpack
        self.counts, self.sources = Counter(), Counter()
        self.mix = Counter()
        self.dense_csw = dense_csw
        self.mix_rng = random.Random(seed + 9211)
        self.splice_rng = random.Random(seed + 193)
        self.splice_rate = splice_rate
        self.alternates = AlternateReadings(alternates, seed+411) if alternates else None
        self.supplement = MixedSpeechSupplement(supplement, supplement_rate, seed+1981) if supplement else None
        if switch_windows and (edge_jitter or splice_rate or alternates or supplement or concat or long_form):
            raise ValueError("Training with a marked passage requires unmodified utterances")
        self.windows = SwitchWindows(switch_windows, seed+71) if switch_windows else None
        self.window_rate = window_rate
        self.dense = defaultdict(list)
        self.bank = []
        report = json.loads((root / "speech.json").read_text())
        self.groups, self.probs = zip(*report["weights"].items())
        self.pools = defaultdict(list)
        self.cursor = Counter()
        for idx, line in enumerate((root / "train.jsonl").open()):
            r = json.loads(line)
            if eligible is not None and (r["source"], r["id"]) not in eligible:
                continue
            self.pools[r["group"]].append(r)
            if r["is_csw"]:
                r["mix"] = csw_profile(r["text"])
            if self.windows:
                self.windows.collect(idx, r)
            if self.rng.random() < .03:
                self.bank.extend(extract_hotwords_from_text(r["text"], max_words=2))
        if self.windows:
            self.windows.ready()
        if speech_shares:
            self.pools, self.probs = stratify_sources(self.pools, report["weights"], speech_shares)
            self.groups = list(self.pools)
        self.phrases = load_phrases(phrase_bank, self.pools) if phrase_bank else []
        for key, items in self.pools.items():
            dense = [r for r in items if r["is_csw"] and r["mix"][2]]
            if dense:
                self.dense[key] = dense
            self.rng.shuffle(items)
        for items in self.dense.values():
            self.mix_rng.shuffle(items)
        print("Indexed train", sum(map(len, self.pools.values())), "sources", report["counts"],
              "target shares", speech_shares or report["shares"], "matched phrases", len(self.phrases), flush=True)
        # Workers receive just the offsets they will read. They never touch CUDA.
        self.pool = mp.get_context("fork").Pool(workers)
        self.refill()

    def draw(self, key):
        pool = self.pools[key]
        i = self.cursor[key]
        if i == len(pool):
            self.rng.shuffle(pool)
            i = 0
        self.cursor[key] = i + 1
        # Draw from the same source so changing code-switch density does not change language shares.
        if self.dense_csw and key in self.dense and self.mix_rng.random() < self.dense_csw:
            dense = self.dense[key]
            j = self.cursor[key, "dense"]
            if j == len(dense):
                self.mix_rng.shuffle(dense)
                j = 0
            self.cursor[key, "dense"] = j + 1
            item = dense[j]
        else:
            item = pool[i]
        if self.windows and item["is_csw"] and item["lang"] == "cmn" and self.windows.rng.random() < self.window_rate:
            return self.windows.draw()
        return item

    def next_items(self):
        if not self.pending:
            rows = []
            for key in self.rng.choices(self.groups, self.probs, k=self.batch_size * 12):
                first = self.draw(key)
                parts = [first]
                dur = first["duration"]
                # Short English clips rarely supply examples at the far end of the positional range.
                long = self.long_form and self.rng.random() < self.long_form
                if long or self.rng.random() < self.concat:
                    for _ in range(12 if long else self.rng.randint(1, 3)):
                        extra = self.draw(key)
                        if dur + .42 + extra["duration"] > self.limit_seconds:
                            if long and dur < .84 * self.limit_seconds:
                                continue
                            break
                        parts.append(extra)
                        dur += .42 + extra["duration"]
                rows.append((dur, parts))
            rows.sort(key=lambda pair: pair[0])
            # Split long groups before padding rather than cutting a waveform with a full reference.
            while rows:
                n = min(len(rows), self.batch_size, max(2, int(self.batch_size * 10 / rows[-1][0])))
                self.pending.append([parts for _, parts in rows[-n:]])
                del rows[-n:]
            self.rng.shuffle(self.pending)
        records = [[] if self.rng.random() < self.silence else parts for parts in self.pending.pop()]
        # Draw and bucket the clean batch first. Paired runs see the same anchors in the same order.
        if self.splice_rate:
            for parts in records:
                if parts and self.splice_rng.random() < self.splice_rate:
                    dur = sum(r["duration"] for r in parts) + .42 * (len(parts) - 1)
                    splice(parts, dur, self.phrases, self.splice_rng, self.limit_seconds)
        if self.alternates:
            for parts in records:
                self.alternates.replace(parts, self.limit_seconds)
        if self.supplement:
            for parts in records:
                self.supplement.replace(parts, self.limit_seconds)
        return records

    def refill(self):
        while len(self.future) < self.workers * 2:
            items = self.next_items()
            call = (self.root, items, self.rng.randrange(2**32), self.noise)
            self.future.append((items, self.pool.apply_async(self.unpack, (call,))))

    def batch(self):
        records, task = self.future.popleft()
        self.current_records = records
        waves, targets, languages = task.get(timeout=90)
        self.refill()
        if self.edge_jitter:
            for i, recs in enumerate(records):
                if recs:
                    # Keep the batch order and the original gaps between words identical across runs.
                    w = waves[i]
                    waves[i] = vary_boundaries(w, self.edge_jitter, self.limit_seconds, self.edge_rng)
                    self.mix["padded"] += int(len(waves[i]) > len(w))
        self.mix.update(utterances=len(waves), over_22s=sum(len(w) >= 22*16000 for w in waves))
        contexts = []
        for recs, text in zip(records, targets, strict=True):
            for r in recs:
                if "span" in r:
                    self.mix["spliced"] += 1
                    self.mix["phrase_words"] += len(r["text"].split())
                    continue
                self.counts[bucket(r)] += 1
                self.sources[r["source"]] += 1
                if "focus" in r:
                    n, en, _ = r["focus_mix"]
                    self.mix.update(windows=1, focus_units=n, focus_english=en)
                if r.get("alternate"):
                    self.mix["alternate"] += 1
                if "anchor_text" in r:
                    self.mix["synth_"+r["construction"]] += 1
                if r["is_csw"]:
                    n, en, dense = r["mix"]
                    self.mix.update(units=n, english=en, dense=int(dense))
            if not recs:
                self.counts["silence"] += 1
            terms = []
            if self.rng.random() < self.hotwords:
                terms = self.rng.sample(self.bank, min(len(self.bank), self.rng.randint(1, 6)))
                if self.rng.random() < .65:
                    if any("span" in r for r in recs):
                        text = "".join(r["text"] for r in recs if "span" not in r)
                    hints = extract_hotwords_from_text(text, 2)
                    if self.supplement and any("anchor_text" in r for r in recs):
                        # Keep the shuffle length (and all future corpus draws) paired with the
                        # no-supplement run, without leaking an absent anchor word into the prompt.
                        anchor = "".join(r.get("anchor_text", r["text"]) for r in recs if "span" not in r)
                        n = len(extract_hotwords_from_text(anchor, 2))
                        hints = (hints + [""]*n)[:n]
                    terms.extend(hints)
                self.rng.shuffle(terms)
            contexts.append(", ".join(t for t in terms if t))
        return waves, targets, languages, contexts

    def close(self):
        # Prefetch is bounded. Let workers finish sending PCM before joining the reader.
        # Terminating mid-packet can leave the result thread blocked in recv_bytes.
        self.pool.close()
        self.pool.join()

    def mix_stats(self):
        return dict(self.mix, english_pct=round(100 * self.mix["english"] / max(1, self.mix["units"]), 2),
                    clips=self.counts["csw"])
