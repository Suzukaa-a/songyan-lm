"""Supervise full Pinyin and Xiaohe directly from the current speech batch."""

from collections import Counter
import random
import re

from .eval_isolator import normalize_for_isolation
from .tokenizer import EOS_ID
from .unified_batches import LAYOUT_TOKEN, collate_text, keyboard_prompt


class PairedKeys:
    def __init__(self, phones, flypy, neighbors, seed):
        self.phones, self.neighbors = phones, neighbors
        self.rng = random.Random(seed)
        self.fly = {s: flypy(s) for s in phones.tok.pinyin_to_id}
        self.counts = Counter()
        codes = {"full_pinyin": set(self.fly), "flypy": set(self.fly.values())}
        self.confusions = {}
        for layout, alphabet in codes.items():
            for code in alphabet:
                self.confusions[layout, code] = [
                    s for i, ch in enumerate(code) for n, _ in neighbors[ch]
                    if (s := code[:i]+n+code[i+1:]) in alphabet
                ]

    def edit(self, units, layout):
        rng = self.rng
        clean = "".join(units)
        op = rng.choices(("clean", "valid", "neighbor", "drop", "insert", "swap", "double"),
                         (.22, .18, .13, .12, .10, .10, .15))[0]
        if op == "clean":
            return clean, op
        if op == "valid":
            positions = [i for i, u in enumerate(units) if self.confusions[layout, u]]
            if positions:
                i = rng.choice(positions)
                changed = rng.choice(self.confusions[layout, units[i]])
                return "".join((*units[:i], changed, *units[i+1:])), op
            op = "neighbor"
        if op == "swap":
            positions = [i for i in range(len(clean)-1) if clean[i] != clean[i+1]]
            if positions:
                i = rng.choice(positions)
                return clean[:i]+clean[i:i+2][::-1]+clean[i+2:], op
            op = "neighbor"
        keys = list(clean)
        if op == "drop":
            keys.pop(rng.randrange(len(keys)))
        elif op == "insert":
            i = rng.randrange(len(keys)+1)
            keys.insert(i, rng.choice(self.neighbors[keys[min(i, len(keys)-1)]])[0])
        else:
            for i in rng.sample(range(len(keys)), 2 if op == "double" else 1):
                keys[i] = rng.choice(self.neighbors[keys[i]])[0]
        return "".join(keys), op

    def examples(self, recordings):
        rows, layouts = [], []
        tok = self.phones.tok
        for group in recordings:
            for r in group:
                if "span" in r or r["lang"] != "cmn" or r["is_csw"] or r["is_synth"]:
                    continue
                if r.get("text_review", "keep") not in ("keep", "format"):
                    continue
                # Keeping the complete normalized sentence preserves its isolation from held-out text.
                text = normalize_for_isolation(r["text"])
                if not re.fullmatch(r"[\u3400-\u9fff]{5,28}", text):
                    continue
                sounds = self.phones.syllabify(text, "cmn")
                if None in sounds:
                    continue
                layout = self.rng.choice(tuple(LAYOUT_TOKEN))
                units = sounds if layout == "full_pinyin" else tuple(self.fly[s] for s in sounds)
                keys, op = self.edit(units, layout)
                if len(keys) > 128:
                    continue
                self.counts[layout+"_"+op] += 1
                prefix = keyboard_prompt(tok, layout, keys)
                rows.append((prefix+tok.encode(text)+[EOS_ID], len(prefix)))
                layouts.append(layout)
        return rows, layouts

    def batch(self, recordings, device):
        rows, layouts = self.examples(recordings)
        if rows:
            return (*collate_text(rows, device), layouts)
        return None
