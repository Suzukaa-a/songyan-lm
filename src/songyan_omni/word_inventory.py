"""English word counts from speech training transcripts only."""
from collections import Counter
import json
from math import log1p
import re
import struct


WORD = re.compile("[a-z']+")


def dictionary(root):
    words = Counter()
    with (root/"train.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if r.get("val_bucket"):
                raise ValueError("Word counts require training labels")
            for word in WORD.findall(r["text"].lower()):
                key = word.strip("'")
                if key:
                    words[key] += 1
    return words


def write_words(writer, root):
    counts = dictionary(root)
    offsets, data = [0], bytearray()
    for word, n in sorted(counts.items()):
        if n < 2:
            continue
        data.append(round(255*min(1., log1p(n)/6.)))
        data.extend(word.encode("ascii"))
        offsets.append(len(data))
    if not data:
        raise ValueError("No recurring English words in the speech training split")
    writer.raw(struct.pack("<IIff", len(offsets)-1, len(data), 0., 3.))
    writer.raw(struct.pack(f"<{len(offsets)}I", *offsets))
    writer.raw(data)
    print("Spelling counts", len(offsets)-1, "bytes", len(data)+4*len(offsets), flush=True)

