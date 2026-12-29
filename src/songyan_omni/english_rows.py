"""Limit an English speech reader to rows with exact keyboard spellings."""

from collections import Counter
import json
from pathlib import Path

from .tokenizer import BYTE_OFFSET, EOS_ID, PHONETIC_START, RESERVED_START, RESERVED_COUNT


def frequencies(search, revision):
    """Count acoustic token usage, never use recognition results as training labels."""
    count = Counter()
    utterances = 0
    for f in sorted(Path(search).glob("batch_*.json")):
        data = json.loads(f.read_text())
        if data["revision"] != revision:
            raise ValueError("The English training search uses a different vocabulary")
        for _, _, _, _, beams in data["rows"]:
            count.update(beams[0][data["prompt"]:])
            utterances += 1
    if not utterances:
        raise ValueError("No English training batches found")
    return count, utterances


def assign_rows(tok, pieces, counts, extra=0, *, eos=3):
    """Map each selected symbol to one unique row, keeping the typing splits fixed."""
    if not 0 <= extra <= RESERVED_COUNT:
        raise ValueError("The additional speech pieces must fit in the keyboard's spare rows")
    # Duplicate fallback bytes are not independent output classes. Favor a
    # real keyboard token over a byte row, and a frequent acoustic spelling
    # over an unused escape carrying exactly the same bytes.
    known = {tok.id_to_bytes[i]:i for i in range(BYTE_OFFSET, PHONETIC_START)
             if tok.id_to_bytes[i] and not tok.id_to_bytes[i].startswith(b"<unused_")}
    source = {}
    for i, raw in enumerate(pieces):
        if not raw or i==eos:
            continue
        if raw not in source or (counts[i],i) > (counts[source[raw]],source[raw]):
            source[raw] = i
    rows = {i:known[raw] for raw,i in source.items() if raw in known}
    rows[eos] = EOS_ID
    missing = [(i,raw) for raw,i in source.items()
               if raw not in known and raw.isascii() and raw.decode().isprintable() and counts[i]>0]
    additions = []
    for j,(i,raw) in enumerate(sorted(missing,key=lambda pair:(-counts[pair[0]],pair[0]))[:extra]):
        target = RESERVED_START+j
        if tok.id_to_bytes[target]!=f"<reserved_{j}>".encode():
            raise ValueError("The keyboard has already assigned a reserved speech row")
        rows[i] = target
        additions.append(raw)
    return rows,additions


def retain_english(raw, frequency):
    """Keep every ASCII spelling, the byte fallback and observed accented units."""
    return raw.isascii() or len(raw) <= 1 or frequency > 0


def keyboard_paths(tok, pieces, counts, prompt):
    """Compile each speech emission to keyboard IDs, including a start-of-window spelling."""
    kept = [i for i, raw in enumerate(pieces) if retain_english(raw, counts[i]) or i in prompt]
    remap = {old: i for i, old in enumerate(kept)}
    if remap.get(3) != 3:
        raise ValueError("The acoustic stop symbol must remain in row three")

    def encode(raw):
        # A split can land inside a multibyte character. Preserve that fragment
        # until all pieces of the word have arrived at the keyboard.
        body = raw.rstrip(b" ")
        try:
            path = tok.encode_bytes(body)
        except UnicodeDecodeError:
            path = [BYTE_OFFSET + b for b in body]
        path.extend([BYTE_OFFSET + 32] * (len(raw) - len(body)))
        if (any(not BYTE_OFFSET <= i < PHONETIC_START for i in path)
                or b"".join(tok.id_to_bytes[i] for i in path) != raw):
            raise ValueError("English emission has no lossless path through the keyboard")
        return path

    # A leading boundary belongs between words. Only the opening piece
    # loses that boundary. Subsequent pieces retain whole-word keyboard IDs.
    paths = []
    for i in kept:
        raw = pieces[i]
        paths.extend((encode(raw), encode(raw.lstrip(b" "))))
    return kept, [remap[i] for i in prompt], paths
