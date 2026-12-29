#!/usr/bin/env python3
"""Build a read-only pronunciation table for optional caller-supplied names.

Usage: PYTHONPATH=src python scripts/export_context_words.py --lexicon FILE --cmudict FILE \
   --cmu-license FILE --out DIR
"""
import argparse
from importlib.metadata import distribution
from pathlib import Path
from struct import pack

from songyan_omni.context_words import lexicon
from songyan_omni.sound_ctc import dictionary


def export(args):
    from opencc import OpenCC

    cc = OpenCC("t2s")
    syllables = lexicon(args.lexicon)
    han = bytearray()
    for number in range(0x3400, 0xa000):
        word = cc.convert(chr(number))
        if len(word) != 1 or not 0x3400 <= ord(word) < 0xa000:
            word = chr(number)
        reading = syllables.get(word, "").encode("ascii")
        if len(reading) > 6:
            raise ValueError(f"Reading for {word} exceeds six letters")
        han += pack("<H6s", ord(word), reading)

    data, offsets = bytearray(), []
    for name, phones in sorted(dictionary(args.cmudict).items()):
        if not name.isascii() or not name.replace("'", "").isalpha():
            continue
        offsets.append(len(data))
        data += bytes([len(name)]) + name.encode("ascii") + bytes(phones)
    offsets.append(len(data))
    index = pack(f"<{len(offsets)}I", *offsets)
    size = 128 + len(han) + len(index) + len(data)
    version = distribution("OpenCC")
    rights = args.cmu_license.read_text()
    notices = [f"Pronunciations adapted from CMUdict (https://github.com/cmusphinx/cmudict).\n{rights}",
               f"Single-character mappings adapted from OpenCC {version.version} (https://github.com/BYVoid/OpenCC)."]
    for name in ("AUTHORS", "LICENSE"):
        info = next(p for p in version.files if p.name == name and "licenses" in p.parts)
        notices.append(version.locate_file(info).read_text())
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out/"pronunciations.NOTICE").write_text("\n\n".join(notices), encoding="utf8")
    with (args.out/"pronunciations.syph").open("wb") as f:
        f.write(pack("<4sIII112x", b"SYPH", 1, size, len(offsets)-1))
        f.write(han)
        f.write(index)
        f.write(data)
    print(len(offsets)-1, "English readings,", size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("lexicon", "cmudict", "cmu-license", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    export(parser.parse_args())
