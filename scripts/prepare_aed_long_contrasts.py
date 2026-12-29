#!/usr/bin/env python3
"""Find token confusions where a second recognizer agrees with the human transcript.

Usage: python scripts/prepare_aed_long_contrasts.py --data features --teachers teacher.json \
    --student train-beams.jsonl --out contrasts.json

The student input contains public training row IDs and tokenized beams without EOS.
The output indexes the original labels. A teacher can confirm, never replace, them.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import json
from pathlib import Path

import numpy as np

from songyan_omni.aed_transfer import END


def confirmed(reference, teacher):
    """Require a matching neighbor as well as the matched token to avoid spurious word pieces."""
    if not teacher:
        return set()
    accepted = set()
    for a, b, size in SequenceMatcher(None, reference, teacher["ids"], autojunk=False).get_matching_blocks():
        if size >= 2:
            accepted.update(a + t for t in range(size) if teacher["keep"][b + t])
    return accepted


def confusions(reference, hypotheses, teachers):
    """Repair at the first diverging token of each local edit, using the correct prefix."""
    supported = {name: confirmed(reference, v) for name, v in teachers.items()}
    seen = set()
    rows = []
    for rank, hyp in enumerate(hypotheses):
        seq = hyp + [END]
        for tag, a, _, b, _ in SequenceMatcher(None, reference, seq, autojunk=False).get_opcodes():
            if tag == "equal" or a in seen or a == len(reference) or b == len(seq):
                continue
            if reference[a] <= END or seq[b] < END or reference[a] == seq[b]:
                continue
            # Margin training is only useful at an observed disagreement.
            votes = int(a in supported["long"]) + 2 * int(a in supported.get("english", ()))
            rows.append([a, seq[b], votes, rank])
            seen.add(a)
    return rows


def prepare(directory, teacher_path, student_path, output):
    teachers = json.loads(teacher_path.read_text(encoding="utf-8"))
    students = {}
    with student_path.open(encoding="utf-8") as f:
        for record in map(json.loads, f):
            if record["id"] in students:
                raise ValueError("A training recording has two sets of student candidates")
            students[record["id"]] = record
    targets = {}
    stats = defaultdict(Counter)
    for piece in sorted(directory.glob("*.npz")):
        with np.load(piece) as batch:
            for key, y in zip(batch["ids"].tolist(), batch["tokens"], strict=True):
                if key in targets or key not in teachers or key not in students:
                    raise ValueError(f"Missing or repeated ID in {piece.name}")
                record = students[key]
                ref = y[y != -100].tolist()
                counts = stats[piece.name.partition("_")[0]]
                counts["sources"] += 1
                # The bilingual route is kept bit-identical at export. It cannot use the learned update.
                if record["margin"] > 0:
                    targets[key] = []
                    counts["bilingual"] += 1
                    continue
                rows = confusions(ref, record["ids"], teachers[key])
                targets[key] = rows
                counts["top1"] += sum(rank == 0 for _, _, _, rank in rows)
                counts["confirmed"] += sum(rank == 0 and vote > 0 for _, _, vote, rank in rows)
                counts["english_only"] += sum(rank == 0 and vote == 2 for _, _, vote, rank in rows)
                counts["other_beams"] += sum(rank != 0 and vote > 0 for _, _, vote, rank in rows)
                counts["clips"] += int(any(vote > 0 for _, _, vote, _ in rows))
    if not targets or set(targets) != set(students):
        raise ValueError("Student hypotheses must cover exactly the training sources")
    for name, counts in stats.items():
        print(name, dict(counts))
    with output.open("x", encoding="utf-8") as f:
        json.dump(targets, f, separators=(",", ":"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for field in ("data", "teachers", "student", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.data, args.teachers, args.student, args.out)
