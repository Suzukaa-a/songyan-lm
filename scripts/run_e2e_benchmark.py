#!/usr/bin/env python3
"""Replay eval/typo_benchmark_v1.json through real librime + the songyan_lm plugin.

Builds the end-to-end harness (rime-plugin/tests/e2e), stages the songyan-pinyin scheme
workspace, replays the benchmark in none/full/holes touch modes, and prints accuracy and latency
tables. With --baseline, a second harness is built from that git ref (in a temporary worktree)
and both are replayed for a before/after comparison (baseline first).

Usage:
  python3 scripts/run_e2e_benchmark.py \\
      --librime-prefix PATH --model M.sylm --grammar G.sygr --scheme-zip songyan-pinyin.zip \\
      [--baseline GIT_REF] [--out DIR] [--modes none,full,holes]

--librime-prefix is the same value as -DSONGYAN_LM_LIBRIME_PREFIX (see README). Work files go to
--out (default .scratch/e2e_benchmark, gitignored). Latency numbers are only meaningful for
Release builds, which this script always uses.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e2e_stage  # noqa: E402
import e2e_summarize  # noqa: E402


def run(cmd, **kw):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, check=True, **kw)


def build_harness(source_root: Path, build_dir: Path, prefix: Path) -> Path:
    run([
        "cmake", "-S", ROOT / "rime-plugin/tests/e2e", "-B", build_dir,
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DSONGYAN_LM_SOURCE_ROOT={source_root}",
        f"-DSONGYAN_LM_LIBRIME_PREFIX={prefix}",
    ])
    run(["cmake", "--build", build_dir, "-j"])
    return build_dir / "songyan_lm_e2e"


def replay(harness: Path, stage: Path, label: str, mode: str) -> Path:
    out = stage / f"{label}_{mode}.jsonl"
    # Fresh user dir per run so deployed data never leaks between harness builds.
    user = stage / f"user_{label}"
    run([
        harness, "--shared", stage / "shared", "--user", user,
        "--cases", stage / f"cases_{mode}.tsv", "--out", out,
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--librime-prefix", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--grammar", type=Path, required=True)
    ap.add_argument("--scheme-zip", type=Path, required=True)
    ap.add_argument("--baseline", help="git ref to compare against")
    ap.add_argument("--out", type=Path, default=ROOT / ".scratch/e2e_benchmark")
    ap.add_argument("--modes", default=",".join(e2e_stage.MODES))
    a = ap.parse_args()
    modes = a.modes.split(",")
    for p in (a.model, a.grammar, a.scheme_zip):
        if not p.is_file():
            sys.exit(f"not a file: {p}")

    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    e2e_stage.stage_workspace(out, a.model.resolve(), a.grammar.resolve(), a.scheme_zip)
    e2e_stage.write_cases(out)

    labels = []
    worktree = out / "baseline_tree"
    try:
        if a.baseline:
            run(["git", "-C", ROOT, "worktree", "add", "--detach", worktree, a.baseline])
            harness = build_harness(worktree, out / "build_baseline", a.librime_prefix.resolve())
            labels.append(("baseline", harness))
        harness = build_harness(ROOT, out / "build_current", a.librime_prefix.resolve())
        labels.append(("current", harness))

        for mode in modes:
            files = [replay(h, out, f"{label}", mode) for label, h in labels]
            print(f"\n=== touch mode: {mode} ({' vs '.join(l for l, _ in labels)}) ===")
            e2e_summarize.main([str(f) for f in files])
    finally:
        if worktree.exists():
            run(["git", "-C", ROOT, "worktree", "remove", worktree])


if __name__ == "__main__":
    main()
