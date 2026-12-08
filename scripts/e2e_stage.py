#!/usr/bin/env python3
"""Stage a Rime workspace and benchmark case files for the end-to-end harness.

Extracts the songyan-pinyin scheme release into <out>/shared, writes per-schema custom.yaml
patches that enable the songyan_lm plugin with the given model/grammar, and generates
<out>/cases_{none,full,holes}.tsv from eval/typo_benchmark_v1.json:
  none   keys only (no touch data)
  full   a synthetic touch trace for every key
  holes  like full, with one random non-typo key missing its sample

Usage:
  python3 scripts/e2e_stage.py --out DIR --model M.sylm --grammar G.sygr --scheme-zip Z.zip

Normally invoked through scripts/run_e2e_benchmark.py.
"""
import argparse
import json
import random
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCHEMAS = {"full_pinyin": "songyan_pinyin", "flypy": "songyan_flypy"}
MODES = ("none", "full", "holes")
KEY_ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm")
ROW_OFFSET = (0.0, 0.35, 0.85)
# Seeded so every run (and every baseline/current pair) replays identical touch traces.
SEED = 7


def stage_workspace(out: Path, model: Path, grammar: Path, scheme_zip: Path) -> Path:
    shared = out / "shared"
    shared.mkdir(parents=True, exist_ok=True)
    if not (shared / "songyan_pinyin.schema.yaml").exists():
        with zipfile.ZipFile(scheme_zip) as z:
            z.extractall(shared)
    (shared / "default.custom.yaml").write_text(
        "patch:\n  schema_list:\n" + "".join(f"    - schema: {s}\n" for s in SCHEMAS.values())
    )
    for schema in SCHEMAS.values():
        (shared / f"{schema}.custom.yaml").write_text(
            f"""patch:
  engine/processors/@before 0: songyan_lm_predictor
  engine/translators/@before 0: songyan_lm_predict_translator
  engine/filters/@after last: songyan_lm_filter
  songyan_lm/model: "{model}"
  songyan_lm/tier3: true
  songyan_lm/tier3_on_demand: false
  songyan_grammar/model: "{grammar}"
  translator/max_homophones: 8
  translator/max_sentences: 5
  translator/enable_user_dict: false
"""
        )
    return shared


def touch_trace(rng, keys, clean_keys, typo_pos, positions, drop_one):
    """Gaussian jitter around key centres; the substituted key drifts toward its intended key."""
    samples = []
    for i, ch in enumerate(keys):
        dx, dy = rng.gauss(0, 0.15), rng.gauss(0, 0.12)
        if i == typo_pos:
            want = clean_keys[i]
            if want in positions and ch in positions:
                dy += 0.55 * (positions[want][0] - positions[ch][0])
                dx += 0.55 * (positions[want][1] - positions[ch][1])
        dx = max(-0.75, min(0.75, dx))
        dy = max(-0.75, min(0.75, dy))
        samples.append(f"{round(dx * 100)}:{round(dy * 100)}")
    if drop_one and len(keys) > 2:
        choices = [i for i in range(len(keys)) if i != typo_pos]
        samples[rng.choice(choices)] = "-"
    return ",".join(samples)


def write_cases(out: Path) -> None:
    bench = json.loads((ROOT / "eval" / "typo_benchmark_v1.json").read_text())
    positions = {
        ch: (r, c + ROW_OFFSET[r]) for r, row in enumerate(KEY_ROWS) for c, ch in enumerate(row)
    }
    for mode in MODES:
        rng = random.Random(SEED)
        lines = []
        for layout, splits in bench["splits"].items():
            for category, items in splits.items():
                for item in items:
                    keys = item.get("noisy_keys") or item["clean_keys"]
                    edit = item.get("edit") or {}
                    typo_pos = edit.get("key_pos") if edit.get("op") == "sub" else None
                    touch = ""
                    if mode != "none":
                        touch = touch_trace(
                            rng, keys, item["clean_keys"], typo_pos, positions, mode == "holes"
                        )
                    lines.append(
                        "\t".join([SCHEMAS[layout], item["id"], category, keys, item["text"], touch])
                    )
        (out / f"cases_{mode}.tsv").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--grammar", type=Path, required=True)
    ap.add_argument("--scheme-zip", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    stage_workspace(a.out, a.model.resolve(), a.grammar.resolve(), a.scheme_zip)
    write_cases(a.out)
    print(f"staged {a.out}")


if __name__ == "__main__":
    main()
