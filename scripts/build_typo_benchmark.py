"""Build a deterministic, leak-free Chinese IME typo-correction benchmark (v1).

Covers BOTH Full Pinyin (`songyan_pinyin`) and Xiaohe Double Pinyin (`songyan_flypy`)
on held-out sentences from `v3_realistic_dev.jsonl` (which is strictly blocklisted from
SongyanLM v9 training) plus 50 high-frequency short phrases.

Splits per layout:
  - clean_guard (200): 150 held-out sentences + 50 short phrases (anti-hijack bar)
  - neighbor_invalid (80): 1-key QWERTY neighbor substitution breaking syllable validity
  - neighbor_valid (80): 1-key QWERTY neighbor substitution colliding with another valid syllable
  - transposition (80): adjacent 2-key swap (intra-syllable or cross-boundary)
  - omission (80): single dropped key
  - insertion (60): double-tap or adjacent-key graze insertion
  - double_typo (50): two independent single-key errors in a longer clause
  - handcrafted (15, full_pinyin only): curated realistic typos from v3_realistic_dev.jsonl

Usage:
  python3 scripts/build_typo_benchmark.py
"""

from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "eval" / "typo_benchmark_v1.json"
V3_DEV_PATH = Path(
    "/Users/leo/Documents/myself/songyan-pinyin/.local/eval-data/v3_realistic/v3_realistic_dev.jsonl"
)

# Standard staggered mobile QWERTY key centers (row, col)
QWERTY_POS: dict[str, tuple[float, float]] = {}
for _r, (_row, _offset) in enumerate([
    ("qwertyuiop", 0.0),
    ("asdfghjkl", 0.35),
    ("zxcvbnm", 0.85),
]):
    for _c, _ch in enumerate(_row):
        QWERTY_POS[_ch] = (float(_r), float(_c) + _offset)


def build_qwerty_neighbors(max_dist: float = 1.25) -> dict[str, list[tuple[str, float]]]:
    """Return sorted (neighbor_key, euclidean_dist) for each lowercase ASCII letter."""
    nbrs: dict[str, list[tuple[str, float]]] = {}
    for a, (ra, ca) in QWERTY_POS.items():
        lst: list[tuple[str, float]] = []
        for b, (rb, cb) in QWERTY_POS.items():
            if a == b:
                continue
            d = math.hypot(ra - rb, ca - cb)
            if d <= max_dist:
                lst.append((b, round(d, 3)))
        lst.sort(key=lambda x: (x[1], x[0]))
        nbrs[a] = lst
    return nbrs


QWERTY_NEIGHBORS = build_qwerty_neighbors(1.25)

# Exact Xiaohe Double Pinyin (songyan_flypy) algebra from songyan-pinyin/schema/songyan_algebra.yaml
_FLYPY_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^([aoe])(ng)?$"), r"\1\1\2"),
    (re.compile(r"iu$"), "Q"),
    (re.compile(r"(.)ei$"), r"\1W"),
    (re.compile(r"uan$"), "R"),
    (re.compile(r"[uv]e$"), "T"),
    (re.compile(r"un$"), "Y"),
    (re.compile(r"^sh"), "U"),
    (re.compile(r"^ch"), "I"),
    (re.compile(r"^zh"), "V"),
    (re.compile(r"uo$"), "O"),
    (re.compile(r"ie$"), "P"),
    (re.compile(r"i?ong$"), "S"),
    (re.compile(r"ing$|uai$"), "K"),
    (re.compile(r"(.)ai$"), r"\1D"),
    (re.compile(r"(.)en$"), r"\1F"),
    (re.compile(r"(.)eng$"), r"\1G"),
    (re.compile(r"[iu]ang$"), "L"),
    (re.compile(r"(.)ang$"), r"\1H"),
    (re.compile(r"ian$"), "M"),
    (re.compile(r"(.)an$"), r"\1J"),
    (re.compile(r"(.)ou$"), r"\1Z"),
    (re.compile(r"[iu]a$"), "X"),
    (re.compile(r"iao$"), "N"),
    (re.compile(r"(.)ao$"), r"\1C"),
    (re.compile(r"ui$"), "V"),
    (re.compile(r"in$"), "B"),
]


def syllable_to_flypy(syl: str) -> str:
    s = syl.lower().replace("ü", "v")
    for pat, repl in _FLYPY_RULES:
        s = pat.sub(repl, s)
    return s.lower()


# Import canonical 413 Mandarin syllables from songyan_lm.tokenizer
import sys

sys.path.insert(0, str(ROOT / "src"))
from songyan_lm.tokenizer import MANDARIN_SYLLABLES_413  # noqa: E402

VALID_FULL_SYLS: set[str] = set(MANDARIN_SYLLABLES_413) | {"nv", "lv", "nve", "lve"}
VALID_FLYPY_CODES: set[str] = {syllable_to_flypy(s) for s in VALID_FULL_SYLS}

# 50 high-frequency 2-4 char daily & tech phrases (including known edge cases like "是的", "回滚")
SHORT_PHRASES: list[tuple[str, list[str]]] = [
    ("是的", ["shi", "de"]),
    ("好的", ["hao", "de"]),
    ("你好", ["ni", "hao"]),
    ("谢谢", ["xie", "xie"]),
    ("没问题", ["mei", "wen", "ti"]),
    ("不好意思", ["bu", "hao", "yi", "si"]),
    ("等一下", ["deng", "yi", "xia"]),
    ("马上到", ["ma", "shang", "dao"]),
    ("明天见", ["ming", "tian", "jian"]),
    ("吃午饭", ["chi", "wu", "fan"]),
    ("发微信", ["fa", "wei", "xin"]),
    ("回滚", ["hui", "gun"]),
    ("迟滞", ["chi", "zhi"]),
    ("内存泄漏", ["nei", "cun", "xie", "lou"]),
    ("情绪价值", ["qing", "xu", "jia", "zhi"]),
    ("充电器", ["chong", "dian", "qi"]),
    ("验证码", ["yan", "zheng", "ma"]),
    ("数据库", ["shu", "ju", "ku"]),
    ("接口文档", ["jie", "kou", "wen", "dang"]),
    ("代码审查", ["dai", "ma", "shen", "cha"]),
    ("单元测试", ["dan", "yuan", "ce", "shi"]),
    ("输入法", ["shu", "ru", "fa"]),
    ("朋友圈", ["peng", "you", "quan"]),
    ("外卖员", ["wai", "mai", "yuan"]),
    ("地铁站", ["di", "tie", "zhan"]),
    ("咖啡厅", ["ka", "fei", "ting"]),
    ("身份证", ["shen", "fen", "zheng"]),
    ("报销单", ["bao", "xiao", "dan"]),
    ("会议室", ["hui", "yi", "shi"]),
    ("加班费", ["jia", "ban", "fei"]),
    ("双十一", ["shuang", "shi", "yi"]),
    ("性价比", ["xing", "jia", "bi"]),
    ("差不多", ["cha", "bu", "duo"]),
    ("来不及", ["lai", "bu", "ji"]),
    ("不知道", ["bu", "zhi", "dao"]),
    ("怎么了", ["zen", "me", "le"]),
    ("为什么", ["wei", "shen", "me"]),
    ("没关系", ["mei", "guan", "xi"]),
    ("太好了", ["tai", "hao", "le"]),
    ("真不错", ["zhen", "bu", "cuo"]),
    ("帮个忙", ["bang", "ge", "mang"]),
    ("看一下", ["kan", "yi", "xia"]),
    ("发给我", ["fa", "gei", "wo"]),
    ("顺便买", ["shun", "bian", "mai"]),
    ("晚安", ["wan", "an"]),
    ("早点睡", ["zao", "dian", "shui"]),
    ("空调", ["kong", "tiao"]),
    ("快递柜", ["kuai", "di", "gui"]),
    ("在的", ["zai", "de"]),
    ("行的", ["xing", "de"]),
]


def load_base_sentences() -> list[dict]:
    rows = [
        json.loads(line)
        for line in V3_DEV_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    out: list[dict] = []
    counts = {"colloquial_short": 0, "internet_slang": 0, "long_narrative": 0}
    limits = {"colloquial_short": 60, "internet_slang": 50, "long_narrative": 40}
    for r in rows:
        sl = r["slice"]
        if sl in limits and counts[sl] < limits[sl]:
            sylls = [s.lower() for s in r["sylls"]]
            out.append({
                "id": r["id"],
                "source_slice": sl,
                "text": r["text"],
                "sylls": sylls,
                "full_keys": "".join(sylls),
                "flypy_codes": [syllable_to_flypy(s) for s in sylls],
                "flypy_keys": "".join(syllable_to_flypy(s) for s in sylls),
            })
            counts[sl] += 1
    for i, (txt, sylls) in enumerate(SHORT_PHRASES):
        out.append({
            "id": f"short-{i:03d}",
            "source_slice": "short_phrase",
            "text": txt,
            "sylls": sylls,
            "full_keys": "".join(sylls),
            "flypy_codes": [syllable_to_flypy(s) for s in sylls],
            "flypy_keys": "".join(syllable_to_flypy(s) for s in sylls),
        })
    return out


def make_neighbor_case(
    item: dict,
    layout: str,
    want_valid: bool,
    rng: random.Random,
) -> dict | None:
    """Mutate 1 key inside 1 syllable to a QWERTY neighbor, controlling syllable validity."""
    units = item["sylls"] if layout == "full_pinyin" else item["flypy_codes"]
    valid_set = VALID_FULL_SYLS if layout == "full_pinyin" else VALID_FLYPY_CODES

    candidates: list[tuple[int, int, str, str, float]] = []
    for u_idx, u in enumerate(units):
        # Prefer interior/content syllables on longer sentences
        for c_idx, ch in enumerate(u):
            for nbr, dist in QWERTY_NEIGHBORS.get(ch, []):
                mutated = u[:c_idx] + nbr + u[c_idx + 1 :]
                is_valid = mutated in valid_set
                if is_valid == want_valid:
                    candidates.append((u_idx, c_idx, ch, nbr, dist))
    if not candidates:
        return None
    # Weight closer (same-row) QWERTY neighbors higher
    weights = [1.0 / (d * d) for (_, _, _, _, d) in candidates]
    u_idx, c_idx, orig_ch, nbr_ch, dist = rng.choices(candidates, weights=weights, k=1)[0]
    mut_units = list(units)
    mut_units[u_idx] = units[u_idx][:c_idx] + nbr_ch + units[u_idx][c_idx + 1 :]
    raw_clean = "".join(units)
    raw_noisy = "".join(mut_units)
    char_pos = sum(len(x) for x in units[:u_idx]) + c_idx
    return {
        "id": f"{layout}:{'nbr_val' if want_valid else 'nbr_inv'}:{item['id']}",
        "base_id": item["id"],
        "source_slice": item["source_slice"],
        "layout": layout,
        "category": "neighbor_valid" if want_valid else "neighbor_invalid",
        "text": item["text"],
        "sylls": item["sylls"],
        "clean_keys": raw_clean,
        "noisy_keys": raw_noisy,
        "edit": {
            "op": "sub",
            "unit_idx": u_idx,
            "key_pos": char_pos,
            "from": orig_ch,
            "to": nbr_ch,
            "dist": dist,
            "unit_from": units[u_idx],
            "unit_to": mut_units[u_idx],
        },
    }


def make_transposition_case(item: dict, layout: str, rng: random.Random) -> dict | None:
    units = item["sylls"] if layout == "full_pinyin" else item["flypy_codes"]
    raw = "".join(units)
    positions = [i for i in range(len(raw) - 1) if raw[i] != raw[i + 1]]
    if not positions:
        return None
    pos = rng.choice(positions)
    noisy = raw[:pos] + raw[pos + 1] + raw[pos] + raw[pos + 2 :]
    return {
        "id": f"{layout}:swap:{item['id']}",
        "base_id": item["id"],
        "source_slice": item["source_slice"],
        "layout": layout,
        "category": "transposition",
        "text": item["text"],
        "sylls": item["sylls"],
        "clean_keys": raw,
        "noisy_keys": noisy,
        "edit": {"op": "swap", "key_pos": pos, "from": raw[pos : pos + 2], "to": noisy[pos : pos + 2]},
    }


def make_omission_case(item: dict, layout: str, rng: random.Random) -> dict | None:
    units = item["sylls"] if layout == "full_pinyin" else item["flypy_codes"]
    raw = "".join(units)
    if len(raw) < 4:
        return None
    # On full pinyin, prefer dropping a letter inside a >=3-letter syllable (more realistic fast typing)
    if layout == "full_pinyin":
        good_pos = []
        off = 0
        for u in units:
            if len(u) >= 3:
                for j in range(1, len(u)):
                    good_pos.append(off + j)
            off += len(u)
        pos = rng.choice(good_pos) if good_pos else rng.randrange(1, len(raw))
    else:
        pos = rng.randrange(1, len(raw) - 1)
    noisy = raw[:pos] + raw[pos + 1 :]
    return {
        "id": f"{layout}:omit:{item['id']}",
        "base_id": item["id"],
        "source_slice": item["source_slice"],
        "layout": layout,
        "category": "omission",
        "text": item["text"],
        "sylls": item["sylls"],
        "clean_keys": raw,
        "noisy_keys": noisy,
        "edit": {"op": "del", "key_pos": pos, "dropped": raw[pos]},
    }


def make_insertion_case(item: dict, layout: str, rng: random.Random) -> dict | None:
    units = item["sylls"] if layout == "full_pinyin" else item["flypy_codes"]
    raw = "".join(units)
    if len(raw) < 4:
        return None
    pos = rng.randrange(1, len(raw))
    # 50% accidental double-tap, 50% neighbor key graze
    if rng.random() < 0.5:
        ins = raw[pos]
        kind = "double_tap"
    else:
        nbrs = QWERTY_NEIGHBORS.get(raw[pos], [])
        ins = nbrs[0][0] if nbrs else raw[pos]
        kind = "graze"
    noisy = raw[:pos] + ins + raw[pos:]
    return {
        "id": f"{layout}:ins:{item['id']}",
        "base_id": item["id"],
        "source_slice": item["source_slice"],
        "layout": layout,
        "category": "insertion",
        "text": item["text"],
        "sylls": item["sylls"],
        "clean_keys": raw,
        "noisy_keys": noisy,
        "edit": {"op": "ins", "kind": kind, "key_pos": pos, "inserted": ins},
    }


def make_double_typo_case(item: dict, layout: str, rng: random.Random) -> dict | None:
    units = item["sylls"] if layout == "full_pinyin" else item["flypy_codes"]
    if len(units) < 7:
        return None
    # Pick two well-separated syllables and apply 1 neighbor sub to each
    idx1 = rng.randrange(1, len(units) // 2)
    idx2 = rng.randrange(len(units) // 2 + 1, len(units) - 1)
    mut = list(units)
    edits = []
    for idx in (idx1, idx2):
        u = mut[idx]
        c_idx = rng.randrange(len(u))
        nbrs = QWERTY_NEIGHBORS.get(u[c_idx], [])
        if not nbrs:
            return None
        # Prefer closest neighbors
        top_nbrs = [b for b, d in nbrs[:3]]
        nbr = rng.choice(top_nbrs)
        mut[idx] = u[:c_idx] + nbr + u[c_idx + 1 :]
        edits.append({"unit_idx": idx, "from": u, "to": mut[idx]})
    return {
        "id": f"{layout}:dbl:{item['id']}",
        "base_id": item["id"],
        "source_slice": item["source_slice"],
        "layout": layout,
        "category": "double_typo",
        "text": item["text"],
        "sylls": item["sylls"],
        "clean_keys": "".join(units),
        "noisy_keys": "".join(mut),
        "edit": {"op": "double_sub", "edits": edits},
    }


def load_handcrafted_typos() -> list[dict]:
    rows = [
        json.loads(line)
        for line in V3_DEV_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    out = []
    for r in rows:
        if r.get("slice") == "fuzzy_abbrev_typo" and r.get("sub_kind") == "typo":
            out.append({
                "id": f"full_pinyin:hc:{r['id']}",
                "base_id": r["id"],
                "source_slice": "handcrafted_v3",
                "layout": "full_pinyin",
                "category": "handcrafted",
                "text": r["text"],
                "sylls": r["sylls"],
                "clean_keys": "".join(r["sylls"]),
                "noisy_keys": "".join(r["noisy_sylls"]),
                "edit": {"op": "handcrafted", "note": r.get("note", "")},
            })
    return out


def main() -> None:
    rng = random.Random(20261204)
    base = load_base_sentences()
    # Keep clauses <= 16 chars for typo mutation so librime decode stays fast & realistic for mobile bursts
    burst_pool = [b for b in base if len(b["text"]) <= 16]
    long_burst_pool = [b for b in base if 8 <= len(b["text"]) <= 16]

    splits: dict[str, dict[str, list[dict]]] = {"full_pinyin": {}, "flypy": {}}

    for layout in ("full_pinyin", "flypy"):
        # Clean guard: all 200 items (150 sentences + 50 short phrases)
        clean_cases = []
        for b in base:
            keys = b["full_keys"] if layout == "full_pinyin" else b["flypy_keys"]
            clean_cases.append({
                "id": f"{layout}:clean:{b['id']}",
                "base_id": b["id"],
                "source_slice": b["source_slice"],
                "layout": layout,
                "category": "clean_guard",
                "text": b["text"],
                "sylls": b["sylls"],
                "clean_keys": keys,
                "noisy_keys": keys,
                "edit": None,
            })
        splits[layout]["clean_guard"] = clean_cases

        def sample_cases(maker, pool, target_n):
            order = list(pool)
            rng.shuffle(order)
            res = []
            for item in order:
                c = maker(item)
                if c is not None:
                    res.append(c)
                if len(res) >= target_n:
                    break
            return res

        splits[layout]["neighbor_invalid"] = sample_cases(
            lambda it: make_neighbor_case(it, layout, want_valid=False, rng=rng), burst_pool, 80
        )
        splits[layout]["neighbor_valid"] = sample_cases(
            lambda it: make_neighbor_case(it, layout, want_valid=True, rng=rng), burst_pool, 80
        )
        splits[layout]["transposition"] = sample_cases(
            lambda it: make_transposition_case(it, layout, rng=rng), burst_pool, 80
        )
        splits[layout]["omission"] = sample_cases(
            lambda it: make_omission_case(it, layout, rng=rng), burst_pool, 80
        )
        splits[layout]["insertion"] = sample_cases(
            lambda it: make_insertion_case(it, layout, rng=rng), burst_pool, 60
        )
        splits[layout]["double_typo"] = sample_cases(
            lambda it: make_double_typo_case(it, layout, rng=rng), long_burst_pool, 50
        )

    splits["full_pinyin"]["handcrafted"] = load_handcrafted_typos()

    summary = {
        layout: {cat: len(items) for cat, items in cats.items()}
        for layout, cats in splits.items()
    }
    doc = {
        "version": 1,
        "seed": 20261204,
        "description": (
            "Dual-layout (Full Pinyin + Xiaohe Double Pinyin) Chinese IME Typo-Correction "
            "Benchmark built from leak-free v3_realistic_dev.jsonl + 50 short phrases."
        ),
        "valid_full_syllables": len(VALID_FULL_SYLS),
        "valid_flypy_codes": len(VALID_FLYPY_CODES),
        "counts": summary,
        "splits": splits,
    }
    OUT_PATH.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KiB)")
    print(json.dumps(summary, indent=2))
    # Print a few sample cases for sanity check
    for layout in ("full_pinyin", "flypy"):
        print(f"\n=== Samples ({layout}) ===")
        for cat in ("neighbor_invalid", "neighbor_valid", "transposition", "omission", "insertion", "double_typo"):
            ex = splits[layout][cat][0]
            print(f"  [{cat:16s}] {ex['text']} | {ex['clean_keys']} -> {ex['noisy_keys']} ({ex['edit']})")


if __name__ == "__main__":
    main()
