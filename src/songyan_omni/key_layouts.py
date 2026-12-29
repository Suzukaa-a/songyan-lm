"""Keyboard layouts for spelling export, typing examples and evaluation."""

import math
import re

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
