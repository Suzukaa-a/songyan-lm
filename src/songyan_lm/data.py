"""Streaming multi-source data pipeline for SongyanLM (Universal Daily Chinese + Everyday CN-EN CSW).

Blends:
  - Fresh modern Chinese web (FineWeb-2 cmn_Hani / Chinese-FineWeb-Edu)
  - Authentic colloquial Chinese Q&A & daily conversation (Zhihu-KOL, Belle/Firefly/LCCC)
  - Natural everyday CN-EN code-switching (oversampled from real Chinese paragraphs containing common English/brand/work/tech terms, without skewing toward raw programming code).
"""

from __future__ import annotations

import random
import re
from typing import Iterator

_CSW_ASCII_RE = re.compile(r"[A-Za-z]{2,}")
_DAILY_CSW_RE = re.compile(
    r"\b(PPT|PDF|Word|Excel|WiFi|VIP|app|App|OK|ok|offer|DDL|email|iPhone|iPad|Mac|"
    r"WeChat|BGM|vlog|CEO|HR|KPI|SOP|AI|UI|UX|link|demo|bug|token|API|PR|CI|iOS|Android|"
    r"JSON|GPU|CPU|VPN|PS|APP|NBA|CBA|GDP|CPI|IPO|FAQ|DIY|SUV|BMW|KFC|MBTI|emo|yyds|PUA)\b"
)
_SLANG_RE = re.compile(
    r"(破防|内卷|躺平|显眼包|情绪价值|搭子|硬控|松弛感|班味|水灵灵|绝绝子|种草|拔草|避雷|"
    r"纯爱|电子榨菜|精神内耗|社恐|社牛|摸鱼|背刺|上岸|已读乱回|尊嘟假嘟|抽象|整活|吃瓜|真香|"
    r"上头|下头|脆皮|特种兵|草台班子|偷感|淡人|多巴胺|平替|智商税|双向奔赴|主打一个|听劝|爆改|"
    r"踩雷|安利|催更|一键三连|弹幕|博主|直播间|薅羊毛|拼单|凑单|红温|包的)"
)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_MD_BULLET_RE = re.compile(r"(?m)^\s*(?:[-*•]+|\d+\.)\s+")
_MD_HEADER_RE = re.compile(r"(?m)^#{1,6}\s+")
_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```")


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CODE_FENCE_RE.sub("", text)
    text = _MD_HEADER_RE.sub("", text)
    text = _MD_BULLET_RE.sub("", text)
    text = _MULTI_SPACE_RE.sub(" ", text)
    text = _MULTI_NL_RE.sub("\n\n", text)
    return text.strip()


def csw_oversample_factor(text: str) -> int:
    """Oversample authentic Chinese paragraphs containing everyday mixed English terms."""
    if len(text) < 12 or len(text) > 3000:
        return 1
    cjk_n = len(_CJK_RE.findall(text))
    if cjk_n < 10:
        return 1
    cjk_ratio = cjk_n / max(1, len(text))
    # Ensure it's genuinely Chinese-dominant (not raw English or code)
    if not (0.45 <= cjk_ratio <= 0.94):
        return 1
    if _DAILY_CSW_RE.search(text):
        return 5
    if _SLANG_RE.search(text):
        return 4
    if _CSW_ASCII_RE.search(text):
        return 2
    return 1


def _stream_hf_source(
    repo: str,
    name: str | None,
    split: str,
    extractor,
    max_docs: int,
) -> Iterator[str]:
    from datasets import load_dataset

    kwargs = {"split": split, "streaming": True}
    ds = load_dataset(repo, name, **kwargs) if name is not None else load_dataset(repo, **kwargs)

    count = 0
    for row in ds:
        txt = clean_text(extractor(row))
        if len(txt) >= 16:
            yield txt
            count += 1
            if count >= max_docs:
                break


def iter_mixed_corpus(
    max_docs_per_source: int = 300_000,
    seed: int = 42,
) -> Iterator[str]:
    """Yield universal fresh modern Chinese + colloquial chat/Q&A + everyday CN-EN CSW."""
    rng = random.Random(seed)
    sources: list[tuple[str, float, Iterator[str]]] = []

    def try_add(label: str, weight: float, repo: str, name: str | None, split: str, extractor) -> bool:
        try:
            it = _stream_hf_source(repo, name, split, extractor, max_docs_per_source)
            first = next(it)

            def chained(f=first, rest=it):
                yield f
                yield from rest

            sources.append((label, weight, chained()))
            print(f"[data] Connected source '{label}' ({repo})", flush=True)
            return True
        except Exception as e:
            print(f"[data] Skipped '{label}' ({repo}): {e}", flush=True)
            return False

    # 1. Fresh modern Chinese web (2024-2025)
    ok_web = try_add(
        "fineweb2-zh",
        0.40,
        "HuggingFaceFW/fineweb-2",
        "cmn_Hani",
        "train",
        lambda r: r.get("text", ""),
    )
    if not ok_web:
        try_add(
            "chinese-fineweb-edu",
            0.40,
            "opencsg/chinese-fineweb-edu",
            None,
            "train",
            lambda r: r.get("text", ""),
        )

    # 2. Authentic modern Chinese Q&A & lifestyle discussions (Zhihu KOL)
    try_add(
        "zhihu-kol",
        0.35,
        "wangrui6/Zhihu-KOL",
        None,
        "train",
        lambda r: f"{r.get('INSTRUCTION', '')}\n{r.get('RESPONSE', '')}",
    )

    # 3. Colloquial Chinese dialogue / chat
    ok_chat = try_add(
        "belle-chat",
        0.25,
        "BelleGroup/train_1M_CN",
        None,
        "train",
        lambda r: f"{r.get('instruction', '')}{r.get('input', '')}\n{r.get('output', '')}",
    )
    if not ok_chat:
        try_add(
            "firefly-chat",
            0.25,
            "YeungNLP/firefly-train-1.1M",
            None,
            "train",
            lambda r: f"{r.get('input', '')}\n{r.get('target', '')}",
        )

    # 4. Parquet-native colloquial Chinese chat (replaces deprecated lccc.py script)
    ok_conv = try_add(
        "smoltalk-zh",
        0.25,
        "opencsg/smoltalk-chinese",
        None,
        "train",
        lambda r: "\n".join(
            m.get("content", "") for m in r.get("messages", []) if isinstance(m, dict)
        ) if isinstance(r.get("messages"), list) else str(r.get("text", "")),
    )
    if not ok_conv:
        try_add(
            "mxode-zh-chat",
            0.25,
            "Mxode/Chinese-Instruct",
            None,
            "train",
            lambda r: f"{r.get('prompt', '')}\n{r.get('response', '')}",
        )

    # 5. Real spontaneous CN-EN code-switching dialogue (ASCEND)
    try_add(
        "ascend-csw",
        0.08,
        "CAiRE/ASCEND",
        None,
        "train",
        lambda r: r.get("transcription", ""),
    )

    if not sources:
        raise RuntimeError("No HuggingFace dataset sources could be connected.")

    while sources:
        weights = [w for _, w, _ in sources]
        idx = rng.choices(range(len(sources)), weights=weights, k=1)[0]
        label, weight, it = sources[idx]
        try:
            doc = next(it)
            rep = csw_oversample_factor(doc)
            for _ in range(rep):
                yield doc
        except StopIteration:
            print(f"[data] Exhausted source '{label}'", flush=True)
            sources.pop(idx)
