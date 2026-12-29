"""Streaming multi-source clean modern data pipeline for SongyanLM.

Co-sourced with songyan-pinyin lexicon and rebuilt .sygr:
  - Removes ALL instruction/synthetic datasets (Belle, Firefly, SmolTalk, Chinese-Instruct,
    and chinese-fineweb-edu-v2).
  - Blends clean modern Chinese social dialogue, colloquial Q&A, Xiaohongshu notes/comments,
    deduped web text, Chinese Wikipedia, and everyday CN-EN code-switching.
  - Enforces ad/spam filtering, LLM-slop filtering, and strict eval-sentence hash isolation.
"""

from __future__ import annotations

import hashlib
import json
import queue
import random
import re
import threading
from collections import defaultdict
from pathlib import Path
from collections.abc import Iterator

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
_AD_SPAM_RE = re.compile(
    r"(扫码关注|扫一扫|加微信|加V信|微信号[:：\s]|免费领取|私信领|领优惠券|优惠券链接|"
    r"代购微信|皇冠网|投注地址|澳门威尼斯|线上博彩|棋牌娱乐|赌博平台|色情视频|"
    r"娱乐城|百家乐|六合彩|时时彩|新葡京|葡京|太阳城|娱乐场|开奖网|赌球|体育投注|现金网|博彩|"
    r"淘宝客|拼多多砍价|点击下方链接|关注公众号|原创不易|转载请注明出处|免责声明：本文|"
    r"广告合作|商务合作[:：\s]|联系客服|长按二维码|进群领)"
)
_INSTRUCT_SLOP_RE = re.compile(
    r"(作为一个人工智能|作为AI语言模型|作为大型语言模型|将以下句子|请根据以下|请翻译以下|"
    r"请改写以下|生成一段关于|判断给定|下面是一篇|以下是为您|综上所述，我们可以|"
    r"非常抱歉，我无法|如果您还有其他问题|希望能帮到您|请帮我写一篇|扮演一个)"
)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_TRAD_MARKERS_RE = re.compile(
    r"[這為個們說對讓從來時會還沒過經現開關點問題學實機動發國種樣業與進產場當於長體應電務記號線總處義條節數認決網運達辦頭給將無該變書區圖車張強師組華語際廣證買賣錢銀醫藥邊離難錯簡單幫聽寫讀見覺歡樂親愛]"
)
_ZH_SEG_RE = re.compile(r"[\u4e00-\u9fff]{2,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_MD_BULLET_RE = re.compile(r"(?m)^\s*(?:[-*•]+|\d+\.)\s+")
_MD_HEADER_RE = re.compile(r"(?m)^#{1,6}\s+")
_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```")


class EvalIsolator:
    def __init__(self, path: str | Path | None) -> None:
        self.hashes: set[str] = set()
        self.prefix6: dict[str, list[str]] = defaultdict(list)
        if path and Path(path).is_file():
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            self.hashes = set(data.get("hashes16", []))
            for s in data.get("long_substrings", []):
                if len(s) >= 12:
                    self.prefix6[s[:6]].append(s)
            print(f"[data] Eval isolation loaded: {len(self.hashes):,} hashes, {len(data.get('long_substrings', [])):,} long substrings", flush=True)

    def hits(self, text: str) -> bool:
        if not self.hashes:
            return False
        segs = _ZH_SEG_RE.findall(text)
        if not segs:
            return False
        joined = "".join(segs)
        if len(joined) >= 4 and hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16] in self.hashes:
            return True
        for seg in segs:
            if len(seg) >= 5 and hashlib.sha256(seg.encode("utf-8")).hexdigest()[:16] in self.hashes:
                return True
            if len(seg) >= 12:
                L = len(seg)
                p6 = self.prefix6
                for i in range(L - 11):
                    cands = p6.get(seg[i : i + 6])
                    if cands:
                        for sub in cands:
                            if seg.startswith(sub, i):
                                return True
        return False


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
    """Oversample authentic Chinese paragraphs containing everyday mixed English terms or modern slang."""
    if len(text) < 12 or len(text) > 3000:
        return 1
    cjk_n = len(_CJK_RE.findall(text))
    if cjk_n < 10:
        return 1
    cjk_ratio = cjk_n / max(1, len(text))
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
    name: str | dict | None,
    split: str,
    extractor,
    max_docs: int,
    extra_kwargs: dict | None = None,
    repeat_max: int = 1,
    shard: tuple[int, int] | None = None,
) -> Iterator[str]:
    from datasets import load_dataset

    for ep in range(repeat_max):
        kwargs = {"split": split, "streaming": True}
        if extra_kwargs:
            kwargs.update(extra_kwargs)
        if isinstance(name, dict):
            ds = load_dataset(repo, data_files=name, **kwargs)
        elif isinstance(name, str):
            ds = load_dataset(repo, name, **kwargs)
        else:
            ds = load_dataset(repo, **kwargs)
        if shard is not None:
            num_shards, shard_idx = shard
            n_avail = getattr(ds, "num_shards", 1) or 1
            if n_avail >= num_shards:
                ds = ds.shard(num_shards=num_shards, index=shard_idx)
            elif shard_idx > 0:
                return

        count = 0
        for row in ds:
            txt = clean_text(extractor(row))
            if len(txt) < 16:
                continue
            if _AD_SPAM_RE.search(txt) or _INSTRUCT_SLOP_RE.search(txt[:200]):
                continue
            if len(_TRAD_MARKERS_RE.findall(txt[:500])) >= 2:
                continue
            yield txt
            count += 1
            if count >= max_docs:
                return


def _extract_lccc(r: dict) -> str:
    dlg = r.get("dialog") or r.get("conversation") or r.get("text")
    if isinstance(dlg, list):
        return "\n".join(str(x).replace(" ", "").strip() for x in dlg[:16] if isinstance(x, str) and x.strip())
    return str(dlg or "").replace(" ", "")


def _extract_cwt2(r: dict) -> str:
    q = r.get("quality_score")
    if isinstance(q, (int, float)) and q < 0.6:
        return ""
    tox = r.get("toxicity")
    if isinstance(tox, (int, float)) and tox > 0.3:
        return ""
    return str(r.get("text", "") or "")[:2000]


def _extract_wildchat(r: dict) -> str:
    lang = r.get("language")
    if lang and lang != "Chinese":
        return ""
    conv = r.get("conversation")
    if not isinstance(conv, list):
        return ""
    parts = []
    for turn in conv:
        if isinstance(turn, dict) and turn.get("role") == "user":
            c = str(turn.get("content", "") or "").strip()
            if len(c) >= 12 and len(_CJK_RE.findall(c)) >= 8:
                parts.append(c[:600])
    return "\n".join(parts)


def _extract_chasm(r: dict) -> str:
    parts = []
    for k in ("title", "description"):
        v = r.get(k)
        if isinstance(v, str) and v.strip():
            parts.append(v.strip()[:600])
    comments = r.get("comments")
    if isinstance(comments, list):
        for c in comments[:25]:
            if isinstance(c, str) and c.strip():
                parts.append(c.strip()[:200])
    return "\n".join(parts)


def iter_mixed_corpus(
    max_docs_per_source: int = 300_000,
    seed: int = 42,
    eval_blocklist_path: str | Path | None = None,
    prefetch_queue_size: int = 512,
) -> Iterator[str]:
    """Yield verified-permissive modern Chinese + colloquial + everyday CN-EN CSW documents.

    Each source runs in its own background producer thread with a bounded prefetch queue so
    HTTP/Parquet fetches, regex cleaning, and eval-hash isolation overlap across all sources.
    """
    rng = random.Random(seed)
    isolator = EvalIsolator(eval_blocklist_path)

    # (label, weight, repo, name, split, extractor, extra_kwargs, repeat_max, shard)
    # High-weight sources (fineweb2-zh, lccc) are sharded across parallel HTTP streams
    # so corpus collection saturates datacenter bandwidth instead of serializing on one stream.
    specs: list[tuple[str, float, str, str | dict | None, str, object, dict | None, int, tuple[int, int] | None]] = [
        ("lccc-0", 0.13, "thu-coai/lccc", None, "train", _extract_lccc, {"revision": "refs/convert/parquet"}, 1, (2, 0)),
        ("lccc-1", 0.13, "thu-coai/lccc", None, "train", _extract_lccc, {"revision": "refs/convert/parquet"}, 1, (2, 1)),
        ("fineweb2-zh-0", 0.14, "HuggingFaceFW/fineweb-2", "cmn_Hani", "train", lambda r: str(r.get("text", "") or "")[:2000], {"columns": ["text"]}, 1, (3, 0)),
        ("fineweb2-zh-1", 0.14, "HuggingFaceFW/fineweb-2", "cmn_Hani", "train", lambda r: str(r.get("text", "") or "")[:2000], {"columns": ["text"]}, 1, (3, 1)),
        ("fineweb2-zh-2", 0.14, "HuggingFaceFW/fineweb-2", "cmn_Hani", "train", lambda r: str(r.get("text", "") or "")[:2000], {"columns": ["text"]}, 1, (3, 2)),
        (
            "zhihu-qa",
            0.12,
            "KrisTHL181/zhihu-qa",
            None,
            "train",
            lambda r: f"{str(r.get('question', '') or '')[:200]}\n{str(r.get('answer', '') or '')[:800]}",
            None,
            1,
            None,
        ),
        ("cwt2", 0.08, "CASIA-LM/ChineseWebText2.0", None, "train", lambda r: str(r.get("text", "") or "")[:1500], None, 1, None),
        ("wenet-formal", 0.03, "TaurenMountain/WenetSpeech-Formal", None, "train", lambda r: str(r.get("text", "") or "")[:1000], None, 1, None),
        ("wildchat-zh", 0.04, "allenai/WildChat-1M", None, "train", _extract_wildchat, {"columns": ["conversation", "language"]}, 1, None),
        ("dianping", 0.02, "zm-hf/dianping-classification", None, "train", lambda r: str(r.get("text") or r.get("comment") or "")[:500], None, 1, None),
        ("kdconv", 0.01, "thu-coai/kdconv", None, "train", lambda r: "\n".join(str(m.get("message", "")) for m in (r.get("messages") or []) if isinstance(m, dict))[:800], None, 1, None),
        (
            "xhs-chasm",
            0.01,
            "Jingyi77/CHASM-Covert_Advertisement_on_RedNote",
            {"train": ["train_part_1.parquet", "train_part_2.parquet"]},
            "train",
            _extract_chasm,
            {"columns": ["title", "description", "comments"]},
            2,
            None,
        ),
        ("bilibili", 0.01, "wencan2024/bilibili-masterpieces", None, "train", lambda r: str(r.get("text") or r.get("title") or "")[:600], None, 1, None),
    ]

    stop_event = threading.Event()
    _SENTINEL = object()
    eval_excluded = 0
    eval_lock = threading.Lock()

    def _connect_source(repo, name, split, extractor, extra_kwargs, repeat_max, shard):
        base_ek = dict(extra_kwargs or {})
        attempts: list[tuple[str | dict | None, dict]] = [(name, base_ek)]
        if "columns" in base_ek:
            no_cols = {k: v for k, v in base_ek.items() if k != "columns"}
            attempts.append((name, no_cols))
        if repo == "thu-coai/lccc" and name is None:
            attempts.append(("LCCC-base", {**base_ek, "revision": "refs/convert/parquet"}))
        if "revision" not in base_ek:
            attempts.append((name, {**base_ek, "revision": "refs/convert/parquet"}))
            if "columns" in base_ek:
                no_cols = {k: v for k, v in base_ek.items() if k != "columns"}
                attempts.append((name, {**no_cols, "revision": "refs/convert/parquet"}))
        last_err = None
        for nm, ek in attempts:
            try:
                it = _stream_hf_source(repo, nm, split, extractor, max_docs_per_source, ek, repeat_max=repeat_max, shard=shard)
                first = next(it)
                return first, it, None
            except Exception as e:
                last_err = e
        return None, None, last_err

    # Connect all HF sources in parallel so startup doesn't pay serial HTTP round-trips.
    connected: list[tuple[str, float, queue.Queue, threading.Thread]] = []
    conn_results: list[tuple[int, str, float, str, object, object, object]] = []
    conn_lock = threading.Lock()

    def _init_worker(idx, spec):
        label, weight, repo, name, split, extractor, extra_kwargs, repeat_max, shard = spec
        first, it, err = _connect_source(repo, name, split, extractor, extra_kwargs, repeat_max, shard)
        with conn_lock:
            conn_results.append((idx, label, weight, repo, first, it, err))

    init_threads = [threading.Thread(target=_init_worker, args=(i, sp), daemon=True) for i, sp in enumerate(specs)]
    for t in init_threads:
        t.start()
    for t in init_threads:
        t.join()
    conn_results.sort(key=lambda x: x[0])

    def _producer(label: str, first_doc: str, it: Iterator[str], q: queue.Queue) -> None:
        nonlocal eval_excluded
        local_excl = 0
        try:
            def _all():
                yield first_doc
                yield from it

            for doc in _all():
                if stop_event.is_set():
                    break
                if isolator.hits(doc):
                    local_excl += 1
                    continue
                rep = csw_oversample_factor(doc)
                item = (doc, rep)
                while not stop_event.is_set():
                    try:
                        q.put(item, timeout=0.5)
                        break
                    except queue.Full:
                        continue
        except Exception as e:
            print(f"[data] Producer '{label}' stopped on error: {e}", flush=True)
        finally:
            if local_excl:
                with eval_lock:
                    eval_excluded += local_excl
            while not stop_event.is_set():
                try:
                    q.put(_SENTINEL, timeout=0.5)
                    break
                except queue.Full:
                    continue

    for _idx, label, weight, repo, first, it, err in conn_results:
        if first is None or it is None:
            print(f"[data] Skipped '{label}' ({repo}): {err}", flush=True)
            continue
        q: queue.Queue = queue.Queue(maxsize=prefetch_queue_size)
        t = threading.Thread(target=_producer, args=(label, first, it, q), daemon=True)
        t.start()
        connected.append((label, weight, q, t))
        print(f"[data] Connected '{label}' ({repo}, weight={weight}) [prefetch={prefetch_queue_size}]", flush=True)

    if not connected:
        raise RuntimeError("No HuggingFace dataset sources could be connected.")

    sources: list[tuple[str, float, queue.Queue]] = [(l, w, q) for l, w, q, _ in connected]
    try:
        while sources:
            weights = [w for _, w, _ in sources]
            idx = rng.choices(range(len(sources)), weights=weights, k=1)[0]
            label, weight, q = sources[idx]
            item = q.get()
            if item is _SENTINEL:
                print(f"[data] Exhausted source '{label}' (eval_excluded_so_far={eval_excluded})", flush=True)
                sources.pop(idx)
                continue
            doc, rep = item
            for _ in range(rep):
                yield doc
    finally:
        stop_event.set()
