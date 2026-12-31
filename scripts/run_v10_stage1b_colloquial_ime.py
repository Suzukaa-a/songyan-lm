#!/usr/bin/env python3
"""Stage 1B Colloquial/IME Annealing + Unified QuEST QAT + Overfit/Val Guard for SongyanOmni v10-L.

Seamless handoff from Stage 1A pure-BF16 checkpoint (step=19,000, strictly BEFORE QAT!):
  1. Clean `strict=False` loading of Stage 1A pure-BF16 checkpoint so newly added `lm_head_bias`
     initializes to `-ln(24576) = -10.11` (FP32), driving `mean(|log(Z)|)` rapidly below 0.5!
  2. Streams all 9 verified pure-commercial `v9_corpus.py` Chinese colloquial corpora
     (STRICTLY EXCLUDING `TaurenMountain/WenetSpeech-Formal`!) + `opencsg/Fineweb-Edu-Chinese-V2.1`
     + `BAAI/IndustryCorpus2` + direct HTTP `HPLT 3.0` (`cmn_Hant`, CC0-1.0) + `OpenAssistant/oasst2`
     + optional crawled GitHub MIT/Apache-2.0 CN-EN dev text (`github_csw_text.jsonl`, cleaned of
     Markdown pipes `|`, `.java/.py/.cc:123` stack refs, and numbered lists).
  3. English colloquial/dev pack mixes `HuggingFaceTB/smol-smoltalk`, `tuetschek/multi_woz_v22`
     (Apache-2.0), `allenai/WildChat-4.8M`, `bigcode/commitpackft`, and `HuggingFaceFW/fineweb-edu`.
  4. Strict per-source repeat caps so small colloquial / GitHub CSW corpora never over-repeat.
  5. 30% Mandarin Pinyin dual-task (`<ime_ctx>...<ime_py>...<ime_hz>`) via verified Viterbi lexicon.
  6. Disjoint held-out validation every `--eval-every` (500) steps reporting `val_ce` (cmn/en/csw/ime),
     `train_val_gap`, `ime_rerank_acc`, `mean_abs_logZ`, `spec_cmn_pct`, `spec_en_pct`, saving
     `stage1b_best.pt` + `stage1b_latest.pt` + `stage1b_final.pt` atomically to Google Drive,
     with 3-consecutive-eval overfit/plateau warning and clean `--resume` extendability!
  7. Proper LR warmup + cosine decay + weight decay + single unified QuEST H_32 Q4_G32 QAT cooldown
     with elevated `z_loss_weight=5e-4` ONLY in the final 20% of `--total-steps` (default 12,000).

Usage:
  # Local CPU smoke test (~4s):
  PYTHONPATH=src .venv/bin/python -u scripts/run_v10_stage1b_colloquial_ime.py --smoke

  # Colab G4 #1 handoff from Stage 1A step=19000 pure-BF16 checkpoint:
  PYTHONPATH=src python3 -u scripts/run_v10_stage1b_colloquial_ime.py \
      --stage1a-ckpt /content/drive/MyDrive/songyan_v10/stage1/stage1_pre_qat.pt \
      --total-steps 12000
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import io
import json
import math
from pathlib import Path
import random
import re
import queue
import shutil
import sys
import threading
import time
import urllib.request
from typing import Any
from collections.abc import Iterator

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_v10_stage1_pretrain import (
    IME_RERANK_PROBES,
    infer_token_lang_targets,
    make_stage1_config,
    start_prefetch_stream,
)
from songyan_omni.config import SongyanOmniConfig
from songyan_omni.data_utils import (
    VerifiedPhoneticViterbi,
    cjk_char_ratio,
    clean_github_csw_text,
    resolve_lexicon_path,
)
from songyan_omni.eval_isolator import EvalIsolator, is_blacklisted_source, normalize_for_isolation
from songyan_omni.model import GlobalBatchBalanceAccumulator, SongyanOmniV10
from songyan_omni.optim import PartitionedMuonAdamW
from songyan_omni.tokenizer import (
    ASCII_START,
    BOS_ID,
    CHAR_START,
    EOS_ID,
    IME_HZ_ID,
    IME_PY_ID,
    PAD_ID,
    VOCAB_SIZE,
    SongyanUnifiedTokenizer,
)
from songyan_omni.train_utils import (
    OverfitGuardTracker,
    atomic_save_checkpoint,
    cosine_warmup_lr_scale,
    ensure_fp32_critical_params,
    load_omni_checkpoint,
    resolve_existing_checkpoint,
    wake_asleep_bf16_modules,
)

# 9 pure-commercial v9 Chinese colloquial corpora (TaurenMountain/WenetSpeech-Formal STRICTLY REMOVED!)
# + modern Chinese web/edu/Traditional (direct HTTP HPLT 3.0 cmn_Hant)
STAGE1B_V9_CMN_SPECS: tuple[tuple[str, str, str | None, str, dict | None, str | None, float], ...] = (
    # (grp, repo, config, split, data_files, revision, weight)
    # Weights compensated for doc token length so colloquial chat (lccc/dianping/bilibili) gets real token share
    ("lccc", "thu-coai/lccc", None, "train", None, "refs/convert/parquet", 0.34),
    ("zhihu_qa", "KrisTHL181/zhihu-qa", None, "train", None, None, 0.14),
    ("fineweb2", "HuggingFaceFW/fineweb-2", "cmn_Hani", "train", None, None, 0.12),
    ("cwt2", "CASIA-LM/ChineseWebText2.0", None, "test", {"test": [f"ChineseWebText2.0/part-{i:04d}.jsonl.gz" for i in range(1, 11)]}, None, 0.10),
    ("fineweb_edu_zh", "opencsg/Fineweb-Edu-Chinese-V2.1", None, "train", None, None, 0.10),
    ("dianping", "zm-hf/dianping-classification", None, "train", None, None, 0.08),
    ("bilibili", "wencan2024/bilibili-masterpieces", None, "train", None, None, 0.06),
    ("wildchat", "allenai/WildChat-4.8M", None, "train", None, None, 0.04),
    ("xhs_chasm", "Jingyi77/CHASM-Covert_Advertisement_on_RedNote", None, "train", {"train": ["train_part_1.parquet", "train_part_2.parquet"]}, None, 0.025),
    ("oasst2_zh", "OpenAssistant/oasst2", None, "train", None, None, 0.02),
)

STAGE1B_EN_SPECS: tuple[tuple[str, str, str | None, str | None, str, float], ...] = (
    # (grp, repo, config, revision, field, weight)
    ("fineweb_edu", "HuggingFaceFW/fineweb-edu", "sample-10BT", None, "text", 0.35),
    ("smoltalk", "HuggingFaceTB/smol-smoltalk", None, None, "messages", 0.30),
    ("wildchat_en", "allenai/WildChat-4.8M", None, None, "conversation", 0.20),
    ("commitpackft", "bigcode/commitpackft", None, "refs/convert/parquet", "message", 0.10),
    ("multiwoz22", "tuetschek/multi_woz_v22", None, None, "turns", 0.05),
)

# Strict per-source repeat caps so smaller colloquial / crawled datasets never over-repeat
STAGE1B_MAX_SOURCE_EPOCHS: dict[str, int] = {
    "xhs_chasm": 3,
    "bilibili": 3,
    "dianping": 3,
    "kdconv": 3,
    "oasst2_zh": 2,
    "multiwoz22": 1,
    "everyday_csw": 4,
    "github_csw": 4,
    "wildchat": 2,
    "wildchat_en": 2,
}

# Disjoint held-out validation bank (NEVER allowed in training; blocked by hash guard!)
STAGE1B_HELD_OUT_VAL: tuple[tuple[str, str], ...] = (
    # Colloquial Mandarin (daily chat, office, ITN, lifestyle)
    ("cmn", "今天下班路上堵车堵了四十多分钟，到家都快九点半了，晚饭随便点个外卖凑合一下。"),
    ("cmn", "刚才财务那边发邮件说报销单的发票抬头写错了，麻烦你明天上午十点前重新提交一份。"),
    ("cmn", "这家咖啡馆的手冲耶加雪菲味道还行，就是周末下午人太多，找个带插座的位子挺难的。"),
    ("cmn", "你帮我看下手机里存的那个快递单号，显示已经派送两天了怎么还没放到丰巢柜里呢。"),
    ("cmn", "国庆节回老家的高铁票太难抢了，候补了三个车次才刚兑现成功一张二等座。"),
    ("cmn", "这个季度预算总共批了十二万八千五百块，研发和测试两边按六四开分摊。"),
    ("cmn", "孩子下周三期中考试，这两天晚上得盯着他把数学错题本重新刷一遍。"),
    ("cmn", "剛才開會討論的新版本上線時間推遲到下週五，記得先通知測試團隊更新排期。"),
    # Colloquial English & Developer Chat
    ("en", "Could you double-check the staging database migration before we cut the release branch tonight?"),
    ("en", "Thanks for catching that edge case in the retry loop—I pushed a fix and added a regression test."),
    ("en", "Let's move tomorrow's design review to 2:30 PM so the Android and iOS teams can both join."),
    ("en", "The memory usage spiked right after enabling background prefetching, probably a missing buffer release."),
    ("en", "I'll grab a quick lunch near the station and be back at my desk in about twenty minutes."),
    ("en", "Make sure the OAuth2 refresh token is rotated atomically and never logged to stdout in production."),
    ("en", "We benchmarked the ARM64 NEON kernel on a Pixel 9 and latency dropped from 8.4 ms to 4.1 ms."),
    ("en", "Sorry I missed your call earlier—my phone was on silent during the dentist appointment."),
    # Wild CN-EN Code-Switching (Workplace / Dev / AI)
    ("csw", "我刚才把那个 PR rebase 了一下，CI 里的 lint 和 unit test 现在全部绿了，有空帮我 review 一下。"),
    ("csw", "线上 Kubernetes 集群有个 pod 一直 CrashLoopBackOff，查了日志发现是 Redis 连接池超时了。"),
    ("csw", "这个 PyTorch checkpoint 转成 Q4_G32 之后体积降了快四倍，在本地跑 benchmark 基本没掉点。"),
    ("csw", "麻烦把 Figma 里的最新版设计稿 export 成 SVG，放到群里的 Google Drive 共享目录下面。"),
    ("csw", "客户端收到 HTTP 429 的时候要走 exponential backoff，别死循环直接把后端 API 打挂了。"),
    ("csw", "我们用 Cloudflare Workers 做了个轻量级 proxy，把静态资源的 cache hit rate 拉到了 95% 以上。"),
    ("csw", "这个 tokenizer 的 vocab 锁死在 24576 之后，中英混打的 byte fallback 直接降到了 0%。"),
    ("csw", "明早 standup 的时候顺便 sync 一下 Android 侧的 Edge-to-Edge 适配进度吧。"),
    # Everyday Lifestyle / Office / Consumer CN-EN CSW
    ("csw", "下午去楼下买杯 iced latte，顺便把刚做的 PPT 和 Excel 表格发给老板 review 一下。"),
    ("csw", "刚到酒店前台办完 check in，房间里的 WiFi 密码好像连不上，我去问下客服。"),
    ("csw", "这双鞋的 size 稍微有点偏小，周末去 outlets 逛的时候看能不能换成大一码的。"),
    ("csw", "出门太急忘了带 AirPods 和 Type-C 充电线，还好手机电量够撑到下班回家。"),
    ("csw", "明晚有个朋友的 birthday party，咱们提前订个桌顺便看下餐厅最新的 menu 吧。"),
    ("csw", "这个季度的 KPI 和 deadline 都有点紧，今天先把手头的 email 和日报处理完。"),
)

# Expanded held-out IME homophone & CN-EN CSW reranking probes (combined with IME_RERANK_PROBES)
EXTRA_STAGE1B_IME_PROBES: tuple[tuple[str, str, str], ...] = (
    ("刚才把线上数据库的连接池参数重新", "调整了一下", "调正了一下"),
    ("下班后顺路去超市买两盒", "纯牛奶", "春牛奶"),
    ("请你帮我把这份合同的电子版", "发过来", "罚过来"),
    ("这个接口返回401是因为缺少", "Authorization", "Authorisationz"),
    ("我用 Docker 把整个测试环境", "打包好了", "大包好了"),
    ("明早九点前要把周报提交到", "飞书文档", "非书文档"),
)

HPLT3_CMN_HANT_MAP_URL = "https://data.hplt-project.org/three/sorted/cmn_Hant.map"
_CLAUSE_SPLIT_RE = re.compile(r"[。！？；!?;]+")
_STRIP_INNER_RE = re.compile(r'[，,、：:""\'\'「」『』（）()\s]')
_PURE_CJK_RE = re.compile(r"^[\u4e00-\u9fff]+$")
_MD_IMG_RE = re.compile(r"!\[[^\]]*\]\([^)]+\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _fallback_extract_opt_a(grp: str, row: dict) -> list[tuple[str, bool]]:
    """Self-contained fallback for v9_corpus._extract_opt_a when `songyan_lm` is not bundled on Colab."""
    if grp == "zhihu_qa":
        q = str(row.get("question_title", "") or "").strip()[:180]
        c = _MD_LINK_RE.sub(r"\1", _MD_IMG_RE.sub("", str(row.get("content", "") or "").strip()[:1400]))
        txt = f"{q}\n{c}".strip()
        return [(txt, True)] if txt else []
    if grp == "lccc":
        dlg = row.get("dialog") or row.get("conversation") or row.get("text")
        if isinstance(dlg, list):
            parts = [str(x).replace(" ", "").strip() for x in dlg if isinstance(x, str) and x.strip()]
            return [("\n".join(parts[:16]), True)] if parts else []
        return [(dlg.replace(" ", "").strip(), True)] if isinstance(dlg, str) and dlg.strip() else []
    if grp == "fineweb2":
        txt = row.get("text", "")
        return [(txt.strip()[:2200], False)] if isinstance(txt, str) and 40 <= len(txt) <= 10000 else []
    if grp == "cwt2":
        tox = row.get("toxicity") or {}
        if isinstance(tox, dict) and tox.get("label", 0) != 0:
            return []
        qs = row.get("quality_score")
        if qs is not None and float(qs) < 0.65:
            return []
        t = row.get("text", "")
        return [(t.strip()[:2000], True)] if isinstance(t, str) and 40 <= len(t) <= 8000 else []
    if grp == "wildchat":
        lang = row.get("language")
        if lang and lang != "Chinese":
            return []
        conv = row.get("conversation")
        if not isinstance(conv, list):
            return []
        out: list[tuple[str, bool]] = []
        for turn in conv:
            if isinstance(turn, dict) and turn.get("role") == "user":
                c = str(turn.get("content", "") or "").strip()
                if len(c) >= 12 and len(_CJK_RE.findall(c)) >= 8:
                    out.append((c[:600], True))
        return out
    if grp == "dianping":
        t = row.get("sentence", "")
        return [(t.strip()[:500], True)] if isinstance(t, str) and len(t.strip()) >= 12 else []
    if grp == "kdconv":
        msgs = row.get("messages")
        if isinstance(msgs, list):
            parts = [str(m.get("message", "")).strip() for m in msgs if isinstance(m, dict) and m.get("message")]
            return [("\n".join(parts), True)] if parts else []
        return []
    if grp == "xhs_chasm":
        parts = []
        for k in ("title", "description", "comments"):
            v = row.get(k)
            if isinstance(v, str) and v.strip():
                parts.append(v.strip()[:500])
            elif isinstance(v, list):
                parts.extend(x.strip()[:200] for x in v[:12] if isinstance(x, str) and x.strip())
        return [("\n".join(parts), True)] if parts else []
    if grp == "bilibili":
        parts = [str(row.get(k, "") or "").strip()[:300] for k in ("title", "desc", "dynamic")]
        parts = [p for p in parts if p]
        return [("\n".join(parts), True)] if parts else []
    return []


try:
    from songyan_lm.v9_corpus import _extract_opt_a as _v9_extract_opt_a
except Exception:
    _v9_extract_opt_a = _fallback_extract_opt_a


def iter_hplt3_zst_stream(
    map_url: str, *, min_cjk_ratio: float = 0.35, max_epochs: int = 3, seed: int = 0
) -> Iterator[str]:
    """Stream clean CJK text directly from official HPLT 3.0 HTTP WDS-sorted .jsonl.zst shards (CC0-1.0)."""
    try:
        import zstandard as zstd  # type: ignore
    except ImportError:
        return
    try:
        with urllib.request.urlopen(map_url, timeout=15) as r:
            shard_urls = [u.strip() for u in r.read().decode("utf-8").splitlines() if u.strip()]
    except Exception as e:
        print(f"[stage1b-hplt3] Map fetch note ({map_url}): {str(e)[:90]}", flush=True)
        return

    def _wds_key(url: str) -> tuple[int, str]:
        stem = Path(url).name.split("_", 1)[0]
        return (-int(stem) if stem.isdigit() else 0, url)

    shard_urls.sort(key=_wds_key)
    for ep in range(max_epochs):
        urls_ep = list(shard_urls)
        if seed != 0 or ep > 0:
            random.Random(seed + ep * 1009).shuffle(urls_ep)
        for url in urls_ep:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "SongyanOmniV10/1.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    dctx = zstd.ZstdDecompressor()
                    with dctx.stream_reader(resp) as reader:
                        txt_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="ignore")
                        for line in txt_stream:
                            if not line.strip():
                                continue
                            try:
                                row = json.loads(line)
                            except Exception:
                                continue
                            txt = str(row.get("text", "")).strip()
                            if len(txt) >= 20 and cjk_char_ratio(txt[:400]) >= min_cjk_ratio:
                                yield txt[:1500]
            except Exception:
                continue


def maybe_viterbi_pinyin_dual_task(
    text: str,
    tok: SongyanUnifiedTokenizer,
    py_vit: VerifiedPhoneticViterbi | None,
    rng: random.Random,
    prob: float = 0.30,
) -> list[int]:
    """Build `<bos><ime_ctx>ctx<ime_py>syls...<ime_hz>hanzi<eos>` via Qwen3.5+Unihan Viterbi lexicon."""
    if py_vit is None or rng.random() >= prob or len(text) < 4:
        return tok.encode(text, add_bos=True, add_eos=True)
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(text) if c.strip()]
    prev_ctx = ""
    candidates: list[tuple[str, str, list[str]]] = []
    for cl in clauses:
        clean_cl = _STRIP_INNER_RE.sub("", cl)
        if 3 <= len(clean_cl) <= 24 and _PURE_CJK_RE.fullmatch(clean_cl):
            syls = py_vit.convert(clean_cl)
            if syls is not None:
                ctx = prev_ctx[-48:] if (prev_ctx and rng.random() < 0.65) else ""
                candidates.append((ctx, clean_cl, syls))
        prev_ctx = cl[-48:]
    if not candidates:
        return tok.encode(text, add_bos=True, add_eos=True)
    ctx, tgt, syls = rng.choice(candidates)
    return tok.encode_ime_pinyin(ctx, syls, tgt, add_bos=True, add_eos=True)


def _ascii_ratio(text: str) -> float:
    if not text:
        return 0.0
    sample = text[:400]
    return sum(1 for ch in sample if ord(ch) < 128) / len(sample)


def _extract_en_row(grp: str, row: dict, field: str) -> str:
    if grp == "wildchat_en":
        lang = str(row.get("language", "")).strip().lower()
        if lang and not lang.startswith("en"):
            return ""
    if grp == "multiwoz22":
        turns = row.get("turns")
        if isinstance(turns, dict):
            utts = turns.get("utterance") or []
            if isinstance(utts, list):
                txt = "\n".join(str(u).strip() for u in utts if isinstance(u, str) and u.strip())
                return txt if _ascii_ratio(txt) >= 0.85 else ""
        return ""
    val = row.get(field)
    if isinstance(val, str):
        txt = val.strip()
        return txt if _ascii_ratio(txt) >= 0.85 else ""
    if isinstance(val, list):
        parts = []
        for t in val:
            if isinstance(t, dict):
                c = t.get("content") or t.get("text") or ""
                if isinstance(c, str) and c.strip():
                    parts.append(c.strip())
            elif isinstance(t, str) and t.strip():
                parts.append(t.strip())
        txt = "\n".join(parts)
        return txt if _ascii_ratio(txt) >= 0.85 else ""
    return ""


def _extract_cmn_row(grp: str, row: dict) -> str:
    if grp in ("zhihu_qa", "lccc", "cwt2", "fineweb2", "wildchat", "dianping", "kdconv", "xhs_chasm", "bilibili"):
        items = _v9_extract_opt_a(grp, row)
        return items[0][0] if items else ""
    if grp == "oasst2_zh":
        if str(row.get("lang", "")).lower().startswith("zh"):
            return str(row.get("text", "")).strip()
        return ""
    return str(row.get("text", "")).strip()


def build_stage1b_val_blocker() -> set[str]:
    """Build normalized-text hash guard so ZERO held-out val sentences or IME probes leak into training."""
    blocked: set[str] = set()
    for _, txt in STAGE1B_HELD_OUT_VAL:
        blocked.add(normalize_for_isolation(txt))
    for ctx, good, bad in IME_RERANK_PROBES + EXTRA_STAGE1B_IME_PROBES:
        blocked.add(normalize_for_isolation(ctx + good))
        blocked.add(normalize_for_isolation(ctx + bad))
    return blocked


def _raw_stage1b_stream(
    tok: SongyanUnifiedTokenizer,
    isolator: EvalIsolator,
    py_vit: VerifiedPhoneticViterbi | None,
    val_blocker: set[str],
    batch_size: int,
    seq_len: int,
    cmn_ratio: float = 0.68,
    pinyin_prob: float = 0.30,
    everyday_csw_jsonl: Path | None = None,
    github_csw_jsonl: Path | None = None,
    default_max_epochs: int = 4,
    resume_step: int = 0,
) -> Iterator[torch.Tensor]:
    from datasets import load_dataset

    base_seed = 20261215 + int(resume_step) * 7919
    rng = random.Random(base_seed)
    # Each entry: [grp, repo, opener_fn, iterator, weight, epochs_done, max_epochs]
    cmn_pools: list[list[Any]] = []
    en_pools: list[list[Any]] = []

    def _make_hf_opener(
        repo: str, cfg: str | None, split: str, dfiles: dict | None, rev: str | None, src_idx: int
    ):
        ep_box = [0]

        def _open():
            ep_idx = ep_box[0]
            ep_box[0] += 1
            kw: dict[str, Any] = {"split": split, "streaming": True}
            if rev:
                kw["revision"] = rev
            if dfiles:
                ds = load_dataset(repo, data_files=dfiles, **kw)
            elif cfg:
                ds = load_dataset(repo, cfg, **kw)
            else:
                ds = load_dataset(repo, **kw)
            # Shard + buffer shuffle keyed by resume_step & epoch so resumes never re-read row 0..N
            shuf_seed = base_seed + src_idx * 131 + ep_idx * 9973
            try:
                ds = ds.shuffle(seed=shuf_seed, buffer_size=2048)
            except Exception:
                pass
            return iter(ds)

        return _open

    for src_i, (grp, repo, cfg, split, dfiles, rev, w) in enumerate(STAGE1B_V9_CMN_SPECS):
        assert not is_blacklisted_source(repo), f"Blacklisted source: {repo}"
        opener = _make_hf_opener(repo, cfg, split, dfiles, rev, src_i)
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                it = opener()
                max_ep = STAGE1B_MAX_SOURCE_EPOCHS.get(grp, default_max_epochs)
                cmn_pools.append([grp, repo, opener, it, w, 0, max_ep])
                print(f"[stage1b-data] Connected CMN stream: {grp} ({repo}) w={w} max_epochs={max_ep}", flush=True)
                last_err = None
                break
            except Exception as e:
                last_err = e
                time.sleep(2.0 * (attempt + 1))
        if last_err is not None:
            print(f"[stage1b-data] Skipping CMN {grp} ({repo}): {str(last_err)[:90]}", flush=True)

    # Direct HTTP HPLT 3.0 cmn_Hant (CC0-1.0)
    hplt_opener = lambda: iter_hplt3_zst_stream(HPLT3_CMN_HANT_MAP_URL, max_epochs=3, seed=base_seed + 41)
    cmn_pools.append(["hplt3_cmn_hant", "HPLT/HPLT3.0:cmn_Hant", hplt_opener, hplt_opener(), 0.05, 0, 3])

    # Everyday lifestyle / office / consumer CN-EN CSW text (75% of dedicated CSW weight)
    if everyday_csw_jsonl is not None and everyday_csw_jsonl.is_file():
        ev_lines: list[str] = []
        for l in everyday_csw_jsonl.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not l.strip():
                continue
            try:
                raw_t = str(json.loads(l).get("text", ""))
            except Exception:
                continue
            cleaned = clean_github_csw_text(raw_t)
            if len(cleaned) >= 12:
                ev_lines.append(cleaned)
        if ev_lines:
            max_ev_ep = STAGE1B_MAX_SOURCE_EPOCHS.get("everyday_csw", 6)

            def _make_ev_opener(pool=ev_lines):
                ep_b = [0]

                def _open():
                    shuffled = list(pool)
                    random.Random(base_seed + 17 + ep_b[0] * 997 + len(shuffled)).shuffle(shuffled)
                    ep_b[0] += 1
                    for t in shuffled:
                        yield {"text": t}

                return _open

            ev_opener = _make_ev_opener()
            cmn_pools.append(["everyday_csw", "everyday_permissive_csw", ev_opener, ev_opener(), 0.055, 0, max_ev_ep])
            print(
                f"[stage1b-data] Mounted {len(ev_lines):,} everyday lifestyle/office CSW texts (w=0.055, cap={max_ev_ep} epochs)",
                flush=True,
            )

    # Optional local crawled GitHub MIT/Apache-2.0 CN-EN dev CSW text (25% of dedicated CSW weight)
    if github_csw_jsonl is not None and github_csw_jsonl.is_file():
        gh_lines: list[str] = []
        for l in github_csw_jsonl.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not l.strip():
                continue
            try:
                raw_t = str(json.loads(l).get("text", ""))
            except Exception:
                continue
            cleaned = clean_github_csw_text(raw_t)
            if len(cleaned) >= 16:
                gh_lines.append(cleaned)
        if gh_lines:
            max_gh_ep = STAGE1B_MAX_SOURCE_EPOCHS.get("github_csw", 6)

            def _make_gh_opener(pool=gh_lines):
                ep_b = [0]

                def _open():
                    shuffled = list(pool)
                    random.Random(base_seed + 31 + ep_b[0] * 997 + len(shuffled)).shuffle(shuffled)
                    ep_b[0] += 1
                    for t in shuffled:
                        yield {"text": t}

                return _open

            gh_opener = _make_gh_opener()
            cmn_pools.append(["github_csw", "github_permissive_csw", gh_opener, gh_opener(), 0.020, 0, max_gh_ep])
            print(
                f"[stage1b-data] Mounted {len(gh_lines):,} cleaned GitHub MIT/Apache-2.0 CSW texts (w=0.020, cap={max_gh_ep} epochs)",
                flush=True,
            )

    for en_i, (grp, repo, cfg, rev, field, w) in enumerate(STAGE1B_EN_SPECS):
        assert not is_blacklisted_source(repo), f"Blacklisted source: {repo}"
        opener = _make_hf_opener(repo, cfg, "train", None, rev, 100 + en_i)
        last_err_en: Exception | None = None
        for attempt in range(3):
            try:
                it = opener()
                max_ep = STAGE1B_MAX_SOURCE_EPOCHS.get(grp, default_max_epochs)
                en_pools.append([grp, repo, opener, it, w, 0, max_ep, field])
                print(f"[stage1b-data] Connected EN stream: {grp} ({repo}) w={w} max_epochs={max_ep}", flush=True)
                last_err_en = None
                break
            except Exception as e:
                last_err_en = e
                time.sleep(2.0 * (attempt + 1))
        if last_err_en is not None:
            print(f"[stage1b-data] Skipping EN {grp} ({repo}): {str(last_err_en)[:90]}", flush=True)

    assert cmn_pools and en_pools
    buf: list[int] = []
    src_tok_counts: dict[str, int] = {}
    src_err_counts: dict[str, int] = {}
    batches_yielded = 0
    while True:
        batch_rows: list[list[int]] = []
        while len(batch_rows) < batch_size:
            while len(buf) < seq_len:
                is_cmn = rng.random() < cmn_ratio
                pools = cmn_pools if is_cmn else en_pools
                weights = [p[4] for p in pools]
                if sum(weights) <= 0.0:
                    # Only reopen large web corpora (never small colloquial sets) if everything exhausted
                    for p in pools:
                        if p[0] not in STAGE1B_MAX_SOURCE_EPOCHS:
                            p[4] = 0.1
                            p[3] = p[2]()
                    weights = [p[4] for p in pools]
                idx = rng.choices(range(len(pools)), weights=weights, k=1)[0]
                entry = pools[idx]
                grp, repo = entry[0], entry[1]
                try:
                    row = next(entry[3])
                except StopIteration:
                    entry[5] += 1
                    if entry[5] >= entry[6]:
                        entry[4] = 0.0
                        print(f"[stage1b-cap] Source '{grp}' hit repeat cap ({entry[6]} epochs) -> muted.", flush=True)
                    else:
                        entry[3] = entry[2]()
                    continue
                except Exception:
                    src_err_counts[grp] = src_err_counts.get(grp, 0) + 1
                    if src_err_counts[grp] % 10 == 1:
                        try:
                            entry[3] = entry[2]()
                        except Exception:
                            pass
                    continue

                if is_cmn:
                    txt = row if isinstance(row, str) else _extract_cmn_row(grp, row)
                    if len(txt) < 12:
                        continue
                else:
                    txt = _extract_en_row(grp, row, entry[7])
                    if len(txt) < 16:
                        continue

                norm_t = normalize_for_isolation(txt[:512])
                if norm_t in val_blocker:
                    continue
                leaked, _ = isolator.is_leaked(txt[:512], source_tag=repo)
                if leaked:
                    continue

                if is_cmn:
                    ids = maybe_viterbi_pinyin_dual_task(txt[:640], tok, py_vit, rng, prob=pinyin_prob)
                else:
                    ids = tok.encode(txt[:640], add_bos=True, add_eos=True)
                src_tok_counts[grp] = src_tok_counts.get(grp, 0) + len(ids)
                buf.extend(ids)
            batch_rows.append(buf[:seq_len])
            del buf[:seq_len]
        batches_yielded += 1
        if batches_yielded % 1000 == 0:
            tot_t = max(1, sum(src_tok_counts.values()))
            top_s = sorted(src_tok_counts.items(), key=lambda x: -x[1])[:8]
            mix_str = ", ".join(f"{k}:{100.0*v/tot_t:.1f}%" for k, v in top_s)
            print(f"[stage1b-mix] microbatches={batches_yielded} top_sources=[{mix_str}] errs={sum(src_err_counts.values())}", flush=True)
        yield torch.tensor(batch_rows, dtype=torch.long)


@torch.inference_mode()
def run_stage1b_validation(
    model: SongyanOmniV10,
    tok: SongyanUnifiedTokenizer,
    py_vit: VerifiedPhoneticViterbi | None,
    device: torch.device,
    *,
    amp_dtype: torch.dtype = torch.bfloat16,
    max_seq_len: int = 256,
) -> dict[str, float]:
    """Disjoint held-out eval: val_ce (cmn/en/csw/ime), ime_rerank_acc, mean_abs_logZ, spec_cmn/en."""
    model.eval()
    use_amp = (device.type == "cuda" and amp_dtype == torch.bfloat16)
    nll_by_cat: dict[str, list[float]] = {}
    z_abs_vals: list[float] = []
    p_cmn_on_cjk: list[float] = []
    p_en_on_ascii: list[float] = []

    val_rng = random.Random(20261215)
    for cat, txt in STAGE1B_HELD_OUT_VAL:
        ids = tok.encode(txt, add_bos=True, add_eos=True)[:max_seq_len]
        if len(ids) < 3:
            continue
        t = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(input_ids=t, top_k=1)
        logits = out["logits"][:, :-1, :].float()
        targets = t[:, 1:]
        nll = float(F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1), reduction="sum").item())
        ntok = int(targets.numel())
        for k in (cat, "all"):
            acc = nll_by_cat.setdefault(k, [0.0, 0.0])
            acc[0] += nll
            acc[1] += ntok
        z_abs_vals.append(float(torch.logsumexp(logits, dim=-1).abs().mean().item()))

        # Track router specialization on final layer
        st_last = out["router_stats"][-1]
        probs = st_last["probs"][0]
        tgts = infer_token_lang_targets(t[0])
        if (tgts == 0).any():
            p_cmn_on_cjk.append(float(probs[tgts == 0, 0].mean().item()))
        if (tgts == 1).any():
            p_en_on_ascii.append(float(probs[tgts == 1, 1].mean().item()))

        # Also evaluate IME Pinyin dual-task CE on Mandarin validation sentences
        if cat == "cmn" and py_vit is not None:
            dt_ids = maybe_viterbi_pinyin_dual_task(txt, tok, py_vit, val_rng, prob=1.0)[:max_seq_len]
            if IME_PY_ID in dt_ids and IME_HZ_ID in dt_ids and len(dt_ids) >= 4:
                td = torch.tensor([dt_ids], dtype=torch.long, device=device)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    dout = model(input_ids=td, top_k=1)
                dlogits = dout["logits"][:, :-1, :].float()
                dtgts = td[:, 1:]
                # Score Hanzi target positions after <ime_hz>
                hz_pos = dt_ids.index(IME_HZ_ID)
                if hz_pos < len(dt_ids) - 1:
                    sub_l = dlogits[:, hz_pos:, :]
                    sub_t = dtgts[:, hz_pos:]
                    dnll = float(F.cross_entropy(sub_l.reshape(-1, VOCAB_SIZE), sub_t.reshape(-1), reduction="sum").item())
                    dacc = nll_by_cat.setdefault("ime", [0.0, 0.0])
                    dacc[0] += dnll
                    dacc[1] += int(sub_t.numel())

    # Expanded held-out IME homophone & CN-EN CSW reranking accuracy
    all_probes = IME_RERANK_PROBES + EXTRA_STAGE1B_IME_PROBES
    wins = 0
    for ctx, good, bad in all_probes:
        ctx_ids = tok.encode(ctx, add_bos=True, add_eos=False)
        good_ids = tok.encode(good)
        bad_ids = tok.encode(bad)

        def _score(cand_ids: list[int]) -> float:
            full = torch.tensor([(ctx_ids + cand_ids)[:max_seq_len]], dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(input_ids=full, top_k=1)
            logits = out["logits"][0].float()
            lp = F.log_softmax(logits, dim=-1)
            start = len(ctx_ids) - 1
            sc = 0.0
            for k, tid in enumerate(cand_ids):
                if start + k < logits.size(0):
                    sc += float(lp[start + k, tid].item())
                    z_abs_vals.append(abs(float(torch.logsumexp(logits[start + k], dim=-1).item())))
            return sc

        if _score(good_ids) > _score(bad_ids):
            wins += 1

    model.train()
    res: dict[str, float] = {
        "val_ce": round(nll_by_cat["all"][0] / max(nll_by_cat["all"][1], 1.0), 4),
        "ime_rerank_acc": round(100.0 * wins / len(all_probes), 1),
        "mean_abs_logZ": round(sum(z_abs_vals) / max(len(z_abs_vals), 1), 4),
        "spec_cmn_pct": round(100.0 * sum(p_cmn_on_cjk) / max(len(p_cmn_on_cjk), 1), 1),
        "spec_en_pct": round(100.0 * sum(p_en_on_ascii) / max(len(p_en_on_ascii), 1), 1),
    }
    for cat in ("cmn", "en", "csw", "ime"):
        if cat in nll_by_cat and nll_by_cat[cat][1] > 0:
            res[f"val_ce_{cat}"] = round(nll_by_cat[cat][0] / nll_by_cat[cat][1], 4)
    return res


def _build_ckpt_payload(
    model: SongyanOmniV10,
    opt: PartitionedMuonAdamW,
    step: int,
    qat_active: bool,
    metrics: dict[str, Any],
    tracker: OverfitGuardTracker,
) -> dict[str, Any]:
    return {
        "stage": "stage1b",
        "master_dtype": "float32",
        "step": step,
        "qat_active": qat_active,
        "config": asdict(model.cfg),
        "model_state_dict": model.state_dict(),
        "muon_state": opt.muon.state_dict() if opt.muon is not None else None,
        "adamw_state": opt.adamw.state_dict() if opt.adamw is not None else None,
        "metrics": metrics,
        "overfit_tracker": tracker.state_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--from-scratch", action="store_true", help="Initialize fresh FP32 v10-L unified Stage 1 model from scratch.")
    parser.add_argument("--stage1a-ckpt", default="/content/drive/MyDrive/songyan_v10/stage1/stage1_pre_qat.pt")
    parser.add_argument("--resume", action="store_true", help="Resume from stage1b_latest.pt (or --resume-ckpt) and extend cleanly.")
    parser.add_argument("--resume-ckpt", default="")
    parser.add_argument("--word-py-tsv", default=str(ROOT / "artifacts" / "v10" / "v9_word_py.tsv.gz"))
    parser.add_argument("--everyday-csw-jsonl", default="/content/drive/MyDrive/songyan_v10/stage1b_data/everyday_csw_text.jsonl")
    parser.add_argument("--github-csw-jsonl", default="/content/drive/MyDrive/songyan_v10/stage1b_data/github_csw_text.jsonl")
    parser.add_argument("--total-steps", type=int, default=20000)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--muon-lr", type=float, default=1e-3)
    parser.add_argument("--adamw-lr", type=float, default=4e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--z-weight-bf16", type=float, default=1e-4)
    parser.add_argument("--z-weight-cooldown", type=float, default=5e-4)
    parser.add_argument("--route-sup-weight", type=float, default=0.05)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--early-stop-patience", type=int, default=0, help="Optional early stop after N worse evals (0 = warn only at 3).")
    parser.add_argument("--rollback-to-best-on-stop", action="store_true", default=True)
    parser.add_argument("--out-dir", default="/content/artifacts_v10/stage1b")
    parser.add_argument("--drive-dir", default="/content/drive/MyDrive/songyan_v10/stage1b")
    parser.add_argument("--no-compile", action="store_true", help="Disable torch.compile on Transformer blocks")
    parser.add_argument("--ce-chunk-size", type=int, default=2048, help="Token chunk size for fused chunked LM-head CE+Z-loss")
    args = parser.parse_args()

    if torch.cuda.is_available() and not args.smoke:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    tok = SongyanUnifiedTokenizer.load(ROOT / "artifacts" / "v10" / "tokenizer_v10.json")
    isolator = EvalIsolator.load(ROOT / "artifacts" / "v10" / "eval_isolator_v10.json")
    assert tok.vocab_size == VOCAB_SIZE
    for _, repo, *_ in STAGE1B_V9_CMN_SPECS:
        assert not is_blacklisted_source(repo), f"Blacklisted source: {repo}"
    for _, repo, *_ in STAGE1B_EN_SPECS:
        assert not is_blacklisted_source(repo), f"Blacklisted source: {repo}"
    assert is_blacklisted_source("TaurenMountain/WenetSpeech-Formal"), "WenetSpeech-Formal MUST be blacklisted!"

    py_tsv = resolve_lexicon_path(args.word_py_tsv, "v9_word_py.tsv.gz")
    py_vit = None
    if py_tsv is not None:
        if args.smoke:
            py_vit = VerifiedPhoneticViterbi(
                {
                    "今天": (("jin", "tian"), -1.0),
                    "天气": (("tian", "qi"), -1.0),
                    "不错": (("bu", "cuo"), -1.0),
                    "下班": (("xia", "ban"), -1.0),
                    "路上": (("lu", "shang"), -1.0),
                    "堵车": (("du", "che"), -1.0),
                },
                frozenset(tok.pinyin_to_id.keys()),
            )
        else:
            py_vit = VerifiedPhoneticViterbi.from_tsv(py_tsv, frozenset(tok.pinyin_to_id.keys()))
            print(f"[stage1b] Loaded {len(py_vit.word_syls):,} Qwen3.5+Unihan Viterbi pinyin readings ({py_tsv})", flush=True)
    elif not args.smoke:
        raise FileNotFoundError(
            "Missing v9_word_py.tsv.gz! Expected locally or at /content/drive/MyDrive/songyan_v10/artifacts/v9_word_py.tsv.gz"
        )

    device = torch.device("cuda" if torch.cuda.is_available() and not args.smoke else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and not args.smoke) else torch.float32
    val_blocker = build_stage1b_val_blocker()

    if args.smoke:
        args.total_steps = 6
        args.warmup_steps = 2
        args.grad_accum = 1
        args.batch_size = 4
        args.seq_len = 32
        args.eval_every = 3
        args.save_every = 3
        args.out_dir = str(ROOT / ".scratch" / "stage1b_smoke")
        args.drive_dir = ""

        # Verify Viterbi dual-task + GitHub CSW hygiene guard (Spot-check #3)
        dt_ids = maybe_viterbi_pinyin_dual_task("今天天气不错。", tok, py_vit, random.Random(7), prob=1.0)
        assert IME_PY_ID in dt_ids and IME_HZ_ID in dt_ids, f"Missing pinyin dual-task markers: {dt_ids}"
        dirty_gh = "| 🇨🇳 中文 | 🐞 Bug |\n1. First item\nException at Foo.java:4919\n我们用 Docker 部署了 API 服务。"
        assert clean_github_csw_text(dirty_gh) == "我们用 Docker 部署了 API 服务。"

        # Simulate legacy Stage 1A pure-BF16 checkpoint WITHOUT lm_head_bias to verify strict=False init!
        cfg = make_stage1_config(smoke=True)
        legacy_m = SongyanOmniV10(cfg, with_speech_adapter=False)
        legacy_sd = {k: v for k, v in legacy_m.state_dict().items() if k != "lm_head_bias"}
        legacy_p = Path(args.out_dir) / "mock_stage1a_step19000.pt"
        legacy_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"step": 19000, "qat_active": False, "config": asdict(cfg), "model_state_dict": legacy_sd}, legacy_p)
        model, ckpt = load_omni_checkpoint(legacy_p, device=device, amp_dtype=amp_dtype, require_pre_qat=True)
        assert abs(float(model.lm_head_bias.item()) - (-math.log(VOCAB_SIZE))) < 1e-4
        assert model.lm_head_bias.dtype == torch.float32
    else:
        out_dir_check = Path(args.out_dir)
        drive_dir_check = Path(args.drive_dir) if args.drive_dir else None
        resume_p = resolve_existing_checkpoint(
            [
                args.resume_ckpt,
                out_dir_check / "stage1b_latest.pt" if args.resume else "",
                (drive_dir_check / "stage1b_latest.pt") if (args.resume and drive_dir_check) else "",
            ]
        )
        if resume_p is not None:
            model, ckpt = load_omni_checkpoint(resume_p, device=device, amp_dtype=amp_dtype, require_pre_qat=False)
            print(f"[stage1b] Resuming Stage 1B from {resume_p} (step={ckpt.get('step')})", flush=True)
        elif args.from_scratch:
            cfg = make_stage1_config(smoke=False)
            model = SongyanOmniV10(cfg, with_speech_adapter=False).to(device=device, dtype=torch.float32)
            woken = wake_asleep_bf16_modules(model)
            ckpt = {}
            print(
                f"[stage1b] Initialized FRESH FP32 unified v10-L ({model.parameter_summary()['total_params']/1e6:.1f}M params) | "
                f"lm_head_bias={model.lm_head_bias.item():.4f} | woke={woken} | muon_lr={args.muon_lr} adamw_lr={args.adamw_lr} wd={args.weight_decay}",
                flush=True,
            )
        else:
            model, ckpt = load_omni_checkpoint(args.stage1a_ckpt, device=device, amp_dtype=amp_dtype, require_pre_qat=True)
            print(
                f"[stage1b] Loaded Stage 1A pure-BF16 checkpoint (step={ckpt.get('step')}) | "
                f"lm_head_bias={model.lm_head_bias.item():.4f}",
                flush=True,
            )

    ensure_fp32_critical_params(model)
    opt = PartitionedMuonAdamW(model, muon_lr=args.muon_lr, adamw_lr=args.adamw_lr, weight_decay=args.weight_decay)
    bal = GlobalBatchBalanceAccumulator()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(args.drive_dir) if (args.drive_dir and not args.smoke) else None
    tracker = OverfitGuardTracker(
        metric_name="val_ce",
        lower_is_better=True,
        min_delta=1e-3,
        warn_patience=3,
        stop_patience=args.early_stop_patience,
        history_path=out_dir / "stage1b_eval_history.jsonl",
    )

    start_step = 0
    qat_active = False
    if (not args.smoke) and ckpt.get("stage") == "stage1b":
        start_step = int(ckpt.get("step", 0))
        qat_active = bool(ckpt.get("qat_active", False))
        if ckpt.get("master_dtype") == "float32":
            if opt.muon is not None and ckpt.get("muon_state") is not None:
                opt.muon.load_state_dict(ckpt["muon_state"])
            if opt.adamw is not None and ckpt.get("adamw_state") is not None:
                opt.adamw.load_state_dict(ckpt["adamw_state"])
            tracker.load_state_dict(ckpt.get("overfit_tracker", {}))
        else:
            # Upgrading from legacy pure-BF16 checkpoint -> fresh FP32 optimizer states + wake trapped Engram/mHC!
            woken = wake_asleep_bf16_modules(model)
            print(
                f"[stage1b] Upgraded legacy BF16 ckpt (step={start_step}) -> FP32 master weights + BF16 autocast! "
                f"Woke trapped modules: {woken}; reset optimizer & val tracker cleanly.",
                flush=True,
            )
        model.set_qat(enabled=qat_active, bits=model.cfg.qat_bits)

    if args.smoke:
        g = torch.Generator().manual_seed(20261215)

        def _smoke_stream():
            while True:
                ids_c = torch.randint(CHAR_START, CHAR_START + 1500, (args.batch_size // 2, args.seq_len), generator=g)
                ids_e = torch.randint(ASCII_START + 95, ASCII_START + 1500, (args.batch_size - args.batch_size // 2, args.seq_len), generator=g)
                ids = torch.cat([ids_c, ids_e], dim=0)
                ids[:, 0] = BOS_ID
                ids[:, -1] = EOS_ID
                yield ids.to(device)

        stream = _smoke_stream()
    else:
        raw_it = _raw_stage1b_stream(
            tok,
            isolator,
            py_vit,
            val_blocker,
            args.batch_size,
            args.seq_len,
            everyday_csw_jsonl=Path(args.everyday_csw_jsonl) if args.everyday_csw_jsonl else None,
            github_csw_jsonl=Path(args.github_csw_jsonl) if args.github_csw_jsonl else None,
            resume_step=start_step,
        )
        stream = start_prefetch_stream(raw_it, device=device, maxsize=32)

    qat_start = int(args.total_steps * 0.80)
    if (not args.smoke) and (not args.no_compile) and device.type == "cuda":
        if model.compile_blocks(mode="default"):
            print("[stage1b-perf] Enabled in-place torch.compile on all 24 SongyanOmniBlocks + fused chunked CE/Z-loss + batched Muon NS5 + fused AdamW!", flush=True)

    # Serialized async Drive uploader so GPU never stalls at 0% waiting for Google Drive FUSE I/O!
    _drive_q: queue.Queue[tuple[Path, Path, str, int] | None] = queue.Queue()

    def _drive_sync_worker() -> None:
        while True:
            item = _drive_q.get()
            if item is None:
                _drive_q.task_done()
                break
            src_p, dst_p, tag_s, st_n = item
            try:
                if src_p.is_file() and dst_p.parent.is_dir():
                    tmp_d = dst_p.with_suffix(dst_p.suffix + ".tmp")
                    shutil.copy2(src_p, tmp_d)
                    tmp_d.replace(dst_p)
                    print(f"  [{tag_s}-drive] Async synced {dst_p.name} (step={st_n}) -> {dst_p}", flush=True)
            except Exception as exc:
                print(f"  [{tag_s}-drive-warn] Async sync failed for {dst_p.name}: {exc}", flush=True)
            finally:
                _drive_q.task_done()

    _drive_thread = threading.Thread(target=_drive_sync_worker, daemon=True)
    _drive_thread.start()

    def _queue_drive_sync(src_p: Path, dst_name: str, tag_s: str, st_n: int) -> None:
        if drive_dir is not None and drive_dir.is_dir():
            _drive_q.put((src_p, drive_dir / dst_name, tag_s, st_n))

    t0 = time.time()
    last_metrics: dict[str, Any] = {}
    stopped_early = False

    # Initial baseline validation right after Stage 1A handoff (verifies lm_head_bias -> |log(Z)| < 0.5 immediately!)
    if start_step == 0:
        init_eval = run_stage1b_validation(model, tok, py_vit, device, max_seq_len=min(256, model.cfg.max_seq_len))
        print(f"[stage1b-eval] step=0 (handoff) {init_eval}", flush=True)
        if args.smoke:
            assert init_eval["mean_abs_logZ"] < 0.5, f"Expected initial |log(Z)| < 0.5 with lm_head_bias, got {init_eval}"

    for step in range(start_step + 1, args.total_steps + 1):
        if (not qat_active) and step > qat_start:
            qat_active = True
            model.set_qat(enabled=True, bits=4)
            print(
                f"[stage1b] Step {step}: ENABLED unified QuEST H_32 Q4_G32 QAT + elevated z_weight={args.z_weight_cooldown}!",
                flush=True,
            )

        lr_scale = cosine_warmup_lr_scale(step, args.total_steps, warmup_steps=args.warmup_steps, min_scale=0.08)
        opt.set_lr_scale(lr_scale, args.muon_lr, args.adamw_lr)
        z_w = args.z_weight_cooldown if qat_active else args.z_weight_bf16

        opt.zero_grad()
        bal.reset()
        ce_acc = z_acc = lb_acc = rsup_acc = 0.0
        use_amp = (device.type == "cuda" and amp_dtype == torch.bfloat16)
        for _ in range(args.grad_accum):
            ids = next(stream)
            lang_tgts = infer_token_lang_targets(ids)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(input_ids=ids, top_k=1, return_logits=False)
                hidden_shift = out["hidden"][:, :-1, :]
                targets = ids[:, 1:]
                ce, z = model.fused_chunked_ce_and_z_loss(
                    hidden_shift, targets, ignore_index=PAD_ID, chunk_size=args.ce_chunk_size
                )
                lb = bal.micro_loss_and_accumulate(out["router_stats"], valid_mask=(ids != PAD_ID))
                # Zero-sync branchless router supervision (eliminates 25x/micro-batch GPU->CPU syncs!)
                valid_lt = lang_tgts != -100
                valid_f = valid_lt.float()
                safe_lt = torch.where(valid_lt, lang_tgts, torch.zeros_like(lang_tgts))
                denom_lt = valid_f.sum().clamp(min=1.0)
                rsup = torch.stack(
                    [
                        (-st["probs"].clamp(min=1e-6).log().gather(-1, safe_lt.unsqueeze(-1)).squeeze(-1) * valid_f).sum()
                        / denom_lt
                        for st in out["router_stats"]
                    ]
                ).mean()
                loss_micro = (ce + z_w * z + 0.01 * lb + args.route_sup_weight * rsup) / float(args.grad_accum)
            loss_micro.backward()
            ce_acc += float(ce.item()) / float(args.grad_accum)
            z_acc += float(z.item()) / float(args.grad_accum)
            lb_acc += float(lb.item()) / float(args.grad_accum)
            rsup_acc += float(rsup.item()) / float(args.grad_accum)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        train_ema = tracker.update_train_loss(ce_acc)

        last_metrics = {
            "ce": round(ce_acc, 4),
            "train_ce_ema": round(train_ema, 4),
            "z_loss": round(z_acc, 4),
            "z_weight": z_w,
            "lr_scale": round(lr_scale, 4),
            "qat_active": float(qat_active),
        }
        if args.smoke or step % 50 == 0 or step == args.total_steps:
            print(
                f"[stage1b] step={step}/{args.total_steps} ce={ce_acc:.4f} (ema={train_ema:.4f}) "
                f"z={z_acc:.4f} z_w={z_w} lr_s={lr_scale:.3f} qat={int(qat_active)} ({time.time()-t0:.1f}s)",
                flush=True,
            )

        need_best = False
        if step % args.eval_every == 0 or step == args.total_steps:
            probe = run_stage1b_validation(model, tok, py_vit, device, max_seq_len=min(256, model.cfg.max_seq_len))
            ev_state = tracker.record_eval(
                step, probe["val_ce"], val_ce_for_gap=probe["val_ce"], metrics=probe, tag="stage1b"
            )
            last_metrics.update(probe)
            last_metrics["train_val_gap"] = ev_state["train_val_gap"]
            last_metrics["best_val_ce"] = round(ev_state["best_val"], 4)
            print(
                f"[stage1b-eval] step={step} val_ce={probe['val_ce']:.4f} (best={ev_state['best_val']:.4f}@{ev_state['best_step']}) "
                f"gap={ev_state['train_val_gap']:+.4f} ime_acc={probe['ime_rerank_acc']}% |logZ|={probe['mean_abs_logZ']:.4f} "
                f"spec=({probe['spec_cmn_pct']}%/{probe['spec_en_pct']}%) worse={ev_state['consecutive_worse']}",
                flush=True,
            )
            need_best = bool(ev_state["is_best"])
            if ev_state["should_stop"]:
                stopped_early = True
                print(
                    f"[stage1b] Early-stopping at step={step} (best_val_ce={ev_state['best_val']:.4f} @ step={ev_state['best_step']}).",
                    flush=True,
                )

        need_latest = (step % args.save_every == 0) or (step == args.total_steps)
        if need_best or need_latest:
            # Serialize ONCE to fast local NVMe, copy locally if both needed (~0.8s), and sync to Drive asynchronously!
            payload = _build_ckpt_payload(model, opt, step, qat_active, last_metrics, tracker)
            if need_latest:
                atomic_save_checkpoint(out_dir / "stage1b_latest.pt", payload, drive_dir=None, tag="stage1b")
                _queue_drive_sync(out_dir / "stage1b_latest.pt", "stage1b_latest.pt", "stage1b", step)
                if need_best:
                    tmp_b = out_dir / "stage1b_best.pt.tmp"
                    shutil.copy2(out_dir / "stage1b_latest.pt", tmp_b)
                    tmp_b.replace(out_dir / "stage1b_best.pt")
                    _queue_drive_sync(out_dir / "stage1b_best.pt", "stage1b_best.pt", "stage1b-best", step)
            else:
                atomic_save_checkpoint(out_dir / "stage1b_best.pt", payload, drive_dir=None, tag="stage1b-best")
                _queue_drive_sync(out_dir / "stage1b_best.pt", "stage1b_best.pt", "stage1b-best", step)
            del payload

        if stopped_early:
            break

    # Wait for any in-flight async Drive sync before finalization
    _drive_q.put(None)
    _drive_q.join()

    if stopped_early and args.rollback_to_best_on_stop and (out_dir / "stage1b_best.pt").is_file():
        best_blob = torch.load(out_dir / "stage1b_best.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(best_blob["model_state_dict"], strict=True)
        print(f"[stage1b] Rolled back model weights to stage1b_best.pt (step={best_blob.get('step')})!", flush=True)

    final_step = step if "step" in locals() else start_step
    atomic_save_checkpoint(
        out_dir / "stage1b_final.pt",
        _build_ckpt_payload(model, opt, final_step, qat_active, last_metrics, tracker),
        drive_dir=drive_dir,
        tag="stage1b-final",
    )
    if not args.smoke:
        # Mirror to stage1_final.pt for seamless Stage 2 default path compatibility
        shutil.copy2(out_dir / "stage1b_final.pt", out_dir / "stage1_final.pt")
        if drive_dir is not None and drive_dir.is_dir():
            dtmp = drive_dir / "stage1_final.pt.tmp"
            shutil.copy2(out_dir / "stage1_final.pt", dtmp)
            dtmp.replace(drive_dir / "stage1_final.pt")
    else:
        assert qat_active is True
        assert (out_dir / "stage1b_best.pt").is_file()
        assert (out_dir / "stage1b_latest.pt").is_file()
        assert (out_dir / "stage1b_final.pt").is_file()
        assert (out_dir / "stage1b_eval_history.jsonl").is_file()
        print(
            f"[stage1b-smoke] PASS! strict=False Stage1A->lm_head_bias + disjoint val + best/final ckpt + "
            f"GitHub CSW hygiene + unified QAT verified (val_ce={last_metrics.get('val_ce')}, "
            f"|logZ|={last_metrics.get('mean_abs_logZ')})."
        )


if __name__ == "__main__":
    main()
