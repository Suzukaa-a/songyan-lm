"""Shared audio/text hygiene, Cantonese-safe MER, and phonetic lexicon utilities for SongyanOmni v10.

Used across real speech harvesting, cross-vocoder synthesis + ASR filtering, YouTube CC-BY
crawling, Stage 1B colloquial/IME training, and Stage 2 Cantonese+Jyutping training.
"""

from __future__ import annotations

import gzip
import io
import math
from pathlib import Path
import re
import shutil
import subprocess
import unicodedata
from typing import Sequence

import numpy as np

from songyan_omni.eval_isolator import count_cantonese_leak_chars

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]{2,}")
_PUNCT_RE = re.compile(
    r"[\s\.,!?;:\"'`~\-—–…\(\)\[\]\{\}《》「」『』【】、，。！？；：·•/\\|@#$%^&*+=<>]+"
)
_MER_TOK_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?|[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]")
_PURE_CJK_RE = re.compile(r"^[\u4e00-\u9fff]+$")

# Built-in Traditional -> Simplified fallback mapping covering high-frequency HK/TW characters
# so Cantonese-safe MER and Mandarin ASR t2s normalization work cleanly even without OpenCC installed.
_T2S_PAIRS: tuple[tuple[str, str], ...] = (
    ("這們來個時國會說點開關門問題經濟產業應該對錯還沒有為麼裡從讓給與及或但因所雖經現剛後今早晚週錢萬億兩幾多少長高舊壞真醜遠難易貴熱紅黃藍綠銀鐵電網腦手機體學習語書話聽讀寫畫買賣進退車馬飛船廠館樓廳房間園場邊頭臉眼耳鼻嘴聲氣風雲雨雪陽熱冷暖涼動靜開始結束變化成長發展進步幫助照顧關心喜歡愛戀討厭高興開心難過擔心害怕生氣感謝起係請問麻煩等待馬以明昨星禮拜鐘塊元百千雙隻條張件套組批類種樣式號版層級段節章篇頁行字詞句音調韻",
     "这们来个时国会说点开关门问题经济产业应该对错还没有为么里从让给与及或但因所虽经现刚后今早晚周钱万亿两几多少长高旧坏真丑远难易贵热红黄蓝绿银铁电网脑手机体学习语书话听读写画买卖进退车马飞船厂馆楼厅房间园场边头脸眼耳鼻嘴声气风云雨雪阳热冷暖凉动静开始结束变化成长发展进步帮助照顾关心喜欢爱恋讨厌高兴开心难过担心害怕生气感谢起系请问麻烦等待马以明昨星礼拜钟块元百千双只条张件套组批类种样式号版层级段节章篇页行字词句音调韵"),
    ("簡單無趕專義務樂鄉親僅僕價優兒黨蘭興養內冊軍農決況淨準減創劃劇劉辦務勵勸區醫華協衛歷壓厭參臺員啟喚嗎嘆響嚴圍圓圖團堅報處備複夠夾奪獎奧婦媽孫寧實審寬寶寵導壽將尋爾屬歲島幣帥師帳帶幹廣庫廟廢異棄強彈歸當錄憶憂態懷懶戲戰戶撲擴掃揚換損搖搶攝擺擬據擠攜擇擊擋擁撥數敵斷暢暫曆曉術殺雜權楊極構標檢樹橋歐殘匯漢沖溝溫測滿漸潔潛潤漲灣濟燈靈災爐煉煙燒營爭爺牆獨獲獸獻環畢療監盤盡眾著睜確碼離稱積穩窮競筆築範籃級紀約純紙紛細終絕絡統絲綜維緊綿線練總績織繞繪繼續羅罰罷聯聰職肅勝腳脫臨舉艦艱藝莊葉藏藥蘇虛虧蟲補裝製見規視覺覽觀觸計訂認討訓議訊記講許論設訪證評識譯試詩詳誤誰課調談諾變貝負財責賢敗貨質販貪貧購貫貸費貼貿賀資賞賴賺賽贊贈贏趙趨跡躍軌軒軟較載輕輔輛輝輩輪輯輸轉辭達違連遲適選遺邁運遞郵鄭鄰釋針銅鍋鍵鎖鎮鏡鑑閃閉閒陰陳陸險隨隱際霧頁頂項順須預領頻額顏願顯飄飯飲飾飽驅駐駕驗騎騙騷魚鮮鳥雞鳴麗麥麵齊齒齡龍龜",
     "简单无赶专义务乐乡亲仅仆价优儿党兰兴养内册军农决况净准减创划剧刘办务励劝区医华协卫历压厌参台员启唤吗叹响严围圆图团坚报处备复够夹夺奖奥妇妈孙宁实审宽宝宠导寿将寻尔属岁岛币帅师帐带干广库庙废异弃强弹归当录忆忧态怀懒戏战户扑扩扫扬换损摇抢摄摆拟据挤携择击挡拥拨数敌断畅暂历晓术杀杂权杨极构标检树桥欧残汇汉冲沟温测满渐洁潜润涨湾济灯灵灾炉炼烟烧营争爷墙独获兽献环毕疗监盘尽众着睁确码离称积稳穷竞笔筑范篮级纪约纯纸纷细终绝络统丝综维紧绵线练总绩织绕绘继续罗罚罢联聪职肃胜脚脱临举舰艰艺庄叶藏药苏虚亏虫补装制见规视觉览观触计订认讨训议讯记讲许论设访证评识译试诗详误谁课调谈诺变贝负财责贤败货质贩贪贫购贯贷费贴贸贺资赏赖赚赛赞赠赢赵趋迹跃轨轩软较载轻辅辆辉辈轮辑输转辞达违连迟适选遗迈运递邮郑邻释针铜锅键锁镇镜鉴闪闭闲阴陈陆险随隐际雾页顶项顺须预领频额颜愿显飘饭饮饰饱驱驻驾验骑骗骚鱼鲜鸟鸡鸣丽麦面齐齿龄龙龟"),
)


def _build_t2s_map() -> dict[int, int]:
    mapping: dict[int, int] = {}
    for trad_s, simp_s in _T2S_PAIRS:
        assert len(trad_s) == len(simp_s), f"T2S length mismatch: {len(trad_s)} vs {len(simp_s)}"
        for tc, sc in zip(trad_s, simp_s):
            if tc != sc:
                mapping[ord(tc)] = ord(sc)
    return mapping


_T2S_MAP = _build_t2s_map()

# Cantonese <-> Standard Written Chinese semantic-parity substitutions applied ONLY when
# evaluating Cantonese (`lang == "yue"`) TTS/ASR round-trip parity against Mandarin-biased ASR
# (e.g. Whisper outputting written Chinese "不是"/"这里" for spoken HK Cantonese "唔係"/"呢度").
_YUE_SEMANTIC_PHRASE_PARITY: tuple[tuple[str, str], ...] = (
    ("唔係", "不是"),
    ("唔系", "不是"),
    ("係咪", "是不是"),
    ("系咪", "是不是"),
    ("即係", "就是"),
    ("即系", "就是"),
    ("點解", "为什么"),
    ("点解", "为什么"),
    ("乜嘢", "什么"),
    ("咩嘢", "什么"),
    ("邊度", "哪里"),
    ("边度", "哪里"),
    ("呢度", "这里"),
    ("嗰度", "那里"),
    ("聽日", "明天"),
    ("听日", "明天"),
    ("尋晚", "昨晚"),
    ("寻晚", "昨晚"),
    ("琴日", "昨天"),
    ("而家", "现在"),
    ("啱啱", "刚刚"),
    ("唔該", "麻烦"),
    ("唔该", "麻烦"),
    ("唔好", "不要"),
    ("唔使", "不用"),
    ("唔洗", "不用"),
    ("我哋", "我们"),
    ("你哋", "你们"),
    ("佢哋", "他们"),
    ("呢個", "这个"),
    ("呢个", "这个"),
    ("嗰個", "那个"),
    ("嗰个", "那个"),
    ("下晝", "下午"),
    ("下昼", "下午"),
    ("禮拜", "星期"),
    ("礼拜", "星期"),
    ("返工", "上班"),
    ("放工", "下班"),
    ("收工", "下班"),
    ("睇吓", "看一下"),
    ("睇下", "看一下"),
    ("傾下", "聊一下"),
    ("倾下", "聊一下"),
    ("整好", "做好"),
    ("搞掂", "搞定"),
    ("冇問題", "没问题"),
    ("冇问题", "没问题"),
    ("過咗期", "过期了"),
    ("过咗期", "过期了"),
)

_YUE_SEMANTIC_CHAR_PARITY = str.maketrans(
    {
        "佢": "他",
        "喺": "在",
        "唔": "不",
        "嘅": "的",
        "咗": "了",
        "冇": "没",
        "嘢": "事",
        "咁": "这",
        "係": "是",
        "系": "是",
        "個": "的",
        "个": "的",
        "啲": "些",
        "嗰": "那",
        "嚟": "来",
        "睇": "看",
        "搵": "找",
        "諗": "想",
        "瞓": "睡",
        "俾": "给",
        "畀": "给",
        "咩": "什",
        "蚊": "块",
        "哋": "们",
        "吓": "下",
        "喇": "啦",
        "㗎": "呀",
        "喎": "哦",
    }
)

_OPENCC_T2S = None
_OPENCC_TRIED = False


def to_simplified(text: str) -> str:
    """Convert Traditional Chinese to Simplified (uses OpenCC t2s if installed, else built-in map)."""
    global _OPENCC_T2S, _OPENCC_TRIED
    if not _OPENCC_TRIED:
        _OPENCC_TRIED = True
        try:
            import opencc  # type: ignore

            _OPENCC_T2S = opencc.OpenCC("t2s")
        except Exception:
            _OPENCC_T2S = None
    if _OPENCC_T2S is not None:
        return _OPENCC_T2S.convert(text)
    return text.translate(_T2S_MAP)


def is_wild_csw(text: str) -> bool:
    """Return True if text mixes CJK ideographs and >=2-char Latin words."""
    return bool(_CJK_RE.search(text) and _LATIN_WORD_RE.search(text))


def cjk_char_ratio(text: str) -> float:
    """Fraction of non-whitespace characters that are CJK ideographs."""
    compact = re.sub(r"\s+", "", text)
    if not compact:
        return 0.0
    return len(_CJK_RE.findall(compact)) / float(len(compact))


def _levenshtein(a: Sequence[str], b: Sequence[str]) -> int:
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if ai == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[m]


_SPACED_ACRONYM_RE = re.compile(r"(?<![a-z0-9])([a-z])(?:\s+([a-z])){1,6}(?![a-z0-9])")


def tokenize_for_mer(text: str, *, lang: str = "cmn", yue_semantic_parity: bool = False) -> list[str]:
    """Normalize and tokenize text into mixed CJK-char + English-word units for MER."""
    s = unicodedata.normalize("NFKC", text).strip().lower()
    if lang in ("yue", "cmn", "auto"):
        s = to_simplified(s)
    if yue_semantic_parity and lang == "yue":
        for src_p, dst_p in _YUE_SEMANTIC_PHRASE_PARITY:
            s = s.replace(src_p, dst_p)
        s = s.translate(_YUE_SEMANTIC_CHAR_PARITY)
        s = to_simplified(s)
    s = _PUNCT_RE.sub(" ", s)
    # Collapse ASR-spaced acronyms ("s p r" -> "spr", "a p i" -> "api") so valid CSW clips are not falsely rejected
    s = re.sub(r"(?<![a-z0-9])(?:[a-z]\s+){1,6}[a-z](?![a-z0-9])", lambda m: m.group(0).replace(" ", ""), s)
    return _MER_TOK_RE.findall(s)


def compute_normalized_mer(
    ref: str,
    hyp: str,
    *,
    lang: str = "cmn",
    yue_semantic_parity: bool = True,
) -> float:
    """Compute normalized Mixed Error Rate (CJK chars + Latin words).

    When `lang == "yue"` and `yue_semantic_parity=True`, takes the minimum of exact t2s MER and
    Cantonese<->written-Chinese semantic-parity MER so authentic Hong Kong Cantonese audio is not
    falsely rejected when an ASR model normalizes colloquial Cantonese into written Chinese.
    """
    r_exact = tokenize_for_mer(ref, lang=lang, yue_semantic_parity=False)
    h_exact = tokenize_for_mer(hyp, lang=lang, yue_semantic_parity=False)
    if not r_exact:
        return 0.0 if not h_exact else 1.0
    mer_exact = _levenshtein(r_exact, h_exact) / float(len(r_exact))
    if not (yue_semantic_parity and lang == "yue"):
        return mer_exact
    r_sem = tokenize_for_mer(ref, lang="yue", yue_semantic_parity=True)
    h_sem = tokenize_for_mer(hyp, lang="yue", yue_semantic_parity=True)
    if not r_sem:
        return mer_exact
    mer_sem = _levenshtein(r_sem, h_sem) / float(len(r_sem))
    return min(mer_exact, mer_sem)


def detect_repetition_hallucination(ref: str, hyp: str) -> tuple[bool, str]:
    """Detect ASR/TTS loop hallucinations, empty drops, and extreme length runaway."""
    hyp_clean = _PUNCT_RE.sub("", unicodedata.normalize("NFKC", hyp).strip().lower())
    ref_clean = _PUNCT_RE.sub("", unicodedata.normalize("NFKC", ref).strip().lower())
    if not hyp_clean:
        return (True, "empty_hyp") if ref_clean else (False, "")
    if ref_clean:
        ratio = len(hyp_clean) / float(max(len(ref_clean), 1))
        if ratio > 2.2 and len(hyp_clean) - len(ref_clean) >= 8:
            return True, f"length_runaway:{ratio:.2f}x"
        if ratio < 0.30 and len(ref_clean) >= 6:
            return True, f"length_truncated:{ratio:.2f}x"
    # Catch consecutive repeated substrings of length 2..10 repeated >= 3 times (e.g. "的好的好的好")
    if re.search(r"(.{2,10}?)\1{2,}", hyp_clean):
        m = re.search(r"(.{2,10}?)\1{2,}", hyp_clean)
        if m and m.group(0) not in ref_clean:
            return True, f"repeat_loop:{m.group(1)}"
    # Catch single character stuck >= 5 times when not in reference
    if re.search(r"(.)\1{4,}", hyp_clean):
        m = re.search(r"(.)\1{4,}", hyp_clean)
        if m and m.group(0) not in ref_clean:
            return True, f"char_loop:{m.group(1)}"
    return False, ""


def check_audio_hygiene(
    wav_16k: np.ndarray,
    *,
    min_dur: float = 0.6,
    max_dur: float = 18.0,
    min_rms: float = 0.003,
    max_clip_ratio: float = 0.05,
    min_snr_db: float = 5.0,
) -> tuple[bool, str, dict[str, float]]:
    """Validate 16 kHz mono float32 waveform for duration, RMS, clipping, and active-to-floor SNR."""
    n = len(wav_16k)
    dur = n / 16000.0
    if dur < min_dur:
        return False, "too_short", {"dur": dur}
    if dur > max_dur:
        return False, "too_long", {"dur": dur}
    if not np.isfinite(wav_16k).all():
        return False, "non_finite", {"dur": dur}

    rms = float(np.sqrt(np.mean(wav_16k * wav_16k))) if n else 0.0
    if rms < min_rms:
        return False, "low_rms", {"dur": dur, "rms": rms}

    clip_ratio = float(np.mean(np.abs(wav_16k) >= 0.995))
    if clip_ratio > max_clip_ratio:
        return False, "clipped", {"dur": dur, "rms": rms, "clip_ratio": clip_ratio}

    # Estimate speech-to-floor dynamic SNR on 50 ms frames (only reject flat static/hum when dur >= 1.5s)
    snr_db = 30.0
    frame_len = 800  # 50 ms @ 16 kHz
    n_frames = n // frame_len
    if n_frames >= 30:
        frames = wav_16k[: n_frames * frame_len].reshape(n_frames, frame_len)
        f_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        p90 = float(np.percentile(f_rms, 90))
        p10 = float(np.percentile(f_rms, 10))
        snr_db = 20.0 * math.log10((p90 + 1e-6) / (p10 + 1e-6))
        if p10 > 0.05 and snr_db < min_snr_db:
            return False, "low_snr_static", {"dur": dur, "rms": rms, "snr_db": snr_db}

    return True, "", {
        "dur": round(dur, 2),
        "rms": round(rms, 5),
        "clip_ratio": round(clip_ratio, 5),
        "snr_db": round(snr_db, 1),
    }


def decode_audio_bytes_16k(raw_b: bytes) -> np.ndarray | None:
    """Decode arbitrary audio bytes (MP3/OPUS/FLAC/WAV/M4A) to 16 kHz mono float32.

    Tries soundfile first, falling back seamlessly to ffmpeg pipe so libsndfile MP3/Opus bugs
    never crash ingestion.
    """
    if not raw_b:
        return None
    try:
        import soundfile as sf  # type: ignore

        wav, sr = sf.read(io.BytesIO(raw_b), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if sr != 16000:
            try:
                from scipy.signal import resample_poly  # type: ignore

                g = math.gcd(sr, 16000)
                wav = resample_poly(wav, 16000 // g, sr // g).astype(np.float32, copy=False)
            except Exception:
                import librosa  # type: ignore

                wav = librosa.resample(wav, orig_sr=sr, target_sr=16000).astype(np.float32, copy=False)
        return wav
    except Exception:
        try:
            p = subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                    "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", "16000", "pipe:1",
                ],
                input=raw_b,
                capture_output=True,
                check=True,
                timeout=20,
            )
            arr = np.frombuffer(p.stdout, dtype=np.float32)
            return arr.copy() if len(arr) else None
        except Exception:
            return None


def encode_flac_16k(wav_16k: np.ndarray) -> bytes:
    """Encode 16 kHz mono float32 waveform to PCM_16 FLAC bytes (ffmpeg fallback if soundfile absent)."""
    clipped = np.clip(wav_16k, -1.0, 1.0).astype(np.float32, copy=False)
    try:
        import soundfile as sf  # type: ignore

        buf = io.BytesIO()
        sf.write(buf, clipped, 16000, format="FLAC", subtype="PCM_16")
        return buf.getvalue()
    except Exception:
        pcm16 = (clipped * 32767.0).astype("<i2").tobytes()
        p = subprocess.run(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                "-f", "s16le", "-ar", "16000", "-ac", "1", "-i", "pipe:0",
                "-f", "flac", "pipe:1",
            ],
            input=pcm16,
            capture_output=True,
            check=True,
            timeout=20,
        )
        return p.stdout


def mirror_file_atomic(local_path: Path, local_root: Path, drive_root: Path) -> bool:
    """Atomically mirror a completed local artifact/shard to Google Drive when mounted."""
    if not drive_root.parent.parent.is_dir():
        return False
    try:
        rel = local_path.relative_to(local_root)
    except ValueError:
        return False
    if local_root.resolve() == drive_root.resolve():
        return False
    dst = drive_root / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(local_path, tmp)
    tmp.replace(dst)
    return True


class VerifiedPhoneticViterbi:
    """Word-level Viterbi phonetic converter for Mandarin Pinyin or Cantonese Jyutping.

    Loads compact `word\\tsyl1 syl2...\\tlog_weight` TSV/TSV.GZ lexicons (zero external pypinyin/
    ToJyutping runtime dependency) and strictly validates every syllable against `valid_syllables`.
    """

    def __init__(
        self,
        word_syls: dict[str, tuple[tuple[str, ...], float]],
        valid_syllables: frozenset[str],
        max_word_len: int = 6,
    ) -> None:
        self.word_syls = word_syls
        self.valid_syllables = valid_syllables
        self.max_word_len = max_word_len

    @classmethod
    def from_tsv(cls, path: str | Path, valid_syllables: frozenset[str]) -> "VerifiedPhoneticViterbi":
        word_syls: dict[str, tuple[tuple[str, ...], float]] = {}
        max_len = 1
        p = Path(path)
        opener = gzip.open if p.suffix == ".gz" else open
        with opener(p, "rt", encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                w, syl_s, lw_s = parts[0], parts[1], parts[2]
                syls = tuple(syl_s.split(" "))
                if len(syls) != len(w) or not all(s in valid_syllables for s in syls):
                    continue
                lw = float(lw_s)
                prev = word_syls.get(w)
                if prev is None or lw > prev[1]:
                    word_syls[w] = (syls, lw)
                    if len(w) > max_len:
                        max_len = len(w)
        return cls(word_syls, valid_syllables, max_word_len=min(6, max_len))

    def convert(self, text: str) -> list[str] | None:
        """Segment pure-CJK span via Viterbi DP and return toneless syllable list."""
        n = len(text)
        if n == 0 or not _PURE_CJK_RE.fullmatch(text):
            return None
        ws = self.word_syls
        max_l = self.max_word_len
        dp = [-1e18] * (n + 1)
        back: list[tuple[int, tuple[str, ...]] | None] = [None] * (n + 1)
        dp[0] = 0.0
        for i in range(n):
            base = dp[i]
            if base <= -1e17:
                continue
            for j in range(i + 1, min(n, i + max_l) + 1):
                rec = ws.get(text[i:j])
                if rec is not None:
                    sc = base + rec[1]
                    if sc > dp[j]:
                        dp[j] = sc
                        back[j] = (i, rec[0])
        if dp[n] <= -1e17:
            return None
        chunks: list[tuple[str, ...]] = []
        pos = n
        while pos > 0:
            step = back[pos]
            if step is None:
                return None
            prev_i, syls = step
            chunks.append(syls)
            pos = prev_i
        chunks.reverse()
        out: list[str] = []
        for c in chunks:
            out.extend(c)
        return out if len(out) == n else None


_SPEAKER_TAG_PREFIX_RE = re.compile(r"^(?:\s*<[^>]{1,20}>:\s*)+")
_SPEAKER_TAG_INLINE_RE = re.compile(r"(?:^|\s)<Speaker\d+>:\s*", re.IGNORECASE)
_LEADING_BULLET_RE = re.compile(r"^(?:\*\s+\*\s*|[-•*]+\s+)")
_PLAY_SCRIPT_DIR_RE = re.compile(r"(?:\[[^\]]{3,}\]|\[Exeunt\b|Dramatis\s+Person)", re.IGNORECASE)
_CODE_LINE_REF_RE = re.compile(r"\.(?:java|py|cc|cpp|cxx|h|hpp|go|ts|tsx|js|jsx|rs|kt|swift):\d+\b", re.IGNORECASE)
_NUMBERED_LIST_LINE_RE = re.compile(r"^\s*\d+\.\s+")
_FORUM_VOTE_LINE_RE = re.compile(r"^\s*\d+\s*(?:like|dislike|讚|赞|回覆|回复)s?\s*$", re.IGNORECASE)


def resolve_lexicon_path(path: str | Path, filename: str) -> Path | None:
    """Resolve a phonetic lexicon from local path first, then Google Drive shared artifacts."""
    for cand in (
        Path(path),
        Path("/content/drive/MyDrive/songyan_v10/artifacts") / filename,
    ):
        if cand.is_file():
            return cand
    return None


def strip_asr_speaker_tags(text: str) -> str:
    """Strip speaker-tag prefixes such as `<Speaker1>: ` (MNSC) or `<S1>: ` from ASR transcripts."""
    s = _SPEAKER_TAG_PREFIX_RE.sub("", text)
    s = _SPEAKER_TAG_INLINE_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def normalize_asr_transcript(text: str, lang: str) -> str:
    """Clean ASR transcript: strip speaker tags/bullets, drop play scripts, and t2s `cmn`.

    Mandarin (`lang == "cmn"`) targets from TW/HK sources (CV22 zh-TW, CV25 zh-TW, synth_regional_cmn)
    are normalized to Simplified Chinese via OpenCC `t2s` (or built-in fallback), while Cantonese
    (`lang == "yue"`) is preserved in authentic Traditional HK Chinese.
    """
    s = strip_asr_speaker_tags(text)
    s = _LEADING_BULLET_RE.sub("", s).strip()
    if lang == "en" and s and _PLAY_SCRIPT_DIR_RE.search(s):
        return ""
    if lang == "cmn" and s:
        s = to_simplified(s)
    return s


def clean_github_csw_text(text: str) -> str:
    """Filter Markdown tables (`|`), stack line refs (`Foo.java:4919`), and numbered list prefixes."""
    kept: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "|" in line:
            continue
        if _CODE_LINE_REF_RE.search(line):
            continue
        if _NUMBERED_LIST_LINE_RE.match(line):
            continue
        kept.append(line)
    return "\n".join(kept).strip()


def clean_hk_yue_text(text: str) -> str:
    """Strip forum vote-counter lines (e.g. `1519 Like`, `210 Dislike`, `32 讚`) from HK Cantonese text."""
    kept: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _FORUM_VOTE_LINE_RE.match(line):
            continue
        kept.append(line)
    return "\n".join(kept).strip()


def is_clean_cantonese_guard(text: str, lang: str) -> bool:
    """Reject Mandarin targets that leak exclusive Cantonese characters."""
    if lang == "cmn" and count_cantonese_leak_chars(text) > 0:
        return False
    return True
