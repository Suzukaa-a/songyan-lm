"""Compact hybrid IME tokenizer: CJK char-level + ASCII/English subwords + UTF-8 byte fallback.

Design goals:
1. 100% lossless UTF-8 round-trip (every byte 0..255 has a dedicated token ID 4..259).
2. CJK characters are single-character tokens -> maximal KV-cache prefix sharing across IME candidates.
3. High-frequency ASCII/English/tech subwords (case-sensitive) -> compact 1-2 token representation
   for code-switching (e.g. 'token', 'refresh', 'API', 'iOS', 'Android', 'PR').
4. Identical, deterministic greedy longest-match encoding in both Python and zero-dependency C++.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
from typing import Iterable

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
BYTE_OFFSET = 4  # raw UTF-8 bytes 0..255 -> IDs 4..259
BASE_VOCAB_START = 260

# Core punctuation, digits, and high-value tech/English terms always seeded into vocab.
SEED_ASCII_TOKENS = [
    " ", "  ", "\n", "\t",
    # Common English words & tech terms for CN-EN code-switching
    "the", "to", "of", "and", "in", "is", "for", "on", "with", "that", "this",
    "it", "be", "are", "as", "at", "by", "from", "or", "an", "not", "can",
    "you", "we", "I", "my", "your", "our", "me", "us", "he", "she", "they",
    "have", "has", "had", "do", "does", "did", "will", "would", "should",
    "get", "set", "add", "run", "use", "make", "need", "want", "know", "see",
    "ok", "OK", "yes", "no", "hi", "hello", "thanks", "please", "sorry",
    # Dev / Tech / AI / Mobile terms frequently mixed into Chinese
    "AI", "LLM", "API", "SDK", "UI", "UX", "PR", "MR", "CI", "CD", "QA", "PM",
    "OS", "CPU", "GPU", "RAM", "ROM", "SSD", "URL", "URI", "HTTP", "HTTPS",
    "JSON", "YAML", "XML", "SQL", "HTML", "CSS", "JS", "TS", "ID", "IP", "DNS",
    "SSH", "TLS", "SSL", "JWT", "OAuth", "OAuth2", "UTF", "EOF", "OOM", "P95",
    "iOS", "macOS", "Android", "Linux", "Windows", "Chrome", "Safari",
    "Python", "Swift", "Kotlin", "Rust", "Java", "Go", "C++", "React", "Vue",
    "Git", "git", "GitHub", "Docker", "k8s", "Redis", "MySQL", "Nginx",
    "OpenAI", "Claude", "Gemini", "DeepSeek", "Qwen", "Llama", "GPT", "ChatGPT",
    "token", "tokens", "prompt", "model", "agent", "context", "cache", "kv",
    "bug", "fix", "test", "build", "deploy", "release", "commit", "merge",
    "branch", "push", "pull", "clone", "diff", "log", "logs", "debug", "trace",
    "error", "warning", "crash", "timeout", "retry", "async", "sync", "thread",
    "server", "client", "backend", "frontend", "app", "App", "web", "cloud",
    "data", "file", "path", "dir", "config", "env", "key", "value", "list",
    "map", "dict", "json", "code", "script", "tool", "plugin", "service",
    "login", "logout", "auth", "refresh", "expired", "status", "version",
    "update", "upgrade", "install", "download", "upload", "import", "export",
    "check", "review", "issue", "demo", "beta", "alpha", "prod", "dev", "local",
    "online", "offline", "open", "close", "start", "stop", "reset", "clear",
    "input", "output", "text", "word", "char", "byte", "size", "limit", "max",
    "min", "avg", "top", "score", "rank", "loss", "train", "eval", "batch",
    "layer", "head", "dim", "norm", "quant", "int8", "fp16", "bf16", "mmap",
    "WeChat", "iPhone", "iPad", "Mac", "MacBook", "Apple", "Google", "Meta",
    "Bilibili", "GitHub", "YouTube", "Twitter", "Slack", "Notion", "Figma",
    "PDF", "PPT", "Excel", "Word", "VSCode", "Xcode", "Gradle", "CMake",
    "WiFi", "VIP", "offer", "DDL", "email", "BGM", "vlog", "HR", "KPI",
    "SOP", "link", "CEO", "VPN", "FAQ", "DIY", "APP",
    # Common English subword pieces (prefixes/suffixes)
    "ing", "tion", "ment", "ness", "able", "ible", "er", "ed", "es", "ly",
    "re", "un", "pre", "pro", "de", "in", "im", "con", "com", "ex", "sub",
    "inter", "auto", "multi", "micro", "super", "over", "under", "out",
    "ch", "sh", "th", "ph", "wh", "qu", "ck", "ng", "st", "tr", "pr", "br",
    "cr", "dr", "fr", "gr", "pl", "bl", "cl", "fl", "gl", "sl", "sp", "sw",
    "al", "an", "ar", "at", "ea", "ee", "el", "en", "et", "ic", "id", "il",
    "ir", "it", "le", "ll", "nd", "nt", "ol", "on", "oo", "op", "or", "ot",
    "ou", "ow", "ra", "ri", "ro", "se", "si", "ss", "ta", "te", "ti", "to",
    "tt", "ul", "um", "up", "ur", "us", "ut", "ve", "wa", "wi",
    # Common digits & multi-char punctuation
    "00", "10", "20", "24", "25", "26", "30", "50", "100", "2024", "2025", "2026",
    "...", "->", "=>", "::", "://", "==", "!=", ">=", "<=", "--", "__",
]

SEED_UNICODE_CHARS = (
    "，。！？、；：“”‘’（）《》【】—…·～￥"
    "「」『』〈〉〔〕〖〗—–―…"
    "℃℉%‰°±×÷≈≠≤≥→←↑↓"
)

_ASCII_WORD_RE = re.compile(r"[A-Za-z0-9_]+")


class SongyanTokenizer:
    """Fast deterministic hybrid tokenizer with identical Python and C++ behavior."""

    def __init__(self, id_to_bytes: list[bytes]) -> None:
        self.id_to_bytes: list[bytes] = list(id_to_bytes)
        self.vocab_size: int = len(self.id_to_bytes)
        self.unicode_char_to_id: dict[str, int] = {}
        self.ascii_trie: dict[bytes, int] = {}
        self.max_ascii_len: int = 1

        for tid in range(BASE_VOCAB_START, self.vocab_size):
            b = self.id_to_bytes[tid]
            if not b:
                continue
            if b[0] < 0x80 and all(x < 0x80 for x in b):
                self.ascii_trie[b] = tid
                if len(b) > self.max_ascii_len:
                    self.max_ascii_len = len(b)
            else:
                try:
                    ch = b.decode("utf-8")
                    if len(ch) == 1:
                        self.unicode_char_to_id[ch] = tid
                except UnicodeDecodeError:
                    pass

    @classmethod
    def train_from_texts(
        cls,
        texts: Iterable[str],
        vocab_size: int = 8192,
        target_ascii_tokens: int = 2200,
    ) -> "SongyanTokenizer":
        """Build a balanced CJK-char + ASCII/EN-subword + byte-fallback vocabulary."""
        unicode_counts: Counter[str] = Counter()
        ascii_word_counts: Counter[str] = Counter()
        ascii_sub_counts: Counter[str] = Counter()

        for text in texts:
            if not text:
                continue
            for ch in text:
                o = ord(ch)
                if o >= 0x80:
                    unicode_counts[ch] += 1
            for m in _ASCII_WORD_RE.finditer(text):
                w = m.group(0)
                if 2 <= len(w) <= 16:
                    ascii_word_counts[w] += 1
                    # Also count 2-4 char subwords for generalization
                    lw = w.lower()
                    for n in (2, 3, 4):
                        for i in range(0, len(lw) - n + 1):
                            ascii_sub_counts[lw[i : i + n]] += 1

        id_to_bytes: list[bytes] = [
            b"<pad>",
            b"<bos>",
            b"<eos>",
            b"<unk>",
        ] + [bytes([i]) for i in range(256)]
        seen: set[bytes] = set(id_to_bytes)

        def add_token(b: bytes) -> bool:
            if len(id_to_bytes) >= vocab_size or b in seen or len(b) == 0:
                return False
            seen.add(b)
            id_to_bytes.append(b)
            return True

        # 1. Seed essential Unicode punctuation
        for ch in SEED_UNICODE_CHARS:
            add_token(ch.encode("utf-8"))

        # 2. Seed essential ASCII/English/Tech tokens (length >= 2, since length 1 is in byte table)
        ascii_added = 0
        for tok in SEED_ASCII_TOKENS:
            b = tok.encode("ascii")
            if len(b) >= 2 and add_token(b):
                ascii_added += 1

        # 3. Fill remaining ASCII/English budget with top frequent words & subwords
        ascii_budget = target_ascii_tokens
        word_quota = int(ascii_budget * 0.75)
        for w, _ in ascii_word_counts.most_common(word_quota * 2):
            if ascii_added >= word_quota:
                break
            b = w.encode("ascii", errors="ignore")
            if len(b) >= 2 and add_token(b):
                ascii_added += 1

        for sub, _ in ascii_sub_counts.most_common(ascii_budget * 2):
            if ascii_added >= ascii_budget:
                break
            b = sub.encode("ascii", errors="ignore")
            if len(b) >= 2 and add_token(b):
                ascii_added += 1

        # 4. Fill remaining slots with top frequent non-ASCII Unicode chars (CJK + punct)
        for ch, _ in unicode_counts.most_common(vocab_size * 2):
            if len(id_to_bytes) >= vocab_size:
                break
            add_token(ch.encode("utf-8"))

        # 5. If still under vocab_size (e.g. tiny corpus), fill with common CJK range U+4E00..U+9FFF
        cp = 0x4E00
        while len(id_to_bytes) < vocab_size and cp <= 0x9FFF:
            add_token(chr(cp).encode("utf-8"))
            cp += 1

        return cls(id_to_bytes)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        """Deterministic encoding matching the C++ runtime byte-for-byte."""
        out: list[int] = []
        if add_bos:
            out.append(BOS_ID)

        raw = text.encode("utf-8")
        n = len(raw)
        i = 0
        ascii_trie = self.ascii_trie
        max_al = self.max_ascii_len
        uch_map = self.unicode_char_to_id

        while i < n:
            b0 = raw[i]
            if b0 < 0x80:
                # Greedy longest match in ASCII table (length >= 2)
                best_len = 0
                best_id = -1
                limit = min(max_al, n - i)
                # Stop at first non-ASCII byte
                for l in range(limit, 1, -1):
                    seg = raw[i : i + l]
                    tid = ascii_trie.get(seg)
                    if tid is not None:
                        best_len = l
                        best_id = tid
                        break
                if best_id >= 0:
                    out.append(best_id)
                    i += best_len
                else:
                    out.append(BYTE_OFFSET + b0)
                    i += 1
            else:
                # Determine UTF-8 sequence length
                if (b0 & 0xE0) == 0xC0:
                    seq_len = 2
                elif (b0 & 0xF0) == 0xE0:
                    seq_len = 3
                elif (b0 & 0xF8) == 0xF0:
                    seq_len = 4
                else:
                    seq_len = 1

                if i + seq_len <= n:
                    seg = raw[i : i + seq_len]
                    try:
                        ch = seg.decode("utf-8")
                        tid = uch_map.get(ch)
                        if tid is not None:
                            out.append(tid)
                            i += seq_len
                            continue
                    except UnicodeDecodeError:
                        pass
                # Byte fallback
                out.append(BYTE_OFFSET + b0)
                i += 1

        if add_eos:
            out.append(EOS_ID)
        return out

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        chunks: list[bytes] = []
        for tid in ids:
            if tid < 0 or tid >= self.vocab_size:
                continue
            if skip_special and tid < BYTE_OFFSET:
                continue
            chunks.append(self.id_to_bytes[tid])
        return b"".join(chunks).decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        payload = {
            "version": 1,
            "vocab_size": self.vocab_size,
            # Store as hex strings for lossless binary representation
            "tokens_hex": [b.hex() for b in self.id_to_bytes],
        }
        Path(path).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "SongyanTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        id_to_bytes = [bytes.fromhex(h) for h in payload["tokens_hex"]]
        return cls(id_to_bytes)
