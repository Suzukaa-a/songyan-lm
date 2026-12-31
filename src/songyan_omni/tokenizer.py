"""Songyan's 24,576-row keyboard and speech vocabulary.

Legacy v10 layout:
  [0, 32)         : 32 control tokens (<pad>, <bos>, <eos>, <unk>, <ctx_*>, <audio_*>,
                    <lang_*>, <verbatim>, <smooth>, <ctc_blank>, <ime_*>, reserved ctrl)
  [32, 288)       : 256 raw UTF-8 byte fallback tokens (100% lossless round-trip)
  [288, 14088)    : 13,800 single-character Unicode tokens (CJK Simplified/Traditional,
                    HKSCS/Cantonese, Japanese Hiragana/Katakana/Joyo Shinjitai, punct/symbols)
  [14088, 22088)  : 8,000 case-sensitive ASCII/English & tech subwords
  [22088, 23288)  : 1,200 phonetic syllable tokens (\\t\\x1ep:<py>, \\t\\x1ej:<jp>, \\t\\x1er:<romaji>)
  [23288, 24576)  : 1,288 fixed reserved ID slots (masked out until assigned)

In v11, wordpieces replace the character and ASCII ranges. Training frequencies
determine segmentation costs. Raw keystrokes use one byte per key.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from collections.abc import Iterable, Sequence

# Exact fixed vocabulary boundaries (Day-1 locked)
VOCAB_SIZE = 24_576

CTRL_START = 0
CTRL_COUNT = 32
LAYOUT_TOKEN = {"full_pinyin": 30, "flypy": 31}
BYTE_OFFSET = 32
BYTE_COUNT = 256
CHAR_START = 288
CHAR_COUNT = 13_800
ASCII_START = 14_088
ASCII_COUNT = 8_000
PHONETIC_START = 22_088
PHONETIC_COUNT = 1_200
RESERVED_START = 23_288
RESERVED_COUNT = 1_288

assert RESERVED_START + RESERVED_COUNT == VOCAB_SIZE

# Fixed control token IDs [0..31]
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
CTX_START_ID = 4
CTX_END_ID = 5
AUDIO_START_ID = 6
AUDIO_END_ID = 7
LANG_AUTO_ID = 8
LANG_CMN_ID = 9
LANG_EN_ID = 10
LANG_YUE_ID = 11
LANG_JA_ID = 12
VERBATIM_ID = 13
SMOOTH_ID = 14
CTC_BLANK_ID = 15
IME_CTX_ID = 16
IME_PY_ID = 17
IME_JP_ID = 18
IME_ROMAJI_ID = 19
IME_HZ_ID = 20

CONTROL_TOKENS: tuple[str, ...] = (
    "<pad>",
    "<bos>",
    "<eos>",
    "<unk>",
    "<ctx_start>",
    "<ctx_end>",
    "<audio_start>",
    "<audio_end>",
    "<lang_auto>",
    "<lang_cmn>",
    "<lang_en>",
    "<lang_yue>",
    "<lang_ja>",
    "<verbatim>",
    "<smooth>",
    "<ctc_blank>",
    "<ime_ctx>",
    "<ime_py>",
    "<ime_jp>",
    "<ime_romaji>",
    "<ime_hz>",
    *(f"<ctrl_{i}>" for i in range(21, CTRL_COUNT)),
)
assert len(CONTROL_TOKENS) == CTRL_COUNT

# Phonetic prefix namespace isolated from normal text & Engram n-grams.
# All-ASCII starting with '\t\x1e' so C++ IME output filters reject them automatically.
PHONETIC_PREFIX = "\t\x1e"
PY_PREFIX = "\t\x1ep:"
JP_PREFIX = "\t\x1ej:"
ROMAJI_PREFIX = "\t\x1er:"

# Canonical 413 toneless Mandarin Pinyin syllables (exact parity with songyan-lm v9).
MANDARIN_SYLLABLES_413: tuple[str, ...] = (
    "a", "ai", "an", "ang", "ao", "ba", "bai", "ban", "bang", "bao", "bei", "ben", "beng", "bi", "bian", "biao",
    "bie", "bin", "bing", "bo", "bu", "ca", "cai", "can", "cang", "cao", "ce", "cen", "ceng", "cha", "chai", "chan",
    "chang", "chao", "che", "chen", "cheng", "chi", "chong", "chou", "chu", "chua", "chuai", "chuan", "chuang",
    "chui", "chun", "chuo", "ci", "cong", "cou", "cu", "cuan", "cui", "cun", "cuo", "da", "dai", "dan", "dang",
    "dao", "de", "dei", "den", "deng", "di", "dia", "dian", "diao", "die", "ding", "diu", "dong", "dou", "du",
    "duan", "dui", "dun", "duo", "e", "ei", "en", "eng", "er", "fa", "fan", "fang", "fei", "fen", "feng", "fiao",
    "fo", "fou", "fu", "ga", "gai", "gan", "gang", "gao", "ge", "gei", "gen", "geng", "gong", "gou", "gu", "gua",
    "guai", "guan", "guang", "gui", "gun", "guo", "ha", "hai", "han", "hang", "hao", "he", "hei", "hen", "heng",
    "hong", "hou", "hu", "hua", "huai", "huan", "huang", "hui", "hun", "huo", "ji", "jia", "jian", "jiang", "jiao",
    "jie", "jin", "jing", "jiong", "jiu", "ju", "juan", "jue", "jun", "ka", "kai", "kan", "kang", "kao", "ke",
    "kei", "ken", "keng", "kong", "kou", "ku", "kua", "kuai", "kuan", "kuang", "kui", "kun", "kuo", "la", "lai",
    "lan", "lang", "lao", "le", "lei", "leng", "li", "lia", "lian", "liang", "liao", "lie", "lin", "ling", "liu",
    "lo", "long", "lou", "lu", "luan", "lun", "luo", "lv", "lve", "ma", "mai", "man", "mang", "mao", "me", "mei",
    "men", "meng", "mi", "mian", "miao", "mie", "min", "ming", "miu", "mo", "mou", "mu", "na", "nai", "nan",
    "nang", "nao", "ne", "nei", "nen", "neng", "ni", "nian", "niang", "niao", "nie", "nin", "ning", "niu", "nong",
    "nou", "nu", "nuan", "nun", "nuo", "nv", "nve", "o", "ou", "pa", "pai", "pan", "pang", "pao", "pei", "pen",
    "peng", "pi", "pian", "piao", "pie", "pin", "ping", "po", "pou", "pu", "qi", "qia", "qian", "qiang", "qiao",
    "qie", "qin", "qing", "qiong", "qiu", "qu", "quan", "que", "qun", "ran", "rang", "rao", "re", "ren", "reng",
    "ri", "rong", "rou", "ru", "rua", "ruan", "rui", "run", "ruo", "sa", "sai", "san", "sang", "sao", "se", "sen",
    "seng", "sha", "shai", "shan", "shang", "shao", "she", "shei", "shen", "sheng", "shi", "shou", "shu", "shua",
    "shuai", "shuan", "shuang", "shui", "shun", "shuo", "si", "song", "sou", "su", "suan", "sui", "sun", "suo",
    "ta", "tai", "tan", "tang", "tao", "te", "tei", "teng", "ti", "tian", "tiao", "tie", "ting", "tong", "tou",
    "tu", "tuan", "tui", "tun", "tuo", "wa", "wai", "wan", "wang", "wei", "wen", "weng", "wo", "wu", "xi", "xia",
    "xian", "xiang", "xiao", "xie", "xin", "xing", "xiong", "xiu", "xu", "xuan", "xue", "xun", "ya", "yan", "yang",
    "yao", "ye", "yi", "yin", "ying", "yo", "yong", "you", "yu", "yuan", "yue", "yun", "za", "zai", "zan", "zang",
    "zao", "ze", "zei", "zen", "zeng", "zha", "zhai", "zhan", "zhang", "zhao", "zhe", "zhei", "zhen", "zheng",
    "zhi", "zhong", "zhou", "zhu", "zhua", "zhuai", "zhuan", "zhuang", "zhui", "zhun", "zhuo", "zi", "zong", "zou",
    "zu", "zuan", "zui", "zun", "zuo",
)

# Canonical LSHK Jyutping toneless syllable inventory (665 attested Hong Kong Cantonese syllables).
_JYUTPING_ONSETS: tuple[str, ...] = (
    "", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "ng", "h", "gw", "kw", "w", "z", "c", "s", "j",
)
_JYUTPING_FINALS: tuple[str, ...] = (
    "aa", "aai", "aau", "aam", "aan", "aang", "aap", "aat", "aak",
    "a", "ai", "au", "am", "an", "ang", "ap", "at", "ak",
    "e", "ei", "eu", "em", "en", "eng", "ep", "et", "ek",
    "i", "iu", "im", "in", "ing", "ip", "it", "ik",
    "o", "oi", "ou", "on", "ong", "ot", "ok",
    "u", "ui", "un", "ung", "ut", "uk",
    "oe", "oeng", "oek", "oet",
    "eoi", "eon", "eot",
    "yu", "yun", "yut",
)

# High-frequency curated Cantonese Jyutping syllables + valid onset*final filter (<= 680 slots)
_JYUTPING_STANDALONE: tuple[str, ...] = ("m", "ng", "hm", "hng")

def _build_jyutping_inventory(max_count: int = 675) -> tuple[str, ...]:
    """Build deterministic canonical toneless LSHK Jyutping syllables within max_count."""
    # Phonotactically valid Cantonese finals per onset group (LSHK standard + colloquial HK)
    labial = {"b", "p", "m", "f"}
    labiovelar = {"gw", "kw", "w"}
    alveolar = {"d", "t", "n", "l"}
    sibilant = {"z", "c", "s"}
    velar = {"g", "k", "ng", "h"}
    palatal = {"j"}
    syllables: list[str] = list(_JYUTPING_STANDALONE)
    seen = set(syllables)

    # Disallowed labial-coda finals after labial/labiovelar onsets (dissimilation)
    labial_coda = {"aam", "aap", "am", "ap", "em", "ep", "im", "ip"}
    rounded_finals = {"o", "oi", "ou", "on", "ong", "ot", "ok", "u", "ui", "un", "ung", "ut", "uk",
                      "oe", "oeng", "oek", "oet", "eoi", "eon", "eot", "yu", "yun", "yut"}
    high_front = {"i", "iu", "im", "in", "ing", "ip", "it", "ik", "yu", "yun", "yut"}

    for onset in _JYUTPING_ONSETS:
        for final in _JYUTPING_FINALS:
            # Filter phonotactically impossible combinations to stay tight within budget
            if onset in labial and (final in labial_coda or final in {"yu", "yun", "yut", "oet", "eu", "em", "ep"}):
                if not (onset == "b" and final in {"oek"}):
                    continue
            if onset == "f" and final in {"e", "eu", "em", "ep", "en", "et", "i", "iu", "im", "in", "ing", "ip", "it", "ik",
                                          "oi", "on", "ot", "oe", "oeng", "oek", "oet", "eoi", "eon", "eot", "yu", "yun", "yut"}:
                continue
            if onset in labiovelar and (final in labial_coda or final in {"o", "oi", "ou", "on", "ong", "ot", "ok",
                                                                          "u", "ui", "un", "ung", "ut", "uk",
                                                                          "oe", "oeng", "oek", "oet", "eoi", "eon", "eot",
                                                                          "yu", "yun", "yut", "eu", "em", "ep", "iu", "im", "ip"}):
                if not (onset == "w" and final in {"u", "ui", "un", "ut", "o", "ok", "ong"}):
                    if not (onset in {"gw", "kw"} and final in {"o", "ok", "ong"}):
                        continue
            if onset in {"gw", "kw"} and final in {"i", "in", "ing", "it", "ik", "e", "ei", "en", "eng", "et", "ek"}:
                if not (onset == "gw" and final in {"i", "ik", "ing", "e", "eng"}):
                    if not (onset == "kw" and final in {"ik", "ing", "e"}):
                        continue
            if onset == "ng" and final in high_front | {"oe", "oeng", "oek", "oet", "eoi", "eon", "eot", "u", "ui", "un", "ut", "ung", "uk"}:
                continue
            if onset in palatal and final in {"a", "eu", "em", "ep", "en", "et", "o", "oi", "ou", "on", "ot", "u", "ui", "un", "ut",
                                              "eoi", "eon", "eot", "oet"}:
                if not (onset == "j" and final in {"o", "eoi", "eon", "eot"}):
                    continue
            if onset in velar - {"ng"} and final in {"yu", "yun", "yut", "oet", "eu", "em", "ep"}:
                if not (onset == "h" and final in {"yu", "yun", "yut", "eu"}):
                    continue
            if onset in alveolar and final in {"oet"}:
                continue
            if onset in sibilant and final in {"oet", "en"}:
                continue
            if onset == "" and final in {"a", "e", "oet", "oe", "oeng", "oek", "eoi", "eon", "eot", "yu", "yun", "yut",
                                         "i", "iu", "im", "in", "ing", "ip", "it", "ik", "u", "ui", "un", "ung", "ut", "uk"}:
                if final not in {"a", "e", "o", "oi", "ou", "on", "ong", "ot", "ok", "uk", "ung"}:
                    continue
            # Rare colloquial finals
            if final in {"en", "et", "em", "ep", "eu", "oet"} and onset not in {"", "d", "t", "n", "l", "g", "k", "h", "z", "c", "s", "m", "b", "p"}:
                continue
            syl = onset + final
            if syl not in seen:
                seen.add(syl)
                syllables.append(syl)

    # Always guarantee essential HK Cantonese colloquial syllables are present
    essential = (
        "aa", "aai", "aau", "aam", "aan", "aang", "aap", "aat", "aak",
        "ba", "baa", "baai", "baak", "baan", "baang", "baat", "baau", "bai", "bak", "ban", "bang", "bat", "bau",
        "be", "bei", "bek", "beng", "bi", "bik", "bin", "bing", "bit", "biu", "bo", "bok", "bong", "bou", "bu", "bui", "buk", "bun", "bung", "but",
        "caa", "caai", "caak", "caam", "caan", "caang", "caap", "caat", "caau", "cai", "cak", "cam", "can", "cang", "cap", "cat", "cau",
        "ce", "cek", "ceng", "ceoi", "ceon", "ceot", "ci", "cik", "cim", "cin", "cing", "cip", "cit", "ciu",
        "co", "coek", "coeng", "coi", "cok", "cong", "cou", "cuk", "cun", "cung", "cyu", "cyun", "cyut",
        "daa", "daai", "daak", "daam", "daan", "daap", "daat", "dai", "dak", "dam", "dan", "dang", "dap", "dat", "dau",
        "de", "dei", "dek", "deng", "deoi", "deon", "deot", "deu", "di", "dik", "dim", "din", "ding", "dip", "dit", "diu",
        "do", "doe", "doek", "doeng", "doi", "dok", "dong", "dou", "duk", "dun", "dung", "dyun", "dyut",
        "faa", "faai", "faan", "faat", "fai", "fan", "fang", "fat", "fau", "fe", "fei", "fo", "fok", "fong", "fu", "fui", "fuk", "fun", "fung", "fut",
        "gaa", "gaai", "gaak", "gaam", "gaan", "gaang", "gaap", "gaat", "gaau", "gai", "gak", "gam", "gan", "gang", "gap", "gat", "gau",
        "ge", "gei", "gek", "geng", "geoi", "gi", "gik", "gim", "gin", "ging", "gip", "git", "giu",
        "go", "goe", "goek", "goeng", "goi", "gok", "gong", "gou", "gu", "gui", "guk", "gun", "gung", "gut",
        "gwaa", "gwaai", "gwaan", "gwaang", "gwaat", "gwai", "gwan", "gwang", "gwat", "gwik", "gwing", "gwo", "gwok", "gwong",
        "haa", "haai", "haak", "haam", "haan", "haang", "haap", "haat", "haau", "hai", "hak", "ham", "han", "hang", "hap", "hat", "hau",
        "he", "hei", "hek", "heng", "heoi", "hik", "him", "hin", "hing", "hip", "hit", "hiu",
        "ho", "hoe", "hoeng", "hoi", "hok", "hong", "hou", "huk", "hung", "hyun", "hyut",
        "jaa", "jaak", "jaau", "jai", "jam", "jan", "jap", "jat", "jau", "je", "jeng", "jeoi", "jeon",
        "ji", "jik", "jim", "jin", "jing", "jip", "jit", "jiu", "jo", "joek", "joeng", "juk", "jung", "jyu", "jyun", "jyut",
        "kaa", "kaai", "kaak", "kaat", "kaau", "kai", "kak", "kam", "kan", "kang", "kap", "kat", "kau",
        "ke", "kei", "kek", "keng", "keoi", "kik", "kim", "kin", "king", "kip", "kit", "kiu",
        "ko", "koek", "koeng", "koi", "kok", "kong", "kou", "ku", "kui", "kuk", "kun", "kung", "kut",
        "kwaa", "kwaai", "kwaan", "kwaang", "kwai", "kwan", "kwik", "kwok", "kwong",
        "laa", "laai", "laak", "laam", "laan", "laang", "laap", "laat", "laau", "lai", "lak", "lam", "lan", "lang", "lap", "lat", "lau",
        "le", "lei", "lek", "leng", "leoi", "leon", "leot", "li", "lik", "lim", "lin", "ling", "lip", "lit", "liu",
        "lo", "loe", "loek", "loeng", "loi", "lok", "long", "lou", "luk", "lun", "lung", "lyun", "lyut",
        "m", "maa", "maai", "maak", "maan", "maang", "maat", "maau", "mai", "mak", "man", "mang", "mat", "mau",
        "me", "mei", "mek", "meng", "mi", "mik", "min", "ming", "mit", "miu", "mo", "mok", "mong", "mou", "mui", "muk", "mun", "mung", "mut",
        "naa", "naai", "naam", "naan", "naap", "naat", "naau", "nai", "nak", "nam", "nan", "nang", "nap", "nat", "nau",
        "ne", "nei", "nek", "neng", "neoi", "neon", "neot", "ng", "ngaa", "ngaai", "ngaak", "ngaam", "ngaan", "ngaang", "ngaap", "ngaat", "ngaau",
        "ngai", "ngak", "ngam", "ngan", "ngang", "ngap", "ngat", "ngau", "ngo", "ngoi", "ngok", "ngong", "ngou", "nguk", "ngung",
        "ni", "nik", "nim", "nin", "ning", "nip", "nit", "niu", "no", "noeng", "noi", "nok", "nong", "nou", "nuk", "nung", "nyun",
        "o", "oi", "ok", "on", "ong", "ou",
        "paa", "paai", "paak", "paan", "paang", "paat", "paau", "pai", "pak", "pan", "pang", "pat", "pau",
        "pe", "pei", "pek", "peng", "pi", "pik", "pin", "ping", "pit", "piu", "po", "pok", "pong", "pou", "pui", "puk", "pun", "pung", "put",
        "saa", "saai", "saak", "saam", "saan", "saang", "saap", "saat", "saau", "sai", "sak", "sam", "san", "sang", "sap", "sat", "sau",
        "se", "sei", "sek", "seng", "seoi", "seon", "seot", "si", "sik", "sim", "sin", "sing", "sip", "sit", "siu",
        "so", "soe", "soek", "soeng", "soi", "sok", "song", "sou", "suk", "sun", "sung", "syu", "syun", "syut",
        "taa", "taai", "taam", "taan", "taap", "taat", "tai", "tak", "tam", "tan", "tang", "tap", "tat", "tau",
        "te", "tei", "tek", "teng", "teoi", "teon", "ti", "tik", "tim", "tin", "ting", "tip", "tit", "tiu",
        "to", "toe", "toi", "tok", "tong", "tou", "tuk", "tun", "tung", "tyun", "tyut",
        "uk", "ung",
        "waa", "waai", "waak", "waan", "waang", "waat", "wai", "wan", "wang", "wat", "wik", "wing", "wo", "wok", "wong", "wu", "wui", "wun", "wut",
        "zaa", "zaai", "zaak", "zaam", "zaan", "zaang", "zaap", "zaat", "zaau", "zai", "zak", "zam", "zan", "zang", "zap", "zat", "zau",
        "ze", "zei", "zek", "zeng", "zeoi", "zeon", "zeot", "zi", "zik", "zim", "zin", "zing", "zip", "zit", "ziu",
        "zo", "zoe", "zoek", "zoeng", "zoi", "zok", "zong", "zou", "zuk", "zun", "zung", "zyu", "zyun", "zyut",
    )
    # Prioritize essential syllables first, then remaining phonotactically valid syllables up to max_count
    ordered: list[str] = []
    used: set[str] = set()
    for s in essential:
        if s not in used:
            used.add(s)
            ordered.append(s)
    for s in syllables:
        if s not in used and len(ordered) < max_count:
            used.add(s)
            ordered.append(s)
    return tuple(ordered[:max_count])


JYUTPING_SYLLABLES: tuple[str, ...] = _build_jyutping_inventory(675)

# Standard Japanese Romaji morae (105 slots; brings total phonetic tokens to 413 + 675 + 105 = 1,193 <= 1,200)
JAPANESE_ROMAJI_MORAE: tuple[str, ...] = (
    "a", "i", "u", "e", "o",
    "ka", "ki", "ku", "ke", "ko", "ga", "gi", "gu", "ge", "go",
    "sa", "shi", "su", "se", "so", "za", "ji", "zu", "ze", "zo",
    "ta", "chi", "tsu", "te", "to", "da", "de", "do",
    "na", "ni", "nu", "ne", "no",
    "ha", "hi", "fu", "he", "ho", "ba", "bi", "bu", "be", "bo", "pa", "pi", "pu", "pe", "po",
    "ma", "mi", "mu", "me", "mo",
    "ya", "yu", "yo",
    "ra", "ri", "ru", "re", "ro",
    "wa", "wo", "n",
    "kya", "kyu", "kyo", "gya", "gyu", "gyo",
    "sha", "shu", "sho", "ja", "ju", "jo",
    "cha", "chu", "cho",
    "nya", "nyu", "nyo",
    "hya", "hyu", "hyo", "bya", "byu", "byo", "pya", "pyu", "pyo",
    "mya", "myu", "myo",
    "rya", "ryu", "ryo",
    "si", "ti", "tu", "hu", "zi", "nn", "ltsu",
)

# Essential modern Cantonese, CJK punctuation, and Japanese Kana/symbols always seeded first
SEED_CANTONESE_AND_PUNCT_CHARS = (
    "，。！？、；：“”‘’（）《》【】—…·～￥"
    "「」『』〈〉〔〕〖〗—–―…"
    "℃℉%‰°±×÷≈≠≤≥→←↑↓€£¥₩・ー々〆〇"
    "佢喺唔嘅咗冇嘢咁係啲嗰邊度點解嚟睇講食飲搵傾諗瞓俾畀擺拎執揀試"
    "唔該多謝靚仔叻啱晒乜邊個樣嘅話喎呀㗎喇囉咩嘞咋啩嘛吖咧噃噏"
    "哋咗緊過埋翻返嚟去到晒嗮啲嘢啖嚿碌條隻件套張幅棵棟層間"
    "諗住點知原來所以但係不過或者如果因為雖然而且其實即係好似"
    "屋企返工放工食飯飲茶行街睇戲打機傾計講笑搵食慳錢洗錢"
)

SEED_TECH_AND_CONVERSATIONAL_ASCII = [
    " ", "  ", "\n", "\t",
    # Everyday conversational English (high-priority for mobile IM/ASR)
    "the", "to", "of", "and", "in", "is", "for", "on", "with", "that", "this", "it", "be", "are",
    "as", "at", "by", "from", "or", "an", "not", "can", "you", "we", "I", "my", "your", "our",
    "me", "us", "he", "she", "they", "have", "has", "had", "do", "does", "did", "will", "would",
    "should", "could", "might", "must", "get", "got", "set", "add", "run", "use", "make", "made",
    "need", "want", "know", "see", "saw", "think", "feel", "look", "like", "just", "really",
    "very", "much", "more", "most", "some", "any", "all", "one", "two", "three", "time", "day",
    "today", "tomorrow", "yesterday", "now", "later", "soon", "here", "there", "where", "when",
    "what", "why", "how", "who", "which", "good", "great", "nice", "fine", "bad", "sure", "okay",
    "ok", "OK", "yes", "yeah", "yep", "no", "nope", "hi", "hey", "hello", "bye", "thanks",
    "thank", "please", "sorry", "excuse", "welcome", "wait", "hold", "call", "text", "send",
    "sent", "check", "checked", "meeting", "schedule", "lunch", "dinner", "coffee", "home",
    "work", "office", "phone", "message", "email", "address", "number", "price", "order",
    "flight", "hotel", "train", "bus", "car", "park", "street", "road", "room", "table",
    "don't", "can't", "won't", "didn't", "doesn't", "isn't", "aren't", "wasn't", "weren't",
    "I'm", "I've", "I'll", "I'd", "you're", "you've", "you'll", "we're", "they're", "it's",
    "that's", "there's", "here's", "what's", "let's", "gonna", "wanna", "gotta", "kinda",
    # Dev / Tech / AI / Mobile terms frequently code-switched into CN & YUE
    "AI", "LLM", "API", "SDK", "UI", "UX", "PR", "MR", "CI", "CD", "QA", "PM", "RD", "FE", "BE",
    "OS", "CPU", "GPU", "NPU", "TPU", "RAM", "ROM", "SSD", "HDD", "URL", "URI", "HTTP", "HTTPS",
    "JSON", "YAML", "XML", "TOML", "CSV", "TSV", "SQL", "HTML", "CSS", "JS", "TS", "ID", "IP",
    "DNS", "SSH", "TLS", "SSL", "JWT", "OAuth", "OAuth2", "UTF", "EOF", "OOM", "P50", "P95", "P99",
    "iOS", "macOS", "iPadOS", "Android", "Linux", "Ubuntu", "Windows", "Chrome", "Safari", "Edge",
    "Python", "Swift", "Kotlin", "Rust", "Java", "Go", "Golang", "C++", "React", "Vue", "Next",
    "TypeScript", "JavaScript", "PyTorch", "CUDA", "Triton", "ONNX", "MLIR", "LLVM", "NEON",
    "Git", "git", "GitHub", "GitLab", "Docker", "Kubernetes", "k8s", "Redis", "MySQL", "Postgres",
    "PostgreSQL", "SQLite", "MongoDB", "Kafka", "Nginx", "Envoy", "gRPC", "GraphQL", "REST",
    "OpenAI", "Anthropic", "Claude", "Gemini", "DeepSeek", "Qwen", "Llama", "GPT", "ChatGPT",
    "Cursor", "Copilot", "Antigravity", "HuggingFace", "Colab", "Kaggle", "AWS", "GCP", "Azure",
    "Cloudflare", "Vercel", "Supabase", "Stripe", "Notion", "Figma", "Linear", "Slack", "Discord",
    "WeChat", "iPhone", "iPad", "Mac", "MacBook", "Apple", "Google", "Meta", "Microsoft", "NVIDIA",
    "Bilibili", "YouTube", "Twitter", "Reddit", "TikTok", "Instagram", "WhatsApp", "Telegram",
    "token", "tokens", "prompt", "model", "agent", "context", "cache", "kv", "KV", "MoE", "LoRA",
    "QAT", "INT4", "INT8", "FP16", "BF16", "FP32", "mmap", "CTC", "ASR", "TTS", "IME", "Rime",
    "bug", "fix", "test", "build", "deploy", "release", "commit", "merge", "rebase", "cherry",
    "branch", "push", "pull", "clone", "fork", "diff", "log", "logs", "debug", "trace", "profile",
    "error", "warning", "crash", "timeout", "retry", "async", "sync", "thread", "mutex", "lock",
    "server", "client", "backend", "frontend", "app", "App", "APP", "web", "cloud", "edge",
    "data", "file", "path", "dir", "config", "env", "key", "value", "list", "map", "dict",
    "code", "script", "tool", "plugin", "addon", "service", "daemon", "worker", "queue", "batch",
    "login", "logout", "auth", "refresh", "expired", "status", "version", "update", "upgrade",
    "install", "download", "upload", "import", "export", "review", "issue", "demo", "beta",
    "alpha", "prod", "staging", "dev", "local", "online", "offline", "open", "close", "start",
    "stop", "reset", "clear", "PDF", "PPT", "Excel", "Word", "VSCode", "Xcode", "Gradle", "CMake",
    "WiFi", "VIP", "offer", "DDL", "BGM", "vlog", "HR", "KPI", "OKR", "SOP", "link", "CEO",
    "CTO", "VPN", "FAQ", "DIY", "QR", "NFC", "USB", "HDMI", "4K", "5G", "6G",
    "00", "10", "20", "24", "25", "26", "30", "50", "100", "2024", "2025", "2026", "2027",
    "...", "->", "=>", "::", "://", "==", "!=", ">=", "<=", "--", "__",
]


def _gpt2_unicode_to_bytes() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class SongyanUnifiedTokenizer:
    """Shared text and phonetic encoding for the keyboard and speech decoder."""

    def __init__(self, id_to_bytes: Sequence[bytes], *, piece_costs: Sequence[int] | None = None,
                 mixed_text: bool = False, text_only_ascii: Sequence[int] = ()) -> None:
        if len(id_to_bytes) != VOCAB_SIZE:
            raise ValueError(f"SongyanUnifiedTokenizer requires exact vocab_size={VOCAB_SIZE}, got {len(id_to_bytes)}")
        self.id_to_bytes: list[bytes] = list(id_to_bytes)
        self.vocab_size: int = VOCAB_SIZE

        self.control_to_id: dict[str, int] = {tok: i for i, tok in enumerate(CONTROL_TOKENS)}
        self.unicode_char_to_id: dict[str, int] = {}
        self.ascii_trie: dict[bytes, int] = {}
        self.max_ascii_len: int = 1
        self.pinyin_to_id: dict[str, int] = {}
        self.jyutping_to_id: dict[str, int] = {}
        self.romaji_to_id: dict[str, int] = {}
        self.assigned_reserved_count: int = 0

        self.piece_costs = piece_costs
        self.mixed_text = mixed_text
        self.text_only_ascii = frozenset(text_only_ascii)
        if piece_costs is not None:
            pieces = self.id_to_bytes[BYTE_OFFSET:PHONETIC_START]
            if len(piece_costs) != len(pieces) or len(set(pieces)) != len(pieces) or not all(pieces):
                raise ValueError("Expected one cost per unique text piece")
            if pieces[:256] != [bytes([b]) for b in range(256)]:
                raise ValueError("The 256 byte rows must be in byte order")
            self.piece_trie = {}
            for tid, raw in enumerate(pieces, BYTE_OFFSET):
                node = self.piece_trie
                for b in raw:
                    node = node.setdefault(b, {})
                node[-1] = (tid, piece_costs[tid-BYTE_OFFSET])
                try:
                    ch = raw.decode("utf-8")
                except UnicodeDecodeError:
                    continue  # Byte-pair tokens may end inside a code point.
                if len(ch) == 1:
                    self.unicode_char_to_id[ch] = tid
        else:
            for tid in range(CHAR_START, PHONETIC_START):
                b = self.id_to_bytes[tid]
                if not b or b.startswith(b"<unused_"):
                    continue
                # Old tables reserve a separate interval for ASCII. Mixed tables reuse
                # rare character slots to keep an entire word, including its space.
                is_ascii = b.isascii() if mixed_text else tid >= ASCII_START
                if is_ascii:
                    self.ascii_trie[b] = tid
                    self.max_ascii_len = max(self.max_ascii_len, len(b))
                else:
                    ch = b.decode("utf-8")
                    if len(ch) == 1:
                        self.unicode_char_to_id[ch] = tid

        py_b = PY_PREFIX.encode("ascii")
        jp_b = JP_PREFIX.encode("ascii")
        rm_b = ROMAJI_PREFIX.encode("ascii")
        for tid in range(PHONETIC_START, PHONETIC_START + PHONETIC_COUNT):
            b = self.id_to_bytes[tid]
            if b.startswith(py_b):
                self.pinyin_to_id[b[len(py_b):].decode("ascii")] = tid
                self.ascii_trie[b] = tid
                self.max_ascii_len = max(self.max_ascii_len, len(b))
            elif b.startswith(jp_b):
                self.jyutping_to_id[b[len(jp_b):].decode("ascii")] = tid
                self.ascii_trie[b] = tid
                self.max_ascii_len = max(self.max_ascii_len, len(b))
            elif b.startswith(rm_b):
                self.romaji_to_id[b[len(rm_b):].decode("ascii")] = tid
                self.ascii_trie[b] = tid
                self.max_ascii_len = max(self.max_ascii_len, len(b))

    @staticmethod
    def is_control_token(tid: int) -> bool:
        return CTRL_START <= tid < CTRL_START + CTRL_COUNT

    @staticmethod
    def is_phonetic_token(tid: int) -> bool:
        return PHONETIC_START <= tid < PHONETIC_START + PHONETIC_COUNT

    @staticmethod
    def is_reserved_token(tid: int) -> bool:
        return RESERVED_START <= tid < VOCAB_SIZE

    @staticmethod
    def is_audio_boundary_token(tid: int) -> bool:
        return tid in (BOS_ID, AUDIO_START_ID, AUDIO_END_ID)

    @staticmethod
    def is_engram_reset_token(tid: int) -> bool:
        """Tokens that reset Engram n-gram rolling context (prevents phonetic/audio leakage)."""
        return (tid < BYTE_OFFSET) or (PHONETIC_START <= tid < VOCAB_SIZE)

    @staticmethod
    def is_bad_ime_output_token(tid: int) -> bool:
        """Tokens permanently masked out during IME next-word prediction."""
        return (tid < BYTE_OFFSET) or (PHONETIC_START <= tid < VOCAB_SIZE)

    def encode_bytes(self, raw: bytes) -> list[int]:
        """Find the least-cost lossless segmentation using only the shipped wordpieces."""
        if self.piece_costs is None:
            return self.encode(raw.decode("utf-8"))
        n = len(raw)
        costs = [0] + [float("inf")] * n
        previous = [None] * (n+1)
        for i in range(n):
            node = self.piece_trie
            for j in range(i, n):
                node = node.get(raw[j])
                if node is None:
                    break
                if -1 in node:
                    tid, weight = node[-1]
                    candidate = costs[i] + weight
                    if candidate < costs[j+1]:
                        costs[j+1] = candidate
                        previous[j+1] = i, tid
        result = []
        while n:
            n, tid = previous[n]
            result.append(tid)
        result.reverse()
        return result

    def encode_keys(self, keys: str) -> list[int]:
        # Single keystrokes keep literal English spellings intact across Pinyin boundaries.
        if self.piece_costs is not None:
            return [BYTE_OFFSET + b for b in keys.encode("ascii")]
        return self.encode(keys, keys=True)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False, *, keys: bool = False) -> list[int]:
        if self.piece_costs is not None:
            tokens = self.encode_bytes(text.encode("utf-8"))
            if add_bos:
                tokens.insert(0, BOS_ID)
            if add_eos:
                tokens.append(EOS_ID)
            return tokens
        ids: list[int] = []
        if add_bos:
            ids.append(BOS_ID)
        n = len(text)
        i = 0
        while i < n:
            ch = text[i]
            cp = ord(ch)
            if cp < 0x80:
                j = i
                while j < n and ord(text[j]) < 0x80:
                    j += 1
                run = text[i:j].encode("ascii")
                pos = 0
                rlen = len(run)
                while pos < rlen:
                    matched_id = -1
                    matched_len = 0
                    max_l = min(self.max_ascii_len, rlen - pos)
                    for l in range(max_l, 0, -1):
                        tid = self.ascii_trie.get(run[pos : pos + l])
                        if tid is not None and not (keys and tid in self.text_only_ascii):
                            matched_id = tid
                            matched_len = l
                            break
                    if matched_id >= 0:
                        ids.append(matched_id)
                        pos += matched_len
                    else:
                        ids.append(BYTE_OFFSET + run[pos])
                        pos += 1
                i = j
            else:
                tid = self.unicode_char_to_id.get(ch)
                if tid is not None:
                    ids.append(tid)
                else:
                    for b in ch.encode("utf-8"):
                        ids.append(BYTE_OFFSET + b)
                i += 1
        if add_eos:
            ids.append(EOS_ID)
        return ids

    def encode_ime_pinyin(
        self,
        context: str,
        syllables: Sequence[str],
        target: str,
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> list[int]:
        """Encode Mandarin IME sequence: <bos> <ime_ctx> ctx <ime_py> syls... <ime_hz> target <eos>."""
        ids: list[int] = [BOS_ID] if add_bos else []
        ids.append(IME_CTX_ID)
        if context:
            ids.extend(self.encode(context))
        ids.append(IME_PY_ID)
        for syl in syllables:
            tid = self.pinyin_to_id.get(syl.lower())
            if tid is not None:
                ids.append(tid)
            else:
                ids.extend(self.encode(syl))
        ids.append(IME_HZ_ID)
        ids.extend(self.encode(target))
        if add_eos:
            ids.append(EOS_ID)
        return ids

    def encode_ime_jyutping(
        self,
        context: str,
        syllables: Sequence[str],
        target: str,
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> list[int]:
        """Encode Cantonese IME sequence: <bos> <ime_ctx> ctx <ime_jp> syls... <ime_hz> target <eos>."""
        ids: list[int] = [BOS_ID] if add_bos else []
        ids.append(IME_CTX_ID)
        if context:
            ids.extend(self.encode(context))
        ids.append(IME_JP_ID)
        for syl in syllables:
            tid = self.jyutping_to_id.get(syl.lower())
            if tid is not None:
                ids.append(tid)
            else:
                ids.extend(self.encode(syl))
        ids.append(IME_HZ_ID)
        ids.extend(self.encode(target))
        if add_eos:
            ids.append(EOS_ID)
        return ids

    def encode_asr_prefix(
        self,
        context_hotwords: str = "",
        lang_hint: str = "auto",
        mode: str = "verbatim",
    ) -> list[int]:
        """Encode ASR prompt prefix before <audio_start> ... <audio_end>."""
        lang_map = {
            "auto": LANG_AUTO_ID,
            "cmn": LANG_CMN_ID,
            "en": LANG_EN_ID,
            "yue": LANG_YUE_ID,
            "ja": LANG_JA_ID,
        }
        mode_id = SMOOTH_ID if mode == "smooth" else VERBATIM_ID
        ids = [BOS_ID, lang_map.get(lang_hint, LANG_AUTO_ID), mode_id]
        if context_hotwords:
            ids.append(CTX_START_ID)
            ids.extend(self.encode(context_hotwords))
            ids.append(CTX_END_ID)
        ids.append(AUDIO_START_ID)
        return ids

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        buf = bytearray()
        for tid in ids:
            if tid < 0 or tid >= self.vocab_size:
                continue
            if skip_special and (tid < BYTE_OFFSET or tid >= PHONETIC_START):
                continue
            buf.extend(self.id_to_bytes[tid])
        return bytes(buf).decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        out = {
            "version": 10,
            "vocab_size": self.vocab_size,
            "layout": {
                "ctrl": [CTRL_START, CTRL_COUNT],
                "bytes": [BYTE_OFFSET, BYTE_COUNT],
                "chars": [CHAR_START, CHAR_COUNT],
                "ascii": [ASCII_START, ASCII_COUNT],
                "phonetic": [PHONETIC_START, PHONETIC_COUNT],
                "reserved": [RESERVED_START, RESERVED_COUNT],
            },
            "tokens_hex": [b.hex() for b in self.id_to_bytes],
        }
        if self.piece_costs is not None or self.mixed_text:
            out["version"] = 12 if self.mixed_text else 11
            out["layout"].pop("chars")
            out["layout"].pop("ascii")
            out["layout"]["pieces"] = [CHAR_START, PHONETIC_START-CHAR_START]
        if self.text_only_ascii:
            out["text_only_ascii"] = sorted(self.text_only_ascii)
        if self.piece_costs is not None:
            out["piece_costs"] = list(self.piece_costs)
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> SongyanUnifiedTokenizer:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        id_to_bytes = [bytes.fromhex(h) for h in data["tokens_hex"]]
        return cls(id_to_bytes, piece_costs=data.get("piece_costs"), mixed_text=data.get("version") == 12,
                   text_only_ascii=data.get("text_only_ascii", ()))

    def audit_coverage(self, sample_texts: dict[str, Sequence[str]]) -> dict[str, dict[str, float]]:
        """Measure lossless round-trip, byte-fallback rate, and compression ratio per language."""
        report: dict[str, dict[str, float]] = {}
        for name, texts in sample_texts.items():
            total_chars = 0
            total_tokens = 0
            byte_fallback_tokens = 0
            exact_rt = 0
            for t in texts:
                ids = self.encode(t)
                rt = self.decode(ids, skip_special=True)
                if rt == t:
                    exact_rt += 1
                total_chars += len(t)
                total_tokens += len(ids)
                byte_fallback_tokens += sum(1 for x in ids if BYTE_OFFSET <= x < BYTE_OFFSET + BYTE_COUNT)
            report[name] = {
                "samples": len(texts),
                "roundtrip_acc": exact_rt / max(len(texts), 1),
                "tokens_per_char": round(total_tokens / max(total_chars, 1), 4),
                "byte_fallback_rate": round(byte_fallback_tokens / max(total_tokens, 1), 5),
            }
        return report


def _iter_rime_dict_words(dict_path: Path) -> Iterable[str]:
    if not dict_path.is_file():
        return
    in_body = False
    with dict_path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not in_body:
                if s == "...":
                    in_body = True
                continue
            if not s or s.startswith("#"):
                continue
            word = s.split("\t", 1)[0].strip()
            if word:
                yield word


def build_unified_tokenizer_v10(
    v9_tokenizer_path: Path | None = None,
    qwen_vocab_path: Path | None = None,
    pinyin_dicts_dir: Path | None = None,
    opencc_dict_dir: Path | None = None,
) -> SongyanUnifiedTokenizer:
    """Deterministically build the fixed V=24,576 SongyanUnifiedTokenizer v10.

    Harvests priority-ordered characters and case-sensitive ASCII subwords from:
      1. Curated Cantonese/punctuation/Japanese Kana + CJK symbols
      2. SongyanLM v9 IME tokenizer (5,732 top Chinese IME chars + 2,200 ASCII tokens)
      3. Songyan Pinyin Cantonese & hotwords dictionaries
      4. OpenCC Apache-2.0 character tables (ST/TS/HK/TW/JPShinjitai/JPVariants)
      5. Qwen3-ASR Apache-2.0 frequency-ordered pure CJK chars & ASCII BPE subwords
    """
    id_to_bytes: list[bytes] = []

    # 1. [0..31]: Control tokens
    for tok in CONTROL_TOKENS:
        id_to_bytes.append(tok.encode("ascii"))
    assert len(id_to_bytes) == BYTE_OFFSET

    # 2. [32..287]: 256 raw UTF-8 bytes
    for b in range(256):
        id_to_bytes.append(bytes([b]))
    assert len(id_to_bytes) == CHAR_START

    # 3. [288..14087]: 13,800 single-character Unicode tokens
    chars: list[str] = []
    seen_chars: set[str] = set()

    def add_char(ch: str) -> None:
        if len(ch) != 1 or ord(ch) < 0x80 or ch in seen_chars:
            return
        if len(chars) >= CHAR_COUNT:
            return
        seen_chars.add(ch)
        chars.append(ch)

    # 3a. Curated punctuation, Cantonese core chars, and complete Japanese Hiragana + Katakana
    for ch in SEED_CANTONESE_AND_PUNCT_CHARS:
        add_char(ch)
    for cp in range(0x3041, 0x3097):  # Hiragana
        add_char(chr(cp))
    for cp in range(0x30A1, 0x30FB):  # Katakana
        add_char(chr(cp))
    for cp in range(0x3000, 0x3040):  # CJK Symbols & Punctuation
        add_char(chr(cp))
    for cp in range(0xFF01, 0xFF60):  # Fullwidth forms
        add_char(chr(cp))

    # 3b. Existing SongyanLM v9 single Unicode chars (preserves 100% of v9 CJK coverage)
    v9_ascii: list[str] = []
    if v9_tokenizer_path is not None and v9_tokenizer_path.is_file():
        d9 = json.loads(v9_tokenizer_path.read_text(encoding="utf-8"))
        for h in d9["tokens_hex"][260:]:
            raw = bytes.fromhex(h)
            if not raw:
                continue
            if all(x < 0x80 for x in raw):
                if not raw.startswith(b"\t\x1e"):
                    v9_ascii.append(raw.decode("ascii"))
            else:
                try:
                    s = raw.decode("utf-8")
                    if len(s) == 1:
                        add_char(s)
                except UnicodeDecodeError:
                    pass

    # 3c. Songyan Pinyin Cantonese & Chinese hotword dicts
    en_hotwords: list[str] = []
    if pinyin_dicts_dir is not None and pinyin_dicts_dir.is_dir():
        for fname in ("songyan_yue.dict.yaml", "songyan_hotwords.dict.yaml"):
            for w in _iter_rime_dict_words(pinyin_dicts_dir / fname):
                for ch in w:
                    add_char(ch)
        for w in _iter_rime_dict_words(pinyin_dicts_dir / "songyan_en_hotwords.dict.yaml"):
            if w.isascii() and 2 <= len(w) <= 20:
                en_hotwords.append(w)

    # 3d. OpenCC Apache-2.0 tables: Traditional Chinese, HK Cantonese, TW & Japanese Shinjitai Kanji
    if opencc_dict_dir is not None and opencc_dict_dir.is_dir():
        opencc_files = (
            "STCharacters.txt",
            "TSCharacters.txt",
            "HKVariants.txt",
            "TWVariants.txt",
            "JPShinjitaiCharacters.txt",
            "JPVariants.txt",
            "HKVariantsRevPhrases.txt",
        )
        for fname in opencc_files:
            fp = opencc_dict_dir / fname
            if not fp.is_file():
                continue
            with fp.open("r", encoding="utf-8") as f:
                for line in f:
                    for ch in line:
                        cp = ord(ch)
                        if (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF):
                            add_char(ch)

    # 3e. Qwen3-ASR Apache-2.0 vocab: PURE CJK / Kana / essential math/currency ONLY (no Cyrillic/Arabic waste)
    qwen_ascii_candidates: list[str] = []
    if qwen_vocab_path is not None and qwen_vocab_path.is_file():
        u2b = _gpt2_unicode_to_bytes()
        qv = json.loads(qwen_vocab_path.read_text(encoding="utf-8"))
        for tok, _tid in sorted(qv.items(), key=lambda kv: kv[1]):
            try:
                raw = bytes(u2b[c] for c in tok)
            except KeyError:
                continue
            if not raw:
                continue
            if all(x < 0x80 for x in raw):
                s = raw.decode("ascii")
                s_clean = s.lstrip(" ") if (s.startswith(" ") and len(s) > 1) else s
                if s_clean and not any(ord(c) < 0x20 and c not in ("\n", "\t") for c in s_clean):
                    if len(s_clean) <= 18:
                        qwen_ascii_candidates.append(s_clean)
            else:
                try:
                    s = raw.decode("utf-8")
                    for ch in s:
                        cp = ord(ch)
                        if (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF) or (0x3040 <= cp <= 0x30FF):
                            add_char(ch)
                except UnicodeDecodeError:
                    pass

    # 3f. Deterministic fill of remaining CJK Unified Ideographs up to exact CHAR_COUNT (13,800)
    for cp in range(0x4E00, 0x9FFF + 1):
        if len(chars) >= CHAR_COUNT:
            break
        add_char(chr(cp))

    assert len(chars) == CHAR_COUNT, f"Expected {CHAR_COUNT} unicode chars, got {len(chars)}"
    for ch in chars:
        id_to_bytes.append(ch.encode("utf-8"))
    assert len(id_to_bytes) == ASCII_START

    # 4. [14088..22087]: 8,000 case-sensitive ASCII/English & tech subword tokens
    ascii_tokens: list[str] = []
    seen_ascii: set[str] = set()

    def add_ascii(tok: str) -> None:
        if not tok or not tok.isascii() or tok in seen_ascii:
            return
        if tok.startswith(PHONETIC_PREFIX):
            return
        if len(ascii_tokens) >= ASCII_COUNT:
            return
        seen_ascii.add(tok)
        ascii_tokens.append(tok)

    # 4a. All printable single ASCII chars first
    for cp in range(0x20, 0x7F):
        add_ascii(chr(cp))
    # 4b. Curated everyday + tech + code-switching seeds
    for tok in SEED_TECH_AND_CONVERSATIONAL_ASCII:
        add_ascii(tok)
    # 4c. SongyanLM v9 ASCII tokens
    for tok in v9_ascii:
        add_ascii(tok)
    # 4d. Community English hotwords (canonical casing: ComfyUI, HuggingFace, DeepMind, etc.)
    for tok in en_hotwords:
        add_ascii(tok)
    # 4e. Frequency-ordered Qwen3-ASR pure-ASCII BPE subwords (both exact & clean word forms)
    word_like = re.compile(r"^[A-Za-z0-9'_.\-:/+#@!?&*=%()\[\]{}<>,;\"\\]+$")
    for tok in qwen_ascii_candidates:
        if len(ascii_tokens) >= ASCII_COUNT:
            break
        if word_like.match(tok):
            add_ascii(tok)
    # Fill any remaining slots if needed (in case built without Qwen vocab)
    for idx in range(ASCII_COUNT - len(ascii_tokens)):
        ascii_tokens.append(f"<unused_ascii_{idx}>")

    assert len(ascii_tokens) == ASCII_COUNT
    for tok in ascii_tokens:
        id_to_bytes.append(tok.encode("ascii"))
    assert len(id_to_bytes) == PHONETIC_START

    # 5. [22088..23287]: 1,200 phonetic syllable tokens (Mandarin + Cantonese Jyutping + JA Romaji)
    phonetic_tokens: list[str] = []
    for syl in MANDARIN_SYLLABLES_413:
        phonetic_tokens.append(f"{PY_PREFIX}{syl}")
    for syl in JYUTPING_SYLLABLES:
        phonetic_tokens.append(f"{JP_PREFIX}{syl}")
    for mora in JAPANESE_ROMAJI_MORAE:
        phonetic_tokens.append(f"{ROMAJI_PREFIX}{mora}")
    assert len(phonetic_tokens) <= PHONETIC_COUNT, f"Phonetic overflow: {len(phonetic_tokens)}"
    while len(phonetic_tokens) < PHONETIC_COUNT:
        phonetic_tokens.append(f"{PHONETIC_PREFIX}rsv:{len(phonetic_tokens)}")
    for tok in phonetic_tokens:
        id_to_bytes.append(tok.encode("ascii"))
    assert len(id_to_bytes) == RESERVED_START

    # 6. [23288..24575]: 1,288 fixed reserved slots
    for i in range(RESERVED_COUNT):
        id_to_bytes.append(f"<reserved_{i}>".encode("ascii"))

    assert len(id_to_bytes) == VOCAB_SIZE
    return SongyanUnifiedTokenizer(id_to_bytes)
