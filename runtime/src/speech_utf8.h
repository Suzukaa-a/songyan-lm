#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace songyan::mobile {
// The bytes at a UTF-8 boundary are not individual letters. Locale-aware
// byte classification can otherwise insert spaces between Chinese characters.
inline void append_speech(std::string& text, std::string_view part) {
  const auto word = [](char c) {
    return ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z') || ('0' <= c && c <= '9');
  };
  if (!text.empty() && !part.empty() && word(text.back()) && word(part.front())) text.push_back(' ');
  text.append(part);
}

// A speech label may end in the middle of a character. Carry the legal range
// for the next byte across labels, including the first continuation exceptions.
struct SpeechUtf8 {
  unsigned left = 0;
  uint8_t low = 0x80, high = 0xbf;

  bool accept(std::string_view piece, bool last = false) {
    if (piece.empty()) return false;
    SpeechUtf8 state = *this;
    for (unsigned char c : piece) {
      if (state.left) {
        if (c < state.low || c > state.high) return false;
        --state.left;
        state.low = 0x80;
        state.high = 0xbf;
      } else if (c >= 0x80) {
        if (c < 0xc2 || c > 0xf4) return false;
        state.left = c < 0xe0 ? 1 : c < 0xf0 ? 2 : 3;
        if (c == 0xe0) state.low = 0xa0;
        if (c == 0xed) state.high = 0x9f;
        if (c == 0xf0) state.low = 0x90;
        if (c == 0xf4) state.high = 0x8f;
      }
    }
    if (last && state.left) return false;
    *this = state;
    return true;
  }
};

// Byte offsets stay local to the accepted recognition path until punctuation
// and number formatting have produced the actual editor text.
struct SpeechReview {
  enum class Kind { label, phrase, insertion };
  struct Edit {
    size_t begin, end;
    std::string replacement;
    Kind kind;
  };
  std::string source;
  std::vector<Edit> edits;

  // A competing label must have at least one fifth of the selected label's
  // conditional probability at the very same prefix.
  static constexpr float gap = 1.609438f;

  static bool latin(char c) {
    return ('a'<=c && c<='z') || ('A'<=c && c<='Z') || ('0'<=c && c<='9');
  }

  // Two finished sentences may differ in a full word even when no single
  // subword could be replaced in isolation. Keep the common context intact.
  void offer_completed(std::string_view text, std::string_view candidate) {
    const auto boundary = [](std::string_view s, size_t i) {
      return !i || i==s.size() ||
             ((uint8_t(s[i])&0xc0)!=0x80 && !(latin(s[i-1]) && latin(s[i])));
    };
    const size_t n = std::min(text.size(),candidate.size());
    size_t start = 0, tail = 0;
    while (start<n && text[start]==candidate[start]) ++start;
    while (!boundary(text,start) || !boundary(candidate,start)) --start;
    while (tail<n-start && text[text.size()-tail-1]==candidate[candidate.size()-tail-1]) ++tail;
    while (!boundary(text,text.size()-tail) || !boundary(candidate,candidate.size()-tail)) --tail;
    const auto word = text.substr(start,text.size()-start-tail);
    const auto other = candidate.substr(start,candidate.size()-start-tail);
    // An omitted word has no chip. Attach it to the following whole word,
    // only inside matching context and only as an explicit tap alternative.
    if (word.empty() && !other.empty() && start && tail) {
      size_t end = start+1;
      while (!boundary(text,end)) ++end;
      const auto next = text.substr(start,end-start);
      const bool english = latin(next.front()) && text[start-1]==' ' && other.ends_with(' ');
      if (english || uint8_t(next.front())>=0xe3)
        offer(start,next,candidate.substr(start,other.size()+next.size()),Kind::insertion);
      return;
    }
    offer(start,word,other,Kind::phrase);
  }

  void offer(size_t at, std::string_view word, std::string_view other, Kind kind = Kind::label) {
    while (word.starts_with(' ')) { word.remove_prefix(1); ++at; }
    while (word.ends_with(' ')) word.remove_suffix(1);
    while (other.starts_with(' ')) other.remove_prefix(1);
    while (other.ends_with(' ')) other.remove_suffix(1);
    if (word.empty() || other.empty() || word == other || !SpeechUtf8{}.accept(other,true)) return;
    // Don't exchange a single Chinese character for the first piece of a
    // longer word or expose the model's control labels and byte fragments.
    const auto letters = [](std::string_view s) {
      return std::all_of(s.begin(),s.end(),[](char c) {
        return ('a'<=c && c<='z') || ('A'<=c && c<='Z');
      });
    };
    const auto han = [](std::string_view s) {
      if (s.size()%3 || !SpeechUtf8{}.accept(s,true)) return false;
      for (size_t i=0; i<s.size(); i+=3) {
        const auto c = uint8_t(s[i]);
        if (c < 0xe3 || (c == 0xe3 && uint8_t(s[i+1]) < 0x90) || c > 0xe9) return false;
      }
      return true;
    };
    if (kind != Kind::label) {
      // A completed path can join or split a name such as New York.
      // Keep the pair as one optional edit, never a confidence highlight.
      const auto whole = [&](std::string_view s) {
        const auto space = s.find(' ');
        if (space == s.npos) return letters(s) || (s.size()<=9 && han(s));
        return letters(s.substr(0,space)) && letters(s.substr(space+1));
      };
      if (!whole(word) || !whole(other)) return;
    } else if (!(word.size()==other.size() && han(word) && han(other)) &&
               !(letters(word) && letters(other))) return;
    const size_t begin = source.size()+at;
    const size_t end = begin+word.size();
    for (auto it=edits.rbegin(); it!=edits.rend() && it->begin>=source.size(); ++it)
      if (it->begin==begin && it->end==end && it->replacement==other) return;
    edits.push_back({begin,end,std::string(other),kind});
  }

  std::string json(std::string_view text) const {
    if (edits.empty() || !SpeechUtf8{}.accept(source,true)) return "[]";
    struct Glyph {
      std::string_view value;
      size_t byte, utf16;
      size_t end() const { return utf16 + (value.size()==4 ? 2 : 1); }
    };
    const auto glyphs = [](std::string_view s) {
      std::vector<Glyph> out;
      constexpr std::string_view marks = " \r\n\t.,:;!?\"'()[]-，。！？、；：“”‘’（）《》…—　";
      for (size_t byte=0, pos=0; byte<s.size();) {
        const auto c = uint8_t(s[byte]);
        const size_t n = c<0x80 ? 1 : c<0xe0 ? 2 : c<0xf0 ? 3 : 4;
        const auto ch = s.substr(byte,n);
        if (marks.find(ch)==marks.npos) out.push_back({ch,byte,pos});
        byte += n;
        pos += n==4 ? 2 : 1;
      }
      return out;
    };
    const auto same = [](std::string_view a, std::string_view b) {
      const auto fold = [](char c) { return 'A'<=c && c<='Z' ? c+32 : int(c); };
      return std::equal(a.begin(),a.end(),b.begin(),b.end(),
                        [&](char x,char y) { return fold(x)==fold(y); });
    };
    const auto raw = glyphs(source), shown = glyphs(text);
    const size_t limit = std::min(raw.size(),shown.size());
    size_t prefix=0, suffix=0;
    while (prefix<limit && same(raw[prefix].value,shown[prefix].value)) ++prefix;
    const bool unchanged = prefix==raw.size() && prefix==shown.size();
    if (!unchanged)
      while (suffix<limit && same(raw[raw.size()-1-suffix].value,shown[shown.size()-1-suffix].value))
        ++suffix;
    // Dates and amounts can be formatted on both sides of a name. Trust the
    // interior only if every other glyph still matches in the same order.
    std::vector<size_t> middle;
    if (prefix+suffix<limit) {
      const auto numeral = [](const Glyph& g) {
        constexpr std::string_view digits = "零〇一二两兩三四五六七八九十百千";
        return digits.find(g.value)!=digits.npos;
      };
      const auto digit = [](const Glyph& g) { return '0'<=g.value[0] && g.value[0]<='9'; };
      size_t i=prefix, j=prefix;
      const size_t m=raw.size()-suffix, n=shown.size()-suffix;
      middle.resize(m,std::string::npos);
      while (i<m && j<n) {
        if (same(raw[i].value,shown[j].value)) {
          middle[i++]=j++;
        } else if (numeral(raw[i]) && digit(shown[j])) {
          while (i<m && numeral(raw[i])) ++i;
          while (j<n && digit(shown[j])) ++j;
        } else break;
      }
      if (i!=m || j!=n) middle.clear();
    }
    std::string result = "[";
    for (const auto& edit : edits) {
      const auto locate = [&](size_t byte) {
        return size_t(std::lower_bound(raw.begin(),raw.end(),byte,
            [](const Glyph& g,size_t b) { return g.byte<b; })-raw.begin());
      };
      const size_t first = locate(edit.begin), end = locate(edit.end);
      if (first==end) continue;
      // An insertion or deletion can make two alignments of a repeated
      // word equally plausible. Neither is safe to underline.
      size_t at = first;
      if (end>prefix || end>limit-suffix) {
        const auto remaining = raw.size()-first;
        if (remaining<=suffix && remaining<=limit-prefix) {
          at = shown.size()-remaining;
        } else {
          if (end>middle.size() || middle[first]==std::string::npos ||
              middle[end-1]!=middle[first]+(end-first-1)) continue;
          at = middle[first];
        }
      }
      const auto& a = shown[at];
      const auto& b = shown[at+end-first-1];
      const size_t after = b.byte+b.value.size();
      const auto word = text.substr(a.byte,after-a.byte);
      // Alignment ignores punctuation. A hyphen replacing a space inside
      // a name has the same byte length, but must survive an unrelated edit.
      const auto raw_word = std::string_view(source).substr(edit.begin,edit.end-edit.begin);
      if (!same(word,raw_word) || same(word,edit.replacement)) continue;
      // An insertion depends on both sides of the gap. Formatting can
      // already have filled it or changed the preceding word.
      if (edit.kind==Kind::insertion &&
          (!first || !at || !same(raw[first-1].value,shown[at-1].value))) continue;
      // Replacing part of a subword can corrupt an otherwise correct name.
      if ((latin(word.front()) || latin(edit.replacement.front())) &&
          ((a.byte && latin(text[a.byte-1])) || (after<text.size() && latin(text[after])))) continue;
      if (result.size()>1) result += ',';
      // Keep capitalization already applied to the shared English word.
      result += "{\"start\":"+std::to_string(a.utf16)+",\"end\":"+std::to_string(b.end())+
                ",\"replacement\":\"";
      if (edit.kind==Kind::insertion) {
        result.append(edit.replacement,0,edit.replacement.size()-word.size());
        result += word;
      } else {
        result += edit.replacement;
      }
      result += '"';
      if (edit.kind!=Kind::label) result += ",\"secondary\":true";
      result += '}';
    }
    result += ']';
    return result;
  }
};
}  // namespace songyan::mobile
