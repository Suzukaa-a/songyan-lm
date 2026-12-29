#include "mobile_internal.h"

#include <numeric>
#include <string>
#include <string_view>

namespace {
constexpr uint32_t han_first = 0x3400, han_limit = 0xa000;
struct Han { uint16_t simplified; char pinyin[6]; };
static_assert(sizeof(Han) == 8);
struct Unit {
  size_t begin, end;
  std::u16string letters, phones;
};

bool letter(char ch) {
  return (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z');
}

struct Match {
  size_t begin, end;
  std::string_view term;
  double error;
  size_t length;
};
}  // namespace

struct sym_pronunciations {
  songyan::mobile::Mapped file;
  const Han* characters;
  const uint32_t* offsets;
  const uint8_t* data;
  uint32_t count, bytes;

  int open(const char* path) {
    int rc = file.open_file(path);
    if (rc) return rc;
    auto* h = reinterpret_cast<const uint32_t*>(file.data);
    if (std::memcmp(file.data, "SYPH", 4) || h[1] != 1 || h[2] != file.size) return SYM_FORMAT;
    count = h[3];
    constexpr size_t start = 128+sizeof(Han)*(han_limit-han_first);
    auto offset = start+4*(uint64_t(count)+1);
    if (offset > file.size) return SYM_FORMAT;
    bytes = uint32_t(file.size-offset);
    characters = reinterpret_cast<const Han*>(file.data+128);
    offsets = reinterpret_cast<const uint32_t*>(file.data+start);
    data = file.data+offset;
    return SYM_OK;
  }

  int pronounce(std::string_view key, std::u16string& result) const {
    uint32_t first = 0, end = count;
    while (first < end) {
      auto mid = first+(end-first)/2;
      auto a = offsets[mid], b = offsets[mid+1];
      if (b > bytes || a >= b || data[a] >= b-a) return SYM_FORMAT;
      auto size = data[a];
      std::string_view word(reinterpret_cast<const char*>(data+a+1), size);
      if (word < key) first = mid+1;
      else if (word > key) end = mid;
      else {
        for (auto j = a+1+size; j < b; ++j) result.push_back(char16_t(0xe000+data[j]));
        break;
      }
    }
    return SYM_OK;
  }

  int split(std::string_view s, std::vector<Unit>& units) const {
    for (size_t i = 0; i < s.size();) {
      size_t begin = i;
      std::u16string letters, phones;
      if (letter(s[i])) {
        while (i < s.size() && letter(s[i])) ++i;
        size_t extra = s.substr(i,3) == "’" ? 3 : (i < s.size() && s[i] == '\'' ? 1 : 0);
        if (extra && i+extra < s.size() && letter(s[i+extra])) {
          i += extra;
          while (i < s.size() && letter(s[i])) ++i;
        }
        std::string word(s.substr(begin, i-begin));
        for (char& c : word) if (c >= 'A' && c <= 'Z') c += 'a'-'A';
        for (size_t j = 0; j < word.size(); ++j) {
          if (word[j] == char(0xe2)) { letters.push_back(u'’'); j += 2; }
          else letters.push_back(char16_t(word[j]));
        }
        int rc = pronounce(word, phones);
        if (rc) return rc;
      } else if (s[i] >= '0' && s[i] <= '9') {
        letters.push_back(char16_t(s[i++]));
      } else {
        auto ch = uint8_t(s[i++]);
        if (ch < 128) continue;
        if (ch < 0xc2 || ch >= 0xf5) return SYM_INVALID;
        auto left = ch < 0xe0 ? 1u : ch < 0xf0 ? 2u : 3u;
        if (i+left > s.size()) return SYM_INVALID;
        uint32_t cp = ch & (0x3fu >> left);
        for (unsigned j = 0; j < left; ++j) {
          auto c = uint8_t(s[i++]);
          if ((c & 0xc0) != 0x80) return SYM_INVALID;
          cp = (cp << 6) | (c & 63);
        }
        if ((left == 2 && cp < 0x800) || (left == 3 && cp < 0x10000) ||
            (cp >= 0xd800 && cp < 0xe000) || cp > 0x10ffff) return SYM_INVALID;
        if (cp < han_first || cp >= han_limit) continue;
        const auto& entry = characters[cp-han_first];
        letters.push_back(entry.simplified);
        for (auto c : entry.pinyin) {
          if (!c) break;
          phones.push_back(uint8_t(c));
        }
      }
      if (phones.empty()) phones = letters;
      units.push_back({begin, i, std::move(letters), std::move(phones)});
    }
    return SYM_OK;
  }
};

namespace {
// Keep word boundaries even when the acoustic spelling splits a compound.
// Compare letters and phones separately so they never share an edit alphabet.
void closest(const std::vector<Unit>& units, const std::vector<Unit>& terms, bool phones, Match& best) {
  const auto field = phones ? &Unit::phones : &Unit::letters;
  std::u16string pattern;
  for (auto& term : terms) pattern += term.*field;
  const auto m = pattern.size();
  std::vector<unsigned> dp(m+1);
  for (size_t start = 0; start < units.size(); ++start) {
    std::iota(dp.begin(), dp.end(), 0);
    size_t n = 0;
    for (size_t end = start; end < units.size(); ++end) {
      const auto& word = units[end].*field;
      n += word.size();
      if (n > m*1.65+1) break;
      for (auto ch : word) {
        unsigned diagonal = dp[0]++;
        for (size_t j = 1; j <= m; ++j) {
          unsigned up = dp[j];
          dp[j] = std::min({dp[j-1]+1, up+1, diagonal+(pattern[j-1] != ch)});
          diagonal = up;
        }
      }
      if (2*n < m || 2*dp.back() > m) continue;
      double error = double(dp.back())/m + .025*std::abs(double(end+1-start)-terms.size());
      if (error < best.error) {
        best.error = error;
        best.begin = units[start].begin;
        best.end = units[end].end;
      }
    }
  }
}

int rewrite(const sym_pronunciations& table, std::string& s, const sym_phrase* phrases,
            size_t count, double threshold, const songyan::mobile::PhraseEvidence& check) {
  std::vector<Unit> heard;
  int rc = table.split(s, heard);
  if (rc) return rc;
  std::vector<std::string_view> list;
  for (size_t i = 0; i < count; ++i) {
    if (!phrases[i].text || !phrases[i].size) return SYM_INVALID;
    if (phrases[i].size > 128) return SYM_LIMIT;
    list.emplace_back(phrases[i].text, phrases[i].size);
  }
  std::sort(list.begin(), list.end());
  list.erase(std::unique(list.begin(), list.end()), list.end());
  std::vector<Match> proposed, chosen;
  for (auto term : list) {
    std::vector<Unit> words;
    if ((rc = table.split(term, words))) return rc;
    if (words.empty() || heard.empty()) continue;
    auto equal = [](const Unit& x, const Unit& y) { return x.letters == y.letters; };
    if (std::search(heard.begin(), heard.end(), words.begin(), words.end(), equal) != heard.end()) continue;
    Match hit{0, 0, term, 1., 0};
    for (auto& word : words) hit.length += word.phones.size();
    if (hit.length < 4) continue;
    closest(heard, words, false, hit);
    closest(heard, words, true, hit);
    if (hit.error > threshold || (hit.length < 7 && hit.error > .1)) continue;
    // English names are often split into several subwords outside the sparse
    // lattice. Requiring a literal path for those names rejects valid speech.
    if (check && std::all_of(words.begin(), words.end(), [](const Unit& unit) {
          return unit.letters[0] >= han_first;
        }) && !check(hit.begin, hit.end, term)) continue;
    proposed.push_back(hit);
  }
  std::stable_sort(proposed.begin(), proposed.end(), [](const Match& a, const Match& b) {
    return a.error == b.error ? a.length > b.length : a.error < b.error;
  });
  for (auto& m : proposed) {
    if (std::none_of(chosen.begin(), chosen.end(), [&](const Match& prev) {
      return m.begin < prev.end && m.end > prev.begin;
    })) chosen.push_back(m);
  }
  std::sort(chosen.begin(), chosen.end(), [](const Match& a, const Match& b) {return a.begin > b.begin;});
  for (auto& m : chosen) s.replace(m.begin, m.end-m.begin, m.term);
  return SYM_OK;
}
}  // namespace

int sym_pronunciations_open(const char* path, sym_pronunciations** out) {
  if (!path || !out) return SYM_INVALID;
  try {
    auto table = std::make_unique<sym_pronunciations>();
    int rc = table->open(path);
    if (rc) return rc;
    *out = table.release();
    return SYM_OK;
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}
void sym_pronunciations_close(sym_pronunciations* table) { delete table; }

int sym_apply_phrases(const sym_pronunciations* table, const char* transcript, size_t bytes,
                      const sym_phrase* phrases, size_t count, double max_error,
                      char* output, size_t capacity) {
  if (!transcript) return SYM_INVALID;
  if (bytes > 16384) return SYM_LIMIT;
  try {
    std::string text(transcript, bytes);
    return songyan::mobile::apply_terms(table, text, phrases, count, max_error, output, capacity, {});
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}

int songyan::mobile::apply_terms(const sym_pronunciations* table, std::string& text,
                                 const sym_phrase* phrases, size_t count, double max_error,
                                 char* output, size_t capacity, const PhraseEvidence& check) {
  if (!table || (count && !phrases) || !std::isfinite(max_error) ||
      max_error < 0. || max_error > .5) return SYM_INVALID;
  if (count > 128) return SYM_LIMIT;
  int rc = rewrite(*table, text, phrases, count, max_error, check);
  if (rc) return rc;
  if (output) {
    if (text.size() > capacity) return SYM_LIMIT;
    std::memcpy(output, text.data(), text.size());
  }
  return int(text.size());
}
