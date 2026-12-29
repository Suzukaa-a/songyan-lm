// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include "speech_utf8.h"

#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace songyan::mobile::english_numbers {
using View = std::string_view;
using Value = std::int64_t;

inline bool one_of(View s, std::initializer_list<View> choices) {
  for (View word : choices) if (s == word) return true;
  return false;
}

inline Value value(View w) {
  static constexpr View small[] = {"zero", "one", "two", "three", "four", "five", "six",
      "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
      "sixteen", "seventeen", "eighteen", "nineteen"};
  static constexpr View tens[] = {"twenty", "thirty", "forty", "fifty", "sixty", "seventy",
      "eighty", "ninety"};
  if (w.size() < 3 || w.size() > 9) return -1;
  for (int i = 0; i < 20; ++i) if (w == small[i]) return i;
  for (int i = 0; i < 8; ++i) if (w == tens[i]) return 20 + 10 * i;
  if (w == "hundred") return 100;
  if (w == "thousand") return 1000;
  if (w == "million") return 1000000;
  if (w == "billion") return 1000000000;
  if (w == "trillion") return 1000000000000;
  return -1;
}

struct Word {
  View text;
  std::size_t begin, end;
  Value n;
  bool joined;
};

inline bool alpha(char c) { return c >= 'a' && c <= 'z'; }
inline bool digit(char c) { return c >= '0' && c <= '9'; }

inline bool measurement(View w) {
  return one_of(w, {"basis", "percentage", "degrees", "degree", "kilometers", "kilometres",
                    "miles", "kilograms", "millimeters", "millimetres", "meters", "metres",
                    "years", "months", "weeks", "hours", "minutes", "seconds", "shares",
                    "units", "times", "cents"});
}

inline bool fraction(View w) {
  return one_of(w, {"half","halves","quarter","quarters","third","thirds","fourth","fourths",
                    "fifth","fifths","sixth","sixths","seventh","sevenths","eighth","eighths",
                    "ninth","ninths","tenth","tenths","hundredth","hundredths","thousandths"});
}

inline bool ordinal(View w) {
  return one_of(w, {"first","second","eleventh","twelfth","thirteenth","fourteenth","fifteenth",
                    "sixteenth","seventeenth","eighteenth","nineteenth","twentieth","thirtieth",
                    "fortieth","fiftieth","sixtieth","seventieth","eightieth","ninetieth",
                    "thousandth","millionth","billionth"});
}

inline std::vector<Word> split(View s) {
  std::vector<Word> out;
  out.reserve(s.size() / 5 + 2);
  for (std::size_t i = 0; i < s.size();) {
    if (!alpha(s[i]) && !digit(s[i])) { ++i; continue; }
    std::size_t b = i++;
    while (i < s.size() && (alpha(s[i]) || digit(s[i]) ||
           (s[i] == '\'' && i + 1 < s.size() && alpha(s[i+1])))) ++i;
    const View w = s.substr(b, i - b);
    const Value n = value(w);
    bool joined = false;
    if (!out.empty()) {
      const auto& prev = out.back();
      View between = s.substr(prev.end, b - prev.end);
      joined = between.find_first_not_of(" \t") == View::npos ||
               (between == "-" && prev.n >= 20 && prev.n <= 90 && n > 0 && n < 10);
    }
    out.push_back({w, b, i, n, joined});
  }
  return out;
}

struct Parser {
  View input;
  const std::vector<Word>& words;
  std::size_t start;
  std::size_t pos;

  bool linked(std::size_t j) const {
    return j < words.size() && (j == start || words[j].joined);
  }
  View at(std::size_t j) const { return linked(j) ? words[j].text : View{}; }
  Value number(std::size_t j) const { return linked(j) ? words[j].n : -1; }
  View prev() const { return words[start].joined ? words[start-1].text : View{}; }
  bool take(View s) {
    if (at(pos) != s) return false;
    ++pos;
    return true;
  }

  Value below100() {
    Value n = number(pos);
    if (n < 0 || n >= 100) return -1;
    ++pos;
    if (n >= 20 && number(pos) > 0 && number(pos) < 10) n += words[pos++].n;
    return n;
  }
  Value group() {
    const bool article = at(pos) == "a" &&
                         (number(pos+1) >= 100 || one_of(at(pos+1), {"dollar","euro"}));
    if (article) ++pos;
    Value n = article ? 1 : below100();
    if (n <= 0 || !take("hundred")) return n;
    n *= 100;
    const auto tail = pos;
    take("and");
    Value m = below100();
    if (m <= 0) pos = tail;
    else n += m;
    return n;
  }

  // A year cue is needed to disambiguate "twenty twenty" and digit pairs.
  Value year() {
    Value century = number(pos);
    if (century != 19 && century != 20) return -1;
    if (!one_of(prev(), {"in", "of", "for", "from", "through", "until", "since", "during",
         "by", "to", "between", "and", "fiscal", "fy", "year", "early", "late", "january",
         "q1", "q2", "q3", "q4", "quarter",
         "february", "march", "april", "may", "june", "july", "august", "september",
         "october", "november", "december"})) return -1;
    auto saved = pos++;
    bool zero = take("oh") || take("zero");
    Value last = below100();
    if (last < (zero ? 0 : 10) || (zero && last > 9) || number(pos) >= 0 ||
        measurement(at(pos)) ||
        one_of(at(pos), {"percent","per","dollar","dollars","euro","euros","point","vision",
                         "minute","hour","day","week","month","year",
                         "days","people","pounds","feet","yards","points"})) {
      pos = saved;
      return -1;
    }
    return century * 100 + last;
  }

  bool address() const {
    for (auto i = pos; i < pos + 4 && linked(i); ++i) {
      if (one_of(at(i), {"street","avenue","lane","boulevard","road","drive","highway",
                        "court","terrace","parkway","plaza","alley","way","st","rd","ave"}))
        return true;
      if (number(i) >= 0 || one_of(at(i), {"and","or","to","of","for"})) break;
    }
    return false;
  }

  // Do not consume just the first part of an identifier, date, fraction or malformed quantity.
  bool unfinished() const {
    if (number(pos) >= 0 || fraction(at(pos)) || ordinal(at(pos)) ||
        one_of(at(pos), {"oh","point","slash","dot"}))
      return true;
    if (at(pos) == "and" && (ordinal(at(pos+1)) || fraction(at(pos+1)))) return true;
    if (at(pos) == "and" && one_of(at(pos+1), {"a","one"}) &&
        one_of(at(pos+2), {"half","quarter","third"})) return true;
    const auto end = words[pos-1].end;
    return end < input.size() && View("-/@_#'").find(input[end]) != View::npos;
  }

  std::string parse() {
    auto begin = words[start].begin;
    while (begin && (input[begin-1]==' ' || input[begin-1]=='\t')) --begin;
    if ((begin && View("+-/@_#$'").find(input[begin-1]) != View::npos) ||
        (at(pos) == "point" && ((!prev().empty() && digit(prev().back())) ||
          one_of(prev(), {"the","bullet","talking","key","first","second","third","fourth"}))) ||
        (fraction(prev()) && (prev() != "quarter" || at(pos) == "a")) ||
        (prev() == "of" && start >= 2 && words[start-1].joined && fraction(words[start-2].text)) ||
        one_of(prev(), {"address","zip","phone","code","call","dial","extension","room","suite",
                        "route","highway","model","spell","spelled","catch","chapter","version",
                        "number","exit","apt","apartment","grade","cloud","section","paragraph",
                        "slash","dot"}) ||
        (prev().size() == 1 && alpha(prev()[0]) && prev() != "i" && prev() != "a"))
      return {};
    const bool negative = take("negative") || take("minus");
    const bool positive = !negative && (take("positive") || take("plus"));
    const bool sign = negative || positive;
    if (positive && at(pos) == "one" && one_of(prev(), {"a","my","his","her","your","our","their"}))
      return {};
    if (sign && (start && (words[start-1].n >= 0 || digit(words[start-1].text.back()) ||
                           one_of(prev(), {"or","percent","plus","minus","positive","negative"})))) return {};
    // "Milk plus two eggs" and "I am positive one of them left" use the word, not the sign.
    if (positive && !prev().empty() && !one_of(prev(), {"is","was","at","to","of","from"})) return {};
    const auto first = pos;
    const bool indefinite = at(pos) == "a";
    Value n = sign ? -1 : year();
    const bool is_year = n >= 0;
    if (!is_year) n = group();
    if (n < 0 && at(pos) != "point") return {};
    Value total = 0, bound = 1000000000000000;
    View scale;
    if (!is_year && n > 0) {
      while (number(pos) >= 1000) {
        const Value unit = number(pos);
        if (unit >= bound || n >= 1000) return {};
        auto u = pos++;
        auto after = pos;
        bool and_word = take("and");
        Value m = group();
        // A conjunction can separate two amounts. Attaching the sign or the
        // currency to just one side changes "minus one million and ...".
        if (and_word && m > 0 && (unit != 1000 || m >= 100 || number(pos) >= 1000))
          return {};
        if (m <= 0) {
          pos = after;
          if (!total && unit >= 1000000)
            scale = input.substr(words[u].begin,words[u].text.size());
          else n *= unit;
          break;
        }
        if (m >= 1000) return {};
        total += n * unit;
        n = m;
        bound = unit;
      }
    }
    n += total;
    // "Two to three hundred dollars" gives its unit once, for both ends of the range.
    if (!is_year && (n >= 100 || !scale.empty()) && one_of(prev(), {"to","or","and"}) && start >= 2 &&
        words[start-1].joined && words[start-2].n >= 1 && words[start-2].n < 100) return {};
    std::string result = std::to_string(n < 0 ? 0 : n);
    const bool point = take("point");
    if (point) {
      if (is_year || !scale.empty()) return {};
      result += '.';
      const auto mark = pos;
      while ((number(pos) >= 0 && number(pos) < 10) || at(pos) == "oh") {
        if (pos - mark >= 12) return {};
        result += static_cast<char>('0' + (at(pos) == "oh" ? 0 : number(pos)));
        ++pos;
      }
      if (pos == mark) return {};
      if (number(pos) >= 1000) {
        if (total) return {};
        scale = input.substr(words[pos].begin, words[pos].text.size());
        ++pos;
      }
    }
    if (unfinished() || address()) return {};
    if (sign && one_of(at(pos), {"positive","negative"})) return {};
    bool percent = take("percent");
    if (!percent && at(pos) == "per" && at(pos + 1) == "cent") {
      pos += 2;
      percent = true;
    }
    const bool dollar = !percent && (take("dollars") || take("dollar"));
    const bool euro = !percent && !dollar && (take("euros") || take("euro"));
    const bool cash = dollar || euro;
    // Without a whole part, "point" can be a verb or a list item.
    if (n < 0 && !sign && !percent && !cash && scale.empty()) return {};
    if (cash && one_of(at(pos), {"bill","bills","note","notes"})) return {};
    if (cash) {
      const auto after = pos;
      const bool conjunction = take("and");
      const auto tail = pos;
      Value cents = below100();
      if (cents >= 0 && (take("cent") || take("cents"))) {
        if (point || !scale.empty()) return {};
        result += cents < 10 ? ".0" : ".";
        result += std::to_string(cents);
      } else {
        // Preserve colloquial or unfinished amounts such as "a dollar fifty".
        if (indefinite && first + 2 == after) return {};
        if (cents >= 0 && (!conjunction || !one_of(at(pos), {"dollars","dollar","euros",
                                                            "euro","percent"}))) return {};
        if (at(tail) == "a" && one_of(at(tail+1), {"half", "quarter"})) return {};
        pos = after;
      }
    }
    const bool measured = measurement(at(pos));
    if (indefinite && first + 2 == pos && !cash && !percent && !measured) return {};
    if (!sign && !point && !percent && !cash && scale.empty() && first + 1 == pos && !measured)
      return {};
    if (n == 2 && at(pos) == "cents" && one_of(prev(), {"my","his","her","your","our","their"}))
      return {};
    if (!scale.empty()) {
      result += ' ';
      result += scale;
    }
    if (percent) result += '%';
    if (cash) result.insert(0, dollar ? "$" : "€");
    if (sign) result.insert(0, negative ? "-" : "+");
    return result;
  }
};
struct Change {
  std::size_t begin, end, written_end;
};

// The decoder records byte offsets before trimming window edges, while
// append_speech joins English windows with a space. Match the untouched
// letters, not the whitespace at those boundaries.
inline void align_review(SpeechReview& review, View raw, const std::string& written,
                         const std::vector<Change>& changes) {
  std::vector<std::size_t> offsets(review.source.size(), View::npos);
  std::size_t j = 0, k = 0;
  for (std::size_t i = 0; i < review.source.size(); ++i) {
    if (review.source[i] == ' ') continue;
    while (j < raw.size() && raw[j] == ' ') ++j;
    if (j == raw.size() || raw[j] != review.source[i]) return;
    while (k < changes.size() && changes[k].end <= j) ++k;
    if (k == changes.size() || j < changes[k].begin)
      offsets[i] = k ? changes[k-1].written_end + (j - changes[k-1].end) : j;
    ++j;
  }
  if (raw.find_first_not_of(' ',j) != View::npos) return;

  // An alternative on a spoken digit cannot replace part of a written
  // number. An insertion also needs the word immediately before it.
  for (auto& edit : review.edits) {
    const auto first = offsets[edit.begin], last = offsets[edit.end-1];
    const auto prev = edit.kind == SpeechReview::Kind::insertion && edit.begin
                      ? review.source.find_last_not_of(' ',edit.begin-1) : View::npos;
    if (first == View::npos || last == View::npos || last-first != edit.end-edit.begin-1 ||
        (prev != View::npos && offsets[prev] == View::npos)) {
      edit.end = edit.begin;
      continue;
    }
    edit.begin = first;
    edit.end = last+1;
  }
  std::erase_if(review.edits, [](const auto& e) { return e.begin == e.end; });
  review.source = written;
}

// Format only a complete English utterance. Leave mixed speech and partial
// captions alone: later words may disambiguate a sign, date or decimal.
inline void format(std::string& text, SpeechReview* review = nullptr) {
  for (unsigned char c : text) if (c >= 128) return;
  const bool align = review && !review->edits.empty();
  std::vector<Change> changes;
  std::string lower(text);
  for (char& c : lower) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + ('a'-'A'));
  }
  const auto words = split(lower);
  std::string output;
  std::size_t offset = 0;
  for (std::size_t i = 0; i < words.size();) {
    auto& w = words[i];
    const bool article = w.text == "a" && i + 1 < words.size() && words[i+1].joined &&
                         (words[i+1].n >= 100 || one_of(words[i+1].text, {"dollar","euro"}));
    if (w.n < 0 && !article && !one_of(w.text, {"point","minus","negative","plus","positive"})) {
      ++i;
      continue;
    }
    Parser parser{text, words, i, i};
    const std::string number_text = parser.parse();
    if (number_text.empty()) {
      i = parser.pos > i ? parser.pos : i + 1;
      while (i < words.size() && words[i].joined &&
             (words[i].n >= 0 || one_of(words[i].text, {"point","oh"}) ||
              (words[i].text == "and" && words[i-1].n >= 100))) ++i;
      continue;
    }
    output.append(text, offset, w.begin - offset);
    output += number_text;
    i = parser.pos;
    offset = words[i-1].end;
    if (align) changes.push_back({w.begin,offset,output.size()});
  }
  if (offset) {
    output.append(text, offset);
    if (align) align_review(*review, text, output, changes);
    text = std::move(output);
  }
}
} // namespace songyan::mobile::english_numbers
