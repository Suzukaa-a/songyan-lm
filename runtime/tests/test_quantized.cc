#include "../src/quantized.h"
#include "../src/ctc_prefix.h"
#include "../src/mobile_features.h"
#include "../src/mobile_internal.h"
#include "../src/speech_utf8.h"
#include "../src/english_numerals.h"
#include "../src/speech_routing.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace songyan;

template<uint32_t Dim>
static bool check_kv() {
  // Groups can be 4096 times larger than the first. Per-head scaling loses the latter.
  float key[Dim], q[Dim], value[Dim] = {};
  double reference = 0;
  for (int i = 0; i < int(Dim); ++i) {
    const int group = i / 32;
    const int k = i%32 == 0 ? 127 : (i*57)%253 - 126;
    const int x = i%32 == 0 ? -127 : (i*31)%253 - 126;
    key[i] = std::ldexp(float(k), 4*group-13);
    q[i] = std::ldexp(float(x), -4*group-1);
    reference += key[i]*q[i];
  }
  Q8G32<Dim> entry;
  entry.store(key);
  entry.accumulate(value, .25f);
  entry.accumulate(value, -.75f);
  for (int i = 0; i < int(Dim); ++i) if (value[i] != -.5f*key[i]) return false;
  return std::abs(entry.dot(QuantQuery<Dim>(q)) - reference) < .0001;
}

static bool check_speech_kv() {
  float key[64]{}, q[64]{}, value[64]{};
  for (int i = 0; i < 64; ++i) {
    const float scale = i < 32 ? 0.125f : -16.f;
    key[i] = float(i%16-8)*scale;
    q[i] = float(i%2 ? -1 : 1)/scale;
  }
  SpeechQ4G32 entry;
  entry.store(key);
  entry.accumulate(value, .25f);
  float expected = 0.f;
  for (int i = 0; i < 64; ++i) {
    if (value[i] != key[i]*.25f) return false;
    expected += q[i]*key[i];
  }
  if (std::abs(entry.dot(QuantQuery<64>(q)) - expected) > .001f) return false;
  std::fill_n(key, 64, 0.f);
  entry.store(key);
  if (entry.dot(QuantQuery<64>(q)) != 0.f) return false;

  // The first signed peak sets the scale. Its opposite appears earlier
  // in the packed order and must clip, even when the signs are reversed.
  key[3] = 8.f;
  key[17] = -8.f;
  key[4] = .5f;
  key[5] = 1.5f;
  key[6] = 2.5f;
  for (int i = 0; i < 32; ++i) key[i+32] = -key[i];
  entry.store(key);
  std::fill_n(value, 64, 0.f);
  entry.accumulate(value, 1.f);
  for (int i = 0; i < 32; ++i)
    if (value[i] != -value[i+32]) return false;
  return value[3] > 0.f && 7*value[3] == -8*value[17] && value[4] == 0.f &&
         value[5]*4 == value[3] && value[6] == value[5];
}

static bool check_rows(bool int4, uint32_t cols) {
  constexpr uint32_t rows = 37, batch = 31;
  std::mt19937 gen(cols);
  std::uniform_real_distribution<float> unit(-1.f, 1.f);
  std::vector<float> x(batch*cols), y(batch*rows), z(batch*rows);
  std::vector<uint8_t> data(rows*cols/(int4 ? 2 : 1));
  std::vector<float> scales(rows);
  std::vector<uint16_t> half_scales(rows*cols/32);
  for (auto& a : x) a = unit(gen);
  for (auto& a : data) a = int4 ? uint8_t(gen()) : uint8_t(int(gen()%255)-127);
  for (auto& a : scales) a = (.5f+.5f*unit(gen))/127.f;
  for (auto& a : half_scales) a = 0x1800 + gen()%0x1800;
  QMatrix mat{data.data(), {int4 ? nullptr : scales.data()}, int4 ? half_scales.data() : nullptr,
              rows, cols, 32, int4};
  QuantScratch scratch;
  scratch.prefill(mat, x.data(), y.data(), batch);
  for (uint32_t i = 0; i < batch; ++i)
    scratch.multiply(mat, x.data()+cols*i, z.data()+rows*i);
  float diff = 0, max_abs = 0;
  size_t changed = 0;
  for (uint32_t i = 0; i < rows*batch; ++i) {
    if (!std::isfinite(y[i]) || !std::isfinite(z[i])) return false;
    diff = std::max(diff, std::abs(y[i]-z[i]));
    max_abs = std::max(max_abs, std::abs(z[i]));
    changed += y[i] != z[i];
  }
  std::printf("W%d, %u columns: different %zu/%u, max %.8g, peak %.8g\n",
              int4 ? 4 : 8, cols, changed, rows*batch, diff, max_abs);
  // Complete row quartets can share weights across frames. The prompt
  // and each possible tile tail must still round like single tokens.
  --mat.rows;
  for (uint32_t n : {7u, 9u, 10u, batch}) {
    scratch.prefill(mat, x.data(), y.data(), n);
    for (uint32_t i = 0; i < n; ++i)
      if (std::memcmp(y.data()+i*mat.rows, z.data()+i*rows, mat.rows*sizeof(float))) return false;
  }
  return max_abs > 0 && changed == 0;
}

static bool check_mixed_scales(uint32_t cols) {
  // The last row and the last frame can each use a different kernel.
  constexpr uint32_t rows = 37, frames = 48;
  std::mt19937 gen(cols);
  std::vector<uint8_t> data(rows*cols/2);
  std::vector<uint16_t> base(rows*cols/32), mixed(base.size());
  std::vector<int8_t> deltas(base.size());
  std::vector<float> x(frames*cols), y(frames*rows), z(frames*rows);
  for (auto& v : data) v = uint8_t(gen());
  for (auto& v : x) v = float(int(gen()%2001)-1000)/1000.f;
  // A nearly saturated dot can expose a rounding difference on the third
  // hypothesis even when ordinary inputs give the same transcript.
  std::fill_n(data.begin(), rows/2*cols/2, uint8_t(0));
  for (uint32_t g = 0; g < rows/2*cols/32; ++g) data[16*g] = 1;
  std::fill_n(x.begin()+2*cols, cols, 1.f);
  for (uint32_t g = 0; g < cols/32; ++g) x[2*cols+32*g] = (97+g%29)/127.f;
  for (size_t i = 0; i < mixed.size(); ++i) {
    base[i] = 0x1800 + gen()%0x1800;
    deltas[i] = int(i%256)-128;
    mixed[i] = uint16_t(base[i]+deltas[i]);
  }
  QMatrix full{data.data(), {nullptr}, mixed.data(), rows, cols, 32, true};
  QMatrix compact = full;
  compact.scales_f16 = base.data();
  compact.scale_delta = deltas.data();
  compact.has_scale_delta = true;
  QuantScratch scratch;
  for (uint32_t n : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 13u, 24u, 25u, 26u, 27u, 31u, frames}) {
    scratch.multiply(full, x.data(), y.data(), n);
    scratch.multiply(compact, x.data(), z.data(), n);
    if (!std::equal(y.begin(), y.begin()+n*rows, z.begin())) return false;
    if (n > 24) {
      // Combining two acoustic tiles must preserve every activation,
      // including a one-, two- or three-frame remainder.
      for (uint32_t i = 0; i < n; i += 24)
        scratch.multiply(compact, x.data()+i*cols, z.data()+i*rows, std::min(24u, n-i));
      if (std::memcmp(y.data(), z.data(), n*rows*sizeof(float))) return false;
    }
    if (n >= 2) {
      // Retained scores must be bit-identical when the output ends on
      // complete row pairs or quartets, even with trailing audio frames.
      auto pair = compact;
      pair.rows = 2;
      for (auto prefix : {full, compact, pair}) {
        if (prefix.rows == rows) --prefix.rows;
        scratch.multiply(prefix, x.data(), z.data(), n);
        for (uint32_t i = 0; i < n; ++i)
          if (std::memcmp(y.data()+i*rows, z.data()+i*prefix.rows, prefix.rows*sizeof(float)))
            return false;
      }
      // A wide projection takes the dot-product path even on I8MM chips.
      // Its two- and three-way beams must match scoring each one alone.
      if (cols == 6144 && n <= 3) {
        for (uint32_t i = 0; i < n; ++i)
          scratch.multiply(compact, x.data()+i*cols, z.data()+i*rows);
        if (std::memcmp(y.data(), z.data(), n*rows*sizeof(float))) return false;
      }
    }
    scratch.prefill(full, x.data(), y.data(), n);
    scratch.prefill(compact, x.data(), z.data(), n);
    if (!std::equal(y.begin(), y.begin()+n*rows, z.begin())) return false;
  }
  y.resize(cols);
  z.resize(cols);
  full.unpack_group32_row(rows-1, y.data());
  compact.unpack_group32_row(rows-1, z.data());
  return y == z;
}

template<uint32_t cols>
static bool check_projection_delta() {
  // The last tile can be a single row, with values for just a subset of heads.
  constexpr uint32_t rows = 8;
  uint8_t weight[rows*cols/2];
  uint16_t scales[rows*(cols/32)];
  std::fill_n(weight, sizeof(weight), 0x88);
  std::fill_n(scales, rows*(cols/32), 0x3c00);
  QMatrix base{weight, {nullptr}, scales, rows, cols, 32, true};
  int8_t down[8*cols] = {}, up[2*rows*8] = {};
  uint16_t output_scales[2*rows];
  std::fill_n(output_scales, 2*rows, 0x3800);
  for (int i = 0; i < 8; ++i) {
    down[i*cols+cols-8+i] = -2;
    up[(rows+i)*8+i] = i+1;
  }
  Rank8Delta delta{down, up, scales, output_scales};
  QuantScratch scratch;
  float x[3*cols] = {}, y[3*rows];
  for (int i = 0; i < 3; ++i) {
    x[i*cols] = 127*(i+1);
    for (int j = 0; j < 8; ++j) x[i*cols+cols-8+j] = (j-3)*(i+1);
  }
  for (unsigned batch : {3u, 1u}) {
    scratch.multiply(base, x, y, batch);
    delta.add(scratch, base, x, y, batch, rows);
    for (unsigned i = 0; i < batch; ++i)
      for (int j = 0; j < 8; ++j)
        if (y[i*rows+j] != -x[i*cols+cols-8+j]*(j+1)) return false;
  }
  return true;
}

template<int Rank>
static bool check_english_projection() {
  // Two output tiles and a narrow projection with unequal scales expose
  // wrong tile order, offsets and reuse of one frame's quantization scale.
  constexpr uint32_t cols = 128, rows = 32, max_batch = 24;
  uint8_t weight[rows*cols/2];
  std::fill_n(weight, sizeof(weight), 0x88);
  uint16_t scales[rows*cols/32];
  std::fill_n(scales, rows*cols/32, 0x3800);
  int8_t down[Rank*cols]{};
  float down_scales[Rank];
  EnglishDelta::Tile<Rank> up[3]{};
  for (int k = 0; k < Rank; ++k) {
    down[k*cols+cols-Rank+k] = 1;
    down_scales[k] = float(1+k);
  }
  for (int k = 0; k < 16; ++k) {
    for (int b = 1; b <= 2; ++b) {
      up[b].scales[k] = float(b+k);
      up[b].weights[Rank-1-k%Rank][k] = int8_t(1-2*b);
    }
  }
  QMatrix mat{weight, {nullptr}, scales, rows, cols, 32, true};
  mat.english = {down, down_scales, reinterpret_cast<const uint8_t*>(up+1), Rank};
  QuantScratch scratch;
  float x[cols*max_batch]{}, y[rows*max_batch];
  for (unsigned i = 0; i < max_batch; ++i) {
    x[i*cols] = 127.f*(i+1);
    for (unsigned k = 0; k < 16; ++k) x[(i+1)*cols-16+k] = float((i+1)*(k+1));
  }
  for (unsigned batch : {1u, 2u, 3u, 6u, 7u, max_batch}) {
    scratch.multiply(mat, x, y, batch);
    for (unsigned i = 0; i < batch; ++i)
      for (int b = 1; b <= 2; ++b)
        for (int k = 0; k < 16; ++k) {
          const float expected = x[(i+1)*cols-1-k%Rank]*(Rank-k%Rank)*(b+k)*(1-2*b);
          if (std::abs(y[i*rows+(b-1)*16+k]-expected) > .01f) return false;
        }
  }
  return true;
}

static bool check_conversation_projection() {
  // Only the last eight channels carry signal in this rank-24 acoustic update.
  constexpr uint32_t rank = 24, rows = 512, batch = 15;
  std::vector<int8_t> codes(rank*rows);
  std::vector<float> scales(rows, 1.f/127), x(batch*rank), y(batch*rows);
  for (uint32_t r = 0; r < rows; ++r) codes[r*rank+16+r%8] = 127;
  for (uint32_t t = 0; t < batch; ++t) x[t*rank+16+t%8] = 1.f;
  QMatrix mat{reinterpret_cast<const uint8_t*>(codes.data()), {scales.data()}, nullptr,
              rows, rank, 32, false};
  QuantScratch scratch;
  scratch.multiply(mat, x.data(), y.data(), batch);
  for (uint32_t t = 0; t < batch; ++t)
    for (uint32_t r = 0; r < rows; ++r)
      if (!(std::abs(y[t*rows+r]-float(t%8 == r%8)) < 1.e-5f)) return false;
  return true;
}

template<uint32_t Dim, class Group = Q8G32<Dim>>
static bool check_cached_values() {
  constexpr uint32_t frames = 257;
  std::mt19937 gen(923);
  std::uniform_real_distribution<float> unit(-1.f,1.f);
  std::vector<mobile::PackedKV<Dim,Group>> kv(frames);
  float input[Dim], scores[frames], expected[Dim]{}, result[Dim];
  for (auto& row : kv) {
    for (auto& x : input) x = unit(gen);
    row.value.store(input);
  }
  // Beam histories can revisit earlier slots. The order of additions
  // matters when two possible next words have nearly the same score.
  auto entry = [&](uint32_t i) -> const auto& { return kv[(i*31)%frames]; };
  for (uint32_t i = 0; i < frames; ++i) {
    scores[i] = std::abs(unit(gen))/frames;
    entry(i).value.accumulate(expected,scores[i]);
  }
  mobile::sum_cached_values<Dim>(entry,frames,scores,result);
  return std::equal(expected,expected+Dim,result);
}

static bool check_spoken_attention() {
  // One query at a time uses the original accumulation order, including
  // the short tail. Near ties in long utterances are sensitive to rounding.
  constexpr unsigned n = 67, width = 512, begin = 16, count = 15;
  std::mt19937 gen(923);
  std::uniform_real_distribution<float> unit(-1.f, 1.f);
  std::vector<float> query(width*n), kv(2*width*n), tiled(width*count), single(width), scratch(4*n);
  for (auto& x : query) x = unit(gen);
  for (auto& x : kv) x = unit(gen);
  mobile::acoustic_attention(query.data()+begin*width, kv.data(), tiled.data(), scratch.data(), n, count);
  for (unsigned k = 0; k < count; ++k) {
    mobile::acoustic_attention(query.data()+(begin+k)*width, kv.data(), single.data(), scratch.data(), n, 1);
    if (!std::equal(single.begin(), single.end(), tiled.begin()+k*width)) return false;
  }
  return true;
}

static bool check_utf8_fragments() {
  std::string text;
  for (const auto part : {"明", "天", "用", "WiFi", "6", "开会", "", "。"})
    mobile::append_speech(text, part);
  if (text != "明天用WiFi 6开会。") return false;
  mobile::SpeechUtf8 prefix;
  if (!prefix.accept("test\xe6\x98") || prefix.accept("other") ||
      !prefix.accept("\x8e",true)) return false;
  if (prefix.accept("\xf0\x90",true) || !prefix.accept("\xf0\x90") ||
      !prefix.accept("\x80\x80",true)) return false;
  return !prefix.accept("\xed\xa0\x80") && !prefix.accept("\xf4\x90\x80\x80") &&
         !prefix.accept("\xc0\x80") && !prefix.accept("\xe0\x80\x80");
}

static bool check_english_numbers() {
  using mobile::english_numbers::format;
  const auto check = [](std::string raw, std::string_view expected) {
    format(raw);
    return raw == expected;
  };
  if (!check("minus three point zero five percent", "-3.05%") ||
      !check("one dollar and five cents", "$1.05") ||
      !check("we earned three point five million dollars", "we earned $3.5 million") ||
      !check("twenty-five basis points in twenty twenty four", "25 basis points in 2024"))
    return false;
  for (const auto* raw : {"half a million dollars","one dollar fifty","my two cents",
                          "please point three fingers","one two three","in twenty thirty hours",
                          "one hundred Main Street","a plus one","one day","$2.50 and 3%",
                          "涨了 twenty five percent","twenty three 美元","＄１０.５０",
                          "＄ twenty five dollars","two point four point seven"})
    if (!check(raw,raw)) return false;
  // An ordinal, the start of a range, a word that is also a sign, and a duration.
  for (const auto* raw : {"the one hundred fiftieth anniversary", "one hundred and twenty first street",
                          "two to three hundred dollars", "two or three thousand people",
                          "between two and three million dollars", "milk plus two eggs",
                          "I am positive one of them left", "for twenty fifteen minute sessions"})
    if (!check(raw,raw)) return false;
  if (!check("it is plus three degrees", "it is +3 degrees") ||
      !check("two hundred to three hundred dollars", "200 to $300")) return false;

  // Window edges are trimmed before presentation. An alternate for a
  // spoken number must not replace a different word after the contraction.
  mobile::SpeechReview review;
  const std::string labels = " paul paid one euro and five centsto sam then five percent ";
  review.offer(labels.find("one"), "one", "won");
  review.offer(labels.find("sam"), "sam", "pam");
  review.offer(labels.rfind("five"), "five", "fine");
  review.source = labels;
  std::string text = "paul paid one euro and five cents to sam then five percent";
  format(text, &review);
  return text=="paul paid €1.05 to sam then 5%" &&
         review.json("Paul paid €1.05 to Sam, then 5%.")==
           R"([{"start":19,"end":22,"replacement":"pam"}])";
}

static bool check_speech_review() {
  mobile::SpeechReview review;
  review.source = "🙂我想";
  review.offer(3,"听","厅");
  review.offer(3,"听","厅");
  review.offer(3,"听","<unk>");
  review.offer(3,"听","\xe6\x98");
  review.source += "机听";
  if (review.json("🙂，我想，机听。") != R"([{"start":7,"end":8,"replacement":"厅"}])")
    return false;
  if (review.json("🙂我想去机厅。")!="[]") return false;
  review = {};
  review.offer(0,"二","耳");
  review.offer(12,"听","厅");
  review.source = "二十三机听";
  if (review.json("23，机听")!=R"([{"start":4,"end":5,"replacement":"厅"}])") return false;

  review = {};
  review.offer(0,"二","耳");
  review.source = "二十三号🙂去深";
  review.offer(0,"真","圳");
  review.offer(4,"GitHub","GitLab");
  review.source += "真 GitHub，三百五十块";
  if (review.json("23号🙂去深真 GitHub，350块。")!=
      R"([{"start":7,"end":8,"replacement":"圳"},{"start":9,"end":15,"replacement":"GitLab"}])")
    return false;
  // A rewritten phrase or a missing repetition invalidates an interior match.
  if (review.json("23号🙂改深真 GitHub，350块。")!="[]") return false;
  review = {};
  review.source = "二月去深真三月再去深";
  review.offer(0,"真","圳");
  review.source += "真四月回家";
  if (review.json("2月去深真，3月再去深真，4月回家")!=
      R"([{"start":11,"end":12,"replacement":"圳"}])") return false;
  if (review.json("2月去深真，4月回家")!="[]") return false;

  review = {};
  review.offer(0,"他","她");
  review.offer(3,"他","她");
  review.source = "他他";
  if (review.json("他")!="[]") return false;

  review = {};
  review.offer_completed("发到GitHub上","发到GitLab上");
  review.offer_completed("发到GitHub上","发到gitHub上");
  review.offer_completed("发到GitHub上","发到GitHub上吧");
  review.offer_completed("发到GitHub上","发到Git\"Lab上");
  review.source = "发到GitHub上";
  if (review.json("发到 GitHub 上。") != R"([{"start":3,"end":9,"replacement":"GitLab","secondary":true}])")
    return false;
  if (review.json("发到 GitHub2 上。") != "[]") return false;

  review = {};
  review.offer(0,"他","她");
  review.offer_completed("他订了票","她订了票");
  review.offer_completed("他订了票","他定了票");
  review.source = "他订了票";
  if (review.json("他订了票") != R"([{"start":0,"end":1,"replacement":"她"},{"start":1,"end":2,"replacement":"定","secondary":true}])")
    return false;

  review = {};
  review.offer_completed("订了派","订了pie");
  review.source = "订了派";
  if (review.json("订了派") != R"([{"start":2,"end":3,"replacement":"pie","secondary":true}])")
    return false;

  review = {};
  review.offer_completed("去New York开会","去Newark开会");
  review.offer_completed("去New York开会","去New York City开会");
  review.offer_completed("去New York开会","去New \"York\"开会");
  review.source = "去New York开会";
  if (review.json("去 New York 开会。") != R"([{"start":2,"end":10,"replacement":"Newark","secondary":true}])")
    return false;
  if (review.json("去 New, York 开会。") != "[]") return false;
  if (review.json("去 New-York 开会。") != "[]") return false;

  review = {};
  review.offer_completed("去Newark开会","去New York开会");
  review.offer_completed("去Newark开会","去New York City开会");
  review.offer_completed("去Newark开会","去New  York开会");
  review.source = "去Newark开会";
  if (review.json("去 Newark 开会。") != R"([{"start":2,"end":8,"replacement":"New York","secondary":true}])")
    return false;

  review = {};
  review.offer_completed("我同意","我不同意");
  review.offer_completed("我同意","我不能同意");
  review.offer_completed("我同意","我同意吧");
  review.offer_completed("我同意","嗯我同意");
  review.source = "我同意";
  if (review.json("我同意。") != R"([{"start":1,"end":2,"replacement":"不同","secondary":true},{"start":1,"end":2,"replacement":"不能同","secondary":true}])")
    return false;
  if (review.json("我不同意。") != "[]") return false;
  review = {};
  review.offer_completed("we use github now","we use private github now");
  review.offer_completed("we use github now","we use <unk> github now");
  review.source = "we use github now";
  if (review.json("We use GitHub now.") != R"([{"start":7,"end":13,"replacement":"private GitHub","secondary":true}])")
    return false;

  review = {};
  review.offer(0,"音乐","音悦");
  review.source = "音乐";
  if (review.json("音，乐")!="[]") return false;

  review = {};
  review.offer(3,"play","place");
  review.offer(7," can","could");
  review.offer(7," can","CAN");
  review.source = "display can";
  return review.json("Display, can.")==R"([{"start":9,"end":12,"replacement":"could"}])";
}

static bool check_repeat_recovery() {
  using mobile::aed::stalled_tail;
  std::vector<uint32_t> speech{18,22,22,22,51};
  speech.insert(speech.end(),11,7);
  if (stalled_tail(speech)) return false;
  speech.insert(speech.end(),{9,7,7,7,7,7,7});
  if (stalled_tail(speech)) return false;
  speech.insert(speech.end(),160,13);
  if (!stalled_tail(speech)) return false;

  // A short repeated phrase is valid. A prolonged cycle can end in EOS
  // like a normal transcription, even with several distinct tokens.
  std::vector<uint32_t> cycle{3, 41};
  for (size_t i = 0; i < 3; ++i) cycle.insert(cycle.end(), {21, 35, 13, 88, 56});
  if (stalled_tail(cycle)) return false;
  for (size_t i = 0; i < 6; ++i) cycle.insert(cycle.end(), {21, 35, 13, 88, 56});
  if (!stalled_tail(cycle)) return false;
  cycle.back() = 20;
  if (stalled_tail(cycle)) return false;

  // Recover around the pause inside the failing window, away from its edges.
  std::vector<float> pcm(24*16000, .2f);
  std::fill_n(pcm.begin()+13*16000,1600,0.f);
  const auto cut = mobile::quiet_cut(pcm.data(),pcm.size()/2,2*16000);
  return cut >= 13*16000+640 && cut <= 13*16000+960;
}

static bool check_speech_route() {
  using namespace songyan::mobile::aed;
  using namespace songyan::mobile::dictation;
  if (mode_for_language(SYM_DICTATION_ENGLISH) != Mode::base ||
      mode_for_language(SYM_DICTATION_MANDARIN) != Mode::mandarin ||
      mode_for_language(SYM_DICTATION_OTHER) != Mode::reject) return false;
  ForeignSpeech mixed;
  const float han[] = {-8.f,8.f,-8.f}, latin[] = {-8.f,-8.f,8.f};
  for (int i=0; i<200; ++i)
    if (mixed.observe(han,SYM_DICTATION_MANDARIN)>.01f) return false;
  if (mixed.observe(latin,SYM_DICTATION_MANDARIN)<.99f ||
      mixed.observe(han,SYM_DICTATION_MANDARIN)<.99f ||
      ForeignSpeech().observe(han,SYM_DICTATION_ENGLISH)<.99f) return false;
  // Do not mistake a falling alarm for speech, or mute a syllable over it.
  std::vector<float> alarm(10400);
  for (size_t i=0; i<alarm.size(); ++i) {
    const double t = double(i)/16000;
    alarm[i] = .03f*std::sin(6.28318530718*(1600*t-312.5*t*t));
  }
  if (!tone_only(alarm)) return false;
  for (size_t i=8000; i<alarm.size(); ++i)
    alarm[i] += .02f*std::sin(.07*i) + .01f*std::sin(.14*i);
  if (tone_only(alarm)) return false;
  if (!inspect_activity(9600, SpeechWindow::Preview) ||
      inspect_activity(9600, SpeechWindow::ShortRecording) ||
      !inspect_activity(21600, SpeechWindow::ShortRecording) ||
      inspect_activity(9600, SpeechWindow::Full) || inspect_activity(21600, SpeechWindow::Split) ||
      !inspect_activity(80800, SpeechWindow::Full) || inspect_activity(240000, SpeechWindow::Full))
    return false;
  // The last second of a long recording, its provisional preview and a
  // standalone English reply may have identical samples but different context.
  if (english_window(16000, SpeechWindow::ShortRecording, true) != EnglishWindow::Reply ||
      english_window(16000, SpeechWindow::ShortRecording, false) != EnglishWindow::Off ||
      english_window(16000, SpeechWindow::Full, true) != EnglishWindow::Off ||
      english_window(16000, SpeechWindow::Split, true) != EnglishWindow::Off ||
      english_window(16000, SpeechWindow::Preview, true) != EnglishWindow::Off ||
      english_window(32000, SpeechWindow::Preview, true) != EnglishWindow::Off ||
      english_window(32000, SpeechWindow::Full, true) != EnglishWindow::Standard ||
      english_window(160001, SpeechWindow::Full, true) != EnglishWindow::Standard ||
      english_window(35 * 16000 + 1, SpeechWindow::Full, true) != EnglishWindow::Off) return false;
  ScriptEvidence words;
  words.observe("<sil>");
  words.observe("the next train leaves in twenty minutes");
  if (words.language()!=SYM_DICTATION_ENGLISH) return false;
  words.observe("站");
  if (words.language()!=SYM_DICTATION_OTHER) return false;
  ScriptEvidence passage;
  for (int i=0; i<4; ++i) passage.observe("我想预订明天的车票");
  passage.observe("Open");
  passage.observe("<sil>");
  passage.observe("AI");
  if (passage.language()!=SYM_DICTATION_MANDARIN) return false;
  passage.observe(" 的 app");
  if (passage.language()!=SYM_DICTATION_OTHER) return false;
  RecordingChoice recording;
  if (!recording.accept(1,1,SYM_EOS,"明天") || recording.restart()) return false;
  if (recording.accept(2,2,SYM_EOS,"meet") || !recording.restart()) return false;
  RecordingChoice dialogue;
  if (!dialogue.accept(1,1,SYM_EOS,"第一段") ||
      dialogue.accept(1,1,SYM_EOS,"嗯先等一下") || !dialogue.restart()) return false;
  RecordingChoice quick;
  if (!quick.accept(1,1,SYM_EOS,"我在 New",true) ||
      !quick.accept(1,1,SYM_EOS,"York 工作",true) ||
      quick.accept(1,1,SYM_EOS,"明年去 London",true) || !quick.restart()) return false;
  if (RecordingChoice().accept(2,2,SYM_EOS,"speak 慢一点",true)) return false;
  // The long-form decoder can stop early only when no suffix could
  // make the recording acceptable. Punctuation alone is inconclusive.
  RecordingChoice partial;
  if (!partial.allows_text(1,"2026，",true,false) ||
      !partial.allows_text(1,"New",true,false) ||
      !partial.allows_text(1," York",true,false) ||
      !partial.allows_text(1,"的",true,false) ||
      partial.allows_text(1,"A",true,false)) return false;
  RecordingChoice utterance;
  if (!utterance.allows_text(2,"…",true,false) ||
      utterance.allows_text(2,"去",true,false) ||
      utterance.allows_text(1,"嗯",false,false) ||
      utterance.allows_text(1,"呃",true,false) ||
      utterance.accept(2,2,SYM_EOS,"…",true)) return false;
  RecordingChoice truncated;
  if (truncated.accept(1,1,SYM_TOKEN_BUDGET,"一半") || truncated.restart()) return false;
  return !truncated.accept(1,1,SYM_EOS,"继续") && !RecordingChoice().accept(2,1,SYM_EOS,"错了") &&
         !RecordingChoice().accept(2,2,SYM_EOS,"");
}

static bool check_ctc_prepare_if_needed() {
  constexpr uint32_t dim = 64, vocab = 37, tile_size = 24, frames = 55;
  constexpr uint32_t expected_tiles = (frames + tile_size - 1) / tile_size;

  // Reference two-pass implementation matching original CtcGuide::needs_retry + prepare.
  auto reference_two_pass = [&](uint32_t n, size_t words, auto&& project,
                                std::vector<float>& ref_norm, std::vector<float>& ref_blank) {
    std::vector<float> tile(size_t(tile_size) * vocab);
    uint32_t last = 0;
    size_t count = 0;
    bool retry = false;
    for (uint32_t i = 0; i < n && !retry; i += tile_size) {
      const uint32_t width = std::min(n - i, tile_size);
      project(i, tile.data(), width);
      for (uint32_t j = 0; j < width; ++j) {
        const auto* row = tile.data() + size_t(j) * vocab;
        const auto word = uint32_t(std::max_element(row, row + vocab) - row);
        if (word && word != last && 5 * words < 4 * (++count)) {
          retry = true;
          break;
        }
        last = word;
      }
    }
    ref_norm.resize(n);
    ref_blank.resize(n);
    for (uint32_t i = 0; i < n; i += tile_size) {
      const uint32_t width = std::min(n - i, tile_size);
      project(i, tile.data(), width);
      for (uint32_t j = 0; j < width; ++j) {
        const auto* row = tile.data() + size_t(j) * vocab;
        const float peak = *std::max_element(row, row + vocab);
        float sum = 0.f;
        for (uint32_t z = 0; z < vocab; ++z) sum += std::exp(row[z] - peak);
        ref_norm[i + j] = peak + std::log(sum);
        ref_blank[i + j] = row[0] - ref_norm[i + j];
      }
    }
    return retry;
  };

  // 1. Real quantized int4 Linear::apply across multiple tiles (including partial tail).
  {
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> unit(-1.f, 1.f);
    std::vector<uint8_t> data(vocab * dim / 2);
    std::vector<uint16_t> scales(vocab * dim / 32);
    std::vector<float> bias(vocab), memory(frames * dim);
    for (auto& v : data) v = uint8_t(gen());
    for (auto& s : scales) s = 0x2000 + gen() % 0x1800;
    for (auto& b : bias) b = unit(gen);
    for (auto& x : memory) x = unit(gen);

    mobile::features::Linear head{
        QMatrix{data.data(), {nullptr}, scales.data(), vocab, dim, 32, true},
        bias.data(),
    };
    QuantScratch scratch;
    auto run_linear = [&](uint32_t offset, float* dst, uint32_t width) {
      head.apply(scratch, memory.data() + size_t(offset) * dim, dst, width);
    };

    for (size_t words : {size_t(0), size_t(5), size_t(40), size_t(100)}) {
      std::vector<float> ref_norm, ref_blank;
      const bool expected_retry = reference_two_pass(frames, words, run_linear, ref_norm, ref_blank);

      std::vector<float> tile(size_t(tile_size) * vocab), norm(frames), blank(frames);
      uint32_t proj_calls = 0, interrupt_calls = 0;
      const bool got_retry = mobile::ctc::prepare_if_needed(
          frames, tile_size, vocab, words,
          [&] { ++interrupt_calls; },
          [&](uint32_t offset, float* dst, uint32_t width) {
            ++proj_calls;
            run_linear(offset, dst, width);
          },
          tile.data(), norm.data(), blank.data());
      if (got_retry != expected_retry) return false;
      if (proj_calls != expected_tiles || interrupt_calls != expected_tiles) return false;
      if (!std::equal(ref_norm.begin(), ref_norm.end(), norm.begin())) return false;
      if (!std::equal(ref_blank.begin(), ref_blank.end(), blank.begin())) return false;
    }
  }

  // 2. Cross-tile CTC collapsing: same label across tile boundary vs separated by blank.
  {
    std::vector<uint32_t> peaks(frames, 0);
    // Tile 0: tokens 5, 6, and 7 continuing across tile 0->1 boundary (frames 23, 24).
    peaks[0] = 5;
    peaks[1] = 5;
    peaks[5] = 6;
    peaks[23] = 7;
    peaks[24] = 7;  // Must collapse with frame 23 -> still count 3.
    peaks[25] = 0;  // Blank resets last.
    peaks[26] = 7;  // Repeat after blank -> count 4.
    // Blank at end of tile 1 (frame 47 = 0) followed by token at start of tile 2 (frame 48 = 7).
    peaks[47] = 0;
    peaks[48] = 7;  // Count 5.
    // Total collapsed non-blank tokens = 5.
    // 5 * words < 4 * 5 = 20 => retry iff words <= 3; words == 4 gives 20 < 20 (false).
    auto synth = [&](uint32_t offset, float* dst, uint32_t width) {
      for (uint32_t j = 0; j < width; ++j) {
        auto* row = dst + size_t(j) * vocab;
        for (uint32_t z = 0; z < vocab; ++z) row[z] = -2.f + 0.01f * float((offset + j + z) % 13);
        row[peaks[offset + j]] = 3.5f;
      }
    };
    for (size_t words : {size_t(3), size_t(4)}) {
      std::vector<float> ref_norm, ref_blank;
      const bool expected_retry = reference_two_pass(frames, words, synth, ref_norm, ref_blank);
      if (expected_retry != (words == 3)) return false;

      std::vector<float> tile(size_t(tile_size) * vocab), norm(frames), blank(frames);
      uint32_t proj_calls = 0;
      const bool got_retry = mobile::ctc::prepare_if_needed(
          frames, tile_size, vocab, words, [] {},
          [&](uint32_t offset, float* dst, uint32_t width) {
            ++proj_calls;
            synth(offset, dst, width);
          },
          tile.data(), norm.data(), blank.data());
      if (got_retry != expected_retry || proj_calls != expected_tiles) return false;
      if (!std::equal(ref_norm.begin(), ref_norm.end(), norm.begin())) return false;
      if (!std::equal(ref_blank.begin(), ref_blank.end(), blank.begin())) return false;
    }
  }

  // 3. Zero frames and interrupt cancellation before projecting the second tile.
  {
    std::vector<float> tile(size_t(tile_size) * vocab);
    uint32_t proj_calls = 0, interrupt_calls = 0;
    if (mobile::ctc::prepare_if_needed(
            0, tile_size, vocab, 0,
            [&] { ++interrupt_calls; },
            [&](uint32_t, float*, uint32_t) { ++proj_calls; },
            tile.data(), nullptr, nullptr))
      return false;
    if (proj_calls != 0 || interrupt_calls != 0) return false;

    std::vector<float> norm(frames), blank(frames);
    bool caught = false;
    try {
      mobile::ctc::prepare_if_needed(
          frames, tile_size, vocab, 0,
          [&] {
            if (++interrupt_calls == 2) throw 1;
          },
          [&](uint32_t, float* dst, uint32_t width) {
            ++proj_calls;
            std::fill_n(dst, size_t(width) * vocab, 0.f);
          },
          tile.data(), norm.data(), blank.data());
    } catch (int) {
      caught = true;
    }
    if (!caught || proj_calls != 1 || interrupt_calls != 2) return false;
  }

  return true;
}

int main() {
  if (!check_ctc_prepare_if_needed()) {
    std::fprintf(stderr, "Fused CTC retry/prepare check failed\n");
    return 1;
  }
  if (!check_repeat_recovery()) return 1;
  if (!check_english_projection<8>() || !check_english_projection<16>()) return 1;
  if (!check_projection_delta<32>() || !check_projection_delta<5120>()) return 1;
  if (!check_speech_route()) return 1;
  if (!check_utf8_fragments()) return 1;
  if (!check_english_numbers()) {
    std::fprintf(stderr, "English numbers or speech alternatives changed meaning\n");
    return 1;
  }
  if (!check_speech_review()) {
    std::fprintf(stderr, "Speech alternatives did not align with the edited UTF-16 text\n");
    return 1;
  }
  if (!check_cached_values<64,SpeechQ4G32>() ||
      !check_cached_values<64>() || !check_cached_values<128>()) {
    std::fprintf(stderr, "Grouped attention changed a cached value sum\n");
    return 1;
  }
  if (!check_spoken_attention()) {
    std::fprintf(stderr, "Parallel queries changed the acoustic attention result\n");
    return 1;
  }
  if (!check_kv<64>() || !check_kv<128>() || !check_speech_kv()) {
    std::fprintf(stderr, "Q8_G32 attention differs from its representable inputs\n");
    return 1;
  }
  if (!check_conversation_projection() || !check_rows(false, 24)) {
    std::fprintf(stderr, "Rank-24 audio projection lost part of the signal\n");
    return 1;
  }
  for (auto width : {96u, 896u, 1024u, 1536u, 3072u, 3584u, 5120u}) {
    if (!check_rows(true, width) || !check_rows(false, width)) return 1;
  }
  for (auto width : {96u, 896u, 1280u, 2560u, 5120u, 6144u}) {
    if (!check_mixed_scales(width)) {
      std::fprintf(stderr, "Mixed W4 projection changed at %u columns\n", width);
      return 1;
    }
  }
  return 0;
}
