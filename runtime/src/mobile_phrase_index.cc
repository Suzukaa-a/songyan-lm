// Score competing spellings from a read-only, pronunciation-sorted dictionary.
#include "mobile_internal.h"

#include <map>

namespace songyan::mobile {
namespace {
using Evidence = std::array<double, 9>;
using Alternatives = std::map<uint16_t, Evidence>;
constexpr uint16_t first = 0x4e00, last = 0x9fff;

void add(Evidence& e, unsigned where, double context, uint32_t count, bool interior) {
  if (!count) return;
  double strength = std::log1p(double(count));
  e[where] = std::max(e[where], context);
  e[where+1] = std::max(e[where+1], strength);
  e[where+2] = std::max(e[where+2], context*strength);
  e[where+3] += 1.;
  if (!where && interior) e[4] = std::max(e[4], context);
}

double preference(const double* w, const Evidence& next, const Evidence& old,
                  bool seen, bool repeated, PronunciationCost cost) {
  if (cost.present) w+=30;
  double x = 0.;
  for (unsigned j=0; j<9; ++j) x += w[j] * ((j==3 || j==8) ? std::log1p(next[j]) : next[j]);
  for (unsigned j=0; j<9; ++j) x += w[j+9] * ((j==3 || j==8) ? std::log1p(old[j]) : old[j]);
  for (unsigned j=0; j<9; ++j) x += w[j+18] * (next[j] > old[j]);
  x += w[27]*seen + w[28]*repeated;
  if (!cost.present) return w[29]+x;
  x += w[29]*cost.proposed + w[30]*std::min(2.,cost.proposed) + w[31]*cost.runner_up;
  x += w[32]*(cost.proposed==cost.runner_up && cost.proposed<12.);
  return w[33]+x;
}

void collect(const PhraseIndex& index, const uint16_t* phrase, unsigned n,
             std::array<Alternatives,8>& pending, size_t pos) {
  const unsigned stride = n+2;
  const auto* base = index.table[n];
  auto compare = [&](const uint16_t* row) {
    for (unsigned i=0; i<n; ++i) {
      int d = int(index.phones[row[i]]) - int(index.phones[phrase[i]]);
      if (d) return d;
    }
    return 0;
  };
  uint32_t lo = 0, hi = index.sizes[n];
  while (lo<hi) {
    uint32_t m = lo+(hi-lo)/2;
    if (compare(base+size_t(m)*stride)<0) lo = m+1;
    else hi = m;
  }
  for (;lo<index.sizes[n];++lo) {
    const uint16_t* row = base+size_t(lo)*stride;
    if (compare(row)) break;
    unsigned changes = 0;
    for (unsigned i=0;i<n;++i) changes += row[i]!=phrase[i];
    if (changes > std::min(2u,n-2)) continue;
    const double context = n-std::max(1u,changes);
    uint32_t packed = uint32_t(row[n]) | (uint32_t(row[n+1])<<16);
    for (unsigned i=0;i<n;++i) {
      if (changes && row[i]==phrase[i]) continue;
      if (row[i]<first || row[i]>last) continue;
      auto& e = pending[(pos+i)%8][row[i]];
      add(e,0,context,packed & 0x0fffffff,i && i+1<n);
      add(e,5,context,packed >> 28,false);
    }
  }
}
}  // namespace

int PhraseIndex::open(const char* path) {
  int code = file.open_file(path);
  if (code) return code;
  auto* h = reinterpret_cast<const uint32_t*>(file.data);
  if (std::memcmp(h,"SYPI",4) || h[1]!=1) return SYM_FORMAT;
  Reader r{file,0};
  rule = r.take<double>(64);
  phones = r.take<uint16_t>(65536);
  for (unsigned n=3;n<=8;++n) {
    sizes[n]=h[n];
    if (sizes[n]>file.size/((n+2)*2)) return SYM_FORMAT;
    table[n]=r.take<uint16_t>(size_t(sizes[n])*(n+2));
  }
  if (!r.ok || r.offset!=file.size) return SYM_FORMAT;
  for (unsigned i=0;i<64;++i) if (!std::isfinite(rule[i])) return SYM_FORMAT;
  return SYM_OK;
}

bool PhraseIndex::correct(std::string& text, uint32_t samples, const PronunciationEvidence& acoustic) const {
  if (samples < 15u*16000 || text.size()<24*3) return false;
  for (unsigned char c : text)
    if ((c>='A' && c<='Z') || (c>='a' && c<='z')) return false;

  // Only three-byte Han units are replaceable. Other bytes break the phrase,
  // including punctuation and all non-BMP characters.
  auto han = [&](size_t i) -> uint16_t {
    if (i+2>=text.size()) return 0;
    auto* p = reinterpret_cast<const uint8_t*>(text.data()+i);
    if ((p[0]&0xf0)!=0xe0 || (p[1]&0xc0)!=0x80 || (p[2]&0xc0)!=0x80) return 0;
    uint16_t cp = uint16_t(((p[0]&15)<<12) | ((p[1]&63)<<6) | (p[2]&63));
    return cp>=first && cp<=last ? cp : 0;
  };
  std::vector<uint8_t> seen(last-first+1);
  size_t total = 0;
  for (size_t i=0;i<text.size();) {
    if (auto cp=han(i)) {
      if (seen[cp-first]<2) ++seen[cp-first];
      ++total;
      i+=3;
    } else ++i;
  }
  if (total<24) return false;
  bool changed=false;
  // Once all spans starting at this position are scored, future windows
  // cannot refer to it. No later input is affected by its replacement.
  std::array<Alternatives,8> pending;
  for (size_t i=0,pos=0;i<text.size();) {
    uint16_t window[8];
    unsigned n=0;
    while (n<8 && (window[n]=han(i+3*n))!=0) ++n;
    if (!n) { ++i; continue; }
    for (unsigned k=3;k<=n;++k) collect(*this,window,k,pending,pos);
    auto& options = pending[pos%8];
    if (!options.empty()) {
      const auto& original = options[window[0]];
      double best = 0.;
      uint16_t choice = window[0];
      for (const auto& [cp,ev] : options) {
        if (cp==window[0]) continue;
        auto cost = acoustic ? acoustic(i,cp) : PronunciationCost{};
        double value = preference(rule,ev,original,seen[cp-first]>0,seen[window[0]-first]>1,cost);
        if (value>best) { choice=cp; best=value; }
      }
      if (choice!=window[0]) {
        text[i]=char(0xe0|(choice>>12));
        text[i+1]=char(0x80|((choice>>6)&63));
        text[i+2]=char(0x80|(choice&63));
        changed=true;
      }
      options.clear();
    }
    ++pos;
    i+=3;
  }
  return changed;
}
}  // namespace songyan::mobile

