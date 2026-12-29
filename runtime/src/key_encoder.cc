#include "key_encoder.h"

namespace songyan::mobile {

int KeyEncoder::open(const char* path) {
  if (int rc = file.open_file(path)) return rc;
  struct Header {
    char magic[4];
    uint32_t version, dim, depth, chars, bits;
    uint64_t bytes;
  } h;
  std::memcpy(&h,file.data,sizeof(h));
  if (std::memcmp(h.magic,"SYKE",4) || h.version != 1 || h.dim != width ||
      h.depth != std::size(distance) || !h.chars || h.chars > inventory ||
      h.bits != 8 || h.bytes != file.size) return SYM_FORMAT;
  Reader r{file,8};
  glyph = r.take<uint16_t>(inventory);
  embedding = r.take<float>(61*width);
  for (auto& b : blocks) {
    b.norm = r.take<float>(width);
    b.mix = r.matrix(width,3*width);
    b.ff_norm = r.take<float>(width);
    b.expand = r.matrix(4*width,width);
    b.reduce = r.matrix(width,2*width);
  }
  out_norm = r.take<float>(width);
  head = r.matrix(h.chars+1,width);
  bias = r.take<float>(head.rows);
  if (!r.ok || r.offset != file.size ||
      *std::max_element(glyph,glyph+inventory) > h.chars) return SYM_FORMAT;
  return SYM_OK;
}

int KeyEncoder::encode(int layout, std::string_view keys, KeyEvidence& out) const {
  if (layout != SYM_PINYIN && layout != SYM_FLYPY && layout != SYM_NINE) return SYM_INVALID;
  const auto n = uint32_t(keys.size());
  Floats state(n*width), tmp(n*width), joined(n*3*width), expanded(n*4*width);
  QuantScratch q;
  for (uint32_t i=0; i<n; ++i) {
    const unsigned k = uint8_t(keys[i]);
    if (layout == SYM_NINE ? (k<'2' || k>'9') : (k<'a' || k>'z')) return SYM_INVALID;
    const unsigned id = layout == SYM_NINE ? 53+k-'2' : (layout == SYM_PINYIN ? 1 : 27)+k-'a';
    std::copy_n(embedding+id*width,width,state.data()+i*width);
  }
  for (uint32_t i=0; i<std::size(distance); ++i) {
    const auto& b = blocks[i];
    const auto d = distance[i];
    for (uint32_t t=0; t<n; ++t)
      norm(state.data()+t*width,b.norm,tmp.data()+t*width,width,1.e-5f);
    for (uint32_t t=0; t<n; ++t) {
      auto* dst = joined.data()+t*3*width;
      if (t>=d) std::copy_n(tmp.data()+(t-d)*width,width,dst);
      else std::fill_n(dst,width,0.f);
      std::copy_n(tmp.data()+t*width,width,dst+width);
      if (t+d<n) std::copy_n(tmp.data()+(t+d)*width,width,dst+2*width);
      else std::fill_n(dst+2*width,width,0.f);
    }
    q.prefill(b.mix,joined.data(),tmp.data(),n);
    add(state.data(),tmp.data(),1.f,n*width);
    for (uint32_t t=0; t<n; ++t)
      norm(state.data()+t*width,b.ff_norm,tmp.data()+t*width,width,1.e-5f);
    q.prefill(b.expand,tmp.data(),expanded.data(),n);
    for (uint32_t t=0; t<n; ++t) {
      auto* gate = expanded.data()+t*4*width;
      swiglu(gate,gate+2*width,2*width);
      std::copy_n(gate,2*width,joined.data()+t*2*width);
    }
    q.prefill(b.reduce,joined.data(),tmp.data(),n);
    add(state.data(),tmp.data(),1.f,n*width);
  }
  for (uint32_t t=0; t<n; ++t)
    norm(state.data()+t*width,out_norm,tmp.data()+t*width,width,1.e-5f);
  out.glyph = glyph;
  out.classes = head.rows;
  out.scores.resize(n*head.rows);
  q.prefill(head,tmp.data(),out.scores.data(),n);
  // All alignments consume the same keys. Subtracting blank logits removes the
  // per-key normalizer and permits arbitrary word breaks in the dictionary.
  for (uint32_t t=0; t<n; ++t) {
    auto* row = out.scores.data()+t*head.rows;
    const float blank = row[0]+bias[0];
    for (uint32_t j=0; j<head.rows; ++j) row[j] += bias[j]-blank;
  }
  return SYM_OK;
}

float KeyEvidence::align(uint32_t first, uint32_t stop, std::string_view word) const {
  if (word.empty() || word.size()%3 || word.size()/3 > stop-first) return -INFINITY;
  const auto n = uint32_t(word.size()/3);
  uint16_t ids[max_keys];
  const auto* p = reinterpret_cast<const uint8_t*>(word.data());
  for (uint32_t i=0; i<n; ++i,p+=3) {
    if ((p[0]&0xf0)!=0xe0 || (p[1]&0xc0)!=0x80 || (p[2]&0xc0)!=0x80) return -INFINITY;
    const unsigned ch = ((p[0]&15)<<12)|((p[1]&63)<<6)|(p[2]&63);
    if (ch<0x3400 || ch>=0xa000 || !(ids[i]=glyph[ch-0x3400])) return -INFINITY;
  }
  float path[max_keys+1];
  path[0] = 0.f;
  std::fill_n(path+1,n,-INFINITY);
  for (uint32_t t=first; t<stop; ++t) {
    const auto* row = scores.data()+t*classes;
    for (uint32_t j=std::min(n,t-first+1); j; --j) {
      const float emit = path[j-1]+row[ids[j-1]];
      const float skip = path[j];
      path[j] = std::max(emit,skip)+std::log1p(std::exp(-std::abs(emit-skip)));
    }
  }
  return path[n];
}

}  // namespace songyan::mobile
