#pragma once

#include "key_alignment.h"

namespace songyan::mobile {

struct KeyEvidence {
  const uint16_t* glyph = nullptr;
  uint32_t classes = 0;
  Floats scores;

  float align(uint32_t first,uint32_t stop,std::string_view word) const;
};

class KeyEncoder {
  static constexpr uint32_t width = 192;
  static constexpr uint32_t inventory = 0xa000-0x3400;
  static constexpr uint32_t distance[] = {1,1,2,4,8,4,1};
  struct Block {
    const float *norm, *ff_norm;
    QMatrix mix, expand, reduce;
  };
  Mapped file;
  const uint16_t* glyph;
  const float *embedding, *out_norm, *bias;
  Block blocks[std::size(distance)];
  QMatrix head;

 public:
  float weight = 0.f;
  int open(const char* path);
  int encode(int layout, std::string_view keys, KeyEvidence& out) const;
};

}  // namespace songyan::mobile
