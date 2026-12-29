#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(__GNUC__) || defined(__clang__)
#define SYM_API __attribute__((visibility("default")))
#else
#define SYM_API
#endif

enum {
  SYM_OK = 0, SYM_INVALID = -1, SYM_IO = -2, SYM_FORMAT = -3,
  SYM_LIMIT = -4, SYM_NO_AUDIO = -5, SYM_MEMORY = -6, SYM_CANCELLED = -7
};
