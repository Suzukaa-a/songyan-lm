#ifndef SONGYAN_GRAMMAR_H_
#define SONGYAN_GRAMMAR_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef SYLM_LOAD_STATUS_DEFINED
#define SYLM_LOAD_STATUS_DEFINED
typedef enum sylm_load_status {
  SYLM_LOAD_OK = 0,
  SYLM_LOAD_NOT_CONFIGURED = 1,
  SYLM_LOAD_FILE_NOT_FOUND = 2,
  SYLM_LOAD_IO_OR_MMAP_FAILED = 3,
  SYLM_LOAD_INVALID_HEADER_OR_CORRUPT = 4,
  SYLM_LOAD_UNSUPPORTED_VERSION = 5,
  SYLM_LOAD_OUT_OF_MEMORY = 6,
} sylm_load_status_t;
#endif

typedef struct SygrModel SygrModel;

/* Open a read-only mmap'd .sygr (Songyan Grammar v1) binary file.
 * Returns NULL on failure. Zero heap allocation for N-gram tables. */
SygrModel* sygr_model_load_mmap(const char* path);
SygrModel* sygr_model_load_mmap_ex(const char* path, sylm_load_status_t* out_status);

/* Free model and unmap memory. */
void sygr_model_free(SygrModel* model);

/* Score `word` given preceding `context` (both UTF-8, NUL-terminated) using
 * true Modified Kneser-Ney backoff + signed negative typo penalties.
 * Compatible with librime::Grammar::Query(context, word, is_rear). */
double sygr_query(const SygrModel* model, const char* context, const char* word, int is_rear);

/* Model stats for diagnostics. */
typedef struct SygrStats {
  uint32_t version;
  uint32_t max_order;
  uint64_t counts[6];   /* 1-gram .. 6-gram entry counts (v1 uses [0..3]) */
  uint64_t typo_count;  /* signed negative typo penalty entries */
  uint64_t file_bytes;
} SygrStats;

void sygr_model_stats(const SygrModel* model, SygrStats* out_stats);

#ifdef __cplusplus
}
#endif

#endif  /* SONGYAN_GRAMMAR_H_ */
