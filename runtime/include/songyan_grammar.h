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
  SYLM_LOAD_UNREADABLE = 1,
  SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE = 2,
  SYLM_LOAD_OUT_OF_MEMORY = 3,
} sylm_load_status_t;
#endif

typedef struct SygrModel SygrModel;

/* Open a read-only mmap'd .sygr (Songyan Grammar v1) binary file (by path or open POSIX fd).
 * Returns NULL on failure. Zero heap allocation for N-gram tables. */
SygrModel* sygr_model_load_mmap(const char* path);
SygrModel* sygr_model_load_mmap_ex(const char* path, sylm_load_status_t* out_status);
SygrModel* sygr_model_load_fd(int fd);

/* Free model and unmap memory. */
void sygr_model_free(SygrModel* model);

/* Distinct for every model loaded, even when a new one reuses the old address. */
uint64_t sygr_model_serial(const SygrModel* model);

/* Score `word` given preceding `context` (both UTF-8, NUL-terminated) using
 * true Modified Kneser-Ney backoff + signed negative typo penalties.
 * Compatible with librime::Grammar::Query(context, word, is_rear). */
double sygr_query(const SygrModel* model, const char* context, const char* word, int is_rear);

#ifdef __ANDROID__
/* Best-effort read-ahead for sentence-initial and contextual prefix scores.
 * The mapped file and candidate strings stay read-only. */
void sygr_prefetch_prefix(const SygrModel* model, const char* context,
                          const char* const* words, size_t count);
#endif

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
#if defined(__APPLE__) || defined(__ANDROID__)
#include <string>
#include <vector>

// Called only from the serial Rime thread. Input strings are borrowed for one
// graph node and must never be retained with the mapped grammar.
bool sygr_wants_graph_prefetch(const SygrModel* model);
void sygr_prefetch_graph(const SygrModel* model, const std::vector<std::string>& contexts,
                         const std::vector<const std::string*>& words);
#endif
#endif

#endif  /* SONGYAN_GRAMMAR_H_ */
