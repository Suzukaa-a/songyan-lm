#ifndef SONGYAN_LM_H_
#define SONGYAN_LM_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define SYLM_API __attribute__((visibility("default")))
#else
#define SYLM_API
#endif

typedef struct sylm_model sylm_model_t;
typedef struct sylm_session sylm_session_t;

typedef struct sylm_prediction {
  char text[64];
  float score;
} sylm_prediction_t;

typedef struct sylm_hypothesis {
  char text[192];
  float score;
} sylm_hypothesis_t;

/* Load an INT8 .sylm model via read-only mmap. Returns NULL on error. */
SYLM_API sylm_model_t* sylm_model_load_mmap(const char* path);
SYLM_API void sylm_model_free(sylm_model_t* model);

/* Create/destroy a per-engine-thread inference session holding the KV-cache. */
SYLM_API sylm_session_t* sylm_session_create(const sylm_model_t* model);
SYLM_API void sylm_session_free(sylm_session_t* session);

/* Release KV-cache state on memory pressure (iOS memory warning / Android onTrimMemory). */
SYLM_API void sylm_session_trim_memory(sylm_session_t* session);

/* Set or incrementally advance the context before the cursor (UTF-8).
 * Returns number of cached context tokens, or -1 on error. */
SYLM_API int sylm_session_set_context(
    sylm_session_t* session,
    const char* utf8_text,
    size_t byte_len);

/* Mode 1 (Typing / Rerank): Score candidates using cached context + self-normalized
 * candidate dot products (skips full-vocab LM head for <3ms latency).
 * Returns 0 on success, non-zero on error. */
SYLM_API int sylm_score_candidates(
    sylm_session_t* session,
    const char* const* candidates_utf8,
    size_t candidate_count,
    float* out_scores,
    int length_norm);

/* Mode 2 (Post-commit / Pause): Predict top next words, short phrases, and smart
 * punctuation using full tied INT8 LM head + narrow beam search.
 * Returns number of predictions written to out_preds. */
SYLM_API int sylm_predict_next(
    sylm_session_t* session,
    int beam_width,
    int max_steps,
    int top_k,
    sylm_prediction_t* out_preds);

/* Mode 3 (Inline Completion): Extend a partial prefix (e.g. "ref" or "人工") from
 * the current context. Returns number of completions written to out_preds. */
SYLM_API int sylm_complete_prefix(
    sylm_session_t* session,
    const char* prefix_utf8,
    size_t prefix_len,
    int max_steps,
    int top_k,
    sylm_prediction_t* out_preds);

/* Mode 4 (Tier 3 Pinyin-to-Hanzi Supplemental Generation):
 * Runs constrained syllable-by-syllable beam search from `<ctx><PY>syl_1..syl_n<HZ>`
 * using batched Trie-GEMM (batch = beam_width). Each `allowed_chars_utf8[i]` is a
 * concatenated UTF-8 string of valid single characters for `syllables[i]`.
 * Does not mutate session context cache. Returns number of hypotheses written (<=top_k),
 * or 0 if the model does not include v9 pinyin tokens. */
SYLM_API int sylm_generate_from_pinyin(
    sylm_session_t* session,
    const char* const* syllables,
    const char* const* allowed_chars_utf8,
    size_t syllable_count,
    int beam_width,
    int top_k,
    sylm_hypothesis_t* out_hyps);

#ifdef __cplusplus
}
#endif

#endif  // SONGYAN_LM_H_
