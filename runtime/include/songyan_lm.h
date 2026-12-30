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

#ifndef SYLM_LOAD_STATUS_DEFINED
#define SYLM_LOAD_STATUS_DEFINED
typedef enum sylm_load_status {
  SYLM_LOAD_OK = 0,
  SYLM_LOAD_UNREADABLE = 1,
  SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE = 2,
  SYLM_LOAD_OUT_OF_MEMORY = 3,
} sylm_load_status_t;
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

/* Load an INT8/INT4 .sylm model via read-only mmap (by path or open POSIX fd). Returns NULL on error. */
SYLM_API sylm_model_t* sylm_model_load_mmap(const char* path);
SYLM_API sylm_model_t* sylm_model_load_mmap_ex(const char* path, sylm_load_status_t* out_status);
SYLM_API sylm_model_t* sylm_model_load_fd(int fd);
SYLM_API void sylm_model_free(sylm_model_t* model);

/* Create/destroy a per-engine-thread inference session holding the KV-cache. */
SYLM_API sylm_session_t* sylm_session_create(const sylm_model_t* model);
SYLM_API sylm_session_t* sylm_session_create_ex(
    const sylm_model_t* model,
    sylm_load_status_t* out_status);
SYLM_API void sylm_session_free(sylm_session_t* session);

/* Optional v9 cancellation for context, candidate scoring and next-word prediction.
 * Set and clear on the inference thread. A request stays cancelled until cleared. */
typedef int (*sylm_cancel_fn)(const void* user_data);
SYLM_API void sylm_session_set_cancel_callback(
    sylm_session_t* session, sylm_cancel_fn should_cancel, const void* user_data);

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

/* Mode 5a (Zero-Cost Per-Character Surprise Profile):
 * Reads exact per-codepoint conditional log-probabilities logP(c_i | ctx, c_<i) for
 * `candidate_utf8` directly from the persistent candidate prefix-trie KV-cache (`cand_pool`).
 * When `candidate_utf8` was just scored by `sylm_score_candidates`, this performs ZERO
 * Transformer forward passes (<0.05 ms). Writes scores into `out_char_scores[0..n-1]`
 * (up to `max_chars`) and returns the number of UTF-8 codepoints written, or -1 on error. */
SYLM_API int sylm_score_token_profile(
    sylm_session_t* session,
    const char* candidate_utf8,
    float* out_char_scores,
    size_t max_chars);

/* Mode 5b (Surgical Local KV-Cached Span Patch — Fast Tier-3 & Neighbor Typo Repair):
 * Reuses `cand_pool`'s persistent KV-cache for `prefix_utf8` (0 forward steps on cache hit),
 * runs narrow constrained beam search ONLY across `span_len` (1..6) uncertain/typo positions
 * using `allowed_chars_utf8[0..span_len-1]`, and verifies `suffix_utf8` across surviving beams
 * in one batched Trie-GEMM pass.
 *
 * `allowed_penalties` is optional (NULL = 0.0f for all chars); when non-NULL,
 * `allowed_penalties[s][k]` adds a log-prior penalty (e.g. `-lambda * key_dist` for 1-edit
 * neighbor syllables, `0.0f` for exact syllable chars) to the k-th UTF-8 character of
 * `allowed_chars_utf8[s]`.
 *
 * Output `out_hyps[i].text` holds the complete sentence `prefix + patched_span + suffix`,
 * and `out_hyps[i].score` holds the exact full-sentence self-normalized score (including
 * penalties), directly comparable to `sylm_score_candidates(..., length_norm=0)`.
 * Returns number of hypotheses written (<= top_k), or 0 on error. */
SYLM_API int sylm_patch_span(
    sylm_session_t* session,
    const char* prefix_utf8,
    const char* const* allowed_chars_utf8,
    const float* const* allowed_penalties,
    size_t span_len,
    const char* suffix_utf8,
    int beam_width,
    int top_k,
    sylm_hypothesis_t* out_hyps);

#ifdef __cplusplus
}
#endif

#endif  // SONGYAN_LM_H_
