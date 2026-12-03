#ifndef SONGYAN_LM_RIME_H_
#define SONGYAN_LM_RIME_H_

#include <stddef.h>
#include "songyan_lm.h"
#include "songyan_grammar.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Static link anchor (same pattern as rb_require_grammar / rb_require_predict).
 * Registers the "songyan_lm" Rime module providing "songyan_lm_filter". */
SYLM_API void sylm_rime_register_module(void);

/* Load or hot-swap a .sylm model via read-only mmap on the engine serial thread.
 * Returns 0 on success, non-zero on error (fail-closed: filter becomes pass-through). */
SYLM_API int sylm_rime_load_model(const char* sylm_path);
SYLM_API void sylm_rime_unload_model(void);
SYLM_API int sylm_rime_is_loaded(void);

/* Enable/disable neural reranking & prediction (e.g. set 0 for password fields or
 * IME_FLAG_NO_PERSONALIZED_LEARNING). Fail-closed when 0. */
SYLM_API void sylm_rime_set_enabled(int enabled);

/* Enable/disable post-commit prediction independently of live typing reranking.
 * Also configurable per-schema via `songyan_lm/prediction: false` in Rime YAML. */
SYLM_API void sylm_rime_set_prediction_enabled(int enabled);

/* Enable/disable Tier-3 constrained pinyin-to-hanzi supplemental candidate generation.
 * Defaults to schema YAML (`songyan_lm/tier3`, default false) unless overridden here
 * (1 = force enable, 0 = force disable, -1 = defer to schema YAML). */
SYLM_API void sylm_rime_set_tier3_enabled(int enabled);

/* Select Tier-3 trigger policy:
 *   1  = on-demand (mobile): run only when host arms a one-shot trigger after ~100 ms pause;
 *   0  = sync (desktop): run synchronously when length and Top-1/Top-2 margin gates pass;
 *  -1  = defer to schema YAML (`songyan_lm/tier3_on_demand`, default false). */
SYLM_API void sylm_rime_set_tier3_on_demand(int on_demand);

/* Arm a one-shot Tier-3 generation pass for on-demand mode (call on engine serial thread
 * after a typing pause, then refresh candidates). Automatically disarmed on consumption,
 * new keystrokes, or pending_keys > 0. Never spawns threads inside the Rime filter. */
SYLM_API void sylm_rime_trigger_tier3_once(void);

/* Atomic keystroke coalescing hint: when pending_keys > 0 (user mid-burst),
 * songyan_lm_filter skips neural scoring and passes Rime candidates straight through. */
SYLM_API void sylm_rime_set_pending_keys(int pending_keys);

/* Update bounded UTF-8 text before cursor (called on focus/selection/commit on engine thread). */
SYLM_API int sylm_rime_set_context(const char* utf8_before_cursor, size_t byte_len);

/* Clear KV-cache on memory warning (iOS memory warning / Android onTrimMemory). */
SYLM_API void sylm_rime_trim_memory(void);

/* Post-commit next-word / next-phrase / smart punctuation prediction. */
SYLM_API int sylm_rime_predict_next(
    int beam_width,
    int max_steps,
    int top_k,
    sylm_prediction_t* out_preds);

/* Mid-word / prefix completion from current context. */
SYLM_API int sylm_rime_complete_prefix(
    const char* prefix_utf8,
    size_t prefix_len,
    int max_steps,
    int top_k,
    sylm_prediction_t* out_preds);

/* Load or hot-swap a .sygr (Songyan Grammar v1) model via read-only mmap. */
SYLM_API int sylm_rime_load_grammar(const char* sygr_path);
SYLM_API void sylm_rime_unload_grammar(void);

#ifdef __cplusplus
}
#endif

#endif  // SONGYAN_LM_RIME_H_
