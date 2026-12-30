#ifndef SONGYAN_LM_RIME_H_
#define SONGYAN_LM_RIME_H_

#include <stddef.h>
#include "songyan_lm.h"
#include "songyan_grammar.h"

#ifdef __cplusplus
extern "C" {
#endif

/* THREADING CONTRACT
 * librime is a per-process singleton and every function below mutates process-wide state that
 * the Rime engine also touches. Call them ONLY on the engine serial thread (iOS EngineOpQueue,
 * Android single-threaded engine dispatcher) — including sylm_rime_trim_memory(), which frees
 * the KV-cache and session personalization while the filter may be reading it.
 * The ONE exception is sylm_rime_set_pending_keys(), which is a plain atomic store and may be
 * called from the key-input thread.
 * Never call back into the engine from a librime notification callback.
 *
 * HOST PROPERTIES (set with RimeSetProperty on the engine thread, read by the filter)
 *   songyan_lm.context        UTF-8 text before the cursor.
 *   songyan_lm.enabled        "1" / "0"; "0" in password and no-personalized-learning fields.
 *   songyan_lm.prediction     "1" / "0".
 *   songyan_lm.tier3,
 *   songyan_lm.tier3_on_demand "1" / "0" / "" (defer to schema YAML).
 *   songyan_lm.tier3_trigger  Any truthy or increasing nonce arms one Tier-3 pass.
 *   songyan_lm.touch          Where the user's finger landed for the key that is about to be
 *                             fed, formatted "<seq>:<ch>:<dx>,<dy>" (or "<ch>:<dx>,<dy>").
 *                             - seq: host-side monotonic counter, informational.
 *                             - ch:  the lowercase ASCII letter being typed ('a'..'z').
 *                             - dx:  horizontal offset of the touch from the key centre, in
 *                                    PERCENT of key width, positive to the right.
 *                             - dy:  vertical offset, in PERCENT of key height, positive down.
 *                             Both are clamped to +/-75 (0.75 key pitches). The decoder treats
 *                             the keyboard as an isotropic grid, i.e. one key width and one row
 *                             height are the same unit, so percentages (not pixels) must be sent.
 *                             Set it immediately before feeding the key; set it to "" to drop
 *                             the whole trace. Keys with no property (symbols, long-press
 *                             alternates, hardware keyboards) simply use key-centre distances.
 */

/* Static link anchor (same pattern as rb_require_grammar / rb_require_predict).
 * Registers the "songyan_lm" Rime module providing "songyan_lm_filter". */
SYLM_API void sylm_rime_register_module(void);

/* Load or hot-swap a .sylm model via read-only mmap on the engine serial thread.
 * Returns 0 on success, non-zero on error (fail-closed: filter becomes pass-through).
 * Inspect sylm_rime_last_model_status() on the engine serial thread for structured details. */
SYLM_API int sylm_rime_load_model(const char* sylm_path);
SYLM_API void sylm_rime_unload_model(void);
SYLM_API int sylm_rime_is_loaded(void);
SYLM_API sylm_load_status_t sylm_rime_last_model_status(void);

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

/* Atomic keystroke coalescing hint: when pending_keys > 0 (user mid-burst), songyan_lm_filter
 * skips neural scoring and passes Rime candidates straight through.
 * The only entry point callable from any thread. */
SYLM_API void sylm_rime_set_pending_keys(int pending_keys);

/* Update bounded UTF-8 text before cursor (called on focus/selection/commit on engine thread). */
SYLM_API int sylm_rime_set_context(const char* utf8_before_cursor, size_t byte_len);
/* Native decoding already resolved host echoes. Prefill the same window the scorer will use. */
SYLM_API int sylm_rime_set_native_context(const char* context);

/* Yield the typing workspace without forgetting recent word choices. The
 * next cursor update rebuilds the context, even if the text did not change. */
SYLM_API void sylm_rime_pause_for_dictation(void);

/* Clear KV-cache and in-memory personalization on memory warning (iOS memory warning /
 * Android onTrimMemory). Mutates session state: engine serial thread only. */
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

/* Returns the active process-wide sylm_session_t* (engine serial thread only), or NULL. */
SYLM_API sylm_session_t* sylm_rime_current_session(void);

/* Shares the loaded weights. Use and free on the engine thread before returning. */
SYLM_API sylm_session_t* sylm_rime_create_review_session(void);

/* Borrow for one engine-thread operation. Loading or unloading invalidates the pointer. */
SYLM_API const SygrModel* sylm_rime_current_grammar(void);

/* Load or hot-swap a .sygr (Songyan Grammar v1) model via read-only mmap.
 * Inspect sylm_rime_last_grammar_status() on the engine serial thread for structured details. */
SYLM_API int sylm_rime_load_grammar(const char* sygr_path);
SYLM_API void sylm_rime_unload_grammar(void);
SYLM_API sylm_load_status_t sylm_rime_last_grammar_status(void);

#ifdef __cplusplus
}
#endif

#endif  // SONGYAN_LM_RIME_H_
