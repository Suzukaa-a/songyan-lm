#ifndef SONGYAN_OMNI_V10_H_
#define SONGYAN_OMNI_V10_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define SYV10_API __attribute__((visibility("default")))
#else
#define SYV10_API
#endif

typedef enum syv10_status {
  SYV10_OK = 0,
  SYV10_ERR_INVALID_ARG = -1,
  SYV10_ERR_IO = -2,
  SYV10_ERR_FORMAT = -3,
  SYV10_ERR_INTEGRITY = -4,
  SYV10_ERR_ARCH_MISMATCH = -5,
  SYV10_ERR_NO_ACTIVE_PACK = -6,
  SYV10_ERR_PACK_EXISTS = -7,
  SYV10_ERR_PACK_NOT_FOUND = -8,
  SYV10_ERR_SEQ_LIMIT = -9,
  SYV10_ERR_NOT_LOADED = -10,
  SYV10_ERR_OOM = -11,
} syv10_status_t;

/* Verification flags for *_load_mmap / *_load_fd */
#define SYV10_LOAD_DEFAULT       0u         /* Header CRC32 + structural/bounds checks */
#define SYV10_LOAD_VERIFY_CRC32  (1u << 0)  /* Full payload IEEE CRC32 check */
#define SYV10_LOAD_VERIFY_SHA256 (1u << 1)  /* Full payload SHA-256 check */

/* Capability bitmask reported in syv10_base_info_t / syv10_file_info_t */
#define SYV10_CAP_IME            (1u << 0)
#define SYV10_CAP_ENGRAM         (1u << 1)
#define SYV10_CAP_Q4_G32         (1u << 2)
#define SYV10_CAP_Q3_G32         (1u << 3)
#define SYV10_CAP_HADAMARD       (1u << 4)
#define SYV10_CAP_EMBEDDED_PACKS (1u << 5)
#define SYV10_CAP_ASR            (1u << 6)
#define SYV10_CAP_AUX_CTC        (1u << 7)

/* Fixed SongyanUnifiedTokenizer v10 control token IDs */
#define SYV10_PAD_ID         0
#define SYV10_BOS_ID         1
#define SYV10_EOS_ID         2
#define SYV10_UNK_ID         3
#define SYV10_CTX_START_ID   4
#define SYV10_CTX_END_ID     5
#define SYV10_AUDIO_START_ID 6
#define SYV10_AUDIO_END_ID   7
#define SYV10_LANG_AUTO_ID   8
#define SYV10_LANG_CMN_ID    9
#define SYV10_LANG_EN_ID     10
#define SYV10_LANG_YUE_ID    11
#define SYV10_LANG_JA_ID     12
#define SYV10_VERBATIM_ID    13
#define SYV10_SMOOTH_ID      14
#define SYV10_CTC_BLANK_ID   15
#define SYV10_IME_CTX_ID     16
#define SYV10_IME_PY_ID      17
#define SYV10_IME_JP_ID      18
#define SYV10_IME_ROMAJI_ID  19
#define SYV10_IME_HZ_ID      20

typedef struct syv10_base syv10_base_t;
typedef struct syv10_pack syv10_pack_t;
typedef struct syv10_asr syv10_asr_t;
typedef struct syv10_session syv10_session_t;

/* Forward declarations for polymorphic bridge with songyan_lm.h */
struct sylm_model;
struct sylm_session;

typedef struct syv10_base_info {
  char format_magic[4];
  uint32_t format_version;
  char tier[16];
  uint32_t capabilities;
  uint64_t file_bytes;
  uint64_t est_active_ram_bytes;
  uint32_t vocab_size;
  uint32_t d_model;
  uint32_t n_layers;
  uint32_t n_heads;
  uint32_t n_kv_heads;
  uint32_t head_dim;
  uint32_t shared_ffn_dim;
  uint32_t pack_ffn_dim;
  uint32_t max_seq_len;
  uint32_t mhc_streams;
  uint32_t qat_bits;
  uint32_t num_embedded_packs;
  uint8_t arch_hash[32];
} syv10_base_info_t;

typedef struct syv10_prediction {
  char text[64];
  float score;
} syv10_prediction_t;

typedef struct syv10_hypothesis {
  char text[192];
  float score;
} syv10_hypothesis_t;

/* Scoring mode flags for syv10_score_candidates_ex */
#define SYV10_SCORE_SELF_NORM 0u /* Fast O(1) Z-loss self-normalized target dot products (default) */
#define SYV10_SCORE_EXACT     1u /* Exact full-vocab log_softmax normalization per internal Trie node */

typedef struct syv10_router_prior {
  const char* pack_name;
  float bias;
} syv10_router_prior_t;

/* Fast header-only introspection for iOS DeviceMemoryTier / Android RAM-gate checks.
 * Works on .sybase ("SYBS"), .sypack ("SYPK"), .syasr ("SYAS"), and v9 .sylm ("SYLM"). */
SYV10_API syv10_status_t syv10_inspect_file_mmap(const char* path, syv10_base_info_t* out_info);
SYV10_API syv10_status_t syv10_inspect_file_fd(
    int fd, uint64_t offset, uint64_t length, syv10_base_info_t* out_info);

/* -------------------------------------------------------------------------
 * 1. Base Model (.sybase) — strictly immutable, thread-safe, atomically refcounted
 *    so typing and ASR sessions share one zero-copy mmap with 0 double RAM.
 * ------------------------------------------------------------------------- */
SYV10_API syv10_status_t syv10_base_load_mmap(
    const char* path, uint32_t load_flags, syv10_base_t** out_base);
/* If length == 0, maps from offset to end-of-file (fstat). Offset need not be page-aligned. */
SYV10_API syv10_status_t syv10_base_load_fd(
    int fd, uint64_t offset, uint64_t length, uint32_t load_flags, syv10_base_t** out_base);
SYV10_API void syv10_base_retain(const syv10_base_t* base);
SYV10_API void syv10_base_release(const syv10_base_t* base);
SYV10_API void syv10_base_free(syv10_base_t* base);
SYV10_API syv10_status_t syv10_base_get_info(
    const syv10_base_t* base, syv10_base_info_t* out_info);

/* Polymorphic accessors for models/sessions created via songyan_lm.h on .sybase files. */
SYV10_API const syv10_base_t* syv10_base_from_sylm_model(const struct sylm_model* model);
SYV10_API syv10_session_t* syv10_session_from_sylm_session(struct sylm_session* session);

/* -------------------------------------------------------------------------
 * 2. Modular Language Pack (.sypack / .sylp) — immutable, refcounted, hash-bound
 * ------------------------------------------------------------------------- */
SYV10_API syv10_status_t syv10_pack_load_mmap(
    const char* path, uint32_t load_flags, syv10_pack_t** out_pack);
SYV10_API syv10_status_t syv10_pack_load_fd(
    int fd, uint64_t offset, uint64_t length, uint32_t load_flags, syv10_pack_t** out_pack);
SYV10_API void syv10_pack_retain(const syv10_pack_t* pack);
SYV10_API void syv10_pack_release(const syv10_pack_t* pack);
SYV10_API void syv10_pack_free(syv10_pack_t* pack);
SYV10_API const char* syv10_pack_get_name(const syv10_pack_t* pack);
SYV10_API const uint8_t* syv10_pack_get_base_arch_hash(const syv10_pack_t* pack);

/* -------------------------------------------------------------------------
 * 3. Speech Module (.syasr / .syae) — immutable, refcounted, hash-bound
 * ------------------------------------------------------------------------- */
SYV10_API syv10_status_t syv10_asr_load_mmap(
    const char* path, uint32_t load_flags, syv10_asr_t** out_asr);
SYV10_API syv10_status_t syv10_asr_load_fd(
    int fd, uint64_t offset, uint64_t length, uint32_t load_flags, syv10_asr_t** out_asr);
SYV10_API void syv10_asr_retain(const syv10_asr_t* asr);
SYV10_API void syv10_asr_release(const syv10_asr_t* asr);
SYV10_API void syv10_asr_free(syv10_asr_t* asr);
SYV10_API const uint8_t* syv10_asr_get_base_arch_hash(const syv10_asr_t* asr);

/* -------------------------------------------------------------------------
 * 4. Per-thread Inference Session (KV-cache, Conv1d states, Engram history)
 * ------------------------------------------------------------------------- */
SYV10_API syv10_session_t* syv10_session_create(const syv10_base_t* base);
SYV10_API void syv10_session_free(syv10_session_t* session);
SYV10_API void syv10_session_reset(syv10_session_t* session);
SYV10_API void syv10_session_trim_memory(syv10_session_t* session);

/* Configure worker thread count for batched GEMM / LM head:
 * 0 = auto (capped at min(hw_cores, 4)), 1 = deterministic single-threaded, 2..8 = explicit. */
SYV10_API syv10_status_t syv10_session_set_num_threads(
    syv10_session_t* session, int num_threads);

/* Dynamic mount/unmount with strict base_arch_hash verification (fails closed with
 * SYV10_ERR_ARCH_MISMATCH on mismatch without altering existing session state). */
SYV10_API syv10_status_t syv10_session_mount_pack(
    syv10_session_t* session, const syv10_pack_t* pack);
SYV10_API syv10_status_t syv10_session_unmount_pack(
    syv10_session_t* session, const char* pack_name);

/* Convenience helper: replaces all dynamically mounted packs with `pack` (or unmounts all
 * dynamic packs if pack == NULL) and sets optional router prior bias `prior_bias` (0.0f = none).
 * Fails closed with SYV10_ERR_ARCH_MISMATCH on hash mismatch. */
SYV10_API syv10_status_t syv10_session_set_pack(
    syv10_session_t* session, const syv10_pack_t* pack, float prior_bias);

SYV10_API syv10_status_t syv10_session_attach_asr(
    syv10_session_t* session, const syv10_asr_t* asr);
SYV10_API void syv10_session_detach_asr(syv10_session_t* session);

/* Toggle ASR-only decoder adaptations (asr_ctrl_embeds for IDs 4..15, speech_lora on Q/K/V/O,
 * and text-position speech_ffn_lora on shared_ffn).
 * Strictly false by default and reset to false on syv10_session_reset -> 0.000000% IME drift. */
SYV10_API void syv10_session_set_asr_mode(syv10_session_t* session, int enabled);

/* Static IME Schema mask: restricts routing strictly to `pack_names[0..count-1]`.
 * Pass count == 0 (or pack_names == NULL) to clear mask and allow all mounted packs. */
SYV10_API syv10_status_t syv10_session_set_allowed_packs(
    syv10_session_t* session, const char* const* pack_names, size_t count);

/* Router Prior Bias (RPB): additive FP32 logit offsets per pack name.
 * Pass count == 0 (or priors == NULL) to clear priors. */
SYV10_API syv10_status_t syv10_session_set_router_priors(
    syv10_session_t* session, const syv10_router_prior_t* priors, size_t count);

/* -------------------------------------------------------------------------
 * 5. Unified v10 Tokenizer (deterministic parity with SongyanUnifiedTokenizer)
 * ------------------------------------------------------------------------- */
SYV10_API int syv10_tokenize(
    const syv10_base_t* base,
    const char* utf8_text,
    size_t byte_len,
    int add_bos,
    int add_eos,
    int32_t* out_ids,
    size_t max_ids);

SYV10_API int syv10_detokenize(
    const syv10_base_t* base,
    const int32_t* ids,
    size_t count,
    int skip_special,
    char* out_utf8,
    size_t max_bytes);

/* -------------------------------------------------------------------------
 * 6. Exact Low-Level Forward Pass (incremental KV + Conv1d + Engram)
 * ------------------------------------------------------------------------- */
/* Runs seq_len tokens incrementally from current session KV position.
 * If out_logits != NULL:
 *   return_all_logits != 0 -> writes [seq_len * vocab_size] floats
 *   return_all_logits == 0 -> writes [vocab_size] floats for the last token only. */
SYV10_API syv10_status_t syv10_forward_tokens(
    syv10_session_t* session,
    const int32_t* token_ids,
    size_t seq_len,
    float* out_logits,
    int return_all_logits);

/* Multimodal forward step accepting raw embeddings [seq_len * d_model], optional token_ids
 * for Engram (NULL -> zeros), optional boundary_reset_mask [seq_len] (0/1), and optional
 * audio_frame_mask [seq_len] (0/1; 1 routes to speech_ffn instead of language packs). */
SYV10_API syv10_status_t syv10_forward_embeds(
    syv10_session_t* session,
    const float* inputs_embeds,
    const int32_t* token_ids_for_engram,
    const uint8_t* boundary_reset_mask,
    const uint8_t* audio_frame_mask,
    size_t seq_len,
    float* out_logits,
    int return_all_logits);

/* -------------------------------------------------------------------------
 * 7. High-Level IME APIs (prefix-cached context, candidate scoring, prediction)
 * ------------------------------------------------------------------------- */
SYV10_API int syv10_session_set_context(
    syv10_session_t* session, const char* utf8_text, size_t byte_len);

SYV10_API syv10_status_t syv10_score_candidates(
    syv10_session_t* session,
    const char* const* candidates_utf8,
    size_t candidate_count,
    float* out_scores,
    int length_norm);

SYV10_API syv10_status_t syv10_score_candidates_ex(
    syv10_session_t* session,
    const char* const* candidates_utf8,
    size_t candidate_count,
    float* out_scores,
    int length_norm,
    uint32_t score_flags);

/* Score candidates conditioned on Mandarin (<ime_py>, is_jyutping=0) or
 * Cantonese (<ime_jp>, is_jyutping=1) phonetic syllables. Does not mutate context cache. */
SYV10_API syv10_status_t syv10_score_ime_phonetic(
    syv10_session_t* session,
    const char* context_utf8,
    size_t context_len,
    int is_jyutping,
    const char* const* syllables,
    size_t syllable_count,
    const char* const* candidates_utf8,
    size_t candidate_count,
    float* out_scores,
    int length_norm);

SYV10_API int syv10_predict_next(
    syv10_session_t* session,
    int beam_width,
    int max_steps,
    int top_k,
    syv10_prediction_t* out_preds);

SYV10_API int syv10_complete_prefix(
    syv10_session_t* session,
    const char* prefix_utf8,
    size_t prefix_len,
    int max_steps,
    int top_k,
    syv10_prediction_t* out_preds);

/* Mode 4 (Tier 3 Phonetic-to-Text Supplemental Generation):
 * Runs constrained syllable-by-syllable beam search from v10's native phonetic prompt:
 *   <bos><ime_ctx>context<ime_py|ime_jp>syl_1..syl_n<ime_hz>
 * is_jyutping: 0 = Mandarin <ime_py>, 1 = Cantonese <ime_jp>,
 *              -1 = auto (uses <ime_jp> when pack "yue" is active and syllables match jyutping).
 * Does not mutate main context KV cache. Returns number of hypotheses written (<= top_k),
 * or 0 on error / invalid input. */
SYV10_API int syv10_generate_from_phonetic(
    syv10_session_t* session,
    int is_jyutping,
    const char* const* syllables,
    const char* const* allowed_chars_utf8,
    size_t syllable_count,
    int beam_width,
    int top_k,
    syv10_hypothesis_t* out_hyps);

/* Convenience wrapper matching sylm_generate_from_pinyin (auto-detects <ime_jp> vs <ime_py>). */
SYV10_API int syv10_generate_from_pinyin(
    syv10_session_t* session,
    const char* const* syllables,
    const char* const* allowed_chars_utf8,
    size_t syllable_count,
    int beam_width,
    int top_k,
    syv10_hypothesis_t* out_hyps);

/* Mode 5a (Zero-Cost Per-Character Surprise Profile):
 * Reads exact per-codepoint conditional log-scores for candidate_utf8 directly from persistent
 * cand_pool (0 Transformer forward passes when candidate_utf8 was just scored).
 * Returns number of UTF-8 codepoints written (<= max_chars), or -1 on error. */
SYV10_API int syv10_score_token_profile(
    syv10_session_t* session,
    const char* candidate_utf8,
    float* out_char_scores,
    size_t max_chars);

/* Mode 5b (Surgical Local KV-Cached Span Patch — Fast Tier-3 & Neighbor Typo Repair):
 * Reuses cand_pool KV-cache for prefix_utf8 (0 forward passes on cache hit), runs narrow
 * constrained beam search across span_len (1..6) positions using allowed_chars_utf8[0..span_len-1]
 * and optional allowed_penalties[s][k], and scores suffix_utf8 across surviving beams in one
 * batched Trie-GEMM pass. Output scores match syv10_score_candidates(..., length_norm=0). */
SYV10_API int syv10_patch_span(
    syv10_session_t* session,
    const char* prefix_utf8,
    const char* const* allowed_chars_utf8,
    const float* const* allowed_penalties,
    size_t span_len,
    const char* suffix_utf8,
    int beam_width,
    int top_k,
    syv10_hypothesis_t* out_hyps);

/* -------------------------------------------------------------------------
 * 8. Speech Path (.syasr: Multi-Layer Fusion + MoE Projector + 25Hz Aux-CTC + AR)
 * ------------------------------------------------------------------------- */
/* tap_features[i] points to [num_frames * audio_encoder_dim] floats for tap i.
 * out_audio_embeds: [num_frames * d_model] floats.
 * out_ctc_logits_25hz: optional NULL, else [2 * num_frames * vocab_size] floats. */
SYV10_API syv10_status_t syv10_asr_project_taps(
    syv10_session_t* session,
    const float* const* tap_features,
    size_t num_tap_layers,
    size_t num_frames,
    float* out_audio_embeds,
    float* out_ctc_logits_25hz);

/* Multimodal greedy AR decode with <ctx> hotwords injection and audio_frame_mask routing.
 * Returns number of emitted token IDs (excluding <eos>), or negative syv10_status_t on error. */
SYV10_API int syv10_asr_decode_greedy(
    syv10_session_t* session,
    const float* audio_embeds,
    size_t num_frames,
    const char* context_hotwords_utf8,
    size_t context_len,
    int32_t lang_token_id,
    int32_t mode_token_id,
    size_t max_new_tokens,
    int32_t* out_token_ids);

#ifdef __cplusplus
}
#endif

#endif  // SONGYAN_OMNI_V10_H_
