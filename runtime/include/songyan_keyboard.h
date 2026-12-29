#pragma once

#include "songyan_inference.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct sym_model sym_model;
typedef struct sym_context sym_context;

/* Keep each model alive until all of its single-threaded contexts have been freed. */
SYM_API int sym_open(const char* filename, sym_model** out);
SYM_API void sym_close(sym_model* model);
SYM_API int sym_create(const sym_model* model, uint32_t max_tokens, sym_context** out);
SYM_API void sym_free(sym_context* ctx);

/* UTF-8 only. A null destination requests the required number of tokens or bytes. */
SYM_API int sym_encode(const sym_model* model, const char* bytes, size_t len, uint32_t* ids, size_t cap);
SYM_API int sym_decode(const sym_model* model, const uint32_t* ids, size_t n, char* bytes, size_t cap);

typedef struct { const char* text; size_t size; } sym_phrase;

enum { SYM_PINYIN = 30, SYM_FLYPY = 31, SYM_NINE = 32 };
/* Supply all current raw keys on each edit. Returns the reusable prefix length for
   sym_score/sym_rank or a negative error. */
SYM_API int sym_begin_keys(sym_context* ctx, int layout, const char* keys, size_t len);

/* Optional memory-mapped readings and dictionary frequencies. Text is UTF-8.
   An edit costs one key, except for distant substitutions. Up to four full
   phrases are normally enough for neural ranking. */
typedef struct sym_spelling sym_spelling;
typedef struct { float distance; char text[528]; } sym_spelling_candidate;
SYM_API int sym_spelling_open(const char* path, sym_spelling** out);
SYM_API void sym_spelling_close(sym_spelling* index);
SYM_API int sym_spelling_search(const sym_spelling* index, int layout, const char* keys, size_t len,
                                sym_spelling_candidate* out, uint32_t capacity);

/* Coefficients fitted on held-out keystrokes, paired with a specific keyboard.
   Use a context containing BOS and optional preceding text. The prefix is kept.
   Capacity controls the number of dictionary paths considered (1..32). */
typedef struct {
  float per_character, total, edit, scaled_edit, exact, log_rank, reciprocal_rank, first;
} sym_spelling_ranker;
SYM_API int sym_suggest(sym_context* ctx, uint32_t prefix, const sym_spelling* index,
                        int layout, const char* keys, size_t len, const sym_spelling_ranker* ranker,
                        int normalize, sym_spelling_candidate* out, uint32_t capacity);

/* Map the keyboard's optional pronunciation lookahead. Pass NULL to detach. */
SYM_API int sym_attach_syllable_prior(sym_context* ctx, const char* path);

/* Optional whole-key encoder. A zero weight enables independent scoring only.
   Pass NULL to detach. The keyboard language model remains unchanged. */
SYM_API int sym_attach_key_encoder(sym_context* ctx, const char* path, float weight);
/* Score UTF-8 Han phrases against unsegmented Pinyin, Xiaohe or nine-key digits.
   Results are log probabilities relative to the empty string. An unsupported
   phrase receives -infinity. Scoring existing candidates needs no spelling index. */
SYM_API int sym_key_scores(const sym_context* ctx, int layout, const char* keys, size_t len,
                           const sym_phrase* phrases, size_t count, float* scores);

/* Decode full pinyin, Xiaohe or nine-key digits (requires a numeric index) using the current
   text prefix (BOS, optional preceding text). Set it once with sym_forward and
   reuse the context for edits. A fresh sym_forward discards saved continuations.
   Returns up to four complete hypotheses, zero if no path fits the lexicon and
   character vocabulary, or a negative status. Capacity controls returned rows. */
SYM_API int sym_compose(sym_context* ctx, const sym_spelling* index, int layout,
                        const char* keys, size_t len, sym_spelling_candidate* out, uint32_t capacity);

/* Feed tokens at a previously computed prefix length. A position of zero replaces the prefix.
   Each candidate can reuse the same prefix. Scoring excludes EOS unless explicitly supplied.
   Set normalize to zero for the sparse IME path which omits the full softmax. */
SYM_API int sym_forward(sym_context* ctx, uint32_t position, const uint32_t* ids, uint32_t count);
SYM_API int sym_score(sym_context* ctx, uint32_t prefix, const uint32_t* ids, uint32_t count,
                      int normalize, float* score);
/* Offsets delimit candidate sequences in one flat token array. */
SYM_API int sym_rank(sym_context* ctx, uint32_t prefix, const uint32_t* ids, uint32_t count,
                     const uint32_t* offsets, uint32_t candidates, int normalize, float* scores);
SYM_API int sym_logits(sym_context* ctx, float* scores, uint32_t count);
SYM_API int sym_next(sym_context* ctx, uint32_t* id);
/* Continue the current prefix. Returns the number of tokens excluding EOS, or a
   negative status. If requested, logp includes EOS when decoding stops early. */
SYM_API int sym_generate(sym_context* ctx, uint32_t* ids, uint32_t limit, float* logp);
/* Returns the number of keyboard paths (up to four) or a negative error.
   Use a positive log probability margin to prune unlikely paths, zero for full
   search. The current prompt remains available.
   ids has width rows of limit elements. Log probabilities include the final EOS
   when lengths[i] < limit. Keep prefix + limit at or below 256 for this path. */
SYM_API int sym_keyboard_beam(sym_context* ctx, uint32_t width, uint32_t limit, float margin,
                              uint32_t* ids, uint32_t* lengths, float* logps);
/* A phonetic path can emit only tokens with a supplied reading. Supply one
   entry per spelling (1-7 lower-case ASCII keys, zero-terminated), including
   alternatives for polyphonic characters. The table is copied and reusable. */
typedef struct sym_readings sym_readings;
typedef struct { uint32_t token; char code[8]; } sym_reading;
SYM_API int sym_create_readings(int layout, const sym_reading* entries, uint32_t count,
                               sym_readings** out);
SYM_API void sym_free_readings(sym_readings* readings);
/* Supply up to 128 lower-case keys. Reuses the common prompt like sym_begin_keys.
   Penalties guide the beam only. Returned logps are unmodified model scores,
   so exact, phonetic and unconstrained paths can share a final ranker. */
SYM_API int sym_match_keys(sym_context* ctx, const sym_readings* readings,
                           const char* keys, size_t len, float cost, uint32_t width,
                           uint32_t limit, float margin, uint32_t* ids,
                           uint32_t* lengths, float* logps);

#ifdef __cplusplus
}
#endif
