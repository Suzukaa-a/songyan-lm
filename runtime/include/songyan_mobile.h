#pragma once

#include "songyan_keyboard.h"
#include "songyan_speech.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Optional postprocessing of a UTF-8 transcript with up to 128 caller-supplied
   terms. Pass each term as its own UTF-8 slice, at most 128 bytes. No terms
   are retained. A null output returns the byte count, excluding any terminator.
   max_error is a normalized edit distance in [0, .5], calibrated at .24. */
typedef struct sym_pronunciations sym_pronunciations;
SYM_API int sym_pronunciations_open(const char* path, sym_pronunciations** out);
SYM_API void sym_pronunciations_close(sym_pronunciations* table);
SYM_API int sym_apply_phrases(const sym_pronunciations* table, const char* transcript, size_t bytes,
                              const sym_phrase* phrases, size_t count, double max_error,
                              char* output, size_t capacity);

/* The audio file is optional. Supply mono float32 PCM at 16000 Hz, up to 35 s.
   Preparing a wave resets the current prefix. Clear it before keyboard-only scoring. */
SYM_API int sym_attach_audio(sym_context* ctx, const char* path);
/* Optional English expert for the matching CTC model. Gate-only maps use
   the attached bilingual reader. Without it, transcription stays on CTC. */
SYM_API int sym_attach_english(sym_context* ctx, const char* path);
/* Optional Mandarin or bilingual speech module for M. Its emissions expand into the
   attached keyboard's token ids. Pass two NULLs to unload both maps. */
SYM_API int sym_attach_mandarin(sym_context* ctx, const char* reader, const char* encoder);
/* Route Mandarin on the shared acoustic prefix. Pass NULL to unload. */
SYM_API int sym_attach_mandarin_gate(sym_context* ctx, const char* path);
/* Optional, independent homophone index for completed long Mandarin transcripts.
   Pass NULL to unload it. The raw keyboard and short recordings are unchanged. */
SYM_API int sym_attach_phrase_index(sym_context* ctx, const char* path);
/* Apply the attached index to an existing raw UTF-8 transcript. Output has
   the same byte count as input. The sample count refers to mono 16 kHz audio. */
SYM_API int sym_review_transcript(const sym_context* ctx, const char* text, size_t bytes,
                                  uint32_t samples, char* output, size_t capacity);
/* Route mono 16 kHz speech. The shared CTC decoder and keyboard also work
   without either specialist. Above 35 s, overlapping windows share one
   timeline. All voiced windows must agree before English prediction continues
   across cuts. Mixed input uses CTC. All paths return keyboard token ids.
   Sets used_english to one only when the English expert supplied the result. */
SYM_API int sym_transcribe_routed(sym_context* ctx, const float* pcm, uint32_t samples,
                                  uint32_t width, float weight, float bonus, float max_gap,
                                  uint32_t* ids, uint32_t limit, int* stop, int* used_english);
SYM_API int sym_prepare_audio(sym_context* ctx, const float* pcm, uint32_t samples);
/* For a review-enabled CTC model, prepare a second view of voiced input up to
   8 s. ADAPTIVE skips the offset pass for confident speech. EXTENDED uses
   ADAPTIVE on short input and reviews longer recordings in full, ranking
   alternatives between common blanks. Only the ranked and pruned decoders
   use both views. Both preparation calls release previous utterances. */
enum { SYM_REVIEW_OFFSET = 1, SYM_REVIEW_MANDARIN = 2, SYM_REVIEW_ADAPTIVE = 3,
       SYM_REVIEW_EXTENDED = 4 };
SYM_API int sym_prepare_audio_reviewed(sym_context* ctx, const float* pcm, uint32_t samples, int view);

/* Transcribe the prepared recording, with optional UTF-8 hotwords. Returns the
   number of output tokens or a negative error. A non-EOS stop indicates partial text.
   For CTC pass an empty hotword list. Use sym_transcribe_ranked to rescore the paths. */
SYM_API int sym_transcribe(sym_context* ctx, const char* hotwords, size_t len, uint32_t* ids,
                           uint32_t limit, int* stop);
/* Transcribe up to four competing paths with a shared audio memory. Each row in
   ids holds limit tokens, up to 512. The returned paths are ordered by length-
   normalized score. logps contains the cumulative text log probabilities,
   including EOS if present. A positive margin prunes weaker paths. */
SYM_API int sym_transcribe_beam(sym_context* ctx, const char* hotwords, size_t len,
                                uint32_t width, uint32_t limit, float margin,
                                uint32_t* ids, uint32_t* lengths, float* logps, int* stops);
/* Rank local CTC paths with the keyboard MoE. Use width 1..32. Weight and bonus
   come from held-out speech. Set conditioned for a model trained with the
   literal transcription prompt and EOS. Applies to a standalone CTC readout. */
SYM_API int sym_transcribe_ranked(sym_context* ctx, uint32_t width, float weight, float bonus,
                                  int conditioned, uint32_t* ids, uint32_t limit, int* stop);
/* Omit candidates more than max_gap natural log units below a block's leading
   acoustic score. Zero retains every path, as in sym_transcribe_ranked. */
SYM_API int sym_transcribe_pruned(sym_context* ctx, uint32_t width, float weight, float bonus,
                                  int conditioned, float max_gap, uint32_t* ids, uint32_t limit, int* stop);
/* One-shot CTC transcription of mono 16 kHz PCM, including recordings over
   35 s. Overlapping windows share one acoustic timeline. The context is
   cleared on return. As with sym_transcribe_pruned, check stop for truncation. */
SYM_API int sym_transcribe_recording(sym_context* ctx, const float* pcm, uint32_t samples,
                                    uint32_t width, float weight, float bonus, int conditioned,
                                    float max_gap, uint32_t* ids, uint32_t limit, int* stop);
/* Return the latest complete ranked CTC transcript with optional terms. For
   Chinese terms, require frame support within the aligned original phrase.
   Call before sym_clear_audio. Output uses the same convention as sym_apply_phrases. */
SYM_API int sym_apply_spoken_phrases(const sym_context* ctx, const sym_pronunciations* table,
                                     const sym_phrase* phrases, size_t count, double max_error,
                                     float max_penalty, char* output, size_t capacity);
SYM_API void sym_clear_audio(sym_context* ctx);
SYM_API void sym_detach_audio(sym_context* ctx);
#ifdef __cplusplus
}
#endif
