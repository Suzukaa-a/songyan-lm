#pragma once

#include "songyan_inference.h"

#ifdef __cplusplus
extern "C" {
#endif

enum { SYM_EOS = 0, SYM_TOKEN_BUDGET = 1, SYM_DURATION_BUDGET = 2 };

/* Standalone speech decoder, including its own vocabulary. Pass mono 16 kHz
   PCM and a beam width of 1 to 4. Long recordings are split at quiet frames.
   Returns UTF-8 byte count without appending a terminator, or a negative error. */
typedef struct sym_aed sym_aed;
SYM_API int sym_aed_open(const char* path, sym_aed** out);
/* Optional voice detector evaluated after encoding. Keep brief replies and
   long passages outside its calibrated duration range. Attach before use. */
SYM_API int sym_aed_attach_activity(sym_aed* model, const char* path);
/* Attach an optional standalone English speech recognizer before inference.
   Long windows with clear English acoustic evidence may use this recognizer. */
SYM_API int sym_aed_attach_english(sym_aed* model, const char* path);
SYM_API void sym_aed_close(sym_aed* model);
/* Set before transcription on a private handle. The callback runs on the
   calling thread between compute stages. Return nonzero to abandon the entire
   take with SYM_CANCELLED. Pass NULL to clear before releasing the context. */
typedef int (*sym_aed_cancelled)(void* context);
SYM_API void sym_aed_set_cancel_check(sym_aed* model, sym_aed_cancelled check, void* context);
SYM_API int sym_aed_transcribe(const sym_aed* model, const float* pcm, uint32_t samples,
                              uint32_t beam, char* text, size_t capacity, int* stop);
/* Set the maximum audio window to 6..35 seconds to bound working memory.
   Each window is decoded independently, with no audio dropped at the cut. */
SYM_API int sym_aed_transcribe_windowed(const sym_aed* model, const float* pcm, uint32_t samples,
                                       uint32_t beam, uint32_t seconds, char* text,
                                       size_t capacity, int* stop);
/* Also report how many windows used the optional recognizer. */
SYM_API int sym_aed_transcribe_routed(const sym_aed* model, const float* pcm, uint32_t samples,
                                     uint32_t beam, uint32_t seconds, char* text,
                                     size_t capacity, int* stop, uint32_t* english_windows);

/* Fill count consecutive mono 16 kHz float samples, returning zero on success.
   The decoder requests each sample once and buffers one window plus 40 ms.
   kv_bits selects 4 or 8 for the attention cache in the main decoder. */
typedef int (*sym_aed_reader)(void* context, float* dst, uint32_t count);
SYM_API int sym_aed_transcribe_reader(const sym_aed* model, sym_aed_reader reader, void* context,
                                     uint32_t samples, uint32_t beam, uint32_t seconds,
                                     uint32_t kv_bits, char* text, size_t capacity,
                                     int* stop, uint32_t* english_windows);

#ifdef __cplusplus
}
#endif
