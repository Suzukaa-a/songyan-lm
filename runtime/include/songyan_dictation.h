#pragma once

#include "songyan_speech.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Independent long-form Mandarin and English speech reader. A handle has one
   set of temporary encoder buffers. Use a separate handle per concurrent call. */
typedef struct sym_dictation sym_dictation;
enum { SYM_DICTATION_OTHER = 0, SYM_DICTATION_MANDARIN = 1, SYM_DICTATION_ENGLISH = 2 };
SYM_API int sym_dictation_open(const char* decoder, const char* encoder, sym_dictation** out);
SYM_API void sym_dictation_close(sym_dictation* model);
/* Accept one 16 kHz mono window up to 35 seconds. The optional long-form
   attention update is trained for Mandarin. Uncertain or unsupported
   speech returns zero bytes and SYM_DICTATION_OTHER. */
SYM_API int sym_dictation_read(sym_dictation* model, const float* pcm, uint32_t samples,
                               int use_update, char* text, size_t capacity, int* stop, int* language);

/* Optional long-form mode in libsongyan_speech. Use one router per
   concurrent call. The primary AED should have no English attachment.
   The whole recording stays on the primary model if its windows disagree,
   a window is too short, or the specialist cannot finish a transcript.
   English keeps the base decoder and Mandarin enables the long-form update.
   language is SYM_DICTATION_OTHER when the primary model supplied the text. */
typedef struct sym_speech_router sym_speech_router;
SYM_API int sym_speech_router_open(const char* gate, const char* decoder,
                                   const char* encoder, sym_speech_router** out);
SYM_API void sym_speech_router_close(sym_speech_router* router);
SYM_API int sym_aed_transcribe_auto(const sym_aed* model, sym_speech_router* router,
                                    const float* pcm, uint32_t samples, uint32_t beam,
                                    char* text, size_t capacity, int* stop, int* language);

/* One on-device take. The owner keeps model and router alive until close.
   A null router selects S (beam 2, 10-second windows, Q4 cache). M keeps
   the whole take for routing (beam 3). Feed mono 16 kHz PCM16LE on a serial
   worker, not the microphone thread. Append may decode a completed phrase.
   Finish returns a byte count or a negative status. Discard on any error. */
typedef struct sym_recording sym_recording;
SYM_API int sym_recording_open(const sym_aed* model, sym_speech_router* router,
                               sym_recording** out);
/* S only. Limit the attention workspace for a keyboard that already holds
   a large input session. Select a fixed window of 6 to 10 seconds per take.
   sym_recording_open reads long English in windows of up to 23 seconds and
   needs about 12 MiB more for them. */
SYM_API int sym_recording_open_windowed(const sym_aed* model, uint32_t seconds,
                                        sym_recording** out);
/* Opt in before the first append. Only final decoding retains alternatives. */
SYM_API void sym_recording_enable_review(sym_recording* take);
SYM_API int sym_recording_append(sym_recording* take, const uint8_t* pcm, size_t bytes);
/* Optional toolbar draft, on the same worker between append and finish.
   Returns UTF-8 bytes without a terminator or 0 while waiting for more speech.
   A draft can replace all earlier text. It never consumes the final reader.
   Once the speaker pauses, the draft is the finished text, and finish returns
   it at once if only silence follows.
   An interrupted preview returns SYM_CANCELLED and still permits finish. */
SYM_API int sym_recording_preview(sym_recording* take, char* text, size_t capacity);
/* Synchronous preview cancellation callback only. Nonzero means this
   read can finalize a clause once that many PCM samples have arrived.
   An explicit cancellation always wins, even after this point. */
SYM_API uint32_t sym_recording_required_samples(const sym_recording* take);
SYM_API int sym_recording_finish(sym_recording* take, char* text, size_t capacity);
/* After successful finish, pass the actual UTF-8 text to display, including
   punctuation edits. Returns the UTF-8 byte count of a JSON array (no NUL),
   or a negative status. Each {start,end,replacement} uses a zero-based
   half-open UTF-16 range in text. Entries with secondary:true are only
   offered on tap and do not mark a word as uncertain. No alternatives yields []. */
SYM_API int sym_recording_review(const sym_recording* take, const char* text, size_t length,
                                 char* json, size_t capacity);
SYM_API void sym_recording_close(sym_recording* take);
#ifdef __cplusplus
}
#endif
