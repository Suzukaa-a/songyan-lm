# SongyanLM Architecture & Rime Integration Design

> Note: Recommended repository/folder name is `songyan-lm` (replacing `songyan-gram`, since this is a dual-mode neural causal language model rather than an n-gram table).

## 1. Design Philosophy: One Compact Causal LM, Five IME Capabilities

Instead of training separate models for reranking, next-word prediction, and punctuation, SongyanLM uses a **single 8.13M-parameter GQA Causal Transformer** (~8.3 MB INT8 `.sylm` mmap file, ~256 KB KV-cache) with **two inference modes sharing the exact same backbone and prefix KV-cache**:

| Mode | Trigger | Computation | Target Latency | Unlocked Features |
| --- | --- | --- | --- | --- |
| **Mode 1: Rerank** | During typing (only when keystroke queue is drained — *Coalescing*) | Backbone + **candidate-only dot product** (skips full 8192-vocab softmax via Self-Normalization) + Candidate Prefix-Trie KV sharing | 2–5 ms (single-thread ARM64) | Context disambiguation (CN), CN-EN code-switching, Nine-key (T9) ambiguity resolution, Typo-sentinel trigger |
| **Mode 2: Predict & Complete** | Post-commit / pause | Reuses already-warm context KV-cache + 1–3 steps of **tied INT8 LM head** (8192×256) with narrow beam search | 1–4 ms (single-thread ARM64) | Next-word & next-phrase prediction (replaces/augments `librime-predict`), smart punctuation (`？`/`！`/`，`/`。`), mid-word / English prefix completion |

## 2. Model Specification (`SongyanLM-v1`)

- **Parameters**: 8,131,840 (~8.13M)
- **Architecture**: Pre-norm RMSNorm, RoPE ($\theta = 10000$), SwiGLU (`d_ff = 768`), Grouped-Query Attention (`n_layers = 8`, `d_model = 256`, `n_heads = 8`, `n_kv_heads = 2`, `head_dim = 32`), `max_seq_len = 128`, **Tied Input/Output Embeddings**.
- **KV-Cache Budget**: `8 layers × 128 pos × 2 kv_heads × 32 dim × 4B × 2 (K,V) = 512 KB` (FP32) or `256 KB` (FP16) — easily fits inside iOS `KeyboardExtension` jetsam limits.
- **Tokenizer (`V = 8192`, Hybrid IME Tokenizer)**:
  - `0..3`: `<pad>`, `<bos>`, `<eos>`, `<unk>`
  - `4..259`: 256 raw UTF-8 bytes (0% OOV for emoji, rare CJK, Japanese kana, symbols, URLs, identifiers)
  - `260..~2460`: Seeded + corpus-learned case-sensitive ASCII/English/tech subwords (`token`, `refresh`, `API`, `PR`, `iOS`, `Android`, `k8s`, `OOM`, `JSON`, etc.)
  - `~2460..8191`: Top ~5,700 single CJK characters (Simplified + Traditional) + punctuation
  - **Why CJK char-level + English subwords?** Guarantees maximal KV-cache prefix sharing across Chinese IME candidates (`内存泄漏` / `内存溢出` share `内` → `存`) while representing English tech terms in 1–2 tokens for fast code-switching.
- **Dual-Mode Training Loss**:
  $$\mathcal{L} = \mathcal{L}_{\text{CE}} + \lambda_{\text{SN}} \cdot \mathbb{E}\left[(\log \sum_v e^{z_v})^2\right], \quad \lambda_{\text{SN}} = 0.05$$
  - $\mathcal{L}_{\text{CE}}$ trains calibrated full-vocabulary next-token probabilities for **Predict / Complete / Punctuation**.
  - $\mathcal{L}_{\text{SN}}$ drives $\log Z \approx 0$ so raw dot products $h^\top e_y \approx \log P(y \mid x_{<t})$ for **Rerank** without running full-vocab softmax.

## 3. Binary Format (`.sylm` v1)

- 128-byte little-endian header (`SYLM`, version, config, offsets)
- Embedded UTF-8 tokenizer table (no external tokenizer file needed)
- 64-byte aligned per-row symmetric INT8 quantized weight matrices (`int8[rows, cols]` + `fp32[rows]` scales) + FP32 RMSNorm vectors
- Read-only `mmap` (`MAP_PRIVATE`, `PROT_READ`): OS can reclaim clean weight pages under memory pressure; zero weight copying at load time (~0.7 ms cold open).

## 4. Integration into `songyan-ios` & `songyan-android`

1. **Single C++ Static Library**: `runtime/src/sylm_engine.cc` has zero third-party dependencies (compiles to ~74 KB with `-O3 -fvisibility=hidden`), linked into `RimeKit.xcframework` (iOS) and `libsongyan_rime.so` (Android) via the existing `native/` sync pipeline.
2. **Engine-Side Only (Never Frontend Reranking)**:
   - One `sylm_model_t` + `sylm_session_t` owned by the process-wide `librime` serial thread (`EngineOpQueue` on iOS, single-threaded dispatcher on Android).
   - **Coalescing**: An atomic `pending_key_count` in the bridge lets the Rime `Filter` skip neural reranking while the user is mid-burst, running only on the final settled keystroke (zero candidate jumping, zero keystroke lag).
   - **Span Grouping**: Rerank only within candidates covering the same input span (`cand->end()`), preserving original `Candidate` objects so `UserDictionary` learning & `.userdb.txt` backup stay intact.
   - **Post-Commit Prediction**: Feeds the existing `RimeEngineBackend` prediction channel (already wired for tap-to-commit, auto-dismiss on next key, Escape cancel, and password-field bypass).
   - **Privacy & Fail-Closed**: Bypass completely on password fields and `IME_FLAG_NO_PERSONALIZED_LEARNING`; call `sylm_session_trim_memory` on `onTrimMemory` / iOS memory warning and seamlessly fall back to native Rime / `octagram`.

## 5. On-device dictation

The standalone `songyan_speech` library exposes a [recording API](../runtime/include/songyan_dictation.h). A serial worker passes 16 kHz mono PCM16LE to `sym_recording_append`. Toolbar previews have a separate cursor. Only `sym_recording_finish` returns the final text, and `sym_recording_review` maps alternatives to UTF-16 ranges in the displayed text.

[The primary recognizer](../runtime/src/mobile_aed.cc) uses the optional CTC projection to draft toolbar text. Packages without it use the attention decoder for the draft. Both paths use the attention decoder to finalize a clause with two beams.

For a ten-second window, the worker looks for a pause between 6.8 and 9.8 seconds, then as far back as 3.6 seconds. When background noise masks a clear pause, it can use a 12 dB dip between 4.8 and 8.4 seconds. Once the window fills, an idle preview can decode the proposed clause while retaining the audio. The worker reuses the words and review choices only if the confirmed cut matches. Confirmation requires 12.4 seconds of unprocessed speech and at least 3.2 seconds after the cut. Shorter windows keep their three-second lookahead.

The synchronous cancellation check can read `sym_recording_required_samples`. On release, the client lets an in-flight clause finish if the recorder has already supplied the required samples. It discards further previews. Cancelling the recording interrupts both preview and final reads.

With the optional [long-form router](../runtime/src/mobile_dictation.cc), the recognizer keeps the complete take for the language decision. Both modes use the same primary attention kernels. On ARM64, two adjacent encoder queries share key and value loads while preserving each query's accumulation order. Decoder cross-attention splits independent heads across the existing worker pool for windows of at least 128 frames. Shorter windows and causal attention stay on the calling thread.

For long recordings that use the early language gate, the same worker can run part of the [auxiliary acoustic encoder](../runtime/src/mobile_audio.cc) between toolbar previews. Each take owns its first span's spectrum and projected windows. On release, the reader finds the actual quiet cut, recomputes the normalization floor and reuses only frames whose input is unchanged. It releases the temporary buffers before language selection or the next span. Closing a cancelled take discards its work.

### Which decisions reach the keyboard?

| Decision | Runtime behavior | Reason to keep the distinction |
| --- | --- | --- |
| Small profile | FireRedASR2-AED with 4-bit projections, a per-window script probe after encoder block 12, two beams, 4-bit KV and a 10-second window. Both profiles load their own activity detector. | Holding the small profile and beam fixed, changing to one 35-second pass raised mean MER from 14.13% to 15.14% on 200 synthetic English ContextASR recordings. |
| Automatic profile | The same primary package plus a long-form recognizer. The [recording policy](../runtime/src/speech_routing.h) checks the acoustic and decoded languages for windows of at least 15 seconds. A conflict sends the entire recording back to the primary recognizer. | A disqualifying prefix can stop this attempt early. Only a complete accepted window can advance language state. Partial alternatives must be rolled back too. |
| Position and search | Preserve the trained positions. Cut the waveform before encoding. | Halving the position increment worsened the adapted 4-bit model on long calls. Increasing beam width from 3 to 12 on the English synthetic set reduced simulated first-choice MER by only 0.06 percentage points. |
| Missing words in long recordings | A SYAD v9 package can append a 4-bit CTC projection (6,274,944 bytes) and set the header word at byte 60 to 4. With two beams and a compact cache, the reader checks final 2–10 second windows whose output contains Han and no Latin letters. When attention emits fewer than 80% of the collapsed CTC token count, [joint search](../runtime/src/ctc_prefix.h) reuses the encoded frames. Only a longer, complete result that passes the same script check can replace the first result and its alternatives. | The initial retry experiment on 137 Mandarin meeting recordings improved eight recordings and worsened none. Mean MER fell from 8.67% to 7.96%. Applying CTC to every English window raised MER from 14.10% to 15.57%. With rank-16 English updates, an unrestricted retry changed three of 192 English videos and made all three worse. |
| English adaptation | [SYAD v9](../scripts/export_mobile_aed.py) accepts a v8 primary network plus a classifier and rank-8 or rank-16 updates to 196 projections. The header word at byte 56 gives the rank. Zero selects rank 16 for earlier files. The [reader](../runtime/src/mobile_aed.cc) selects them for final 2–10 second windows in the small profile with Latin evidence. If both scripts are present, the mean layer-12 score must exceed the 99.9th percentile of training negatives. | The additions occupy 6,878,528 bytes at rank 8 or 12,367,168 at rank 16. Both keyboard runtimes can load this format. Existing packages keep their original weights. The trial package has not been published. |
| Short English replies | A nonzero rank at byte 64 of SYAD v9 adds a reply classifier, an output bias and updates to 36 encoder projections. The two English paths share the decoder. For a [standalone recording under two seconds](../runtime/src/speech_routing.h), the classifier can recover English missed by the Latin probe. Only this path lowers scores for Han tokens by 3.5. | Earlier packages leave this field at zero. Previews and fragments cut from longer recordings lack the language evidence of a complete reply. |
| English numerals | [The formatter](../runtime/src/english_numerals.h) runs after the small reader joins the final windows, before punctuation. It updates review offsets and drops suggestions that would replace a fragment of a formatted number. | Score “twenty three percent” and “23%” alike. Keep “23” and “23%” distinct. |
| Vocabulary and correction | Acoustic choices come from the final decoder. The keyboard can query the typing engine for alternatives on a tap. | The ranking of spelling suggestions alone overstates their visibility. Measure the displayed list including acoustic suggestions. Count a user selection separately from first-choice accuracy. |

For paired tests, use the [recording entry points](../scripts/eval_dictation_tempo.py) and [bundle loader](../scripts/eval_native_golden.py), including the profile's activity detector. Keep human recordings, synthetic speech and concatenated probes separate. Select models on transcripts with equivalent number forms normalized. Use the raw text only to evaluate formatting. Preserve signs, currencies, decimal places and percentages. Group uncertainty estimates by original call, meeting or video. A GPU replay with simulated quantization can screen alternatives. Only the native reader exercises the shipped cache format, endpointing and final text assembly together.
