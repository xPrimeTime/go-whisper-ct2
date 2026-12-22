# Design

go-whisper-ct2 runs Whisper models from Go through CTranslate2, without Python. Its
reference is faster-whisper 1.2.1: for the same model, compute type and options it
should return the same text and timestamps.

## Layers

```
Go application or cmd/whisper-ct2
        │
pkg/whisper           Go API: Model, options, Result, SRT/VTT
        │ cgo
libwhisper_ct2.so     C API (csrc/include/whisper_ct2.h)
        │
csrc/src              C++: audio, tokenizer, VAD, decoding loop
        │
CTranslate2           encoder, decoder, beam search, alignment
        │
oneDNN (x86-64) or OpenBLAS + Ruy
```

| File | Role |
|------|------|
| `csrc/src/whisper_ct2.cpp` | C API, option validation, decoding loop, word timestamps, energy VAD |
| `csrc/src/audio_processor.cpp` | Audio loading (libsndfile), log-mel features |
| `csrc/src/resampler.cpp` | Resampling to 16 kHz, same filter design as FFmpeg's default |
| `csrc/src/stft.cpp`, `mel_filters.cpp` | STFT (PocketFFT) and Slaney mel filterbank |
| `csrc/src/tokenizer.cpp` | Byte-level BPE from `tokenizer.json`, word splitting |
| `csrc/src/vad_silero.cpp` | Silero VAD v6 through ONNX Runtime |
| `pkg/whisper/model.go`, `transcribe.go` | Model lifecycle, transcription, language detection |
| `pkg/whisper/options.go`, `result.go`, `errors.go` | Options, results and subtitles, errors |

The header and `options.go` document every type, option and default; they are not
repeated here.

## Transcription

1. Load the file, average the channels, resample to 16 kHz.
2. With VAD: find speech, join it, and remember how much silence was removed where.
3. Compute log-mel features for the whole audio (n_fft 400, hop 160, 80 or 128 bins).
4. Until the end of the audio:
   1. Encode the next 30 seconds.
   2. For the first window, detect the language from the encoder output if not given.
   3. Build the prompt: previous tokens or hotwords, language, task, optional prefix.
      English-only models get no language and task tokens.
   4. Decode. If the text is too repetitive or its log probability too low, retry at the
      next temperature; if all fail, keep the most probable result.
   5. Drop the window if it has no speech.
   6. Split the tokens into segments at timestamp pairs, and align words if requested.
   7. Move to the last timestamp, so that a sentence cut by the window is decoded again.
5. With VAD: map times back to the original audio. A word is mapped by its midpoint, so
   it cannot be stretched across removed silence.

This follows `generate_segments`, `generate_with_fallback` and `add_word_timestamps` in
faster-whisper's `transcribe.py`.

## Rules

**Memory.** Results are allocated by the library and freed with `whisper_result_free`,
`whisper_language_probs_free`, `whisper_buffer_free` or `whisper_string_free`. Input
strings belong to the caller and are only read during the call. The Go layer copies
strings and slices to C memory first, because cgo forbids passing Go memory that holds
Go pointers.

**Lifetime.** `Model` has a finalizer as a safety net, so every C call that uses its handle
is followed by `runtime.KeepAlive`. `Close` must not run while a call is in progress.

**Errors.** C functions return a `whisper_error_t` and store a detailed message per thread.
Go reads it on the same OS thread (`checkCall`) and wraps it in `Error`, which matches the
sentinel errors with `errors.Is`. No C++ exception may leave the C API.

**Concurrency.** A model can be used from several goroutines. `InterThreads` sets the number
of CTranslate2 workers, which share the weights; further calls wait. Everything else
shared between calls is immutable after loading (tokenizer, mel filters) or locked (the
cache of Silero sessions).

## Build

`make` builds pinned versions into `.deps/`: oneDNN, CTranslate2, and a prebuilt ONNX
Runtime. The CTranslate2 stamp file names the backend, so changing `CT2_BACKEND` rebuilds
it. The binaries find these libraries through an rpath into `.deps/`.

`scripts/package-release.sh` makes the prebuilt archive for Linux x86-64: it bundles every
library except glibc and makes the rpaths relative.

## Tests

The tests in `pkg/whisper` need models and audio that are not in git, and skip without
them; see `CLAUDE.md` for the list. The parity tests run faster-whisper on the same input
and compare text and timestamps. `regression_test.go` has one test per fixed bug.

## Known differences from faster-whisper

- Audio is decoded with libsndfile instead of FFmpeg, so formats such as AAC/M4A are not
  supported. Features of resampled files differ very slightly.
- Not implemented: GPU, batched decoding, `clip_timestamps`,
  `hallucination_silence_threshold`, per-segment language detection, and results while
  transcribing.
- `Segment.Text` in Go is trimmed; faster-whisper keeps the leading space.
