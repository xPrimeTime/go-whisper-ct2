# Changelog

## v1.2.1 (2026-12-22)

### Fixed

Builds and models:
- The CLI source (`cmd/whisper-ct2`) was missing from the repository, so `make`
  failed on a fresh clone (#1).
- English-only models (`tiny.en`, `base.en`, ...) returned empty transcripts.
- Models with `vocabulary.json` (large-v3) or list-style merges in
  `tokenizer.json` failed to load.
- `int8` compute types failed with the default build.

Crashes:
- `WithTemperatureFallback` and `WithSuppressTokens` panicked with any value.
- Concurrent transcriptions with a prompt, prefix or hotwords could corrupt memory.
- A model could be freed by the garbage collector during its last call.
- Negative option values crashed the process.
- `WithLanguage("")` and `WithTask("")` crashed the process.

Results:
- The energy VAD dropped most speech at its default threshold.
- Silero VAD gave wrong timestamps for audio of 4.064 to 4.096 seconds.
- The Silero model is found from any working directory, instead of silently using
  the energy VAD.
- With VAD, words next to a removed silence were stretched across it.
- `Result.Text` had extra spaces between segments in languages without them.
- `InterThreads` had no effect.
- Automatic language detection ran the encoder twice.
- `WithSampling` and an empty `WithTemperatureFallback` list were ignored.
- Error details were sometimes lost, and memory leaked when a transcription failed.

### Changed

- CTranslate2 now uses oneDNN on x86-64 instead of OpenBLAS, as faster-whisper does.
  Transcribing a file now takes about as long as with faster-whisper: 1.11s against
  1.19s for 18s of audio with whisper-small and int8. OpenBLAS no longer needs to be
  installed there. `make` rebuilds CTranslate2 once; other CPUs, and
  `make CT2_BACKEND=openblas`, use OpenBLAS with Ruy for int8.
- Unsupported devices, unknown compute types, languages or tasks, and out-of-range
  options return `ErrInvalidArgument` instead of being ignored.
- A missing model returns `ErrModelNotFound` instead of `ErrModelLoadFailed`.
- C API: `whisper_segment_t.text` keeps its leading space, as in faster-whisper. Go's
  `Segment.Text` is still trimmed.
- Audio files are resampled with a new filter instead of libsamplerate: about 50 times
  faster (8ms instead of 420ms for 18s at 44.1 kHz) and closer to faster-whisper's
  samples. libsamplerate is no longer needed.
- `scripts/run-comparison.sh` benchmarks the project's own CTranslate2 build. Use
  `--python-ct2` for the previous behavior.
- `make` picks the ONNX Runtime package for the platform (ARM and macOS are untested).
- Energy VAD: `VADThreshold` is a position between noise floor and speech level in
  dB, not a fraction of the peak level.

### Added

- `scripts/package-release.sh`, which builds the prebuilt archive. It now needs an older
  glibc than before and includes the license texts of the bundled libraries.
- `Model.NumWorkers` and `whisper_model_num_workers`.
