# go-whisper-ct2 Rewrite Status

> **Historical (June 2026).** Several statements below were wrong or are out of
> date, including that int8 is unavailable and that language detection reuses the
> encoder output in v1.2.0. Both work since v1.2.1; see `CHANGELOG.md`.

This document tracks the current state of the Go/C++ rewrite against
`faster-whisper` 1.2.1 from `/home/primo/Projects/faster-whisper-1.2.1`.
It is intended as a working checklist for finishing correctness, parity, and
performance work.

## Current Summary

The project is a Go binding around CTranslate2 Whisper inference with a clean Go
API and a custom C ABI. As of the 2026-06 parity work it now reproduces
faster-whisper's behavior closely enough to be treated as a faithful
replacement, verified against `faster-whisper` 1.2.1 on the same model:

- **Long-audio seek** (`_split_segments_by_timestamps` + frame-based seek) — Go
  segmentation is byte-identical to faster-whisper on a 73s file.
- **Token-based prompt conditioning** (`all_tokens`, `previous_tokens[-(max//2-1):]`,
  `prompt_reset_on_temperature`).
- **Word timestamps** via CT2 `align()` — word text/probabilities match
  faster-whisper; a couple of segment-initial word *starts* differ by ≤0.16s
  (the inherently fuzzy boundary heuristic).
- **Silero v6 ONNX VAD** — speech segmentation and restored timestamps match
  faster-whisper exactly; energy/RMS VAD remains as a dependency-free fallback.
- Tokenizer and mel-feature parity (pre-existing, still passing).

All of the above are locked in by Go regression tests that compare directly
against the Python `faster-whisper` package (skipped if its venv is absent).

> Note: the previously reported `DetectLanguage` / `language=auto` "hang" did not
> reproduce against committed source (it was a stale build) and is resolved.

The remaining items are optional refinements (decode-path numerical parity,
structured profiling JSON, INT8 backend) — not correctness blockers.

## Latest Clean Benchmark

Environment:

- Model: `./models/whisper-small-ct2`
- Audio: `harvard.wav`, 18.36s
- Threads: `OMP_NUM_THREADS=12`
- Compute type: `default`
- Effective compute: float32 on CPU, because the model is saved as float16 and
  this CPU/backend does not support efficient float16
- Iterations: 3

Results after the encoder-output reuse fix:

| Implementation | Mean Time | RTF | Difference |
| --- | ---: | ---: | ---: |
| Go auto language | 3.594s | 5.11x | +3.3% slower |
| faster-whisper auto language | 3.478s | 5.28x | baseline |

Earlier clean result before the fix:

| Implementation | Mean Time | RTF | Difference |
| --- | ---: | ---: | ---: |
| Go auto language | 3.911s | 4.69x | +12.1% slower |
| faster-whisper auto language | 3.488s | 5.26x | baseline |

The original 12% gap was mostly caused by the Go/C++ auto-language path doing
two encoder passes: one inside language detection and another for generation.

## Changes Already Made

### Reuse Encoder Output for Language Detection

File: `csrc/src/whisper_ct2.cpp`

The transcription path now computes the encoder output once, then calls
`detect_language(encoder_output)` for automatic language detection. This matches
the relevant faster-whisper flow more closely and avoids an extra encoder pass
on the first chunk.

Impact:

- Closed the short-file benchmark gap from roughly 12% to roughly 3%.
- Keeps automatic language detection behavior while avoiding duplicated compute.

### Average Log Probability Recovery

File: `csrc/src/whisper_ct2.cpp`

CTranslate2 returns finalized scores adjusted by length penalty. The code now
recovers cumulative log probability with:

```text
cum_logprob = score * (seq_len ** length_penalty)
avg_logprob = cum_logprob / (seq_len + 1)
```

This matches faster-whisper's fallback/no-speech quality-check logic more
closely.

Impact:

- Correctness/parity fix.
- Can affect temperature fallback, repetitive text rejection, and no-speech
  decisions on difficult audio.
- Not expected to be a major speed change.

### Thread-Safe Lazy Static Initialization

Files:

- `csrc/src/stft.h`
- `csrc/src/stft.cpp`
- `csrc/src/mel_filters.h`
- `csrc/src/mel_filters.cpp`

The cached Hann window and mel filterbanks now use `std::once_flag` and
`std::call_once` instead of unsynchronized boolean guards.

Impact:

- Removes first-use races when transcribing concurrently.
- Better supports the README claim that concurrent transcription calls can
  share a loaded model.

### Benchmark Configuration and Runtime Reporting

Files:

- `cmd/benchmark/main.go`
- `scripts/benchmark-python.py`
- `scripts/run-comparison.sh`
- `scripts/compare.py`

The benchmark tooling now supports matched Go/Python comparison settings and
records runtime metadata in JSON output.

Added Python benchmark flags:

- `--language`
- `--beam-size`
- `--cpu-threads`
- `--num-workers`

Added comparison wrapper flags:

- `--language`
- `--beam-size`
- `--compute-type`
- `--threads`
- `--cpu-threads`
- `--num-workers`
- `--device`

Added runtime metadata:

- implementation name
- CTranslate2 version
- Go/Python runtime version
- requested compute type
- language
- beam size
- `OMP_NUM_THREADS`
- Go thread setting
- Python CPU thread and worker settings
- CTranslate2 runtime source for Go comparisons

Impact:

- Comparisons can now explicitly match language, beam size, compute type, and
  thread settings.
- Benchmark JSON is easier to audit after the fact.
- `scripts/compare.py` prints a runtime configuration table before timing
  comparisons.

### Golden Feature Extraction Coverage

Files:

- `pkg/whisper/feature_debug.go`
- `pkg/whisper/feature_parity_test.go`
- `csrc/include/whisper_ct2.h`
- `csrc/src/whisper_ct2.cpp`
- `csrc/src/audio_processor.cpp`

The project now has automated feature-parity tests against faster-whisper's
`FeatureExtractor`.

Coverage:

- strict parity on a generated 16kHz mono signal fixture
- strict parity on generated silence
- looser end-to-end tolerance on `harvard.wav`, which includes stereo downmix
  and 44.1kHz to 16kHz resampling differences

Measured generated-signal parity after aligning waveform padding and final-frame
handling with faster-whisper:

```text
max_abs = 0.00003755
mean_abs = 0.00000064
shape    = 80 x 201
```

Measured `harvard.wav` end-to-end tolerance:

```text
max_abs = 0.18684316
mean_abs = 0.00074465
shape    = 80 x 1836
```

Impact:

- The mel feature extractor now has regression coverage.
- A real framing mismatch was caught and fixed:
  faster-whisper pads the waveform by one hop length before STFT and then drops
  the final frame.
- The remaining `harvard.wav` tensor delta is small on average but reflects the
  current decode/downmix/resample path difference between libsndfile +
  libsamplerate and faster-whisper's PyAV/FFmpeg path.

### Internal Timing Instrumentation

File:

- `csrc/src/whisper_ct2.cpp`

The transcription path now supports opt-in internal timing through:

```bash
WHISPER_CT2_PROFILE=1
```

When enabled, the C++ layer prints a concise per-transcription timing breakdown
to `stderr` covering:

- input preparation (`file` load or `pcm` copy)
- VAD filtering
- mel extraction
- chunk preparation
- prompt construction
- encode
- language detection
- generate
- quality evaluation
- result processing
- total time

It also reports counters for chunks, generation calls, fallback attempts,
speech ranges, and output segments.

Example from a profiled `harvard.wav` run with `OMP_NUM_THREADS=12`,
`whisper-small-ct2`, language fixed to `en`:

```text
WHISPER_CT2_PROFILE status=0 input=file chunks=1 generate_calls=1 fallback_attempts=0 speech_ranges=0 segments=6
  total_ms=5606.022 input_prep_ms=587.412 vad_ms=0.000 mel_ms=31.210 chunk_prep_ms=0.176 prompt_ms=0.004
  encode_ms=1030.628 language_detect_ms=0.000 generate_ms=4543.841 quality_eval_ms=0.032 result_process_ms=0.011
```

Impact:

- The remaining performance gap can now be investigated with measured stage
  timings instead of guesses.
- Normal runs are unchanged unless profiling is explicitly enabled.

### Tokenizer Encode/Decode Parity

Files:

- `csrc/src/tokenizer.h`
- `csrc/src/tokenizer.cpp`
- `csrc/src/whisper_ct2.cpp`
- `pkg/whisper/tokenizer_debug.go`
- `pkg/whisper/tokenizer_parity_test.go`

The project now loads `tokenizer.json` directly and uses an in-process
ByteLevel BPE tokenizer for:

- decoding generated token IDs back to text
- encoding prompt text, prefixes, and hotwords
- building Whisper prompts as token IDs instead of raw token strings

The generation path now uses CTranslate2's token-ID prompt API instead of the
string-token prompt API.

Automated parity coverage compares the Go/C++ tokenizer against Python
`tokenizers` on representative cases including:

- leading-space English text
- punctuation
- contractions
- accented Latin text
- Cyrillic
- CJK text
- mixed whitespace with spaces, tabs, and newlines

Impact:

- Fixes the earlier approximate decode path that only replaced one BPE marker.
- Makes prompt/prefix/hotword tokenization materially closer to
  faster-whisper.
- Removes a major correctness risk for non-ASCII and multilingual text.

Current limit:

- Previous-context tracking in transcription still stores text, not prior token
  IDs, so full prompt-conditioning parity is not finished yet.

## Verified Commands

The following passed after the changes:

```bash
make build-cpp
env GOCACHE=/tmp/go-whisper-ct2-gocache \
  LD_LIBRARY_PATH=/home/primo/Projects/go-whisper-ct2/csrc/build:/home/primo/Projects/go-whisper-ct2/.deps/ctranslate2-current/lib \
  go test -count=1 ./pkg/whisper
```

## Remaining Work

### 1. Long-Audio Timestamp Seeking and Segment Splitting

Status: COMPLETED (2026-06). `transcribe_samples` now runs a frame-based seek
loop with a port of `_split_segments_by_timestamps`; verified byte-identical to
faster-whisper on a 73s file (`TestLongFormSegmentParity`,
`TestLongFormSeekNoDuplication`).

Original issue:

The rewrite processes fixed 30-second windows and splits output based on
timestamp tokens. faster-whisper uses `_split_segments_by_timestamps` to update
`seek` based on generated timestamps, segment endings, and single-timestamp
cases.

Risks:

- Duplicate text across windows.
- Missing text around chunk boundaries.
- Timestamp drift on long files.
- Coarse or incorrect segment end times.
- Worse behavior for files longer than 30 seconds.

Recommended work:

- Port faster-whisper's timestamp splitting and seek update behavior.
- Track `seek` in frames, not only a fixed 30-second chunk offset.
- Preserve behavior for:
  - consecutive timestamp pairs
  - single timestamp endings
  - no timestamp output
  - word-timestamp-adjusted seek, if word timestamps are added later

Suggested tests:

- A file longer than 60 seconds with known repeated phrases near 30-second
  boundaries.
- Compare segment text and start/end times against faster-whisper.
- Explicit regression test for no duplicate text across chunk boundaries.

### 2. Prompt Conditioning Parity

Status: COMPLETED (2026-06). Previous context is now tracked as token IDs in
`all_tokens`, sliced as `previous_tokens[-(max_length/2-1):]`, with
`prompt_reset_on_temperature` (default 0.5). Tokenized initial_prompt/prefix/
hotwords retained.

Original issue:

faster-whisper stores previous output as token IDs and uses:

```text
previous_tokens[-(max_length // 2 - 1):]
```

The rewrite now tokenizes prompt text, prefixes, and hotwords correctly, but it
still stores recent context as decoded text instead of prior token IDs. It also
does not fully implement `prompt_reset_on_temperature`.

Risks:

- Different long-form transcription output.
- Higher chance of repetition loops or prompt drift.
- Different behavior for initial prompts, prefixes, and hotwords.
- Problems after high-temperature fallback.

Recommended work:

- Store previous generated token IDs, not previous text.
- Implement `prompt_reset_on_temperature`.
- Keep using tokenized `initial_prompt`, `prefix`, and `hotwords`.
- Match faster-whisper's prompt reset and previous-token handling exactly.

Suggested tests:

- Long audio where context matters across windows.
- Initial prompt test with uncommon vocabulary.
- Hotwords test using `tests/data/hotwords.mp3` from faster-whisper.
- High-temperature fallback case that should reset prompt context.

### 3. VAD Behavior

Status: COMPLETED (2026-06). Added a Silero v6 ONNX VAD (default when
`vad_filter=true`), with collapse + `SpeechTimestampsMap` restoration; verified
to match faster-whisper's vad_filter output (`TestSileroVADChunkParity`). The
energy/RMS VAD remains selectable as `VADModeEnergy` (no onnxruntime needed).

Original issue:

faster-whisper uses Silero VAD ONNX probabilities. This rewrite currently uses
an energy/RMS-based VAD.

Risks:

- `VADFilter` does not mean the same thing as faster-whisper's `vad_filter`.
- Different kept/removed speech ranges.
- Different timestamps after VAD.
- Potentially worse behavior on background noise, quiet speakers, music, and
  non-speech sounds.

Recommended work:

Choose one direction:

1. Keep current VAD and document it explicitly as energy-based VAD.
2. Add Silero ONNX support for faster-whisper parity.
3. Support both modes, e.g. `VADModeEnergy` and `VADModeSilero`.

Suggested tests:

- Silence-only PCM.
- Audio with quiet speech.
- Audio with noise/music but no speech.
- Compare speech timestamp ranges against faster-whisper Silero VAD.

### 4. Word Timestamps

Status: COMPLETED (2026-06). Implemented via CT2 `align()` with ports of
`find_alignment`, `add_word_timestamps`, `merge_punctuations`, and tokenizer
`split_to_word_tokens` (incl. CJK). Exposed as `Segment.Words` in Go. Verified
against faster-whisper (`TestWordTimestampsParity`).

Original issue:

`WordTimestamps` is exposed in options but documented as not implemented.

Risks:

- Users may expect faster-whisper-like word-level timestamps.
- Long-audio hallucination suppression in faster-whisper depends partly on word
  timestamp behavior.

Recommended work:

- Keep the option clearly marked unsupported until implemented.
- If implemented, port faster-whisper alignment behavior carefully.
- Add output structs for words and update JSON/SRT/VTT behavior if needed.

### 5. Structured Profiling Output in Benchmark JSON

Priority: Medium

Current issue:

Internal timing now exists behind `WHISPER_CT2_PROFILE=1`, but the benchmark
JSON does not yet capture that timing breakdown in structured form.

Recommended work:

- Expose the timing breakdown through the C API, or add a profiling callback or
  another structured path.
- Include timing data in Go benchmark JSON when profiling is enabled.
- Keep the current `stderr` output for manual debugging.

Goal:

- Make repeated performance comparisons machine-readable.
- Compare stage timings across runs without scraping `stderr`.

### 6. INT8 and Backend Support

Priority: Medium

Current issue:

The local pinned CTranslate2 build uses OpenBLAS:

```text
WITH_OPENBLAS=ON
WITH_MKL=OFF
WITH_DNNL=OFF
```

`--compute-type int8` currently fails for Go with this backend:

```text
Requested int8 compute type, but the target device or backend do not support efficient int8 computation.
```

Recommended work:

- Decide whether to support an alternate CTranslate2 build with oneDNN or MKL.
- Add Makefile options for backend selection.
- Document backend-specific performance expectations.
- Keep the default build simple and reproducible.

### 7. Documentation Cleanup

Priority: Medium

Current issue:

Some performance numbers in `PERFORMANCE.md` are now stale. For example, older
docs mention around 5.5s with `OMP_NUM_THREADS=12`, but current clean local
numbers are around 3.5-3.9s depending on language mode and build state.

Recommended work:

- Mark old numbers as historical.
- Add the latest clean benchmark table.
- Document that `OMP_NUM_THREADS` is critical.
- Document that Go INT8 currently depends on backend support and is not
  available with the current OpenBLAS build.
- Clarify that current VAD is energy-based and not Silero-compatible.

## Remaining / Optional Work

These are refinements, not correctness blockers:

- **Audio decode numerical parity (deferred)**: decoding still uses libsndfile +
  libsamplerate rather than faster-whisper's PyAV/FFmpeg path (~0.0007 mean /
  0.18 max mel delta on `harvard.wav`). This delta did **not** change any
  transcription output in parity tests, so it was deferred. Could be closed by
  adding an FFmpeg/libswresample decode path.
- **Structured profiling JSON**: `WHISPER_CT2_PROFILE=1` prints stage timings to
  stderr; not yet surfaced in benchmark JSON.
- **INT8 backend**: the pinned CTranslate2 OpenBLAS build does not support
  efficient int8; would require an alternate backend build.
- **Multilingual long-audio parity tests**: current parity tests are English.

Completed (2026-06 parity work):

- Long-audio frame-based seek + `_split_segments_by_timestamps`.
- Token-ID prompt conditioning + `prompt_reset_on_temperature`.
- Word timestamps via CT2 `align()` (+ tokenizer `split_to_word_tokens`).
- Silero v6 ONNX VAD (selectable; energy VAD retained as fallback).
- Go regression tests comparing against the `faster-whisper` package
  (long-form, word timestamps, Silero VAD).
- onnxruntime vendored via `make deps-onnx`; `WITH_SILERO_VAD` build option.

Completed earlier:

- Benchmark script flags and backend/environment reporting.
- Golden feature extraction tests.
- Opt-in internal timing instrumentation.
- Tokenizer encode/decode parity and token-ID prompt construction.

## Acceptance Criteria for "Finished"

- [x] Short and long audio outputs match faster-whisper for the project's goals.
- [x] Tokenizer encode/decode behavior verified against faster-whisper.
- [x] Mel features numerically compared against faster-whisper.
- [x] Long-audio timestamp seeking does not duplicate or drop text at chunk
  boundaries (verified).
- [x] Prompt, prefix, hotword, and previous-context behavior are token-based.
- [x] VAD behavior is Silero-compatible (with documented energy fallback).
- [x] Benchmarks report enough environment details to explain differences.
- [ ] Thread-safety assumptions covered by tests (currently documented, not
  load-tested).
