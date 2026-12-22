# Performance Guide

Transcription time is spent almost entirely in CTranslate2 and its math library, so
the model, compute type, backend and thread count decide the speed.

## Results

Transcribing `harvard.wav` (18.4s of English, 44.1 kHz stereo) on an AMD Ryzen 7 5800X3D
(8 cores, 16 threads), 8 threads, beam size 5, language set. December 2026: v1.2.1,
CTranslate2 4.7.1, oneDNN 3.10.2, faster-whisper 1.2.1.

| Model | Compute type | go-whisper-ct2 | faster-whisper |
|-------|--------------|----------------|----------------|
| tiny.en | int8 | 0.20s | 0.25s |
| tiny.en | float32 | 0.31s | 0.36s |
| small | int8 | 1.11s | 1.19s |
| small | float32 | 2.29s | 2.35s |
| large-v3 | int8 | 5.98s | 6.00s |
| large-v3 | float32 | 12.1s | 11.8s |

Medians of 2 to 7 runs from `scripts/run-comparison.sh`. Times include reading the audio
file, but not loading the model. Your numbers will differ.

`CT2_BACKEND=openblas` is slower on this CPU: about 1.2 times the time for whisper-small
with float32, and 1.7 times with int8.

## Threads

whisper-small, int8, same clip, without reading the file:

| Threads | Time |
|---------|------|
| not set | 1.45s |
| 4 | 1.43s |
| 6 | 1.20s |
| **8 (physical cores)** | **1.15s** |
| 12 | 1.31s |
| 16 | 1.35s or more |

Use one thread per physical core:

```bash
export OMP_NUM_THREADS=8
```

`-threads` in the CLI and `ModelConfig.IntraThreads` in Go do the same. For several
transcriptions at once, see `InterThreads` in the README.

## Going Faster

1. Use `int8`. The model is quantized while loading; no conversion is needed. Output can
   differ slightly from `float32`.
2. Use a smaller model.
3. Use beam size 1. Slightly less accurate.
4. Set the language instead of detecting it.

Not supported yet: GPUs, and decoding several 30-second windows of one file as a batch.

## Measuring

```bash
# Time per stage, printed to stderr
WHISPER_CT2_PROFILE=1 ./bin/whisper-ct2 -model ./whisper-small-ct2 audio.wav

# Repeated runs with statistics
./bin/whisper-benchmark --model ./whisper-small-ct2 --compute-type int8 --threads 8 harvard.wav

# Math library in use: "SGEMM backend" and "GEMM_S8 backend"
CT2_VERBOSE=1 ./bin/whisper-ct2 -model ./whisper-small-ct2 audio.wav
```

Run comparisons one at a time on an idle machine, with the same compute type, thread
count and language on both sides. See [BENCHMARKING.md](BENCHMARKING.md).
