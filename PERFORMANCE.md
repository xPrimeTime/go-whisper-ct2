# Performance Guide

Transcription time is spent almost entirely in CTranslate2 and its math library, so
the model, compute type, backend and thread count decide the speed. The Go and cgo
layers add no measurable overhead.

## Results

18.4s of English (`harvard.wav`) on an AMD Ryzen 7 5800X3D (8 cores, 16 threads), 8
threads, beam size 5, language set. "openblas" is `CT2_BACKEND=openblas`. December 2026,
CTranslate2 4.7.1, oneDNN 3.10.2, faster-whisper 1.2.1.

| Model | Compute type | openblas | onednn (default) | faster-whisper |
|-------|--------------|----------|------------------|----------------|
| tiny.en | int8 | 0.34s | 0.19s | 0.18s |
| tiny.en | float32 | 0.51s | 0.30s | 0.30s |
| small | int8 | 1.94s | 1.12s | 1.11s |
| small | float32 | 2.78s | 2.33s | 2.33s |
| large-v3 | int8 | 9.7s | 6.1s | 5.6s |
| large-v3 | float32 | 14.9s | 12.1s | 11.9s |

Medians of 4 to 6 runs, alternating between builds; large-v3 is one run after a warm-up.
Times exclude model loading and audio decoding. Your numbers will differ.

## Threads

whisper-small, int8, onednn, same clip:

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
