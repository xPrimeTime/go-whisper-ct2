# Performance Analysis & Optimization Guide

This document contains historical measurements from one reference system and should be treated as a tuning guide, not a universal performance guarantee. Always run benchmarks on your target hardware.

## Historical Reference Results

### Sample Benchmark Results (harvard.wav - 18.4s audio)

| Configuration | Time | RTF | vs Python |
|---------------|------|-----|-----------|
| **Go (OMP_NUM_THREADS=12, float32)** | 5.51s | 3.34x | 1.23x slower |
| **Python (cpu_threads=0, float32)** | 4.47s | 4.11x | baseline |
| **Python (cpu_threads=8, float32)** | 3.38s | 5.43x | optimal |
| **Python (cpu_threads=8, int8)** | 2.56s | 7.17x | 2.15x faster |

### Key Findings (Reference Build)

✅ **Core decoding logic** largely follows faster-whisper
- Temperature fallback logic ✓
- Quality threshold checking ✓
- Compression ratio calculation ✓
- No-speech detection ✓
- Result selection ✓

✅ **INT8 Quantization** works with the default build since v1.2.1 (Ruy backend)
- whisper-small, 18.4s audio, 8 threads: about 2.0s with int8, 2.7s with float32
- v1.2.0 and earlier used OpenBLAS only, which cannot run int8

## Performance Breakdown

### Where Time is Spent (Go, OMP_NUM_THREADS=12)

```
Total:     5.51s (100%)
├─ Generate (decode): ~3.8s (69%)  ← Biggest component
├─ Encode:            ~1.0s (18%)
├─ Audio loading:     ~0.44s (8%)
├─ Mel spectrogram:   ~0.02s (0.4%)
└─ Go/cgo overhead:   ~0.25s (4.6%)
```

### Historical Gap Analysis

| Factor | Impact | Notes |
|--------|--------|-------|
| **Backend difference** | ~5-8% | OpenBLAS vs MKL/oneDNN |
| **cgo overhead** | ~5-10% | Go↔C++ marshalling |
| **Audio loading** | ~5-8% | libsndfile vs PyAV |
| **Other** | ~2-5% | Misc overheads |

## Optimization Applied

### 1. Threading Configuration ✅

**Critical Finding**: CTranslate2 uses OpenMP for CPU parallelization.

```bash
# Default (no OMP_NUM_THREADS set): ~10s
# With OMP_NUM_THREADS=12:         ~5.5s  ← 1.8x speedup!
export OMP_NUM_THREADS=12
./bin/whisper-ct2 --model ./whisper-small-ct2 audio.wav
```

**Optimal Settings by CPU:**
- AMD Ryzen 7 5800X3D (8 cores, 16 threads): `OMP_NUM_THREADS=12`
- Intel i7 (4 cores, 8 threads): `OMP_NUM_THREADS=6-8`
- Intel i9 (8 cores, 16 threads): `OMP_NUM_THREADS=10-12`

**Rule**: `OMP_NUM_THREADS` should be ~75% of total threads for best performance.

### 2. Model Configuration ✅

Core parameters were aligned with faster-whisper in this reference build:
- Encoder pre-computation (saves ~30s per file)
- Temperature-dependent beam search
- Correct quality thresholds
- Proper fallback selection

### 3. Code Optimizations ✅

- Use `zlib` for compression ratio (not character frequency)
- Enable `return_scores` for quality checking
- Process only best hypothesis (not all when num_hypotheses > 1)
- Match Python's silence detection logic

## Further Optimization Options

### Option 1: Use INT8 Quantization

```bash
./bin/whisper-ct2 --model ./whisper-small-ct2 --compute-type int8 audio.wav
```

The model is quantized while loading; no conversion is needed. See the README for
running several transcriptions in parallel.

### Option 2: Experimental GEMM Optimization

For Intel CPUs with single-core workloads:
```bash
export CT2_USE_EXPERIMENTAL_PACKED_GEMM=1
export OMP_NUM_THREADS=12
./bin/whisper-ct2 --model ./whisper-small-ct2 audio.wav
```

**Expected**: 5-15% improvement (untested)

### Option 3: Audio Loading Optimization

Current: libsndfile + libsamplerate (~440ms)
Alternative: FFmpeg (like Python) (~200ms)

**Potential savings**: ~200-300ms per file

### Option 4: Pre-convert Model to INT8

Saves disk space and load time. See "Convert Custom Models" in the README.

## Recommendations

### For Production Use (Best Performance Now)

```bash
export OMP_NUM_THREADS=12  # Adjust for your CPU
./bin/whisper-ct2 --model ./whisper-small-ct2 audio.wav
```

**Reference result**: 5.5s for 18.4s audio (RTF: 3.34x)

### For Maximum Performance (Advanced)

1. Use `--compute-type int8`
2. Tune `OMP_NUM_THREADS`
3. On Intel CPUs, try a CTranslate2 build with MKL for faster float32

### For Current Setup (Recommended)

In this historical dataset, Go trailed Python by about 1.23x.
Treat this as a reference point only and re-measure on your deployment target.

## Environment Variables Reference

```bash
# Set OpenMP threads (REQUIRED for good performance)
export OMP_NUM_THREADS=12

# Experimental GEMM optimization (Intel CPUs only, optional)
export CT2_USE_EXPERIMENTAL_PACKED_GEMM=1

# For debugging
export OMP_DISPLAY_ENV=TRUE  # Show OpenMP settings
export CTRANSLATE2_VERBOSE=1  # CTranslate2 debug output
```

## Benchmarking

To benchmark your setup:

```bash
# Go implementation
OMP_NUM_THREADS=12 time ./bin/whisper-ct2 --model ./whisper-small-ct2 harvard.wav

# Python comparison
python3 -c "
import time
from faster_whisper import WhisperModel
model = WhisperModel('./whisper-small-ct2', device='cpu', compute_type='float32', cpu_threads=0)
start = time.time()
segments, _ = model.transcribe('harvard.wav', beam_size=5, best_of=5)
list(segments)
print(f'Time: {time.time() - start:.3f}s')
"
```

## References

- [CTranslate2 Performance Tips](https://opennmt.net/CTranslate2/performance.html)
- [CTranslate2 Parallelism](https://opennmt.net/CTranslate2/parallel.html)
- [faster-whisper Repository](https://github.com/SYSTRAN/faster-whisper)
- [OpenMP Documentation](https://www.openmp.org/)
