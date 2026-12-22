# go-whisper-ct2

Go bindings to [CTranslate2](https://github.com/OpenNMT/CTranslate2) for high-quality Whisper speech-to-text inference — **without Python**.

This library targets faster-whisper-compatible transcription quality using the same CTranslate2 inference engine and model format, accessed from Go/C++ instead of Python. On x86-64 CPUs it runs at about the same speed as faster-whisper.

**Status:** complete for CPU transcription as of v1.2.1. No new features are planned for now; bug reports are welcome.

## Features

- High-quality Whisper transcription via CTranslate2
- About as fast as faster-whisper on x86-64 CPUs; benchmark tooling included
- No Python dependency: Go and C++ only
- All Whisper model sizes (tiny to large-v3), multilingual and English-only (`.en`)
- Multiple audio formats (WAV, MP3, FLAC, OGG, AIFF, AU)
- Automatic language detection (all languages of the model)
- Translation to English from any supported language
- Faithful faster-whisper parity: long-audio timestamp seeking, token-based
  prompt conditioning, word-level timestamps, and Silero VAD (all verified
  against the `faster-whisper` package by the test suite)
- Word-level timestamps via CTranslate2 alignment (`WithWordTimestamps(true)` →
  `Segment.Words`)
- Voice Activity Detection: Silero v6 ONNX (default, faster-whisper-compatible)
  or a dependency-free energy/RMS fallback (`WithVADMode`)
- Multiple output formats (text, JSON, SRT, VTT)
- Quantization support (int8, float32; float16 models are converted at load)
- Concurrent transcription on a shared model; `InterThreads` sets how many run in parallel (avoid calling `Close` while transcriptions are in-flight)
- Advanced optimizations: silent chunk filtering, context conditioning, quality checks, temperature fallback

## Quick Start (100% Python-Free)

On Linux x86-64 you can skip step 1: download the prebuilt CLI from the
[releases page](https://github.com/xPrimeTime/go-whisper-ct2/releases), extract it and
run `./whisper-ct2` from the extracted folder.

```bash
# 1. Build the project
git clone https://github.com/xPrimeTime/go-whisper-ct2.git
cd go-whisper-ct2
make
# The first build also compiles oneDNN and CTranslate2 into .deps/ (several minutes)

# 2. Download a model (needs git-lfs, no Python)
git lfs install
git clone https://huggingface.co/Systran/faster-whisper-small whisper-small-ct2

# 3. Set optimal threading for best performance
export OMP_NUM_THREADS=8  # Number of physical CPU cores

# 4. Transcribe audio
./bin/whisper-ct2 -model ./whisper-small-ct2 -compute-type int8 audio.wav
```

**No Python required** for download, build, or runtime! Python is only needed if you want to convert custom models with specific quantization.

## Table of Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Model Setup](#model-setup)
- [CLI Usage](#cli-usage)
- [Go Library Usage](#go-library-usage)
- [Benchmarking](#benchmarking)
- [Compute Types & Performance](#compute-types--performance)
- [Troubleshooting](#troubleshooting)
- [Project Structure](#project-structure)
- [License](#license)

## Requirements

**Note:** Python is **NOT** required for building or running this library. Python is only needed if you want to convert custom Whisper models (optional - pre-converted models are available).

### System Dependencies

**Arch Linux:**
```bash
sudo pacman -S cmake base-devel pkgconf libsndfile
```

**Ubuntu/Debian:**
```bash
sudo apt install cmake build-essential pkg-config \
    libsndfile1-dev
```

**Fedora:**
```bash
sudo dnf install cmake gcc-c++ pkg-config libsndfile-devel
```

**macOS** (untested):
```bash
brew install cmake pkg-config libsndfile
```

You also need Go 1.21 or later. MP3 input needs libsndfile 1.1.0 or later (Ubuntu
22.04 has 1.0.31).

On CPUs other than x86-64 (such as ARM, untested), also install OpenBLAS: `openblas` on
Arch and Homebrew, `libopenblas-dev` on Ubuntu/Debian, `openblas-devel` on Fedora.

### CTranslate2

`go-whisper-ct2` pins CTranslate2 to **4.7.1** by default and builds it locally in `.deps/`:

```bash
make deps-ct2
```

This avoids system-version drift and keeps build/runtime behavior reproducible.

Verify the pinned build:
```bash
ls .deps/ctranslate2-current/lib/libctranslate2.so*
```

`go-whisper-ct2` runs on the CPU only. `CT2_BACKEND` selects the math library:

| `CT2_BACKEND` | Default on | float32 | int8 |
|---------------|------------|---------|------|
| `onednn` | x86-64 | oneDNN | oneDNN |
| `openblas` | other CPUs | OpenBLAS (system package) | Ruy |

oneDNN is what faster-whisper's x86-64 packages use. The first build downloads and
compiles it into `.deps/`, which takes a few extra minutes. To switch, run
`make CT2_BACKEND=openblas`; changing the backend, or upgrading from v1.2.0 or
earlier, rebuilds CTranslate2 once.

### onnxruntime (Silero VAD)

Silero VAD support uses a prebuilt onnxruntime, fetched automatically into
`.deps/` by `make build-cpp` (or `make deps-onnx`). No system install is needed;
the resulting library finds it via rpath. To build without it (energy VAD only):

```bash
make build-cpp WITH_SILERO_VAD=OFF
```

The `silero_vad_v6.onnx` model is taken from the first of: `WithVADModel(path)`,
the `WHISPER_CT2_VAD_MODEL` env var, the directory of the running executable, the
copy installed by `make install-cpp` (`<prefix>/share/whisper_ct2/`), and
`csrc/assets/` in the source tree the library was built from. If none exists,
transcription prints a warning and uses the less accurate energy VAD. A path you
set yourself that fails to load is an error.

## Installation

### Building from Source

```bash
git clone https://github.com/xPrimeTime/go-whisper-ct2.git
cd go-whisper-ct2
make
```

This builds:
- Pinned oneDNN 3.10.2 and CTranslate2 4.7.1 (`.deps/ctranslate2-4.7.1/`, symlinked as `.deps/ctranslate2-current/`)
- C++ shared library (`csrc/build/libwhisper_ct2.so`)
- Go package (`pkg/whisper`)
- CLI binary (`bin/whisper-ct2`) and benchmark tool (`bin/whisper-benchmark`)

Keep the project folder where it is: the binaries and the installed library load
CTranslate2 and onnxruntime from its `.deps/`.

### Installing System-Wide

```bash
# Install C++ library (requires sudo)
sudo make install-cpp

# Install CLI to your Go bin directory
make install
```

### As a Go Library

**Important:** This package uses cgo and requires the C++ library. You **cannot** simply `go get` it - you must build from source first.

```bash
# Clone and build the C++ library
git clone https://github.com/xPrimeTime/go-whisper-ct2.git
cd go-whisper-ct2
make build-cpp

# Install C++ library system-wide (recommended)
sudo make install-cpp

# Now you can import in your Go code
```

Then in your Go project:

```bash
go get github.com/xPrimeTime/go-whisper-ct2/pkg/whisper
```

**What users need installed:**
1. **System libraries**: libsndfile (and openblas with `CT2_BACKEND=openblas`)
2. **This package's pinned CTranslate2 build**: built via `make deps-ct2` (or `make`)
3. **This package's C++ library**: libwhisper_ct2.so (built via `make build-cpp`)

The package will link against these libraries at compile time and runtime.

## Model Setup

Whisper models must be in CTranslate2 format. Pre-converted models are available - **no Python required for download or runtime!**

### Download Pre-Converted Models (Python-Free)

Pre-converted models are available on Hugging Face. Choose your preferred download method:

#### Method 1: Git LFS (Recommended, No Python)

```bash
# Install git-lfs if not already installed
# Arch: sudo pacman -S git-lfs
# Ubuntu: sudo apt install git-lfs
# macOS: brew install git-lfs

git lfs install

# Clone a model (downloads all files)
git clone https://huggingface.co/Systran/faster-whisper-small whisper-small-ct2

# Or for faster download, clone without history:
GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/Systran/faster-whisper-small whisper-small-ct2
cd whisper-small-ct2
git lfs pull
```

#### Method 2: Direct Download with wget/curl (No Python)

```bash
# Create directory
mkdir -p whisper-small-ct2 && cd whisper-small-ct2

# Download required files
wget https://huggingface.co/Systran/faster-whisper-small/resolve/main/config.json
wget https://huggingface.co/Systran/faster-whisper-small/resolve/main/model.bin
wget https://huggingface.co/Systran/faster-whisper-small/resolve/main/tokenizer.json
wget https://huggingface.co/Systran/faster-whisper-small/resolve/main/vocabulary.txt
# large-v3 has vocabulary.json instead of vocabulary.txt
```

#### Method 3: Browser Download (No Python)

1. Visit https://huggingface.co/Systran/faster-whisper-small/tree/main
2. Download these files: `config.json`, `model.bin`, `tokenizer.json`, `vocabulary.txt`
   (`vocabulary.json` instead for large-v3)
3. Place all files in a directory (e.g., `whisper-small-ct2/`)

#### Method 4: Using huggingface-hub CLI (Optional, Requires Python)

```bash
pip install huggingface-hub
huggingface-cli download Systran/faster-whisper-small --local-dir whisper-small-ct2
```

### Available Models

| Model | Size | Speed | Accuracy | HuggingFace URL |
|-------|------|-------|----------|-----------------|
| tiny | ~75 MB | Fastest | Lower | https://huggingface.co/Systran/faster-whisper-tiny |
| base | ~145 MB | Fast | Good | https://huggingface.co/Systran/faster-whisper-base |
| small | ~486 MB | Medium | Better | https://huggingface.co/Systran/faster-whisper-small |
| medium | ~1.5 GB | Slow | High | https://huggingface.co/Systran/faster-whisper-medium |
| large-v3 | ~3.1 GB | Slowest | Best | https://huggingface.co/Systran/faster-whisper-large-v3 |

**Note:** Pre-converted models use `float16` precision. CTranslate2 converts them to `float32` when loading them on a CPU, or to `int8` with `-compute-type int8`. The warning about this is normal and doesn't affect transcription quality.

### Convert Custom Models (Optional, Requires Python)

Only needed if you want custom quantization (int8, float32) or specific model variants:

```bash
# Install conversion tools (one-time)
pip install ctranslate2 transformers[torch]

# Convert with int8 quantization (fastest on CPU, smallest size)
ct2-transformers-converter --model openai/whisper-small \
    --output_dir whisper-small-ct2-int8 \
    --copy_files tokenizer.json preprocessor_config.json \
    --quantization int8

# Convert with float32 (no runtime conversion warning)
ct2-transformers-converter --model openai/whisper-small \
    --output_dir whisper-small-ct2-fp32 \
    --copy_files tokenizer.json preprocessor_config.json \
    --quantization float32
```

`tokenizer.json` is required, and the converter only copies it when asked to.
Converting is optional: `-compute-type int8` also quantizes a float16 model while
loading it.

## CLI Usage

### Basic Usage

```bash
# Transcribe an audio file
whisper-ct2 -model ./whisper-small-ct2 audio.wav

# Specify language (faster than auto-detection)
whisper-ct2 -model ./whisper-small-ct2 -language en audio.wav

# Translate foreign language to English
whisper-ct2 -model ./whisper-small-ct2 -task translate german_audio.wav
```

### Output Formats

```bash
# Plain text (default)
whisper-ct2 -model ./model audio.wav

# JSON with metadata
whisper-ct2 -model ./model -output json audio.wav

# SRT subtitles
whisper-ct2 -model ./model -output srt audio.wav > subtitles.srt

# WebVTT subtitles
whisper-ct2 -model ./model -output vtt audio.wav > subtitles.vtt
```

### CLI Options

```
Required:
  -model string       Path to CTranslate2 model directory

Audio Options:
  -language string    Language code (e.g., "en", "es", "zh") or "auto" (default "auto")
  -task string        "transcribe" or "translate" to English (default "transcribe")

Output Options:
  -output string      Output format: text, json, srt, vtt (default "text")

Performance Options:
  -beam-size int      Beam search width, higher = more accurate but slower (default 5)
  -compute-type string  Compute precision: int8, float32, default
  -threads int        CPU threads per operation, 0 = auto (default 0)

Other:
  -verbose            Show progress and timing information
  -version            Print version and exit
```

Flags go before the audio file, one file per run. VAD, word timestamps, prompts and
the other options are available in the Go API only.

### Examples

```bash
# Fast transcription with int8
whisper-ct2 -model ./whisper-small-ct2 -compute-type int8 audio.wav

# High accuracy with larger beam
whisper-ct2 -model ./whisper-large-v3-ct2 -beam-size 10 audio.wav

# Process multiple files
for f in *.wav; do
    whisper-ct2 -model ./model -output srt "$f" > "${f%.wav}.srt"
done
```

## Go Library Usage

### Basic Transcription

```go
package main

import (
    "fmt"
    "log"

    "github.com/xPrimeTime/go-whisper-ct2/pkg/whisper"
)

func main() {
    // Load model with default config
    model, err := whisper.LoadModel("./whisper-small-ct2", whisper.DefaultModelConfig())
    if err != nil {
        log.Fatal(err)
    }
    defer model.Close()

    // Transcribe audio file
    result, err := model.TranscribeFile("audio.wav")
    if err != nil {
        log.Fatal(err)
    }

    // Print transcription
    fmt.Println(result.Text)
}
```

### With Options

```go
result, err := model.TranscribeFile("audio.wav",
    whisper.WithLanguage("en"),           // Skip auto-detection
    whisper.WithTask("transcribe"),       // or "translate"
    whisper.WithBeamSize(5),              // Beam search width
    whisper.WithScores(true),             // Include confidence scores
    whisper.WithWordTimestamps(true),     // Fill Segment.Words
    whisper.WithVADFilter(true),          // Skip silence with Silero VAD
)
```

All options are documented in [options.go](pkg/whisper/options.go).

### Language Detection

```go
// Detect language without full transcription
probs, err := model.DetectLanguage("audio.wav")
if err != nil {
    log.Fatal(err)
}

fmt.Printf("Detected: %s (%.1f%% confidence)\n",
    probs[0].Language,
    probs[0].Probability * 100)
```

### Working with Segments

```go
result, err := model.TranscribeFile("audio.wav")
if err != nil {
    log.Fatal(err)
}

// Access individual segments with timestamps
for _, seg := range result.Segments {
    fmt.Printf("[%v -> %v] %s\n", seg.Start, seg.End, seg.Text)
}

// Generate subtitle formats
fmt.Print(result.SRT())  // SRT format
fmt.Print(result.VTT())  // WebVTT format
```

### Model Configuration

```go
config := whisper.ModelConfig{
    Device:       "cpu",       // currently only "cpu" is supported
    ComputeType:  "int8",      // "int8", "float32", "default"
    InterThreads: 1,           // Transcriptions that can run in parallel
    IntraThreads: 4,           // Threads used by each one (0 = auto)
}

model, err := whisper.LoadModel("./model", config)
```

To transcribe several files at once, raise `InterThreads` and call the model from
several goroutines. Keep `InterThreads * IntraThreads` at or below the number of
physical cores. Four jobs of 18s audio with tiny.en and `IntraThreads: 2`, on 8 cores:

| Compute type | InterThreads 1 | InterThreads 4 |
|--------------|----------------|----------------|
| int8 | 1.26s | 0.60s |
| float32 | 2.59s | 0.95s |

With `CT2_BACKEND=openblas` and `float32`, also set `IntraThreads: 1`: common
OpenBLAS packages run only one multi-threaded operation at a time, so workers with
more threads wait for each other.

### Raw PCM Audio

```go
// Transcribe raw PCM samples (16kHz, mono, float32)
samples := []float32{...} // Your audio data
result, err := model.TranscribePCM(samples, whisper.WithLanguage("en"))
```

## Benchmarking

A dedicated benchmark tool is included for performance testing and comparing configurations.

### Build the Benchmark Tool

```bash
make build-benchmark
# Binary: bin/whisper-benchmark
```

### Basic Usage

```bash
# Benchmark with 3 iterations (default)
./bin/whisper-benchmark --model ./whisper-base-ct2 audio.wav

# Multiple iterations for better statistics
./bin/whisper-benchmark --model ./whisper-base-ct2 --iterations 10 audio.wav

# Benchmark multiple files
./bin/whisper-benchmark --model ./whisper-base-ct2 audio1.wav audio2.wav audio3.mp3
```

### Export Results

```bash
# Save results to JSON and CSV
./bin/whisper-benchmark \
  --model ./whisper-base-ct2 \
  --iterations 5 \
  --output-json results.json \
  --output-csv results.csv \
  audio.wav
```

### Reported Metrics

The benchmark tool provides comprehensive statistics:

- **Transcription time**: min, max, mean, median, standard deviation
- **Real-Time Factor (RTF)**: Automatic calculation (audio_duration / transcription_time)
  - Higher RTF = faster (e.g., 3.5x means processing 3.5 seconds of audio per second)
- **Language detection** results
- **Segment and text** statistics

### Example Output

```
Benchmarking: audio.wav
================================================================================

Audio: audio.wav
  Duration:           4.82s
  Iterations:         3

Transcription Time:
  Min:                1.234s
  Max:                1.298s
  Mean:               1.267s
  Median:             1.271s
  Std Dev:            0.027s

Real-Time Factor:
  Min RTF:            3.71x (slowest)
  Max RTF:            3.91x (fastest)
  Mean RTF:           3.81x
  Median RTF:         3.79x

Transcription Info:
  Language:           en
  Segments:           2
  Text length:        142 chars
================================================================================
```

### Comparison Benchmarks

```bash
# Compare different quantization levels
./bin/whisper-benchmark --model ./whisper-base-ct2 --compute-type int8 --output-json int8.json audio.wav
./bin/whisper-benchmark --model ./whisper-base-ct2 --output-json default.json audio.wav

# Compare beam sizes
for beam in 1 5 10; do
  ./bin/whisper-benchmark --model ./whisper-base-ct2 --beam-size $beam --output-json beam-$beam.json audio.wav
done
```

See [cmd/benchmark/README.md](cmd/benchmark/README.md) for complete documentation.

### Comparing with faster-whisper

Automated scripts are provided to benchmark go-whisper-ct2 against faster-whisper:

```bash
# Install faster-whisper
pip install faster-whisper

# Run both benchmarks and compare the results
./scripts/run-comparison.sh --model ./whisper-base-ct2 --threads 8 --cpu-threads 8 audio.wav
```

This will run both implementations with identical settings and display a detailed comparison.
See [scripts/README.md](scripts/README.md) and [BENCHMARKING.md](BENCHMARKING.md) for detailed comparison guides.

## Compute Types & Performance

### Understanding Compute Types

| Type | Size | Speed | Accuracy | Best For |
|------|------|-------|----------|----------|
| `int8` | Smallest | Fastest | Slightly lower | CPU inference, real-time |
| `float32` | Largest | Baseline | Full | Reference quality |

`float16` is a storage format here: models saved that way run as `float32` or `int8`
on the CPU. Asking for `float16` explicitly fails on CPUs without support for it.

### CPU Users

When loading a float16 model without choosing a compute type, you'll see:
```
[warning] The compute type inferred from the saved model is float16, but the target device
or backend do not support efficient float16 computation. The model weights have been
automatically converted to use the float32 compute type instead.
```

**This is normal and harmless.** The transcription works correctly. To avoid the warning:

1. Use `-compute-type int8` (recommended, about twice as fast)
2. Use `-compute-type float32`

### Recommended Setup by Use Case

| Use Case | Model | Compute Type |
|----------|-------|--------------|
| Low latency | whisper-tiny or base | int8 |
| General transcription | whisper-small | int8 |
| High accuracy | whisper-medium or large-v3 | int8 or float32 |

### Performance Benchmarks

With the default oneDNN backend, speed is about the same as faster-whisper: both spend
most of their time in the same CTranslate2 and oneDNN code. Transcribing 18.4s of
English on an AMD Ryzen 7 5800X3D (8 cores) with 8 threads:

| Model | Compute type | go-whisper-ct2 | faster-whisper |
|-------|--------------|----------------|----------------|
| tiny.en | int8 | 0.20s | 0.25s |
| tiny.en | float32 | 0.31s | 0.36s |
| small | int8 | 1.11s | 1.19s |
| small | float32 | 2.29s | 2.35s |
| large-v3 | int8 | 5.98s | 6.00s |
| large-v3 | float32 | 12.1s | 11.8s |

Medians of 2 to 7 runs. Times include reading the audio file, but not loading the
model. Measure your own system with:

```bash
./bin/whisper-benchmark --model ./whisper-small-ct2 --compute-type int8 harvard.wav
./scripts/run-comparison.sh --model ./whisper-small-ct2 --threads 8 --cpu-threads 8 harvard.wav
```

**Threads:** use one per physical core, with `OMP_NUM_THREADS`, `-threads` or
`IntraThreads`. Without any of them CTranslate2 picks a lower number, which was about
25% slower on this CPU; using all 16 hardware threads was 15% slower or worse.

See [PERFORMANCE.md](PERFORMANCE.md) for detailed analysis and optimization guide.

**Quality features (enabled by default, as in faster-whisper):**
1. **No-speech filtering** - Drops 30-second windows without speech
2. **Context conditioning** - Uses previous text as context for the next window
3. **Compression ratio check** - Detects repetitive text
4. **Log probability threshold** - Detects low-confidence text
5. **Temperature fallback** - Retries windows that fail either check

**Fine-Tuning Performance:**

```go
// Faster, slightly less accurate
result, err := model.TranscribeFile("audio.wav",
    whisper.WithBeamSize(1),                         // Greedy decoding
    whisper.WithTemperatureFallback([]float32{0}),   // No retries
    whisper.WithVADFilter(true),                     // Skip silence
)

// Slower, sometimes more accurate
result, err := model.TranscribeFile("audio.wav",
    whisper.WithBeamSize(10),                        // Wider beam search
)
```

## Troubleshooting

### Library not found

```
error while loading shared libraries: libwhisper_ct2.so: cannot open shared object file
```

**Solutions:**

```bash
# Option 1: Set library path temporarily
export LD_LIBRARY_PATH=/path/to/go-whisper-ct2/csrc/build:$LD_LIBRARY_PATH

# Option 2: Install system-wide
sudo make install-cpp
sudo ldconfig

# Option 3: Add to your shell profile (~/.bashrc or ~/.zshrc)
echo 'export LD_LIBRARY_PATH=/path/to/go-whisper-ct2/csrc/build:$LD_LIBRARY_PATH' >> ~/.bashrc
```

### CTranslate2 not found during build

```
Could not find a package configuration file provided by "ctranslate2"
```

**Solutions:**

```bash
# Build the pinned local dependency
make deps-ct2

# Then rebuild the project
make clean && make

# "CMakeCache.txt directory is different" after moving the project folder has the
# same fix. If needed, confirm the pinned config path exists
ls .deps/ctranslate2-current/lib/cmake/ctranslate2/ctranslate2Config.cmake
```

### Model loading errors

```
whisper: failed to load model: ...
```

**Check:**
1. Model directory contains `model.bin`, `config.json`, `tokenizer.json` and
   `vocabulary.json` or `vocabulary.txt`
2. Path is correct (use absolute path if unsure)
3. Model was converted for CTranslate2 (not raw PyTorch)

### Audio loading errors

```
whisper: failed to load audio: ...
```

**Supported formats:** WAV, MP3, FLAC, OGG, AIFF, AU

**Check:**
1. File exists and is readable
2. Audio is not corrupted
3. libsndfile is installed: `pkg-config --libs sndfile`

### Slow transcription

1. Use `-compute-type int8`: about 40-50% less time than `float32`
2. Set `OMP_NUM_THREADS` to the number of physical cores
3. Use a smaller model (tiny or base for real-time)
4. Reduce the beam size: `-beam-size 1`

**Performance troubleshooting:**
```bash
# Check current performance
time OMP_NUM_THREADS=8 ./bin/whisper-ct2 -model ./model audio.wav

# Compare with different thread counts
for threads in 4 8 12 16; do
  echo "Testing OMP_NUM_THREADS=$threads"
  OMP_NUM_THREADS=$threads time ./bin/whisper-ct2 -model ./model audio.wav
done
```

See [PERFORMANCE.md](PERFORMANCE.md) for detailed optimization guide.

## Project Structure

```
go-whisper-ct2/
├── csrc/                       # C++ implementation
│   ├── include/
│   │   └── whisper_ct2.h      # Public C API
│   ├── src/
│   │   ├── whisper_ct2.cpp    # Main implementation
│   │   ├── tokenizer.*        # Byte-level BPE tokenizer
│   │   ├── vad_silero.*       # Silero voice activity detection
│   │   ├── audio_processor.*  # Audio loading & preprocessing
│   │   ├── resampler.*        # Sample rate conversion
│   │   ├── mel_filters.*      # Mel spectrogram filterbank
│   │   └── stft.*             # Short-time Fourier transform
│   ├── assets/                # Silero VAD model
│   ├── third_party/
│   │   └── pocketfft/         # FFT library (header-only)
│   └── CMakeLists.txt
├── pkg/whisper/                # Go package
│   ├── whisper.go             # Main API & cgo bindings
│   ├── model.go               # Model loading
│   ├── transcribe.go          # Transcription functions
│   ├── options.go             # Functional options
│   ├── result.go              # Result types & formatting
│   └── errors.go              # Error handling
├── cmd/whisper-ct2/           # CLI application
├── cmd/benchmark/             # Benchmark tool
├── scripts/                   # Comparison with faster-whisper, release packaging
├── Makefile                   # Build orchestration
├── go.mod
├── README.md
├── CHANGELOG.md
├── DESIGN.md                  # Technical design document
├── PERFORMANCE.md             # Measured results and tuning
└── LICENSE
```

## How It Works

1. **Audio Loading**: libsndfile loads audio files; a windowed-sinc filter resamples to 16kHz
2. **Preprocessing**: STFT computed with PocketFFT, converted to log mel spectrogram
3. **Inference**: CTranslate2 runs the Whisper encoder-decoder model
4. **Decoding**: Beam search generates text tokens with timestamps
5. **Output**: Tokens cleaned (BPE artifacts removed) and formatted

The mel spectrogram computation is designed to closely follow OpenAI Whisper and faster-whisper preprocessing.

## Comparison with faster-whisper

| Feature | faster-whisper | go-whisper-ct2 |
|---------|---------------|----------------|
| Language | Python | Go + C++ |
| Runtime dependency | Python + packages | No Python runtime (native C/C++ libs required) |
| Model format | CTranslate2 | CTranslate2 (same) |
| Transcription output | Reference | Identical in our tests (English, German, Japanese, Chinese) |
| CPU performance | Baseline | About the same on x86-64 |
| Silent chunk filtering | ✓ | ✓ |
| Context conditioning | ✓ | ✓ |
| Compression ratio checks | ✓ | ✓ |
| Log probability thresholds | ✓ | ✓ |
| Temperature fallback | ✓ | ✓ |
| INT8 quantization | ✓ | ✓ |
| Word-level timestamps | ✓ | ✓ |
| VAD preprocessing | ✓ (Silero) | ✓ (Silero, or energy-based) |
| Segments while transcribing | ✓ (generator) | Returned at the end |
| Batched decoding, GPU | ✓ | Not supported |

The outputs were compared at `float32` with whisper-small and large-v3 on clips of up to
73 seconds. `int8` output can differ slightly between builds.

## Contributing

Contributions are welcome! Please feel free to submit issues and pull requests.

## License

MIT License - see [LICENSE](LICENSE) file.

## Acknowledgments

- [CTranslate2](https://github.com/OpenNMT/CTranslate2) - Fast inference engine
- [oneDNN](https://github.com/uxlfoundation/oneDNN) - CPU math library
- [Silero VAD](https://github.com/snakers4/silero-vad) - Voice activity detection model (MIT)
- [ONNX Runtime](https://github.com/microsoft/onnxruntime) - Runs the Silero model
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) - Reference implementation
- [OpenAI Whisper](https://github.com/openai/whisper) - Original model
- [PocketFFT](https://github.com/mreineck/pocketfft) - FFT implementation
- [libsndfile](https://libsndfile.github.io/libsndfile/) - Audio file I/O
