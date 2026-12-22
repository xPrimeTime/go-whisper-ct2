#!/bin/bash
#
# Run full comparison between go-whisper-ct2 and faster-whisper
#
# Usage:
#   ./run-comparison.sh --model ./whisper-base-ct2 audio.wav
#

set -e

cleanup() {
    if [ -n "${CT2_LINK_DIR:-}" ] && [ -d "${CT2_LINK_DIR:-}" ]; then
        rm -rf "${CT2_LINK_DIR}"
    fi
}
trap cleanup EXIT

# Default values
MODEL=""
ITERATIONS=5
AUDIO_FILES=()
VERBOSE=""
PYTHON_BIN="${PYTHON_BIN:-python3}"
LANGUAGE="auto"
BEAM_SIZE=5
COMPUTE_TYPE="default"
GO_THREADS=0
PYTHON_CPU_THREADS=0
PYTHON_NUM_WORKERS=1
PYTHON_DEVICE="cpu"
USE_PYTHON_CT2=0

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --model)
            MODEL="$2"
            shift 2
            ;;
        --iterations)
            ITERATIONS="$2"
            shift 2
            ;;
        --verbose)
            VERBOSE="--verbose"
            shift
            ;;
        --language)
            LANGUAGE="$2"
            shift 2
            ;;
        --beam-size)
            BEAM_SIZE="$2"
            shift 2
            ;;
        --compute-type)
            COMPUTE_TYPE="$2"
            shift 2
            ;;
        --threads)
            GO_THREADS="$2"
            shift 2
            ;;
        --cpu-threads)
            PYTHON_CPU_THREADS="$2"
            shift 2
            ;;
        --num-workers)
            PYTHON_NUM_WORKERS="$2"
            shift 2
            ;;
        --device)
            PYTHON_DEVICE="$2"
            shift 2
            ;;
        --python-ct2)
            USE_PYTHON_CT2=1
            shift
            ;;
        --python)
            PYTHON_BIN="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 --model <model-path> [options] <audio-files...>"
            echo ""
            echo "Options:"
            echo "  --model PATH        Path to CTranslate2 model (required)"
            echo "  --iterations N      Number of iterations (default: 5)"
            echo "  --verbose           Show detailed output"
            echo "  --language LANG     Language code or auto (default: auto)"
            echo "  --beam-size N       Beam search width (default: 5)"
            echo "  --compute-type TYPE Compute type for both runs (default: default)"
            echo "  --threads N         Go intra-op threads (default: 0 = auto)"
            echo "  --cpu-threads N     Python CPU threads (default: 0 = auto)"
            echo "  --num-workers N     Python workers (default: 1)"
            echo "  --device TYPE       Python device (default: cpu)"
            echo "  --python PATH       Python interpreter to use (default: python3)"
            echo "  --python-ct2        Run Go with the CTranslate2 library from the Python package,"
            echo "                      to compare everything except the CTranslate2 build"
            echo "  -h, --help          Show this help"
            echo ""
            echo "Example:"
            echo "  $0 --model ./whisper-base-ct2 --iterations 10 audio.wav"
            exit 0
            ;;
        *)
            AUDIO_FILES+=("$1")
            shift
            ;;
    esac
done

# Validate arguments
if [ -z "$MODEL" ]; then
    echo "Error: --model is required"
    echo "Run with --help for usage information"
    exit 1
fi

if [ ${#AUDIO_FILES[@]} -eq 0 ]; then
    echo "Error: at least one audio file is required"
    echo "Run with --help for usage information"
    exit 1
fi

# Check if model exists
if [ ! -d "$MODEL" ]; then
    echo "Error: Model directory not found: $MODEL"
    exit 1
fi

# Check if audio files exist
for file in "${AUDIO_FILES[@]}"; do
    if [ ! -f "$file" ]; then
        echo "Error: Audio file not found: $file"
        exit 1
    fi
done

# Check if Go benchmark exists
if [ ! -f "./bin/whisper-benchmark" ]; then
    echo "Error: Go benchmark not built"
    echo "Run: make build-benchmark"
    exit 1
fi

# Check if Python is available
if ! command -v "$PYTHON_BIN" &> /dev/null; then
    echo "Error: Python interpreter not found: $PYTHON_BIN"
    exit 1
fi

# Check if faster-whisper is installed
if ! "$PYTHON_BIN" -c "import faster_whisper" 2>/dev/null; then
    echo "Error: faster-whisper not installed"
    echo "Install with: pip install faster-whisper"
    exit 1
fi

# By default Go runs with the CTranslate2 it was built with, which is what users get.
# --python-ct2 swaps in the library from the Python package instead.
CT2_LIB_DIR=""
if [ "$USE_PYTHON_CT2" = 1 ]; then
CT2_LIB_DIR="$("$PYTHON_BIN" - <<'PY'
import pathlib
import sys

try:
    import ctranslate2
except Exception:
    sys.exit(0)

base = pathlib.Path(ctranslate2.__file__).resolve().parent.parent / "ctranslate2.libs"
if not base.is_dir():
    sys.exit(0)

matches = sorted(base.glob("libctranslate2*.so*"))
if matches:
    print(str(base))
PY
)"
if [ -z "$CT2_LIB_DIR" ]; then
    echo "Error: --python-ct2: no CTranslate2 library found in the Python package"
    exit 1
fi
fi

GO_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
CT2_LINK_DIR=""
GO_CT2_RUNTIME_SOURCE="default"
if [ -n "$CT2_LIB_DIR" ]; then
    CT2_LIB_FILE=$(find "$CT2_LIB_DIR" -maxdepth 1 -name "libctranslate2*.so*" | head -n 1)
    if [ -n "$CT2_LIB_FILE" ]; then
        CT2_LINK_DIR=$(mktemp -d /tmp/go-whisper-ct2-ct2.XXXXXX)
        ln -sf "$CT2_LIB_FILE" "$CT2_LINK_DIR/libctranslate2.so.4"
        GO_LD_LIBRARY_PATH="$CT2_LINK_DIR:$CT2_LIB_DIR:${GO_LD_LIBRARY_PATH}"
        GO_CT2_RUNTIME_SOURCE="python-wheel"
    fi
fi

# Get script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

echo "========================================"
echo "Go vs Python Benchmark Comparison"
echo "========================================"
echo ""
echo "Model:      $MODEL"
echo "Iterations: $ITERATIONS"
echo "Files:      ${AUDIO_FILES[@]}"
echo "Python:     $PYTHON_BIN"
echo "Language:   $LANGUAGE"
echo "Beam size:  $BEAM_SIZE"
echo "Compute:    $COMPUTE_TYPE"
echo "Go threads: $GO_THREADS"
echo "Py threads: $PYTHON_CPU_THREADS"
echo "Py workers: $PYTHON_NUM_WORKERS"
echo "Py device:  $PYTHON_DEVICE"
if [ -n "$CT2_LINK_DIR" ]; then
    echo "Go CT2:     from the Python package"
else
    echo "Go CT2:     project build"
fi
echo ""

# 1. Run Go benchmark
echo "========================================"
echo "Running go-whisper-ct2 benchmark..."
echo "========================================"
echo ""

WHISPER_CT2_RUNTIME_SOURCE="$GO_CT2_RUNTIME_SOURCE" \
LD_LIBRARY_PATH="$GO_LD_LIBRARY_PATH" ./bin/whisper-benchmark \
    --model "$MODEL" \
    --iterations "$ITERATIONS" \
    --language "$LANGUAGE" \
    --beam-size "$BEAM_SIZE" \
    --compute-type "$COMPUTE_TYPE" \
    --threads "$GO_THREADS" \
    --output-json go-benchmark.json \
    $VERBOSE \
    "${AUDIO_FILES[@]}"

echo ""
echo "✅ Go benchmark complete!"
echo ""

# 2. Run Python benchmark
echo "========================================"
echo "Running faster-whisper benchmark..."
echo "========================================"
echo ""

"$PYTHON_BIN" "$SCRIPT_DIR/benchmark-python.py" \
    --model "$MODEL" \
    --iterations "$ITERATIONS" \
    --language "$LANGUAGE" \
    --beam-size "$BEAM_SIZE" \
    --compute-type "$COMPUTE_TYPE" \
    --cpu-threads "$PYTHON_CPU_THREADS" \
    --num-workers "$PYTHON_NUM_WORKERS" \
    --device "$PYTHON_DEVICE" \
    --output-json python-benchmark.json \
    $VERBOSE \
    "${AUDIO_FILES[@]}"

echo ""
echo "✅ Python benchmark complete!"
echo ""

# 3. Compare results
echo "========================================"
echo "Comparing Results..."
echo "========================================"
echo ""

"$PYTHON_BIN" "$SCRIPT_DIR/compare.py" go-benchmark.json python-benchmark.json

echo ""
echo "========================================"
echo "Benchmark files saved:"
echo "========================================"
echo "  - go-benchmark.json"
echo "  - python-benchmark.json"
echo ""
