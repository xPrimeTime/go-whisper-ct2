# Benchmarking

How to compare go-whisper-ct2 with faster-whisper on your own machine. Our results are in
[PERFORMANCE.md](PERFORMANCE.md).

## Setup

```bash
make build-benchmark

python3 -m venv venv
source venv/bin/activate
pip install faster-whisper

# Both use the same model files
git lfs install
git clone https://huggingface.co/Systran/faster-whisper-small whisper-small-ct2
```

## Compare

```bash
./scripts/run-comparison.sh --model ./whisper-small-ct2 \
    --compute-type int8 --threads 8 --cpu-threads 8 --language en audio.wav
```

This runs both programs one after the other, prints a comparison, and saves
`go-benchmark.json` and `python-benchmark.json`. Use the number of physical cores for both
thread options: the automatic values are not the best ones.

To find out whether a difference comes from the CTranslate2 build, add `--python-ct2`,
which runs Go with the library from the Python package.

See [scripts/README.md](scripts/README.md) for all options, and
[cmd/benchmark/README.md](cmd/benchmark/README.md) to benchmark Go alone.

## Fair measurements

- Same model, compute type, beam size, language and thread count on both sides.
- One program at a time, on an otherwise idle machine.
- At least 5 iterations. Compare medians.
- Use audio like yours. Short clips are padded to 30 seconds, so they look slower per second.
- Both tools include decoding the audio file but not loading the model.

## Reading the result

The real-time factor (RTF) is audio duration divided by transcription time: at 8x, one
minute of audio takes 7.5 seconds. Higher is faster.

If Go is much slower, check the thread count, then the math library:

```bash
CT2_VERBOSE=1 ./bin/whisper-ct2 -model ./whisper-small-ct2 audio.wav 2>&1 | grep backend
```

On x86-64 it should say `DNNL`, the name CTranslate2 uses for oneDNN.
