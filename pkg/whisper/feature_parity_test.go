package whisper

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"testing"
)

type pythonMelMeta struct {
	Rows int `json:"rows"`
	Cols int `json:"cols"`
}

func testPythonPath() string {
	if v := os.Getenv("WHISPER_TEST_PYTHON"); v != "" {
		return v
	}
	return filepath.Clean(filepath.Join("..", "..", ".venv-bench", "bin", "python"))
}

func requirePythonBench(t *testing.T) string {
	t.Helper()

	pythonPath := testPythonPath()
	if _, err := os.Stat(pythonPath); err != nil {
		t.Skipf("python benchmark environment unavailable (%s): %v", pythonPath, err)
	}

	cmd := exec.Command(pythonPath, "-c", "import faster_whisper")
	if err := cmd.Run(); err != nil {
		t.Skipf("faster-whisper unavailable in %s: %v", pythonPath, err)
	}

	return pythonPath
}

func loadGoMelFromFile(t *testing.T, audioPath string, nMels int) (rows, cols int, values []float32) {
	t.Helper()

	rows, cols, values, err := computeMelFile(audioPath, nMels)
	if err != nil {
		t.Fatalf("computeMelFile failed: %v", err)
	}
	return rows, cols, values
}

func loadPythonMelFromFile(t *testing.T, pythonPath, audioPath string, nMels int) (rows, cols int, values []float32) {
	t.Helper()

	rawPath := filepath.Join(t.TempDir(), "python-mel.bin")
	pyCode := `
import json
import sys
import numpy as np
from faster_whisper.audio import decode_audio
from faster_whisper.feature_extractor import FeatureExtractor

audio_path, raw_path, n_mels = sys.argv[1], sys.argv[2], int(sys.argv[3])
audio = decode_audio(audio_path, sampling_rate=16000)
features = FeatureExtractor(feature_size=n_mels)(audio)
features = np.asarray(features, dtype=np.float32)
features.tofile(raw_path)
print(json.dumps({"rows": int(features.shape[0]), "cols": int(features.shape[1])}))
`

	cmd := exec.Command(pythonPath, "-c", pyCode, audioPath, rawPath, strconv.Itoa(nMels))
	var stdout bytes.Buffer
	var stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		t.Fatalf("python mel extraction failed: %v\nstderr:\n%s", err, stderr.String())
	}

	var meta pythonMelMeta
	if err := json.Unmarshal(bytes.TrimSpace(stdout.Bytes()), &meta); err != nil {
		t.Fatalf("failed to parse python mel metadata: %v\nstdout:\n%s", err, stdout.String())
	}

	raw, err := os.ReadFile(rawPath)
	if err != nil {
		t.Fatalf("failed to read python mel data: %v", err)
	}

	expectedBytes := meta.Rows * meta.Cols * 4
	if len(raw) != expectedBytes {
		t.Fatalf("unexpected python mel size: got %d bytes, want %d", len(raw), expectedBytes)
	}

	values = make([]float32, meta.Rows*meta.Cols)
	for i := range values {
		bits := binary.LittleEndian.Uint32(raw[i*4 : (i+1)*4])
		values[i] = math.Float32frombits(bits)
	}

	return meta.Rows, meta.Cols, values
}

func TestFeatureExtractionMatchesFasterWhisperGeneratedSignal(t *testing.T) {
	pythonPath := requirePythonBench(t)
	signalPath := filepath.Join(t.TempDir(), "signal.wav")
	if err := writeSignalWAV(signalPath, 16000, 16000*2); err != nil {
		t.Fatalf("failed to write signal wav: %v", err)
	}

	const nMels = 80
	goRows, goCols, goValues := loadGoMelFromFile(t, signalPath, nMels)
	pyRows, pyCols, pyValues := loadPythonMelFromFile(t, pythonPath, signalPath, nMels)

	if goRows != pyRows || goCols != pyCols {
		t.Fatalf("mel shape mismatch: go=%dx%d python=%dx%d", goRows, goCols, pyRows, pyCols)
	}
	if len(goValues) != len(pyValues) {
		t.Fatalf("flattened mel length mismatch: go=%d python=%d", len(goValues), len(pyValues))
	}

	var maxAbsDiff float64
	var sumAbsDiff float64
	for i := range goValues {
		diff := math.Abs(float64(goValues[i] - pyValues[i]))
		sumAbsDiff += diff
		if diff > maxAbsDiff {
			maxAbsDiff = diff
		}
	}
	meanAbsDiff := sumAbsDiff / float64(len(goValues))

	const maxAbsTolerance = 5e-5
	const meanAbsTolerance = 1e-6
	if maxAbsDiff > maxAbsTolerance || meanAbsDiff > meanAbsTolerance {
		t.Fatalf(
			"mel parity mismatch: max_abs=%.8f mean_abs=%.8f shape=%dx%d tolerances=(%.8f, %.8f)",
			maxAbsDiff,
			meanAbsDiff,
			goRows,
			goCols,
			maxAbsTolerance,
			meanAbsTolerance,
		)
	}

	t.Logf(
		"mel parity ok: max_abs=%.8f mean_abs=%.8f shape=%dx%d",
		maxAbsDiff,
		meanAbsDiff,
		goRows,
		goCols,
	)
}

func TestFeatureExtractionHarvardStaysWithinDecodeTolerance(t *testing.T) {
	_, audioPath := requireTestAssets(t)
	pythonPath := requirePythonBench(t)

	const nMels = 80
	goRows, goCols, goValues := loadGoMelFromFile(t, audioPath, nMels)
	pyRows, pyCols, pyValues := loadPythonMelFromFile(t, pythonPath, audioPath, nMels)

	if goRows != pyRows || goCols != pyCols {
		t.Fatalf("harvard mel shape mismatch: go=%dx%d python=%dx%d", goRows, goCols, pyRows, pyCols)
	}

	var maxAbsDiff float64
	var sumAbsDiff float64
	for i := range goValues {
		diff := math.Abs(float64(goValues[i] - pyValues[i]))
		sumAbsDiff += diff
		if diff > maxAbsDiff {
			maxAbsDiff = diff
		}
	}
	meanAbsDiff := sumAbsDiff / float64(len(goValues))

	// This fixture exercises file decode + stereo downmix + resample parity, not just mel math.
	const maxAbsTolerance = 0.03
	const meanAbsTolerance = 0.0003
	if maxAbsDiff > maxAbsTolerance || meanAbsDiff > meanAbsTolerance {
		t.Fatalf(
			"harvard decode tolerance mismatch: max_abs=%.8f mean_abs=%.8f shape=%dx%d tolerances=(%.8f, %.8f)",
			maxAbsDiff,
			meanAbsDiff,
			goRows,
			goCols,
			maxAbsTolerance,
			meanAbsTolerance,
		)
	}

	t.Logf(
		"harvard decode tolerance ok: max_abs=%.8f mean_abs=%.8f shape=%dx%d",
		maxAbsDiff,
		meanAbsDiff,
		goRows,
		goCols,
	)
}

// Files at other sample rates must give nearly the same features as faster-whisper.
func TestResamplingMatchesFasterWhisper(t *testing.T) {
	_, audioPath := requireTestAssets(t)
	pythonPath := requirePythonBench(t)
	for _, rate := range []string{"8000", "22050", "48000", "96000"} {
		path := filepath.Join(t.TempDir(), rate+".wav")
		if out, err := exec.Command("ffmpeg", "-y", "-loglevel", "error", "-i", audioPath,
			"-ar", rate, path).CombinedOutput(); err != nil {
			t.Skipf("ffmpeg could not resample: %v\n%s", err, out)
		}
		_, goCols, goValues := loadGoMelFromFile(t, path, 80)
		_, pyCols, pyValues := loadPythonMelFromFile(t, pythonPath, path, 80)
		if goCols != pyCols {
			t.Errorf("%s Hz: %d frames, want %d", rate, goCols, pyCols)
			continue
		}
		var worst, sum float64
		for i := range goValues {
			diff := math.Abs(float64(goValues[i] - pyValues[i]))
			worst = math.Max(worst, diff)
			sum += diff
		}
		if mean := sum / float64(len(goValues)); !(worst <= 0.03 && mean <= 0.0003) { // also catches NaN
			t.Errorf("%s Hz: max difference %.4f, mean %.6f", rate, worst, mean)
		}
	}
}

func TestFeatureExtractionMatchesFasterWhisperSilence(t *testing.T) {
	pythonPath := requirePythonBench(t)

	// Use a generated silence WAV to isolate feature extraction without decode variance.
	silencePath := filepath.Join(t.TempDir(), "silence.wav")
	if err := writeSilentWAV(silencePath, 16000, 16000); err != nil {
		t.Fatalf("failed to write silence wav: %v", err)
	}

	const nMels = 80
	goRows, goCols, goValues := loadGoMelFromFile(t, silencePath, nMels)
	pyRows, pyCols, pyValues := loadPythonMelFromFile(t, pythonPath, silencePath, nMels)

	if goRows != pyRows || goCols != pyCols {
		t.Fatalf("silence mel shape mismatch: go=%dx%d python=%dx%d", goRows, goCols, pyRows, pyCols)
	}

	var maxAbsDiff float64
	for i := range goValues {
		diff := math.Abs(float64(goValues[i] - pyValues[i]))
		if diff > maxAbsDiff {
			maxAbsDiff = diff
		}
	}

	const maxAbsTolerance = 1e-6
	if maxAbsDiff > maxAbsTolerance {
		t.Fatalf("silence mel parity mismatch: max_abs=%.8f tolerance=%.8f", maxAbsDiff, maxAbsTolerance)
	}
}

func writeSilentWAV(path string, sampleRate, samples int) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()

	dataBytes := samples * 2
	riffSize := 36 + dataBytes
	byteRate := sampleRate * 2

	header := []any{
		[]byte("RIFF"),
		uint32(riffSize),
		[]byte("WAVE"),
		[]byte("fmt "),
		uint32(16),
		uint16(1), // PCM
		uint16(1), // mono
		uint32(sampleRate),
		uint32(byteRate),
		uint16(2),  // block align
		uint16(16), // bits per sample
		[]byte("data"),
		uint32(dataBytes),
	}

	for _, part := range header {
		if err := binary.Write(f, binary.LittleEndian, part); err != nil {
			return err
		}
	}

	silence := make([]int16, samples)
	return binary.Write(f, binary.LittleEndian, silence)
}

func writeSignalWAV(path string, sampleRate, samples int) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()

	dataBytes := samples * 2
	riffSize := 36 + dataBytes
	byteRate := sampleRate * 2

	header := []any{
		[]byte("RIFF"),
		uint32(riffSize),
		[]byte("WAVE"),
		[]byte("fmt "),
		uint32(16),
		uint16(1),
		uint16(1),
		uint32(sampleRate),
		uint32(byteRate),
		uint16(2),
		uint16(16),
		[]byte("data"),
		uint32(dataBytes),
	}

	for _, part := range header {
		if err := binary.Write(f, binary.LittleEndian, part); err != nil {
			return err
		}
	}

	signal := make([]int16, samples)
	for i := range signal {
		t := float64(i) / float64(sampleRate)
		value := 0.35*math.Sin(2*math.Pi*220*t) +
			0.2*math.Sin(2*math.Pi*440*t+0.3) +
			0.1*math.Sin(2*math.Pi*880*t*t)
		if value > 0.999 {
			value = 0.999
		} else if value < -0.999 {
			value = -0.999
		}
		signal[i] = int16(value * 32767.0)
	}

	return binary.Write(f, binary.LittleEndian, signal)
}
