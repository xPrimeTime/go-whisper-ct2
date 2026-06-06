package whisper

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func sileroModelPath(t *testing.T) string {
	t.Helper()
	p := filepath.Clean(filepath.Join("..", "..", "csrc", "assets", "silero_vad_v6.onnx"))
	if _, err := os.Stat(p); err != nil {
		t.Skipf("silero model unavailable (%s): %v", p, err)
	}
	return p
}

// TestSileroVADTranscribesSpeech checks the Silero VAD path produces correct
// transcription with VAD-restored timestamps on real speech.
func TestSileroVADTranscribesSpeech(t *testing.T) {
	model := getTestModel(t)
	_, audioPath := requireTestAssets(t)
	vadModel := sileroModelPath(t)

	res, err := model.TranscribeFile(audioPath,
		WithLanguage("en"), WithBeamSize(5),
		WithVADFilter(true), WithVADMode(VADModeSilero), WithVADModel(vadModel))
	if err != nil {
		t.Fatalf("transcription with Silero VAD failed: %v", err)
	}
	if !strings.Contains(strings.ToLower(res.Text), "stale smell") {
		t.Fatalf("expected known phrase with Silero VAD, got: %q", res.Text)
	}
	if len(res.Segments) < 4 {
		t.Fatalf("expected several segments with Silero VAD, got %d", len(res.Segments))
	}
	// Silero pads speech by 400ms, so the first segment should start a bit after 0.
	first := res.Segments[0]
	if first.Start.Seconds() < 0.3 || first.Start.Seconds() > 2.0 {
		t.Fatalf("unexpected first-segment start with Silero VAD: %.2fs", first.Start.Seconds())
	}
}

// TestSileroVADSkipsSilence verifies silence yields no segments under Silero VAD.
func TestSileroVADSkipsSilence(t *testing.T) {
	model := getTestModel(t)
	vadModel := sileroModelPath(t)

	silence := make([]float32, 8*16000)
	res, err := model.TranscribePCM(silence,
		WithLanguage("en"), WithNoSpeechThreshold(0.0),
		WithVADFilter(true), WithVADMode(VADModeSilero), WithVADModel(vadModel))
	if err != nil {
		t.Fatalf("transcribing silence with Silero VAD failed: %v", err)
	}
	if len(res.Segments) != 0 {
		t.Fatalf("expected no segments for silence with Silero VAD, got %d", len(res.Segments))
	}
}

// TestSileroVADChunkParity compares the Silero VAD segmentation against
// faster-whisper's vad_filter output (text exact, timings within tolerance).
func TestSileroVADChunkParity(t *testing.T) {
	pythonPath := requirePythonBench(t)
	model := getTestModel(t)
	modelPath, audioPath := requireTestAssets(t)
	vadModel := sileroModelPath(t)

	res, err := model.TranscribeFile(audioPath,
		WithLanguage("en"), WithBeamSize(5),
		WithVADFilter(true), WithVADModel(vadModel))
	if err != nil {
		t.Fatalf("transcription failed: %v", err)
	}
	fw := runFasterWhisperSegments(t, pythonPath, modelPath, audioPath, true, false)

	if len(res.Segments) != len(fw) {
		t.Fatalf("VAD segment count mismatch: go=%d fw=%d", len(res.Segments), len(fw))
	}
	for i := range fw {
		if strings.TrimSpace(res.Segments[i].Text) != fw[i].Text {
			t.Fatalf("VAD segment %d text mismatch:\n go: %q\n fw: %q",
				i, res.Segments[i].Text, fw[i].Text)
		}
		if absf(res.Segments[i].Start.Seconds()-fw[i].Start) > 0.3 {
			t.Fatalf("VAD segment %d start mismatch: go=%.2f fw=%.2f",
				i, res.Segments[i].Start.Seconds(), fw[i].Start)
		}
	}
}
