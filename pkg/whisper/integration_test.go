package whisper

import (
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

var (
	testModelOnce sync.Once
	testModel     *Model
	testModelErr  error
)

func testModelPath() string {
	if v := os.Getenv("WHISPER_TEST_MODEL"); v != "" {
		return v
	}
	return filepath.Clean(filepath.Join("..", "..", "models", "whisper-small-ct2"))
}

func testAudioPath() string {
	if v := os.Getenv("WHISPER_TEST_AUDIO"); v != "" {
		return v
	}
	return filepath.Clean(filepath.Join("..", "..", "harvard.wav"))
}

func requireTestAssets(t *testing.T) (string, string) {
	t.Helper()

	modelPath := testModelPath()
	audioPath := testAudioPath()

	if _, err := os.Stat(modelPath); err != nil {
		t.Skipf("model path unavailable (%s): %v", modelPath, err)
	}
	if _, err := os.Stat(audioPath); err != nil {
		t.Skipf("audio path unavailable (%s): %v", audioPath, err)
	}

	return modelPath, audioPath
}

func getTestModel(t *testing.T) *Model {
	t.Helper()
	modelPath, _ := requireTestAssets(t)

	testModelOnce.Do(func() {
		cfg := DefaultModelConfig()
		cfg.Device = "cpu"
		cfg.ComputeType = "default"
		cfg.InterThreads = 1
		cfg.IntraThreads = 0
		testModel, testModelErr = LoadModel(modelPath, cfg)
	})

	if testModelErr != nil {
		t.Fatalf("failed to load model: %v", testModelErr)
	}
	return testModel
}

func TestMain(m *testing.M) {
	code := m.Run()
	if testModel != nil {
		testModel.Close()
	}
	os.Exit(code)
}

func TestTranscribeHarvardProducesTimestampedSegments(t *testing.T) {
	model := getTestModel(t)
	_, audioPath := requireTestAssets(t)

	result, err := model.TranscribeFile(audioPath, WithLanguage("en"))
	if err != nil {
		t.Fatalf("transcription failed: %v", err)
	}

	if len(result.Segments) < 4 {
		t.Fatalf("expected at least 4 timestamped segments for harvard audio, got %d", len(result.Segments))
	}
	if strings.TrimSpace(result.Text) == "" {
		t.Fatal("expected non-empty transcription text")
	}
	if !strings.Contains(strings.ToLower(result.Text), "stale smell") {
		t.Fatalf("expected known phrase in transcription, got: %q", result.Text)
	}

	var prevStart time.Duration
	for i, seg := range result.Segments {
		if seg.End < seg.Start {
			t.Fatalf("segment %d has invalid timing: start=%v end=%v", i, seg.Start, seg.End)
		}
		if i > 0 && seg.Start < prevStart {
			t.Fatalf("segment %d starts before previous segment start: %v < %v", i, seg.Start, prevStart)
		}
		prevStart = seg.Start
	}
}

func TestNoSpeechThresholdSkipsSilentPCM(t *testing.T) {
	model := getTestModel(t)

	silence := make([]float32, 8*16000)
	result, err := model.TranscribePCM(
		silence,
		WithLanguage("en"),
		WithNoSpeechThreshold(0.01),
		// Use a strict logprob threshold so high no_speech chunks are skipped.
		WithLogprobThreshold(0.5),
	)
	if err != nil {
		t.Fatalf("transcribing silence failed: %v", err)
	}

	if len(result.Segments) != 0 {
		t.Fatalf("expected no segments for silence with no-speech threshold, got %d", len(result.Segments))
	}
	if strings.TrimSpace(result.Text) != "" {
		t.Fatalf("expected empty text for silence with no-speech threshold, got %q", result.Text)
	}
}

func TestVADFilterSkipsSilentPCM(t *testing.T) {
	model := getTestModel(t)

	silence := make([]float32, 8*16000)
	result, err := model.TranscribePCM(
		silence,
		WithLanguage("en"),
		WithNoSpeechThreshold(0.0), // ensure silence filtering comes from VAD, not no-speech threshold
		WithVADFilter(true),
		WithVADOptions(0.5, 200, 0, 0),
	)
	if err != nil {
		t.Fatalf("transcribing silence with VAD failed: %v", err)
	}

	if len(result.Segments) != 0 {
		t.Fatalf("expected no segments for silence with VAD enabled, got %d", len(result.Segments))
	}
	if strings.TrimSpace(result.Text) != "" {
		t.Fatalf("expected empty text for silence with VAD enabled, got %q", result.Text)
	}
}
