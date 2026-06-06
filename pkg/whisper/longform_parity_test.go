package whisper

import (
	"bytes"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// makeLongAudio builds a >60s WAV by repeating the harvard fixture `loops` times
// using ffmpeg. It skips the test if ffmpeg is unavailable.
func makeLongAudio(t *testing.T, audioPath string, loops int) string {
	t.Helper()
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("ffmpeg not available; skipping long-audio parity test")
	}
	out := filepath.Join(t.TempDir(), "long.wav")
	cmd := exec.Command("ffmpeg", "-y", "-loglevel", "error",
		"-stream_loop", itoa(loops-1), "-i", audioPath, out)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		t.Skipf("ffmpeg failed to build long audio: %v\n%s", err, stderr.String())
	}
	return out
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	neg := n < 0
	if neg {
		n = -n
	}
	var b [20]byte
	i := len(b)
	for n > 0 {
		i--
		b[i] = byte('0' + n%10)
		n /= 10
	}
	if neg {
		i--
		b[i] = '-'
	}
	return string(b[i:])
}

type pySegment struct {
	Start float64 `json:"start"`
	End   float64 `json:"end"`
	Text  string  `json:"text"`
}

// runFasterWhisperSegments runs faster-whisper on the given audio and returns its
// segments, for parity comparison.
func runFasterWhisperSegments(t *testing.T, pythonPath, modelPath, audioPath string, vad bool, words bool) []pySegment {
	t.Helper()
	pyCode := `
import json, sys
from faster_whisper import WhisperModel
model_path, audio_path, vad, words = sys.argv[1], sys.argv[2], sys.argv[3]=="1", sys.argv[4]=="1"
m = WhisperModel(model_path, device="cpu", compute_type="default")
segs, info = m.transcribe(audio_path, language="en", beam_size=5, vad_filter=vad, word_timestamps=words)
out = [dict(start=s.start, end=s.end, text=s.text.strip()) for s in segs]
print(json.dumps(out))
`
	vadArg := "0"
	if vad {
		vadArg = "1"
	}
	wordArg := "0"
	if words {
		wordArg = "1"
	}
	cmd := exec.Command(pythonPath, "-c", pyCode, modelPath, audioPath, vadArg, wordArg)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	cmd.Env = append(os.Environ(), "OMP_NUM_THREADS=4")
	if err := cmd.Run(); err != nil {
		t.Fatalf("faster-whisper failed: %v\nstderr:\n%s", err, stderr.String())
	}
	var segs []pySegment
	if err := json.Unmarshal(bytes.TrimSpace(stdout.Bytes()), &segs); err != nil {
		t.Fatalf("failed to parse faster-whisper output: %v\n%s", err, stdout.String())
	}
	return segs
}

// TestLongFormSeekNoDuplication checks the multi-window seek loop produces
// monotonic, gap-free coverage with no duplicated text across the 30s window
// boundaries on a >60s file.
func TestLongFormSeekNoDuplication(t *testing.T) {
	model := getTestModel(t)
	_, audioPath := requireTestAssets(t)
	longPath := makeLongAudio(t, audioPath, 4) // ~73s, harvard repeated 4x

	res, err := model.TranscribeFile(longPath, WithLanguage("en"), WithBeamSize(5))
	if err != nil {
		t.Fatalf("transcription failed: %v", err)
	}
	if len(res.Segments) < 12 {
		t.Fatalf("expected many segments for ~73s audio, got %d", len(res.Segments))
	}

	// Coverage: last segment should reach near the end of the audio.
	last := res.Segments[len(res.Segments)-1]
	if last.End.Seconds() < 65 {
		t.Fatalf("expected coverage to ~73s, last segment ends at %.2fs", last.End.Seconds())
	}

	// Monotonic, non-overlapping starts and no adjacent duplicate (text+time) segments.
	var prevStart float64 = -1
	for i, seg := range res.Segments {
		if seg.Start.Seconds()+1e-6 < prevStart {
			t.Fatalf("segment %d start %.2f goes backwards (prev %.2f)", i, seg.Start.Seconds(), prevStart)
		}
		prevStart = seg.Start.Seconds()
		if i > 0 {
			p := res.Segments[i-1]
			if strings.TrimSpace(p.Text) == strings.TrimSpace(seg.Text) &&
				absf(p.Start.Seconds()-seg.Start.Seconds()) < 0.05 {
				t.Fatalf("duplicate segment %d at boundary: %q @ %.2f", i, seg.Text, seg.Start.Seconds())
			}
		}
	}

	// The harvard phrase repeats exactly 4 times (once per loop), proving no
	// drops or duplications at window boundaries.
	count := strings.Count(strings.ToLower(res.Text), "stale smell of old beer")
	if count != 4 {
		t.Fatalf("expected 'stale smell of old beer' 4 times, got %d\ntext: %s", count, res.Text)
	}
}

// TestLongFormSegmentParity compares Go segmentation against faster-whisper on
// the same >60s file (text exact, timestamps within tolerance).
func TestLongFormSegmentParity(t *testing.T) {
	pythonPath := requirePythonBench(t)
	model := getTestModel(t)
	modelPath, audioPath := requireTestAssets(t)
	longPath := makeLongAudio(t, audioPath, 4)

	res, err := model.TranscribeFile(longPath, WithLanguage("en"), WithBeamSize(5))
	if err != nil {
		t.Fatalf("transcription failed: %v", err)
	}
	fw := runFasterWhisperSegments(t, pythonPath, modelPath, longPath, false, false)

	if len(res.Segments) != len(fw) {
		t.Fatalf("segment count mismatch: go=%d fw=%d", len(res.Segments), len(fw))
	}
	for i := range fw {
		goSeg := res.Segments[i]
		if strings.TrimSpace(goSeg.Text) != fw[i].Text {
			t.Fatalf("segment %d text mismatch:\n go: %q\n fw: %q", i, goSeg.Text, fw[i].Text)
		}
		if absf(goSeg.Start.Seconds()-fw[i].Start) > 0.25 ||
			absf(goSeg.End.Seconds()-fw[i].End) > 0.25 {
			t.Fatalf("segment %d timing mismatch: go=[%.2f,%.2f] fw=[%.2f,%.2f]",
				i, goSeg.Start.Seconds(), goSeg.End.Seconds(), fw[i].Start, fw[i].End)
		}
	}
}

func absf(x float64) float64 {
	if x < 0 {
		return -x
	}
	return x
}
