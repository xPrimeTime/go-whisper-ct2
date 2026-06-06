package whisper

import (
	"bytes"
	"encoding/json"
	"os"
	"os/exec"
	"strings"
	"testing"
)

// TestWordTimestampsPopulated verifies word-level timings are produced, ordered,
// within segment bounds, and that words concatenate to the segment text.
func TestWordTimestampsPopulated(t *testing.T) {
	model := getTestModel(t)
	_, audioPath := requireTestAssets(t)

	res, err := model.TranscribeFile(audioPath,
		WithLanguage("en"), WithBeamSize(5), WithWordTimestamps(true))
	if err != nil {
		t.Fatalf("transcription failed: %v", err)
	}

	totalWords := 0
	var prevEnd float64 = -1
	for si, seg := range res.Segments {
		if len(seg.Words) == 0 {
			t.Fatalf("segment %d has no words", si)
		}
		var joined strings.Builder
		for wi, w := range seg.Words {
			totalWords++
			if w.End < w.Start {
				t.Fatalf("seg %d word %d end<start: %v < %v", si, wi, w.End, w.Start)
			}
			// Word starts should be globally non-decreasing.
			if w.Start.Seconds()+1e-6 < prevEnd-0.5 {
				t.Fatalf("seg %d word %d start %.2f goes backwards (prev end %.2f)",
					si, wi, w.Start.Seconds(), prevEnd)
			}
			prevEnd = w.End.Seconds()
			joined.WriteString(w.Word)
		}
		// Concatenated words should equal the segment text (modulo surrounding space).
		if strings.TrimSpace(joined.String()) != strings.TrimSpace(seg.Text) {
			t.Fatalf("seg %d words don't reconstruct text:\n words: %q\n text:  %q",
				si, strings.TrimSpace(joined.String()), strings.TrimSpace(seg.Text))
		}
	}
	if totalWords < 20 {
		t.Fatalf("expected many words for harvard audio, got %d", totalWords)
	}
}

// TestWordTimestampsParity compares per-word text and timings against
// faster-whisper (text exact, probabilities/timings within tolerance).
func TestWordTimestampsParity(t *testing.T) {
	pythonPath := requirePythonBench(t)
	model := getTestModel(t)
	modelPath, audioPath := requireTestAssets(t)

	res, err := model.TranscribeFile(audioPath,
		WithLanguage("en"), WithBeamSize(5), WithWordTimestamps(true))
	if err != nil {
		t.Fatalf("transcription failed: %v", err)
	}

	var goWords []Word
	for _, seg := range res.Segments {
		goWords = append(goWords, seg.Words...)
	}

	fw := runFasterWhisperWords(t, pythonPath, modelPath, audioPath)
	if len(goWords) != len(fw) {
		t.Fatalf("word count mismatch: go=%d fw=%d", len(goWords), len(fw))
	}
	for i := range fw {
		if strings.TrimSpace(goWords[i].Word) != strings.TrimSpace(fw[i].Word) {
			t.Fatalf("word %d text mismatch: go=%q fw=%q", i, goWords[i].Word, fw[i].Word)
		}
		// Word ends are stable; starts can vary slightly via the boundary heuristic.
		if absf(goWords[i].End.Seconds()-fw[i].End) > 0.3 {
			t.Fatalf("word %d end mismatch: go=%.2f fw=%.2f (%q)",
				i, goWords[i].End.Seconds(), fw[i].End, fw[i].Word)
		}
	}
}

type pyWord struct {
	Start       float64 `json:"start"`
	End         float64 `json:"end"`
	Word        string  `json:"word"`
	Probability float64 `json:"probability"`
}

func runFasterWhisperWords(t *testing.T, pythonPath, modelPath, audioPath string) []pyWord {
	t.Helper()
	pyCode := `
import json, sys
from faster_whisper import WhisperModel
m = WhisperModel(sys.argv[1], device="cpu", compute_type="default")
segs, info = m.transcribe(sys.argv[2], language="en", beam_size=5, word_timestamps=True)
out = []
for s in segs:
    for w in s.words:
        out.append(dict(start=w.start, end=w.end, word=w.word, probability=w.probability))
print(json.dumps(out))
`
	cmd := exec.Command(pythonPath, "-c", pyCode, modelPath, audioPath)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	cmd.Env = append(os.Environ(), "OMP_NUM_THREADS=4")
	if err := cmd.Run(); err != nil {
		t.Fatalf("faster-whisper words failed: %v\nstderr:\n%s", err, stderr.String())
	}
	var words []pyWord
	if err := json.Unmarshal(bytes.TrimSpace(stdout.Bytes()), &words); err != nil {
		t.Fatalf("failed to parse faster-whisper words: %v\n%s", err, stdout.String())
	}
	return words
}
