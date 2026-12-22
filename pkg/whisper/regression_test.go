package whisper

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

const harvardOpening = "the stale smell of old beer lingers"

// harvardPCM returns the harvard fixture as 16kHz mono samples.
func harvardPCM(t *testing.T) []float32 {
	t.Helper()
	_, audioPath := requireTestAssets(t)
	out, err := exec.Command("ffmpeg", "-loglevel", "error", "-i", audioPath,
		"-ar", "16000", "-ac", "1", "-f", "f32le", "-").Output()
	if err != nil {
		t.Skipf("ffmpeg could not decode %s: %v", audioPath, err)
	}
	pcm := make([]float32, len(out)/4)
	if err := binary.Read(bytes.NewReader(out), binary.LittleEndian, pcm); err != nil {
		t.Fatal(err)
	}
	return pcm
}

func writePCM(t *testing.T, pcm []float32) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "audio.wav")
	cmd := exec.Command("ffmpeg", "-y", "-loglevel", "error", "-f", "f32le", "-ar", "16000",
		"-ac", "1", "-i", "-", "-c:a", "pcm_f32le", path)
	var in bytes.Buffer
	if err := binary.Write(&in, binary.LittleEndian, pcm); err != nil {
		t.Fatal(err)
	}
	cmd.Stdin = &in
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Skipf("ffmpeg could not write audio: %v\n%s", err, out)
	}
	return path
}

func requireText(t *testing.T, res *Result, err error, want string) {
	t.Helper()
	if err != nil {
		t.Fatalf("transcription failed: %v", err)
	}
	if !strings.Contains(strings.ToLower(res.Text), want) {
		t.Fatalf("expected %q in transcription, got %q", want, res.Text)
	}
}

func loadModel(t *testing.T, path string, config ModelConfig) *Model {
	t.Helper()
	model, err := LoadModel(path, config)
	if err != nil {
		t.Fatalf("LoadModel(%s): %v", path, err)
	}
	t.Cleanup(model.Close)
	return model
}

// modelVariant links the test model into a temp dir without the skipped files.
func modelVariant(t *testing.T, skip ...string) (dir, modelPath string) {
	t.Helper()
	modelPath, _ = requireTestAssets(t)
	modelPath, err := filepath.Abs(modelPath)
	if err != nil {
		t.Fatal(err)
	}
	dir = t.TempDir()
	entries, err := os.ReadDir(modelPath)
	if err != nil {
		t.Fatal(err)
	}
next:
	for _, e := range entries {
		for _, s := range skip {
			if e.Name() == s {
				continue next
			}
		}
		if err := os.Symlink(filepath.Join(modelPath, e.Name()), filepath.Join(dir, e.Name())); err != nil {
			t.Fatal(err)
		}
	}
	return dir, modelPath
}

func writeJSON(t *testing.T, path string, v any) {
	t.Helper()
	data, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
}

// English-only models have no language or task tokens in their prompt; given one
// they return no text at all.
func TestEnglishOnlyModel(t *testing.T) {
	path := os.Getenv("WHISPER_TEST_MODEL_EN")
	if path == "" {
		path = filepath.Join("..", "..", "models", "whisper-tiny.en-ct2")
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("English-only model unavailable: %v", err)
	}
	pcm := harvardPCM(t)
	model := loadModel(t, path, DefaultModelConfig())

	res, err := model.TranscribePCM(pcm)
	requireText(t, res, err, harvardOpening)

	res, err = model.TranscribePCM(pcm, WithLanguage("fr"), WithWordTimestamps(true))
	requireText(t, res, err, harvardOpening)
	if res.Language != "en" {
		t.Errorf("language = %q, want en", res.Language)
	}
	if len(res.Segments[0].Words) == 0 {
		t.Error("no word timestamps")
	}
}

func TestLoadModelVocabularyJSON(t *testing.T) {
	dir, src := modelVariant(t, "vocabulary.txt", "vocabulary.json")
	data, err := os.ReadFile(filepath.Join(src, "vocabulary.txt"))
	if err != nil {
		t.Skip("test model has no vocabulary.txt to convert")
	}
	writeJSON(t, filepath.Join(dir, "vocabulary.json"),
		strings.Split(strings.TrimSuffix(string(data), "\n"), "\n"))

	res, err := loadModel(t, dir, DefaultModelConfig()).TranscribePCM(harvardPCM(t), WithLanguage("en"))
	requireText(t, res, err, harvardOpening)
}

func TestLoadModelArrayMerges(t *testing.T) {
	dir, src := modelVariant(t, "tokenizer.json")
	data, err := os.ReadFile(filepath.Join(src, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	var tok map[string]any
	if err := json.Unmarshal(data, &tok); err != nil {
		t.Fatal(err)
	}
	merges := tok["model"].(map[string]any)["merges"].([]any)
	for i, m := range merges {
		if s, ok := m.(string); ok {
			merges[i] = strings.SplitN(s, " ", 2)
		}
	}
	writeJSON(t, filepath.Join(dir, "tokenizer.json"), tok)

	const text = " Hello, world! It's a tokenizer."
	want, err := getTestModel(t).tokenizeTextDebug(text)
	if err != nil {
		t.Fatal(err)
	}
	got, err := loadModel(t, dir, DefaultModelConfig()).tokenizeTextDebug(text)
	if err != nil {
		t.Fatal(err)
	}
	if fmt.Sprint(got) != fmt.Sprint(want) {
		t.Errorf("tokens = %v, want %v", got, want)
	}
}

func TestLoadModelErrors(t *testing.T) {
	if _, err := LoadModel(filepath.Join(t.TempDir(), "missing"), DefaultModelConfig()); !errors.Is(err, ErrModelNotFound) {
		t.Errorf("missing model: got %v, want ErrModelNotFound", err)
	}
	modelPath, _ := requireTestAssets(t)
	for _, config := range []ModelConfig{{Device: "cuda"}, {ComputeType: "banana"}} {
		model, err := LoadModel(modelPath, config)
		if !errors.Is(err, ErrInvalidArgument) {
			t.Errorf("%+v: got %v, want ErrInvalidArgument", config, err)
		}
		if model != nil {
			model.Close()
		}
	}
}

func TestInt8ComputeType(t *testing.T) {
	modelPath, _ := requireTestAssets(t)
	model := loadModel(t, modelPath, ModelConfig{ComputeType: "int8"})
	res, err := model.TranscribePCM(harvardPCM(t), WithLanguage("en"))
	requireText(t, res, err, harvardOpening)
}

func TestInterThreadsSetsWorkers(t *testing.T) {
	modelPath, _ := requireTestAssets(t)
	config := DefaultModelConfig()
	config.InterThreads = 3
	if got := loadModel(t, modelPath, config).NumWorkers(); got != 3 {
		t.Errorf("NumWorkers() = %d, want 3", got)
	}
}

// Slices in the options used to be passed as Go pointers inside a Go struct,
// which cgo rejects with a panic.
func TestSliceOptions(t *testing.T) {
	model := getTestModel(t)
	res, err := model.TranscribePCM(harvardPCM(t), WithLanguage("en"),
		WithTemperatureFallback([]float32{0, 0.4}), WithSuppressTokens([]int32{-1}))
	requireText(t, res, err, harvardOpening)
}

// Empty strings mean the defaults, which are constants that must not be freed.
func TestEmptyLanguageAndTask(t *testing.T) {
	model := getTestModel(t)
	res, err := model.TranscribePCM(harvardPCM(t), WithLanguage(""), WithTask(""))
	requireText(t, res, err, harvardOpening)
	if res.Language != "en" {
		t.Errorf("language = %q, want en", res.Language)
	}
}

func TestInvalidOptions(t *testing.T) {
	model := getTestModel(t)
	pcm := make([]float32, 16000)
	nan := float32(math.NaN())
	for name, opt := range map[string]Option{
		"beam 0":            WithBeamSize(0),
		"beam -1":           WithBeamSize(-1),
		"best of -1":        WithBestOf(-1),
		"patience 0":        WithPatience(0),
		"patience NaN":      WithPatience(nan),
		"ngram -1":          WithNoRepeatNgramSize(-1),
		"max length 0":      WithMaxLength(0),
		"max length 449":    WithMaxLength(449),
		"top-k -1":          WithSampling(-1, 1),
		"temperature -1":    WithTemperatureFallback([]float32{0, -1}),
		"VAD silence -1":    WithVADOptions(0.5, -1, 0, 0),
		"VAD threshold NaN": WithVADOptions(nan, 0, 0, 0),
		"unknown language":  WithLanguage("xx"),
		"unknown task":      WithTask("summarise"),
	} {
		if _, err := model.TranscribePCM(pcm, WithLanguage("en"), opt); !errors.Is(err, ErrInvalidArgument) {
			t.Errorf("%s: got %v, want ErrInvalidArgument", name, err)
		}
	}
}

// The tokenizer is shared by concurrent transcriptions.
func TestTokenizerConcurrentUse(t *testing.T) {
	model := getTestModel(t)
	var wg sync.WaitGroup
	for g := 0; g < 16; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			for i := 0; i < 3000; i++ {
				if _, err := model.tokenizeTextDebug(fmt.Sprintf(" w%dx%d", g, i)); err != nil {
					t.Error(err)
					return
				}
			}
		}(g)
	}
	wg.Wait()
}

// A model whose last Go reference is the running call must not be finalized.
func TestModelNotCollectedDuringCall(t *testing.T) {
	modelPath, _ := requireTestAssets(t)
	pcm := harvardPCM(t)
	done := make(chan struct{})
	defer close(done)
	go func() {
		for {
			select {
			case <-done:
				return
			default:
				runtime.GC()
				time.Sleep(time.Millisecond)
			}
		}
	}()
	load := func() *Model {
		model, err := LoadModel(modelPath, DefaultModelConfig())
		if err != nil {
			t.Fatal(err)
		}
		return model
	}
	res, err := load().TranscribePCM(pcm, WithLanguage("en"))
	requireText(t, res, err, harvardOpening)
}

// The detailed message is thread-local in C and used to be read by a second call
// that could run on another thread.
func TestErrorDetailNotLost(t *testing.T) {
	model := getTestModel(t)
	missing := filepath.Join(t.TempDir(), "missing.wav")
	var wg sync.WaitGroup
	for g := 0; g < 64; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 2000; i++ {
				_, err := model.TranscribeFile(missing)
				var detail *Error
				if !errors.As(err, &detail) || !strings.Contains(detail.Message, "missing.wav") {
					t.Errorf("error without its detail: %v", err)
					return
				}
			}
		}()
	}
	wg.Wait()
}

func TestJoinSegments(t *testing.T) {
	for _, tc := range []struct {
		texts []string
		want  string
	}{
		{nil, ""},
		{[]string{" Hello.", " World."}, "Hello. World."},
		{[]string{"你好", "世界"}, "你好世界"},
	} {
		if got := joinSegments(tc.texts); got != tc.want {
			t.Errorf("joinSegments(%q) = %q, want %q", tc.texts, got, tc.want)
		}
	}
}

func TestEnergyVADKeepsSpeech(t *testing.T) {
	model := getTestModel(t)
	speech := harvardPCM(t)

	click := make([]float32, len(speech))
	for i, v := range speech {
		click[i] = v * 0.15
	}
	for i := 1600; i < 2080; i++ { // 30ms at full scale
		click[i] = 0.95 * float32(1-2*(i/8%2))
	}
	gap := append(append(append([]float32{}, speech...), make([]float32, 6*16000)...), speech...)

	for name, pcm := range map[string][]float32{"clean": speech, "click": click, "gap": gap} {
		t.Run(name, func(t *testing.T) {
			res, err := model.TranscribePCM(pcm, WithLanguage("en"),
				WithVADFilter(true), WithVADMode(VADModeEnergy))
			requireText(t, res, err, harvardOpening)
			requireText(t, res, err, "hot cross bun")
			if name != "gap" {
				return
			}
			if n := strings.Count(strings.ToLower(res.Text), harvardOpening); n != 2 {
				t.Errorf("opening found %d times, want 2: %q", n, res.Text)
			}
			for _, seg := range res.Segments {
				if seg.Start.Seconds() > 19.5 && seg.Start.Seconds() < 23.5 {
					t.Errorf("segment inside the silence: %v %q", seg.Start, seg.Text)
				}
			}
		})
	}
}

// Utterances shorter than the VAD's level window must still count as speech.
func TestEnergyVADShortSpeech(t *testing.T) {
	for name, span := range map[string][2]int{
		"middle": {24000, 25600}, // 100ms
		"end":    {45600, 48000}, // last 150ms
	} {
		pcm := make([]float32, 48000)
		for i := span[0]; i < span[1]; i++ {
			pcm[i] = 0.15 * float32(math.Sin(float64(i)*2*math.Pi*220/16000))
		}
		if n := profileValue(t, runProfiled(t, "", "energy VAD", pcm), "speech_ranges"); n != 1 {
			t.Errorf("%s: %v speech ranges, want 1", name, n)
		}
	}
}

// 128 VAD windows (4.064-4.096s) give the probability output the same size as the
// LSTM states.
func TestSileroVAD128Windows(t *testing.T) {
	model := getTestModel(t)
	res, err := model.TranscribePCM(harvardPCM(t)[:65400], WithLanguage("en"),
		WithVADFilter(true), WithVADModel(sileroModelPath(t)))
	requireText(t, res, err, "stale smell")
	if start := res.Segments[0].Start.Seconds(); start < 0.8 {
		t.Errorf("first segment starts at %.2fs; the leading silence was not removed", start)
	}
}

// The bundled model must be found from any working directory: the energy
// fallback is only for when it is really missing.
func TestSileroVADModelFoundByDefault(t *testing.T) {
	t.Setenv("WHISPER_CT2_VAD_MODEL", "")
	stderr := runProfiled(t, t.TempDir(), "vad", harvardPCM(t)[:4*16000])
	if strings.Contains(stderr, "not compiled in") {
		t.Skip("built without Silero VAD")
	}
	if strings.Contains(stderr, "falling back") {
		t.Errorf("fell back to the energy VAD:\n%s", stderr)
	}
}

// Words next to removed silence must match faster-whisper instead of being
// stretched across the silence.
func TestVADWordTimestampsParity(t *testing.T) {
	pythonPath := requirePythonBench(t)
	model := getTestModel(t)
	modelPath, _ := requireTestAssets(t)

	// Insert silence in the middle of words, and cut it out without padding.
	speech := harvardPCM(t)
	var pcm []float32
	prev := 0
	for _, at := range []float64{3.3, 8.1, 10.6, 15.45, 17.3} {
		cut := int(at * 16000)
		pcm = append(append(pcm, speech[prev:cut]...), make([]float32, 3*16000)...)
		prev = cut
	}
	audioPath := writePCM(t, append(pcm, speech[prev:]...))

	res, err := model.TranscribeFile(audioPath, WithLanguage("en"), WithWordTimestamps(true),
		WithVADOptions(0.5, 500, 0, 0))
	if err != nil {
		t.Fatal(err)
	}
	const script = `
import json, sys
from faster_whisper import WhisperModel
m = WhisperModel(sys.argv[1], device="cpu", compute_type="default")
segs, _ = m.transcribe(sys.argv[2], language="en", word_timestamps=True, vad_filter=True,
    vad_parameters=dict(threshold=0.5, min_silence_duration_ms=500, speech_pad_ms=0))
print(json.dumps([dict(start=s.start, end=s.end, text=s.text,
    words=[dict(start=w.start, end=w.end, word=w.word) for w in s.words]) for s in segs]))
`
	cmd := exec.Command(pythonPath, "-c", script, modelPath, audioPath)
	cmd.Env = append(os.Environ(), "OMP_NUM_THREADS=4")
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("faster-whisper failed: %v", err)
	}
	var want []struct {
		pySegment
		Words []pyWord `json:"words"`
	}
	if err := json.Unmarshal(bytes.TrimSpace(out), &want); err != nil {
		t.Fatal(err)
	}
	if len(res.Segments) != len(want) {
		t.Fatalf("got %d segments, want %d", len(res.Segments), len(want))
	}
	near := func(got time.Duration, want float64) bool { return absf(got.Seconds()-want) <= 0.05 }
	for i, seg := range res.Segments {
		if !near(seg.Start, want[i].Start) || !near(seg.End, want[i].End) {
			t.Errorf("segment %d: got %v-%v, want %.2f-%.2f", i, seg.Start, seg.End, want[i].Start, want[i].End)
		}
		if len(seg.Words) != len(want[i].Words) {
			t.Fatalf("segment %d: got %d words, want %d", i, len(seg.Words), len(want[i].Words))
		}
		for j, w := range seg.Words {
			if p := want[i].Words[j]; !near(w.Start, p.Start) || !near(w.End, p.End) {
				t.Errorf("word %q: got %v-%v, want %.2f-%.2f", w.Word, w.Start, w.End, p.Start, p.End)
			}
		}
	}
}

// profiledCases are run in a child process by runProfiled, which reads the
// library's WHISPER_CT2_PROFILE report from stderr.
var profiledCases = map[string][]Option{
	"vad":        {WithLanguage("en"), WithVADFilter(true)},
	"auto":       {},
	"energy VAD": {WithLanguage("en"), WithVADFilter(true), WithVADMode(VADModeEnergy)},
	// No decode reaches a positive average log probability, so every attempt fails.
	"default ladder": {WithLanguage("en"), WithLogprobThreshold(10)},
	"no fallback":    {WithLanguage("en"), WithLogprobThreshold(10), WithTemperatureFallback([]float32{})},
	"sampling":       {WithLanguage("en"), WithLogprobThreshold(10), WithSampling(5, 0.3)},
	"custom list":    {WithLanguage("en"), WithLogprobThreshold(10), WithTemperatureFallback([]float32{0, 0.5})},
}

func TestHelperProfile(t *testing.T) {
	name := os.Getenv("WHISPER_TEST_PROFILE_CASE")
	if name == "" {
		t.Skip("helper for runProfiled")
	}
	model := loadModel(t, os.Getenv("WHISPER_TEST_MODEL"), DefaultModelConfig())
	opts := append([]Option{WithNoSpeechThreshold(0)}, profiledCases[name]...)
	if _, err := model.TranscribeFile(os.Getenv("WHISPER_TEST_AUDIO"), opts...); err != nil {
		t.Fatal(err)
	}
}

func runProfiled(t *testing.T, dir, name string, pcm []float32) string {
	t.Helper()
	modelPath, _ := requireTestAssets(t)
	modelPath, err := filepath.Abs(modelPath)
	if err != nil {
		t.Fatal(err)
	}
	audioPath := writePCM(t, pcm)
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(exe, "-test.run=^TestHelperProfile$")
	cmd.Dir = dir
	cmd.Env = append(os.Environ(), "WHISPER_CT2_PROFILE=1", "WHISPER_TEST_PROFILE_CASE="+name,
		"WHISPER_TEST_MODEL="+modelPath, "WHISPER_TEST_AUDIO="+audioPath)
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	if err := cmd.Run(); err != nil {
		t.Fatalf("%s: %v\n%s%s", name, err, stdout.String(), stderr.String())
	}
	return stderr.String()
}

func profileValue(t *testing.T, report, key string) float64 {
	t.Helper()
	m := regexp.MustCompile(key + `=([\d.]+)`).FindStringSubmatch(report)
	if m == nil {
		t.Fatalf("no %s in profile report:\n%s", key, report)
	}
	v, err := strconv.ParseFloat(m[1], 64)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

func TestDecodeAttempts(t *testing.T) {
	pcm := harvardPCM(t)[:4*16000]
	for name, want := range map[string]float64{
		"default ladder": 6, "no fallback": 1, "sampling": 1, "custom list": 2,
	} {
		if got := profileValue(t, runProfiled(t, "", name, pcm), "generate_calls"); got != want {
			t.Errorf("%s: %v decode attempts, want %v", name, got, want)
		}
	}
}

// Language detection must reuse the encoder output: encoding dominates its cost,
// so running it again shows up as a time close to encode_ms.
func TestLanguageDetectionReusesEncoder(t *testing.T) {
	report := runProfiled(t, "", "auto", harvardPCM(t)[:4*16000])
	detect, encode := profileValue(t, report, "language_detect_ms"), profileValue(t, report, "encode_ms")
	if detect > encode/2 {
		t.Errorf("language detection took %.0fms against %.0fms of encoding", detect, encode)
	}
}
