package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/xPrimeTime/go-whisper-ct2/pkg/whisper"
)

var (
	modelPath   = flag.String("model", "", "Path to CTranslate2 model directory (required)")
	modelShort  = flag.String("m", "", "Path to CTranslate2 model directory (shorthand)")
	language    = flag.String("language", "auto", "Language code (e.g., en, fr) or 'auto' for detection")
	langShort   = flag.String("l", "", "Language code (shorthand)")
	task        = flag.String("task", "transcribe", "Task: 'transcribe' or 'translate'")
	taskShort   = flag.String("t", "", "Task (shorthand)")
	outputFmt   = flag.String("output", "text", "Output format: text, json, srt, vtt")
	outputShort = flag.String("o", "", "Output format (shorthand)")
	beamSize    = flag.Int("beam-size", 5, "Beam search width")
	beamShort   = flag.Int("b", 0, "Beam search width (shorthand)")
	computeType = flag.String("compute-type", "default", "Compute type: int8, int16, float16, float32, default")
	threads     = flag.Int("threads", 0, "Number of threads (0 = auto)")
	verbose     = flag.Bool("verbose", false, "Enable verbose output")
	verboseV    = flag.Bool("v", false, "Enable verbose output (shorthand)")
	version     = flag.Bool("version", false, "Print version and exit")
)

func main() {
	flag.Usage = usage
	flag.Parse()

	// Handle version flag
	if *version {
		fmt.Printf("whisper-ct2 %s (CTranslate2 %s)\n", whisper.Version(), whisper.CTranslate2Version())
		os.Exit(0)
	}

	// Resolve shorthand flags
	model := resolveString(*modelPath, *modelShort)
	lang := resolveString(*language, *langShort)
	tsk := resolveString(*task, *taskShort)
	outFmt := resolveString(*outputFmt, *outputShort)
	beam := resolveInt(*beamSize, *beamShort)
	verb := *verbose || *verboseV

	// Validate arguments
	if model == "" {
		fmt.Fprintln(os.Stderr, "Error: --model is required")
		fmt.Fprintln(os.Stderr, "")
		usage()
		os.Exit(1)
	}

	if flag.NArg() == 0 {
		fmt.Fprintln(os.Stderr, "Error: audio file argument is required")
		fmt.Fprintln(os.Stderr, "")
		usage()
		os.Exit(1)
	}

	if flag.NArg() > 1 {
		fmt.Fprintf(os.Stderr, "Error: expected one audio file, got %d (flags must come before the file)\n", flag.NArg())
		os.Exit(1)
	}

	// Reject a bad format now rather than after a long transcription.
	outFmt = strings.ToLower(outFmt)
	switch outFmt {
	case "text", "json", "srt", "vtt":
	default:
		fmt.Fprintf(os.Stderr, "Error: unknown output format: %s\n", outFmt)
		os.Exit(1)
	}

	audioPath := flag.Arg(0)

	// Load model
	if verb {
		fmt.Fprintf(os.Stderr, "Loading model from %s...\n", model)
	}

	config := whisper.ModelConfig{
		Device:       "cpu",
		ComputeType:  *computeType,
		InterThreads: 1,
		IntraThreads: *threads,
	}

	start := time.Now()
	mdl, err := whisper.LoadModel(model, config)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error loading model: %v\n", err)
		os.Exit(1)
	}
	defer mdl.Close()

	if verb {
		fmt.Fprintf(os.Stderr, "Model loaded in %v\n", time.Since(start))
		fmt.Fprintf(os.Stderr, "  Multilingual: %v\n", mdl.IsMultilingual())
		fmt.Fprintf(os.Stderr, "  Mel bins: %d\n", mdl.NumMels())
	}

	// Transcribe
	if verb {
		fmt.Fprintf(os.Stderr, "Transcribing %s...\n", audioPath)
	}

	start = time.Now()
	result, err := mdl.TranscribeFile(audioPath,
		whisper.WithLanguage(lang),
		whisper.WithTask(tsk),
		whisper.WithBeamSize(beam),
	)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error transcribing: %v\n", err)
		os.Exit(1)
	}

	if verb {
		fmt.Fprintf(os.Stderr, "Transcribed in %v\n", time.Since(start))
		fmt.Fprintf(os.Stderr, "  Language: %s (%.2f%%)\n", result.Language, result.LanguageProbability*100)
		fmt.Fprintf(os.Stderr, "  Duration: %v\n", result.Duration)
		fmt.Fprintf(os.Stderr, "  Segments: %d\n", len(result.Segments))
		fmt.Fprintln(os.Stderr, "")
	}

	// Output result
	switch outFmt {
	case "text":
		fmt.Println(result.Text)
	case "json":
		if err := outputJSON(result); err != nil {
			fmt.Fprintf(os.Stderr, "Error writing JSON: %v\n", err)
			os.Exit(1)
		}
	case "srt":
		fmt.Print(result.SRT())
	case "vtt":
		fmt.Print(result.VTT())
	}
}

func usage() {
	fmt.Fprintf(os.Stderr, `whisper-ct2 - Transcribe audio using Whisper via CTranslate2

Usage:
  whisper-ct2 [flags] <audio-file>

Flags:
  -m, --model string        Path to CTranslate2 model directory (required)
  -l, --language string     Language code or "auto" (default "auto")
  -t, --task string         "transcribe" or "translate" (default "transcribe")
  -o, --output string       Output format: text, json, srt, vtt (default "text")
  -b, --beam-size int       Beam search width (default 5)
      --compute-type string Compute type: int8, float16, float32, default
      --threads int         Number of threads (0 = auto)
  -v, --verbose             Enable verbose output
      --version             Print version and exit
  -h, --help                Show this help message

Examples:
  # Basic transcription
  whisper-ct2 -m ./whisper-base-ct2 audio.wav

  # Specify language and output format
  whisper-ct2 -m ./whisper-base-ct2 -l en -o srt audio.mp3

  # Translate to English
  whisper-ct2 -m ./whisper-base-ct2 -t translate foreign.wav

  # Use int8 quantization for faster inference
  whisper-ct2 -m ./whisper-base-ct2-int8 --compute-type int8 audio.wav

Supported audio formats: %s
`, whisper.SupportedAudioFormats())
}

func resolveString(long, short string) string {
	if short != "" {
		return short
	}
	return long
}

func resolveInt(long, short int) int {
	if short != 0 {
		return short
	}
	return long
}

// JSONOutput represents the JSON output format.
type JSONOutput struct {
	Language            string        `json:"language"`
	LanguageProbability float32       `json:"language_probability"`
	Duration            float64       `json:"duration"`
	Text                string        `json:"text"`
	Segments            []JSONSegment `json:"segments"`
}

// JSONSegment represents a segment in JSON output.
type JSONSegment struct {
	ID    int     `json:"id"`
	Start float64 `json:"start"`
	End   float64 `json:"end"`
	Text  string  `json:"text"`
}

func outputJSON(result *whisper.Result) error {
	output := JSONOutput{
		Language:            result.Language,
		LanguageProbability: result.LanguageProbability,
		Duration:            result.Duration.Seconds(),
		Text:                result.Text,
		Segments:            make([]JSONSegment, len(result.Segments)),
	}

	for i, seg := range result.Segments {
		output.Segments[i] = JSONSegment{
			ID:    i,
			Start: seg.Start.Seconds(),
			End:   seg.End.Seconds(),
			Text:  seg.Text,
		}
	}

	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(output)
}
