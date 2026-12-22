package whisper

// VADMode selects the voice-activity-detection backend.
type VADMode int

const (
	// VADModeEnergy is a dependency-free RMS energy heuristic.
	VADModeEnergy VADMode = 0
	// VADModeSilero uses the Silero v6 ONNX model, matching faster-whisper.
	VADModeSilero VADMode = 1
)

// TranscribeOptions configures transcription behavior.
type TranscribeOptions struct {
	// BeamSize specifies the beam search width.
	// Higher values may improve accuracy but are slower.
	// Default: 5
	BeamSize int

	// BestOf is the number of candidates sampled when decoding at a temperature
	// above 0. Beam search does not use it.
	// Default: 5 (same as faster-whisper)
	BestOf int

	// Patience is the beam search patience factor.
	// Default: 1.0
	Patience float32

	// LengthPenalty penalizes longer sequences.
	// Default: 1.0
	LengthPenalty float32

	// RepetitionPenalty penalizes repeated tokens.
	// Default: 1.0
	RepetitionPenalty float32

	// NoRepeatNgramSize prevents n-gram repetition.
	// 0 means disabled.
	// Default: 0
	NoRepeatNgramSize int

	// MaxLength is the maximum tokens per 30s window including the prompt (1-448).
	// Default: 448
	MaxLength int

	// SamplingTopK enables top-k sampling.
	// 1 means greedy/beam search, 0 samples from the full distribution.
	// Default: 1
	SamplingTopK int

	// SamplingTemperature controls randomness in sampling.
	// Only used when SamplingTopK is not 1 and TemperatureFallback is empty.
	// Default: 1.0
	SamplingTemperature float32

	// MaxInitialTimestampIndex limits the initial timestamp.
	// Default: 50
	MaxInitialTimestampIndex int

	// SuppressBlank suppresses blank tokens at the beginning.
	// Default: true
	SuppressBlank bool

	// WithoutTimestamps only samples text tokens, no timestamps.
	// Default: false
	WithoutTimestamps bool

	// SuppressTokens is a list of token IDs to suppress.
	// nil means use model defaults.
	SuppressTokens []int32

	// Language specifies the spoken language.
	// Use ISO 639-1 codes like "en", "fr", "de", etc.
	// Use "auto" for automatic language detection (multilingual models only).
	// Default: "auto"
	Language string

	// Task specifies the transcription task.
	// Options: "transcribe" (same language) or "translate" (to English).
	// Default: "transcribe"
	Task string

	// InitialPrompt is optional text to provide as a prompt for the first window.
	// This can help guide the model's style and vocabulary.
	// Default: ""
	InitialPrompt string

	// Prefix is optional text to provide as a prefix for the first window.
	// This takes precedence over hotwords.
	// Default: ""
	Prefix string

	// Hotwords are hint phrases to the model.
	// Has no effect if Prefix is set.
	// Default: ""
	Hotwords string

	// ReturnScores includes confidence scores in the result.
	// Default: false
	ReturnScores bool

	// ReturnNoSpeechProb includes no-speech probability in the result.
	// Default: false
	ReturnNoSpeechProb bool

	// WordTimestamps enables word-level timestamp computation via CT2 alignment.
	// When enabled, each Segment is populated with per-word timings in Words.
	// Default: false
	WordTimestamps bool

	// NoSpeechThreshold skips chunks with no_speech_prob above this value.
	// This matches faster-whisper's VAD behavior for silent chunk filtering.
	// Set to 0.0 to disable (process all chunks).
	// Default: 0.6
	NoSpeechThreshold float32

	// ConditionOnPreviousText uses previous transcribed text as context.
	// This improves accuracy and consistency across segments.
	// Default: true
	ConditionOnPreviousText bool

	// CompressionRatioThreshold skips chunks with compression_ratio above this.
	// Detects repetitive/hallucinated text. Set to 0.0 to disable.
	// Default: 2.4
	CompressionRatioThreshold float32

	// LogprobThreshold skips chunks with average log probability below this.
	// Detects low-confidence transcriptions. Set to 0.0 to disable.
	// Default: -1.0
	LogprobThreshold float32

	// PromptResetOnTemperature resets the previous-text prompt context when the
	// temperature fallback exceeds this value, matching faster-whisper.
	// Default: 0.5
	PromptResetOnTemperature float32

	// TemperatureFallback is a list of temperatures to try on quality failure.
	// If nil, uses default: [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
	// Set to a non-nil empty slice to disable fallback (one attempt per window).
	// If nil and sampling is enabled, one attempt is made at SamplingTemperature.
	TemperatureFallback []float32

	// VADFilter enables a Voice Activity Detection prefilter.
	// Non-speech regions are skipped before transcription.
	// Default: false
	VADFilter bool

	// VADMode selects the VAD backend: VADModeSilero (faster-whisper parity, the
	// default) or VADModeEnergy (dependency-free RMS heuristic).
	VADMode VADMode

	// VADModelPath is the path to silero_vad_v6.onnx, used when VADMode is
	// VADModeSilero. If empty, it is looked up in the WHISPER_CT2_VAD_MODEL env
	// var, next to the executable, then where the C++ library was installed or
	// built. If none has it, the energy VAD is used and a warning is printed.
	// A path given here (or in the env var) that fails to load is an error.
	VADModelPath string

	// VADThreshold is the speech threshold for VAD.
	// Silero: probabilities above this value are considered speech.
	// Energy: position of the threshold between the noise floor (0) and the
	// speech level (1), on a dB scale.
	// Default: 0.5
	VADThreshold float32

	// VADMinSilenceMs is the minimum silence duration in milliseconds.
	// Wait this long before separating speech chunks.
	// Default: 2000
	VADMinSilenceMs int

	// VADMinSpeechMs is the minimum speech duration in milliseconds.
	// Speech chunks shorter than this are discarded.
	// Default: 0
	VADMinSpeechMs int

	// VADSpeechPadMs is the padding for speech chunks in milliseconds.
	// Final speech chunks are padded by this amount on each side.
	// Default: 400
	VADSpeechPadMs int
}

// DefaultTranscribeOptions returns sensible defaults for transcription.
func DefaultTranscribeOptions() TranscribeOptions {
	return TranscribeOptions{
		BeamSize:                  5,
		BestOf:                    5, // Match faster-whisper default
		Patience:                  1.0,
		LengthPenalty:             1.0,
		RepetitionPenalty:         1.0,
		NoRepeatNgramSize:         0,
		MaxLength:                 448,
		SamplingTopK:              1,
		SamplingTemperature:       1.0,
		MaxInitialTimestampIndex:  50,
		SuppressBlank:             true,
		WithoutTimestamps:         false,
		SuppressTokens:            nil,
		Language:                  "auto",
		Task:                      "transcribe",
		InitialPrompt:             "",
		Prefix:                    "",
		Hotwords:                  "",
		ReturnScores:              false,
		ReturnNoSpeechProb:        false,
		WordTimestamps:            false,
		NoSpeechThreshold:         0.6, // Match faster-whisper default
		ConditionOnPreviousText:   true,
		CompressionRatioThreshold: 2.4,  // Match faster-whisper default
		LogprobThreshold:          -1.0, // Match faster-whisper default
		PromptResetOnTemperature:  0.5,  // Match faster-whisper default
		TemperatureFallback:       nil,  // Use default [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
		VADFilter:                 false,
		VADMode:                   VADModeSilero, // Match faster-whisper
		VADModelPath:              "",
		VADThreshold:              0.5,
		VADMinSilenceMs:           2000,
		VADMinSpeechMs:            0,
		VADSpeechPadMs:            400,
	}
}

// Option is a functional option for configuring transcription.
type Option func(*TranscribeOptions)

// WithLanguage sets the language for transcription.
//
// Use ISO 639-1 codes: "en", "fr", "de", "es", "zh", "ja", etc.
// Use "auto" for automatic language detection (multilingual models only).
func WithLanguage(lang string) Option {
	return func(o *TranscribeOptions) {
		o.Language = lang
	}
}

// WithTask sets the transcription task.
//
// Options:
//   - "transcribe": Transcribe speech to text in the original language
//   - "translate": Translate speech to English text
func WithTask(task string) Option {
	return func(o *TranscribeOptions) {
		o.Task = task
	}
}

// WithBeamSize sets the beam search width.
//
// Higher values may improve accuracy but increase computation time.
// Typical values: 1 (greedy), 5 (default), 10 (higher quality).
func WithBeamSize(size int) Option {
	return func(o *TranscribeOptions) {
		o.BeamSize = size
	}
}

// WithBestOf sets the number of candidate sequences to generate.
//
// It only applies when sampling at a temperature above 0, not to beam search.
// Default: 5 (same as faster-whisper)
func WithBestOf(count int) Option {
	return func(o *TranscribeOptions) {
		o.BestOf = count
	}
}

// WithPatience sets the beam search patience factor.
func WithPatience(patience float32) Option {
	return func(o *TranscribeOptions) {
		o.Patience = patience
	}
}

// WithLengthPenalty sets the length penalty.
//
// Values > 1.0 favor longer sequences, < 1.0 favor shorter.
func WithLengthPenalty(penalty float32) Option {
	return func(o *TranscribeOptions) {
		o.LengthPenalty = penalty
	}
}

// WithRepetitionPenalty sets the repetition penalty.
//
// Values > 1.0 discourage repetition.
func WithRepetitionPenalty(penalty float32) Option {
	return func(o *TranscribeOptions) {
		o.RepetitionPenalty = penalty
	}
}

// WithNoRepeatNgramSize prevents n-gram repetition.
//
// Set to 0 to disable, or a positive value to prevent that size n-gram
// from being repeated.
func WithNoRepeatNgramSize(size int) Option {
	return func(o *TranscribeOptions) {
		o.NoRepeatNgramSize = size
	}
}

// WithMaxLength sets the maximum tokens per window including the prompt (1-448).
func WithMaxLength(length int) Option {
	return func(o *TranscribeOptions) {
		o.MaxLength = length
	}
}

// WithSampling enables sampling with the given top-k and temperature.
//
// When topK > 1, the model samples from the top-k tokens instead of
// using beam search. Temperature controls randomness (higher = more random).
// One attempt is made at that temperature, unless WithTemperatureFallback gives a
// list, which then sets the temperatures while topK still applies.
func WithSampling(topK int, temperature float32) Option {
	return func(o *TranscribeOptions) {
		o.SamplingTopK = topK
		o.SamplingTemperature = temperature
	}
}

// WithSuppressBlank controls blank token suppression.
func WithSuppressBlank(suppress bool) Option {
	return func(o *TranscribeOptions) {
		o.SuppressBlank = suppress
	}
}

// WithSuppressTokens sets token IDs to suppress during generation.
func WithSuppressTokens(tokens []int32) Option {
	return func(o *TranscribeOptions) {
		o.SuppressTokens = tokens
	}
}

// WithScores enables confidence score output.
func WithScores(enabled bool) Option {
	return func(o *TranscribeOptions) {
		o.ReturnScores = enabled
	}
}

// WithNoSpeechProb enables no-speech probability output.
func WithNoSpeechProb(enabled bool) Option {
	return func(o *TranscribeOptions) {
		o.ReturnNoSpeechProb = enabled
	}
}

// WithWordTimestamps enables word-level timestamp computation.
//
// When enabled, each Segment's Words field is populated with per-word timings.
func WithWordTimestamps(enabled bool) Option {
	return func(o *TranscribeOptions) {
		o.WordTimestamps = enabled
	}
}

// WithNoSpeechThreshold sets the threshold for skipping silent chunks.
//
// Chunks with no_speech_prob above this value are skipped, matching
// faster-whisper's VAD behavior. Set to 0.0 to process all chunks.
// Default: 0.6
func WithNoSpeechThreshold(threshold float32) Option {
	return func(o *TranscribeOptions) {
		o.NoSpeechThreshold = threshold
	}
}

// WithConditionOnPreviousText controls context conditioning.
//
// When enabled, previous transcribed text is used as context for
// better accuracy and consistency. Disable for independent segments.
// Default: true
func WithConditionOnPreviousText(enabled bool) Option {
	return func(o *TranscribeOptions) {
		o.ConditionOnPreviousText = enabled
	}
}

// WithCompressionRatioThreshold sets the threshold for skipping repetitive text.
//
// Chunks with compression ratio above this value are skipped or retried.
// Set to 0.0 to disable. Default: 2.4
func WithCompressionRatioThreshold(threshold float32) Option {
	return func(o *TranscribeOptions) {
		o.CompressionRatioThreshold = threshold
	}
}

// WithLogprobThreshold sets the threshold for skipping low-confidence text.
//
// Chunks with average log probability below this value are skipped or retried.
// Set to 0.0 to disable. Default: -1.0
func WithLogprobThreshold(threshold float32) Option {
	return func(o *TranscribeOptions) {
		o.LogprobThreshold = threshold
	}
}

// WithTemperatureFallback sets the temperature fallback sequence.
//
// When a chunk fails quality checks, it's retried with each temperature.
// Default: [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
// Set to a non-nil empty slice to disable fallback: one beam search attempt, or
// one sampling attempt when used with WithSampling.
func WithTemperatureFallback(temps []float32) Option {
	return func(o *TranscribeOptions) {
		o.TemperatureFallback = temps
	}
}

// WithInitialPrompt sets the initial prompt for the first window.
//
// This can help guide the model's style and vocabulary.
// The prompt should be a text string that provides context.
func WithInitialPrompt(prompt string) Option {
	return func(o *TranscribeOptions) {
		o.InitialPrompt = prompt
	}
}

// WithPrefix sets a prefix for the first window.
//
// This takes precedence over hotwords if both are set.
// The prefix is added after the timestamp token.
func WithPrefix(prefix string) Option {
	return func(o *TranscribeOptions) {
		o.Prefix = prefix
	}
}

// WithHotwords sets hint phrases for the model.
//
// Hotwords can help the model recognize specific terms or phrases.
// Has no effect if Prefix is also set.
func WithHotwords(hotwords string) Option {
	return func(o *TranscribeOptions) {
		o.Hotwords = hotwords
	}
}

// WithoutTimestamps disables timestamp generation.
//
// When enabled, only text tokens are sampled without timestamps.
func WithoutTimestamps(without bool) Option {
	return func(o *TranscribeOptions) {
		o.WithoutTimestamps = without
	}
}

// WithVADFilter enables or disables the VAD prefilter.
//
// When enabled, non-speech regions are filtered before transcription.
// This can improve quality for audio with long silences. The backend is
// selected by VADMode (Silero by default).
func WithVADFilter(enabled bool) Option {
	return func(o *TranscribeOptions) {
		o.VADFilter = enabled
	}
}

// WithVADMode selects the VAD backend (VADModeSilero or VADModeEnergy).
func WithVADMode(mode VADMode) Option {
	return func(o *TranscribeOptions) {
		o.VADMode = mode
	}
}

// WithVADModel sets the path to the Silero ONNX model (silero_vad_v6.onnx).
func WithVADModel(path string) Option {
	return func(o *TranscribeOptions) {
		o.VADModelPath = path
	}
}

// WithVADOptions configures all built-in VAD parameters.
//
// threshold: Speech threshold (default 0.5)
// minSilenceMs: Minimum silence duration before splitting (default 2000)
// minSpeechMs: Minimum speech duration (default 0)
// speechPadMs: Padding around speech chunks (default 400)
func WithVADOptions(threshold float32, minSilenceMs, minSpeechMs, speechPadMs int) Option {
	return func(o *TranscribeOptions) {
		o.VADFilter = true
		o.VADThreshold = threshold
		o.VADMinSilenceMs = minSilenceMs
		o.VADMinSpeechMs = minSpeechMs
		o.VADSpeechPadMs = speechPadMs
	}
}
