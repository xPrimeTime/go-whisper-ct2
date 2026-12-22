package whisper

/*
#include <whisper_ct2.h>
#include <stdlib.h>
*/
import "C"
import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"
	"unsafe"
)

// TranscribeFile transcribes audio from a file path.
//
// Supported formats include WAV, FLAC, OGG, MP3, and others supported
// by libsndfile. Audio is automatically resampled to 16kHz mono.
//
// Example:
//
//	result, err := model.TranscribeFile("audio.wav",
//	    whisper.WithLanguage("en"),
//	    whisper.WithBeamSize(5),
//	)
//	if err != nil {
//	    return err
//	}
//	fmt.Println(result.Text)
func (m *Model) TranscribeFile(path string, opts ...Option) (*Result, error) {
	if m.handle == nil {
		return nil, ErrInvalidModel
	}

	options := DefaultTranscribeOptions()
	for _, opt := range opts {
		opt(&options)
	}

	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))

	cOpts := toCOptions(&options)
	defer freeCOptions(&cOpts)

	var cResult C.whisper_result_t
	err := checkCall(func() C.whisper_error_t {
		return C.whisper_transcribe_file(m.handle, cPath, &cOpts, &cResult)
	})
	runtime.KeepAlive(m)
	if err != nil {
		return nil, err
	}
	defer C.whisper_result_free(&cResult)

	return resultFromC(&cResult), nil
}

// TranscribePCM transcribes raw PCM audio samples.
//
// The samples must be float32, mono channel, 16kHz sample rate,
// normalized to the range [-1, 1].
//
// Example:
//
//	// Assuming you have audio samples from another source
//	result, err := model.TranscribePCM(samples, whisper.WithLanguage("en"))
func (m *Model) TranscribePCM(samples []float32, opts ...Option) (*Result, error) {
	if m.handle == nil {
		return nil, ErrInvalidModel
	}
	if len(samples) == 0 {
		return nil, ErrEmptyAudio
	}

	options := DefaultTranscribeOptions()
	for _, opt := range opts {
		opt(&options)
	}

	cOpts := toCOptions(&options)
	defer freeCOptions(&cOpts)

	var cResult C.whisper_result_t
	err := checkCall(func() C.whisper_error_t {
		return C.whisper_transcribe_pcm(
			m.handle,
			(*C.float)(unsafe.Pointer(&samples[0])),
			C.size_t(len(samples)),
			&cOpts,
			&cResult,
		)
	})
	runtime.KeepAlive(m)
	if err != nil {
		return nil, err
	}
	defer C.whisper_result_free(&cResult)

	return resultFromC(&cResult), nil
}

// DetectLanguage detects the spoken language in an audio file.
//
// This method requires a multilingual model. For English-only models,
// it returns ErrNotMultilingual.
//
// Returns a slice of LanguageProb sorted by probability (highest first).
//
// Example:
//
//	probs, err := model.DetectLanguage("audio.wav")
//	if err != nil {
//	    return err
//	}
//	fmt.Println("Detected language:", probs[0].Language)
func (m *Model) DetectLanguage(path string) ([]LanguageProb, error) {
	if m.handle == nil {
		return nil, ErrInvalidModel
	}
	if !m.IsMultilingual() {
		return nil, ErrNotMultilingual
	}

	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))

	var cProbs *C.whisper_language_prob_t
	var count C.size_t

	err := checkCall(func() C.whisper_error_t {
		return C.whisper_detect_language_file(m.handle, cPath, &cProbs, &count)
	})
	runtime.KeepAlive(m)
	if err != nil {
		return nil, err
	}
	defer C.whisper_language_probs_free(cProbs, count)

	return languageProbsFromC(cProbs, int(count)), nil
}

// DetectLanguagePCM detects the spoken language from PCM samples.
//
// The samples must be float32, mono channel, 16kHz sample rate.
// Only the first 30 seconds are used for detection.
func (m *Model) DetectLanguagePCM(samples []float32) ([]LanguageProb, error) {
	if m.handle == nil {
		return nil, ErrInvalidModel
	}
	if !m.IsMultilingual() {
		return nil, ErrNotMultilingual
	}
	if len(samples) == 0 {
		return nil, ErrEmptyAudio
	}

	var cProbs *C.whisper_language_prob_t
	var count C.size_t

	err := checkCall(func() C.whisper_error_t {
		return C.whisper_detect_language_pcm(
			m.handle,
			(*C.float)(unsafe.Pointer(&samples[0])),
			C.size_t(len(samples)),
			&cProbs,
			&count,
		)
	})
	runtime.KeepAlive(m)
	if err != nil {
		return nil, err
	}
	defer C.whisper_language_probs_free(cProbs, count)

	return languageProbsFromC(cProbs, int(count)), nil
}

// toCOptions converts Go options to C options struct. Everything it points to is
// C memory (cgo forbids passing Go memory that holds Go pointers) and must be
// released with freeCOptions.
func toCOptions(opts *TranscribeOptions) C.whisper_transcribe_options_t {
	var cOpts C.whisper_transcribe_options_t
	C.whisper_transcribe_options_init(&cOpts)
	// These defaults are string constants, which freeCOptions must not free. NULL
	// means the same: detect the language, and transcribe.
	cOpts.language = nil
	cOpts.task = nil

	cOpts.beam_size = C.int32_t(opts.BeamSize)
	cOpts.best_of = C.int32_t(opts.BestOf)
	cOpts.patience = C.float(opts.Patience)
	cOpts.length_penalty = C.float(opts.LengthPenalty)
	cOpts.repetition_penalty = C.float(opts.RepetitionPenalty)
	cOpts.no_repeat_ngram_size = C.int32_t(opts.NoRepeatNgramSize)
	cOpts.max_length = C.int32_t(opts.MaxLength)
	cOpts.sampling_topk = C.int32_t(opts.SamplingTopK)
	cOpts.sampling_temperature = C.float(opts.SamplingTemperature)
	cOpts.max_initial_timestamp_index = C.int32_t(opts.MaxInitialTimestampIndex)
	cOpts.suppress_blank = C.bool(opts.SuppressBlank)
	cOpts.without_timestamps = C.bool(opts.WithoutTimestamps)
	cOpts.return_scores = C.bool(opts.ReturnScores)
	cOpts.return_no_speech_prob = C.bool(opts.ReturnNoSpeechProb)
	cOpts.word_timestamps = C.bool(opts.WordTimestamps)
	cOpts.no_speech_threshold = C.float(opts.NoSpeechThreshold)
	cOpts.condition_on_previous_text = C.bool(opts.ConditionOnPreviousText)
	cOpts.compression_ratio_threshold = C.float(opts.CompressionRatioThreshold)
	cOpts.logprob_threshold = C.float(opts.LogprobThreshold)
	cOpts.prompt_reset_on_temperature = C.float(opts.PromptResetOnTemperature)

	// VAD options
	cOpts.vad_filter = C.bool(opts.VADFilter)
	cOpts.vad_mode = C.int32_t(opts.VADMode)
	cOpts.vad_threshold = C.float(opts.VADThreshold)
	cOpts.vad_min_silence_ms = C.int32_t(opts.VADMinSilenceMs)
	cOpts.vad_min_speech_ms = C.int32_t(opts.VADMinSpeechMs)
	cOpts.vad_speech_pad_ms = C.int32_t(opts.VADSpeechPadMs)

	if opts.VADFilter && opts.VADMode == VADModeSilero {
		modelPath := opts.VADModelPath
		if modelPath == "" {
			modelPath = defaultVADModelPath()
		}
		if modelPath != "" {
			cOpts.vad_model_path = C.CString(modelPath)
		}
	}

	// A non-nil empty list disables fallback, so it must stay distinct from nil.
	if opts.TemperatureFallback != nil {
		cOpts.temperature_fallback = (*C.float)(cArray(opts.TemperatureFallback))
		cOpts.temperature_fallback_count = C.size_t(len(opts.TemperatureFallback))
	}

	if opts.Language != "" {
		cOpts.language = C.CString(opts.Language)
	}
	if opts.Task != "" {
		cOpts.task = C.CString(opts.Task)
	}
	if opts.InitialPrompt != "" {
		cOpts.initial_prompt = C.CString(opts.InitialPrompt)
	}
	if opts.Prefix != "" {
		cOpts.prefix = C.CString(opts.Prefix)
	}
	if opts.Hotwords != "" {
		cOpts.hotwords = C.CString(opts.Hotwords)
	}

	if len(opts.SuppressTokens) > 0 {
		cOpts.suppress_tokens = (*C.int32_t)(cArray(opts.SuppressTokens))
		cOpts.suppress_tokens_count = C.size_t(len(opts.SuppressTokens))
	}

	return cOpts
}

// cArray copies a slice to C memory. The result is never nil.
func cArray[T float32 | int32](values []T) unsafe.Pointer {
	size := len(values) * int(unsafe.Sizeof(T(0)))
	p := C.malloc(C.size_t(max(size, 1)))
	copy(unsafe.Slice((*T)(p), len(values)), values)
	return p
}

// freeCOptions frees the C memory allocated in toCOptions.
func freeCOptions(cOpts *C.whisper_transcribe_options_t) {
	C.free(unsafe.Pointer(cOpts.temperature_fallback))
	C.free(unsafe.Pointer(cOpts.suppress_tokens))
	if cOpts.language != nil {
		C.free(unsafe.Pointer(cOpts.language))
	}
	if cOpts.task != nil {
		C.free(unsafe.Pointer(cOpts.task))
	}
	if cOpts.initial_prompt != nil {
		C.free(unsafe.Pointer(cOpts.initial_prompt))
	}
	if cOpts.prefix != nil {
		C.free(unsafe.Pointer(cOpts.prefix))
	}
	if cOpts.hotwords != nil {
		C.free(unsafe.Pointer(cOpts.hotwords))
	}
	if cOpts.vad_model_path != nil {
		C.free(unsafe.Pointer(cOpts.vad_model_path))
	}
}

// defaultVADModelPath resolves the Silero model location: the
// WHISPER_CT2_VAD_MODEL env var, then the directory of the running executable.
// It returns "" otherwise, and the C layer then uses the copy installed with the
// library or in the source tree it was built from.
func defaultVADModelPath() string {
	if p := os.Getenv("WHISPER_CT2_VAD_MODEL"); p != "" {
		return p
	}
	if exe, err := os.Executable(); err == nil {
		p := filepath.Join(filepath.Dir(exe), "silero_vad_v6.onnx")
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	return ""
}

// resultFromC converts a C result to a Go Result.
func resultFromC(cResult *C.whisper_result_t) *Result {
	result := &Result{
		Language:            C.GoString(cResult.detected_language),
		LanguageProbability: float32(cResult.language_probability),
		Duration:            time.Duration(float64(cResult.duration) * float64(time.Second)),
	}

	segmentCount := int(cResult.segment_count)
	if segmentCount > 0 && cResult.segments != nil {
		cSegments := unsafe.Slice(cResult.segments, segmentCount)
		result.Segments = make([]Segment, segmentCount)

		texts := make([]string, segmentCount)
		for i, cs := range cSegments {
			text := C.GoString(cs.text)
			seg := Segment{
				Text:         strings.TrimSpace(text),
				Start:        time.Duration(float64(cs.start_time) * float64(time.Second)),
				End:          time.Duration(float64(cs.end_time) * float64(time.Second)),
				Score:        float32(cs.score),
				NoSpeechProb: float32(cs.no_speech_prob),
			}
			wordCount := int(cs.word_count)
			if wordCount > 0 && cs.words != nil {
				cWords := unsafe.Slice(cs.words, wordCount)
				seg.Words = make([]Word, wordCount)
				for j, cw := range cWords {
					seg.Words[j] = Word{
						Word:        C.GoString(cw.word),
						Start:       time.Duration(float64(cw.start) * float64(time.Second)),
						End:         time.Duration(float64(cw.end) * float64(time.Second)),
						Probability: float32(cw.probability),
					}
				}
			}
			result.Segments[i] = seg
			texts[i] = text
		}
		result.Text = joinSegments(texts)
	}

	return result
}

// joinSegments builds the full text from untrimmed segment texts. Whisper emits
// the separating space itself, and only for languages that use one.
func joinSegments(texts []string) string {
	return strings.TrimSpace(strings.Join(texts, ""))
}

// languageProbsFromC converts C language probabilities to Go slice.
func languageProbsFromC(cProbs *C.whisper_language_prob_t, count int) []LanguageProb {
	if count == 0 || cProbs == nil {
		return nil
	}

	probs := make([]LanguageProb, count)
	cProbsSlice := unsafe.Slice(cProbs, count)
	for i, cp := range cProbsSlice {
		probs[i] = LanguageProb{
			Language:    C.GoString(cp.language),
			Probability: float32(cp.probability),
		}
	}

	return probs
}
