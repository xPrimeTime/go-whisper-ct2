#include "whisper_ct2.h"
#include "audio_processor.h"
#include "tokenizer.h"
#ifdef WHISPER_CT2_WITH_SILERO_VAD
#include "vad_silero.h"
#endif

#include <ctranslate2/models/whisper.h>
#include <ctranslate2/storage_view.h>
#include <ctranslate2/replica_pool.h>
#include <ctranslate2/vocabulary.h>

#include <memory>
#include <vector>
#include <string>
#include <cstring>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <future>
#include <fstream>
#include <limits>
#include <chrono>
#include <cstdio>
#include <new>
#include <stdexcept>
#include <zlib.h>

using namespace whisper_ct2;

#ifndef WHISPER_CT2_CTRANSLATE2_VERSION
#define WHISPER_CT2_CTRANSLATE2_VERSION "unknown"
#endif


// Version info
static const char* VERSION = "1.2.1";

using steady_clock = std::chrono::steady_clock;

struct transcription_profile_t {
    bool enabled = false;
    const char* input_kind = "pcm";
    double input_prep_ms = 0.0;
    double vad_ms = 0.0;
    double mel_ms = 0.0;
    double chunk_prep_ms = 0.0;
    double prompt_ms = 0.0;
    double encode_ms = 0.0;
    double language_detect_ms = 0.0;
    double generate_ms = 0.0;
    double quality_eval_ms = 0.0;
    double result_process_ms = 0.0;
    double total_ms = 0.0;
    size_t chunk_count = 0;
    size_t generate_calls = 0;
    size_t fallback_attempts = 0;
    size_t speech_range_count = 0;
    size_t segment_count = 0;
};

class profile_scope_timer_t {
public:
    explicit profile_scope_timer_t(double* dest)
        : _dest(dest), _start(steady_clock::now()) {}

    ~profile_scope_timer_t() {
        if (_dest) {
            *_dest += elapsed_ms(_start);
        }
    }

    profile_scope_timer_t(const profile_scope_timer_t&) = delete;
    profile_scope_timer_t& operator=(const profile_scope_timer_t&) = delete;

private:
    static double elapsed_ms(const steady_clock::time_point& start) {
        return std::chrono::duration<double, std::milli>(steady_clock::now() - start).count();
    }

    double* _dest;
    steady_clock::time_point _start;
};

static bool profiling_enabled() {
    const char* value = std::getenv("WHISPER_CT2_PROFILE");
    return value && value[0] != '\0' && std::strcmp(value, "0") != 0;
}

static double elapsed_ms(const steady_clock::time_point& start) {
    return std::chrono::duration<double, std::milli>(steady_clock::now() - start).count();
}

static void print_profile_report(const transcription_profile_t& profile, whisper_error_t status) {
    if (!profile.enabled) {
        return;
    }

    std::fprintf(stderr, "WHISPER_CT2_PROFILE status=%d input=%s chunks=%zu generate_calls=%zu fallback_attempts=%zu speech_ranges=%zu segments=%zu\n",
                 static_cast<int>(status),
                 profile.input_kind,
                 profile.chunk_count,
                 profile.generate_calls,
                 profile.fallback_attempts,
                 profile.speech_range_count,
                 profile.segment_count);
    std::fprintf(stderr, "  total_ms=%.3f input_prep_ms=%.3f vad_ms=%.3f mel_ms=%.3f chunk_prep_ms=%.3f prompt_ms=%.3f\n",
                 profile.total_ms,
                 profile.input_prep_ms,
                 profile.vad_ms,
                 profile.mel_ms,
                 profile.chunk_prep_ms,
                 profile.prompt_ms);
    std::fprintf(stderr, "  encode_ms=%.3f language_detect_ms=%.3f generate_ms=%.3f quality_eval_ms=%.3f result_process_ms=%.3f\n",
                 profile.encode_ms,
                 profile.language_detect_ms,
                 profile.generate_ms,
                 profile.quality_eval_ms,
                 profile.result_process_ms);
}

// Internal model wrapper
struct whisper_model {
    std::unique_ptr<ctranslate2::models::Whisper> model;
    std::unique_ptr<ctranslate2::Vocabulary> vocabulary;
    std::unique_ptr<ByteLevelBPETokenizer> tokenizer;
    bool is_multilingual;
    int n_mels;
    size_t eot_token_id;  // End of text token ID for filtering
};

// Thread-local error state
thread_local whisper_error_t g_last_error = WHISPER_OK;
thread_local std::string g_last_error_message;

// Helper: Set error state
static void set_error(whisper_error_t error, const std::string& message) {
    g_last_error = error;
    g_last_error_message = message;
}

// Helper: Clear error state
static void clear_error() {
    g_last_error = WHISPER_OK;
    g_last_error_message.clear();
}

// Helper: Duplicate string (caller must free)
static char* strdup_safe(const std::string& s) {
    char* result = static_cast<char*>(malloc(s.size() + 1));
    if (result) {
        std::strcpy(result, s.c_str());
    }
    return result;
}

static std::string decode_tokens(
    const std::vector<size_t>& token_ids,
    const ByteLevelBPETokenizer& tokenizer,
    size_t eot_token_id
) {
    return tokenizer.decode(token_ids, eot_token_id);
}

// Helper: Extract language code from token like "<|en|>"
static std::string extract_language_code(const std::string& token) {
    if (token.size() > 4 && token[0] == '<' && token[1] == '|' &&
        token[token.size()-2] == '|' && token[token.size()-1] == '>') {
        return token.substr(2, token.size() - 4);
    }
    return token;
}

static std::string trim_ascii_copy(const std::string& text) {
    size_t begin = 0;
    while (begin < text.size() &&
           std::isspace(static_cast<unsigned char>(text[begin])) != 0) {
        ++begin;
    }

    size_t end = text.size();
    while (end > begin &&
           std::isspace(static_cast<unsigned char>(text[end - 1])) != 0) {
        --end;
    }

    return text.substr(begin, end - begin);
}

// Helper: Convert compute type string to enum
static ctranslate2::ComputeType parse_compute_type(const char* compute_type) {
    if (!compute_type || compute_type[0] == '\0' || std::string(compute_type) == "default") {
        return ctranslate2::ComputeType::DEFAULT;
    }
    std::string ct = compute_type;
    if (ct == "int8") return ctranslate2::ComputeType::INT8;
    if (ct == "int8_float32") return ctranslate2::ComputeType::INT8_FLOAT32;
    if (ct == "int8_float16") return ctranslate2::ComputeType::INT8_FLOAT16;
    if (ct == "int8_bfloat16") return ctranslate2::ComputeType::INT8_BFLOAT16;
    if (ct == "int16") return ctranslate2::ComputeType::INT16;
    if (ct == "float16") return ctranslate2::ComputeType::FLOAT16;
    if (ct == "bfloat16") return ctranslate2::ComputeType::BFLOAT16;
    if (ct == "float32") return ctranslate2::ComputeType::FLOAT32;
    throw std::invalid_argument("Unknown compute type '" + ct + "'");
}

// Helper: Build prompt tokens for Whisper (matching Python's get_prompt)
// Python reference: faster-whisper/transcribe.py lines 1532-1565
// previous_tokens are prior generated token IDs (text + timestamps), already
// limited by the caller's prompt_reset_since window; this function applies the
// final previous_tokens[-(max_length//2 - 1):] slice.
static std::vector<size_t> build_prompt(
    const ByteLevelBPETokenizer& tokenizer,
    const char* language,
    const char* task,
    bool is_multilingual,
    const std::vector<size_t>& previous_tokens,
    const char* hotwords,
    const char* prefix,
    bool without_timestamps,
    size_t max_length
) {
    std::vector<size_t> prompt;
    const size_t half_max = max_length >= 2 ? max_length / 2 - 1 : 0;
    const bool has_prefix = prefix && prefix[0] != '\0';
    const bool has_hotwords = hotwords && hotwords[0] != '\0';

    // Add previous tokens/hotwords with sot_prev token (Python lines 1542-1550)
    if (!previous_tokens.empty() || (has_hotwords && !has_prefix)) {
        prompt.push_back(tokenizer.start_of_prev_id());

        // Add hotwords if provided and no prefix (Python lines 1544-1548)
        if (has_hotwords && !has_prefix) {
            auto hotwords_tokens = tokenizer.encode(" " + trim_ascii_copy(hotwords));
            if (hotwords_tokens.size() >= max_length / 2) {
                hotwords_tokens.resize(half_max);
            }
            prompt.insert(prompt.end(), hotwords_tokens.begin(), hotwords_tokens.end());
        }

        // Add previous tokens, keeping only the last half_max (Python line 1550)
        if (!previous_tokens.empty()) {
            size_t begin = previous_tokens.size() > half_max
                               ? previous_tokens.size() - half_max
                               : 0;
            prompt.insert(prompt.end(),
                          previous_tokens.begin() + static_cast<std::ptrdiff_t>(begin),
                          previous_tokens.end());
        }
    }

    // Add SOT sequence (Python line 1552)
    prompt.push_back(tokenizer.start_of_transcript_id());

    // Add language token for multilingual models (Python lines 1553-1554)
    if (is_multilingual && language && std::string(language) != "auto") {
        prompt.push_back(tokenizer.token_to_id("<|" + std::string(language) + "|>"));
    }

    // Add task token. English-only models were trained without language and task
    // tokens and produce no text when given one.
    if (is_multilingual) {
        prompt.push_back(task && std::string(task) == "translate"
                             ? tokenizer.translate_id()
                             : tokenizer.transcribe_id());
    }

    // Add notimestamps if requested (Python lines 1554-1555)
    if (without_timestamps) {
        prompt.push_back(tokenizer.no_timestamps_id());
    }

    // Add prefix if provided (Python lines 1557-1563)
    if (has_prefix) {
        auto prefix_tokens = tokenizer.encode(" " + trim_ascii_copy(prefix));
        if (prefix_tokens.size() >= max_length / 2) {
            prefix_tokens.resize(half_max);
        }
        if (!without_timestamps) {
            prompt.push_back(tokenizer.timestamp_begin_id());
        }
        prompt.insert(prompt.end(), prefix_tokens.begin(), prefix_tokens.end());
    }

    if (prompt.size() > max_length) {
        throw std::invalid_argument(
            "Prompt of " + std::to_string(prompt.size()) + " tokens exceeds max_length " +
            std::to_string(max_length) + "; shorten the hotwords, prefix or initial prompt");
    }

    return prompt;
}

// Helper: Calculate compression ratio for text (matches faster-whisper)
static float calculate_compression_ratio(const std::string& text) {
    if (text.empty()) return 1.0f;

    // Use zlib compression ratio like faster-whisper does
    // compression_ratio = len(text) / len(zlib.compress(text))
    uLongf compressed_size = compressBound(text.length());
    std::vector<Bytef> compressed(compressed_size);

    int result = compress(compressed.data(), &compressed_size,
                         reinterpret_cast<const Bytef*>(text.data()), text.length());

    if (result != Z_OK) {
        return 1.0f;  // Compression failed, assume no repetition
    }

    return static_cast<float>(text.length()) / static_cast<float>(compressed_size);
}

// Helper: Calculate average log probability (matching Python's faster-whisper exactly)
// Python: cum_logprob = result.scores[0] * (seq_len ** length_penalty)
//         avg_logprob = cum_logprob / (seq_len + 1)
// Note: CTranslate2 returns cumulative logprob adjusted by length_penalty
static float calculate_avg_logprob(float score, size_t seq_len, float length_penalty) {
    if (seq_len == 0) return 0.0f;
    // CTranslate2 returns a finalized score divided by length**length_penalty.
    // Recover cumulative logprob before averaging, as faster-whisper does.
    const float cum_logprob = score * std::pow(static_cast<float>(seq_len), length_penalty);
    return cum_logprob / static_cast<float>(seq_len + 1);
}

struct sample_range_t {
    size_t start_sample;
    size_t end_sample;
};

static void trim_ascii_whitespace(std::string& text) {
    size_t begin = 0;
    while (begin < text.size() &&
           std::isspace(static_cast<unsigned char>(text[begin])) != 0) {
        ++begin;
    }

    size_t end = text.size();
    while (end > begin &&
           std::isspace(static_cast<unsigned char>(text[end - 1])) != 0) {
        --end;
    }

    if (begin == 0 && end == text.size()) {
        return;
    }
    text = text.substr(begin, end - begin);
}

// Timing constants matching faster-whisper's WhisperModel.
// Mel frames advance at hop_length/sample_rate (0.01s); timestamp tokens are in
// time_precision (0.02s) units; the encoder downsamples mel frames by input_stride.
static constexpr double TIME_PER_FRAME =
    static_cast<double>(AudioProcessor::HOP_LENGTH) / AudioProcessor::SAMPLE_RATE;  // 0.01
static constexpr double TIME_PRECISION = 0.02;
static constexpr int INPUT_STRIDE = 2;
[[maybe_unused]] static constexpr double FRAMES_PER_SECOND =
    static_cast<double>(AudioProcessor::SAMPLE_RATE) / AudioProcessor::HOP_LENGTH;  // 100

static constexpr double TOKENS_PER_SECOND =
    static_cast<double>(AudioProcessor::SAMPLE_RATE) /
    (AudioProcessor::HOP_LENGTH * INPUT_STRIDE);  // 50

// A single aligned word with timing (faster-whisper Word).
struct word_timing_t {
    std::string word;
    std::vector<size_t> tokens;
    float start = 0.0f;
    float end = 0.0f;
    float probability = 0.0f;
};

// One subsegment produced by splitting a generated token sequence on timestamps.
struct split_segment_t {
    float start;
    float end;
    std::vector<size_t> tokens;  // includes timestamp tokens; decode filters them
    std::vector<word_timing_t> words;  // populated when word_timestamps is set
};

// Port of faster-whisper's _split_segments_by_timestamps (transcribe.py:1024-1101).
// Updates `seek` (in mel frames) and reports whether the window ended on a single
// dangling timestamp.
static std::vector<split_segment_t> split_segments_by_timestamps(
    const std::vector<size_t>& tokens,
    size_t timestamp_begin,
    float time_offset,
    int segment_size,
    float segment_duration,
    int& seek,
    bool& single_timestamp_ending
) {
    std::vector<split_segment_t> current_segments;

    single_timestamp_ending =
        tokens.size() >= 2 &&
        tokens[tokens.size() - 2] < timestamp_begin &&
        tokens[tokens.size() - 1] >= timestamp_begin;

    std::vector<size_t> consecutive;
    for (size_t i = 1; i < tokens.size(); ++i) {
        if (tokens[i] >= timestamp_begin && tokens[i - 1] >= timestamp_begin) {
            consecutive.push_back(i);
        }
    }

    if (!consecutive.empty()) {
        std::vector<size_t> slices = consecutive;
        if (single_timestamp_ending) {
            slices.push_back(tokens.size());
        }

        size_t last_slice = 0;
        for (size_t current_slice : slices) {
            std::vector<size_t> sliced(tokens.begin() + static_cast<std::ptrdiff_t>(last_slice),
                                       tokens.begin() + static_cast<std::ptrdiff_t>(current_slice));
            if (!sliced.empty()) {
                // A slice can start with text (e.g. after a prefix); it then starts
                // at the window start rather than at a wrapped-around offset.
                const auto position = [timestamp_begin](size_t token) -> size_t {
                    return token >= timestamp_begin ? token - timestamp_begin : 0;
                };
                const size_t start_pos = position(sliced.front());
                const size_t end_pos = position(sliced.back());
                split_segment_t seg;
                seg.start = time_offset + static_cast<float>(start_pos * TIME_PRECISION);
                seg.end = time_offset + static_cast<float>(end_pos * TIME_PRECISION);
                seg.tokens = std::move(sliced);
                current_segments.push_back(std::move(seg));
            }
            last_slice = current_slice;
        }

        if (single_timestamp_ending) {
            seek += segment_size;
        } else {
            const size_t last_timestamp_position =
                tokens[last_slice - 1] - timestamp_begin;
            seek += static_cast<int>(last_timestamp_position) * INPUT_STRIDE;
        }
    } else {
        double duration = segment_duration;
        size_t last_ts = 0;
        bool have_ts = false;
        for (size_t token : tokens) {
            if (token >= timestamp_begin) {
                last_ts = token;
                have_ts = true;
            }
        }
        if (have_ts && last_ts != timestamp_begin) {
            duration = static_cast<double>(last_ts - timestamp_begin) * TIME_PRECISION;
        }

        split_segment_t seg;
        seg.start = time_offset;
        seg.end = time_offset + static_cast<float>(duration);
        seg.tokens = tokens;
        current_segments.push_back(std::move(seg));

        seek += segment_size;
    }

    return current_segments;
}



static std::vector<sample_range_t> detect_speech_ranges(
    const std::vector<float>& samples,
    const whisper_transcribe_options_t& opts
) {
    std::vector<sample_range_t> ranges;
    if (samples.empty()) {
        return ranges;
    }

    const size_t frame_samples = static_cast<size_t>(AudioProcessor::HOP_LENGTH);  // 10ms
    const size_t num_frames = (samples.size() + frame_samples - 1) / frame_samples;
    if (num_frames == 0) {
        return ranges;
    }

    std::vector<float> frame_rms(num_frames, 0.0f);
    for (size_t i = 0; i < num_frames; ++i) {
        const size_t frame_start = i * frame_samples;
        const size_t frame_end = std::min(frame_start + frame_samples, samples.size());
        if (frame_end <= frame_start) {
            continue;
        }

        double sum_sq = 0.0;
        for (size_t j = frame_start; j < frame_end; ++j) {
            const double value = samples[j];
            sum_sq += value * value;
        }

        const float rms = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(frame_end - frame_start)));
        frame_rms[i] = rms;
    }

    // Speech level: the loudest 300ms window, judged by its median frame so that
    // clicks and other short transients do not set the reference. Shorter windows
    // are only tried when that finds nothing, for a brief utterance in silence.
    constexpr float kSilenceRms = 3.2e-4f;  // about -70 dBFS
    float speech_rms = 0.0f;
    std::vector<float> window;
    for (size_t length : {size_t{30}, size_t{10}, size_t{1}}) {
        length = std::min(length, num_frames);
        const size_t last_start = num_frames - length;
        const size_t step = std::max<size_t>(1, length / 2);
        for (size_t start = 0;; start = std::min(start + step, last_start)) {
            const auto begin = frame_rms.begin() + static_cast<std::ptrdiff_t>(start);
            window.assign(begin, begin + static_cast<std::ptrdiff_t>(length));
            const auto mid = window.begin() + static_cast<std::ptrdiff_t>(length / 2);
            std::nth_element(window.begin(), mid, window.end());
            speech_rms = std::max(speech_rms, *mid);
            if (start == last_start) {
                break;
            }
        }
        if (speech_rms >= kSilenceRms) {
            break;
        }
    }
    if (speech_rms < kSilenceRms) {
        return ranges;
    }

    // Noise floor: the 10th percentile frame, at most 60 dB below speech.
    std::vector<float> sorted = frame_rms;
    auto p10 = sorted.begin() + static_cast<std::ptrdiff_t>(sorted.size() / 10);
    std::nth_element(sorted.begin(), p10, sorted.end());
    const float noise_rms = std::max(*p10, speech_rms * 1e-3f);

    // Place the threshold between the two on a dB scale. With under 10 dB between
    // them speech cannot be told apart by level, so keep everything.
    constexpr float kMinDynamicRange = 3.162f;  // 10 dB
    const float normalized_threshold = std::clamp(opts.vad_threshold, 0.0f, 1.0f);
    const float dynamic_range = speech_rms / noise_rms;
    const float rms_threshold = dynamic_range < kMinDynamicRange
                                    ? 0.0f
                                    : noise_rms * std::pow(dynamic_range, normalized_threshold);

    std::vector<bool> is_speech(num_frames, false);
    for (size_t i = 0; i < num_frames; ++i) {
        is_speech[i] = frame_rms[i] >= rms_threshold;
    }

    const auto ms_to_frames = [&](int32_t ms, size_t minimum) -> size_t {
        if (ms <= 0) {
            return minimum;
        }
        const double frames = (static_cast<double>(ms) / 1000.0) *
                              static_cast<double>(AudioProcessor::SAMPLE_RATE) /
                              static_cast<double>(frame_samples);
        return std::max(minimum, static_cast<size_t>(std::llround(frames)));
    };

    const size_t min_silence_frames = ms_to_frames(opts.vad_min_silence_ms, 1);
    const size_t min_speech_frames = ms_to_frames(opts.vad_min_speech_ms, 0);
    const size_t speech_pad_frames = ms_to_frames(opts.vad_speech_pad_ms, 0);

    std::vector<std::pair<size_t, size_t>> frame_ranges;
    bool in_speech = false;
    size_t start_frame = 0;
    size_t silence_run = 0;

    for (size_t i = 0; i < num_frames; ++i) {
        if (is_speech[i]) {
            if (!in_speech) {
                in_speech = true;
                start_frame = i;
            }
            silence_run = 0;
            continue;
        }

        if (!in_speech) {
            continue;
        }

        ++silence_run;
        if (silence_run >= min_silence_frames) {
            const size_t end_frame = i + 1 - silence_run;
            if (end_frame > start_frame) {
                frame_ranges.emplace_back(start_frame, end_frame);
            }
            in_speech = false;
            silence_run = 0;
        }
    }

    if (in_speech) {
        frame_ranges.emplace_back(start_frame, num_frames);
    }

    if (frame_ranges.empty()) {
        return ranges;
    }

    std::vector<std::pair<size_t, size_t>> merged_ranges;
    for (const auto& frame_range : frame_ranges) {
        if (frame_range.second <= frame_range.first) {
            continue;
        }

        const size_t speech_frames = frame_range.second - frame_range.first;
        if (min_speech_frames > 0 && speech_frames < min_speech_frames) {
            continue;
        }

        size_t padded_start = frame_range.first > speech_pad_frames
                                  ? frame_range.first - speech_pad_frames
                                  : 0;
        size_t padded_end = std::min(num_frames, frame_range.second + speech_pad_frames);
        if (padded_end <= padded_start) {
            continue;
        }

        if (!merged_ranges.empty() && padded_start <= merged_ranges.back().second) {
            merged_ranges.back().second = std::max(merged_ranges.back().second, padded_end);
        } else {
            merged_ranges.emplace_back(padded_start, padded_end);
        }
    }

    for (const auto& range : merged_ranges) {
        sample_range_t sample_range;
        sample_range.start_sample = std::min(samples.size(), range.first * frame_samples);
        sample_range.end_sample = std::min(samples.size(), range.second * frame_samples);
        if (sample_range.end_sample > sample_range.start_sample) {
            ranges.push_back(sample_range);
        }
    }

    return ranges;
}

#ifdef WHISPER_CT2_WITH_SILERO_VAD
// Path of the bundled Silero model: the caller's, else the installed copy, else
// the source tree this library was built from. Empty if none exists.
static std::string resolve_vad_model_path(const char* requested) {
    if (requested && requested[0] != '\0') {
        return requested;
    }
    for (const char* candidate : {WHISPER_CT2_VAD_MODEL_INSTALLED, WHISPER_CT2_VAD_MODEL_SOURCE}) {
        if (std::ifstream(candidate).good()) {
            return candidate;
        }
    }
    return {};
}
#endif

// Chooses the VAD backend. Silero (faster-whisper parity) is used when compiled
// in, requested, and a model is found; otherwise falls back to the energy/RMS
// VAD with a warning. A caller-supplied path that fails to load is an error.
static std::vector<sample_range_t> compute_speech_ranges(
    const std::vector<float>& samples,
    const whisper_transcribe_options_t& opts
) {
    if (opts.vad_mode == WHISPER_VAD_MODE_SILERO) {
#ifdef WHISPER_CT2_WITH_SILERO_VAD
        const std::string vad_model_path = resolve_vad_model_path(opts.vad_model_path);
        if (!vad_model_path.empty()) {
            VadOptions vopts;
            vopts.threshold = opts.vad_threshold;
            vopts.min_speech_duration_ms = opts.vad_min_speech_ms;
            vopts.min_silence_duration_ms = opts.vad_min_silence_ms;
            vopts.speech_pad_ms = opts.vad_speech_pad_ms;
            auto chunks = silero_get_speech_timestamps(
                vad_model_path, samples, vopts, AudioProcessor::SAMPLE_RATE);
            std::vector<sample_range_t> ranges;
            ranges.reserve(chunks.size());
            for (const auto& ch : chunks) {
                if (ch.end > ch.start) {
                    ranges.push_back({ch.start, std::min(samples.size(), ch.end)});
                }
            }
            return ranges;
        }
        std::fprintf(stderr,
            "WHISPER_CT2: Silero VAD requested but silero_vad_v6.onnx was not found; "
            "falling back to energy VAD.\n");
#else
        std::fprintf(stderr,
            "WHISPER_CT2: Silero VAD requested but not compiled in "
            "(WITH_SILERO_VAD=OFF); falling back to energy VAD.\n");
#endif
    }
    return detect_speech_ranges(samples, opts);
}

// Maps timestamps from VAD-collapsed audio back to original audio time.
// Port of faster-whisper's SpeechTimestampsMap (vad.py:246-286).
struct SpeechTimestampsMap {
    std::vector<double> chunk_end_sample;     // collapsed-space sample positions
    std::vector<double> total_silence_before; // seconds of silence dropped before
    double sample_rate = AudioProcessor::SAMPLE_RATE;

    static SpeechTimestampsMap build(const std::vector<sample_range_t>& ranges, double sr) {
        SpeechTimestampsMap m;
        m.sample_rate = sr;
        double previous_end = 0.0;
        double silent = 0.0;
        for (const auto& r : ranges) {
            silent += static_cast<double>(r.start_sample) - previous_end;
            previous_end = static_cast<double>(r.end_sample);
            m.chunk_end_sample.push_back(static_cast<double>(r.end_sample) - silent);
            m.total_silence_before.push_back(silent / sr);
        }
        return m;
    }

    static double round2(double x) { return std::round(x * 100.0) / 100.0; }

    size_t get_chunk_index(double time, bool is_end) const {
        if (chunk_end_sample.empty()) {
            return 0;
        }
        // Times are multiples of 10ms held as float; undo the float error first.
        const double query = std::floor(round2(time) * sample_rate + 1e-6) - (is_end ? 1.0 : 0.0);
        size_t idx = static_cast<size_t>(
            std::upper_bound(chunk_end_sample.begin(), chunk_end_sample.end(), query) -
            chunk_end_sample.begin());
        if (idx > chunk_end_sample.size() - 1) {
            idx = chunk_end_sample.size() - 1;
        }
        return idx;
    }

    double get_original_time(double time, bool is_end) const {
        if (total_silence_before.empty()) {
            return time;
        }
        return original_time_in_chunk(time, get_chunk_index(time, is_end));
    }

    double original_time_in_chunk(double time, size_t chunk) const {
        return round2(total_silence_before[chunk] + time);
    }

    // Maps a word with a single chunk, chosen by its midpoint, so that a word
    // touching a removed silence is not stretched across it.
    void restore_word(float& start, float& end) const {
        if (total_silence_before.empty()) {
            return;
        }
        // The midpoint is a multiple of 5ms; undo the float error at that precision.
        const double middle = std::round((static_cast<double>(start) + end) * 500.0) / 1000.0;
        const double query = std::floor(middle * sample_rate + 1e-6);
        const auto it = std::upper_bound(chunk_end_sample.begin(), chunk_end_sample.end(), query);
        const size_t chunk = std::min<size_t>(it - chunk_end_sample.begin(),
                                              chunk_end_sample.size() - 1);
        start = static_cast<float>(original_time_in_chunk(start, chunk));
        end = static_cast<float>(original_time_in_chunk(end, chunk));
    }
};

// Shared per-transcription decode context (avoids huge parameter lists).
struct decode_ctx_t {
    whisper_model* model;
    const whisper_transcribe_options_t* opts;
    const ctranslate2::models::WhisperOptions* base_gen_opts;
    const float* temps;
    size_t temp_count;
    bool use_logprob_threshold;
    transcription_profile_t* profile;
};

// Chosen decode result for a window after temperature fallback.
struct fallback_result_t {
    ctranslate2::models::WhisperGenerationResult result;
    float avg_logprob = 0.0f;
    float temperature = 0.0f;
    float compression_ratio = 0.0f;
    bool ok = false;
};

// Port of faster-whisper's generate_with_fallback (transcribe.py:1402-1530).
static fallback_result_t generate_with_fallback(
    decode_ctx_t& ctx,
    const ctranslate2::StorageView& encoder_output,
    const std::vector<size_t>& prompt
) {
    const auto& opts = *ctx.opts;
    fallback_result_t out;

    const bool cr_enabled = opts.compression_ratio_threshold > 0.0f;

    float best_below_logprob = -std::numeric_limits<float>::infinity();
    bool has_below = false;
    ctranslate2::models::WhisperGenerationResult below_res;
    float below_cr = 0.0f;

    float best_all_logprob = -std::numeric_limits<float>::infinity();
    bool has_all = false;
    ctranslate2::models::WhisperGenerationResult all_res;
    float all_cr = 0.0f;

    for (size_t t = 0; t < ctx.temp_count; ++t) {
        const float temperature = ctx.temps[t];
        ++ctx.profile->generate_calls;
        if (t > 0) {
            ++ctx.profile->fallback_attempts;
        }

        auto temp_opts = *ctx.base_gen_opts;
        temp_opts.return_scores = true;
        temp_opts.return_no_speech_prob = true;
        if (temperature > 0.0f) {
            temp_opts.sampling_temperature = temperature;
            temp_opts.beam_size = 1;
            temp_opts.num_hypotheses = opts.best_of;
            // Full distribution unless the caller asked for top-k sampling.
            temp_opts.sampling_topk = opts.sampling_topk != 1 ? opts.sampling_topk : 0;
        } else {
            temp_opts.beam_size = opts.beam_size;
            temp_opts.patience = opts.patience;
            temp_opts.num_hypotheses = 1;
            temp_opts.sampling_topk = 1;
            temp_opts.sampling_temperature = 1.0f;
        }

        ctranslate2::models::WhisperGenerationResult result;
        {
            profile_scope_timer_t timer(ctx.profile->enabled ? &ctx.profile->generate_ms : nullptr);
            auto futures = ctx.model->model->generate(encoder_output, {prompt}, temp_opts);
            if (futures.empty()) {
                continue;
            }
            result = futures[0].get();
        }
        if (result.sequences_ids.empty()) {
            continue;
        }

        float compression_ratio = 0.0f;
        float avg_logprob = 0.0f;
        {
            profile_scope_timer_t timer(ctx.profile->enabled ? &ctx.profile->quality_eval_ms : nullptr);
            const auto& toks = result.sequences_ids[0];
            std::string text = decode_tokens(toks, *ctx.model->tokenizer, ctx.model->eot_token_id);
            trim_ascii_whitespace(text);
            compression_ratio = calculate_compression_ratio(text);
            const size_t seq_len = toks.size();
            const float score = result.scores.empty() ? 0.0f : result.scores[0];
            avg_logprob = calculate_avg_logprob(score, seq_len, opts.length_penalty);
        }

        if (!has_all || avg_logprob > best_all_logprob) {
            best_all_logprob = avg_logprob;
            all_res = result;
            all_cr = compression_ratio;
            has_all = true;
        }

        bool needs_fallback = false;
        if (cr_enabled) {
            if (compression_ratio > opts.compression_ratio_threshold) {
                needs_fallback = true;  // too repetitive
            } else if (!has_below || avg_logprob > best_below_logprob) {
                best_below_logprob = avg_logprob;
                below_res = result;
                below_cr = compression_ratio;
                has_below = true;
            }
        }
        if (ctx.use_logprob_threshold && avg_logprob < opts.logprob_threshold) {
            needs_fallback = true;  // average log probability too low
        }
        if (opts.no_speech_threshold > 0.0f &&
            result.no_speech_prob > opts.no_speech_threshold &&
            ctx.use_logprob_threshold &&
            avg_logprob < opts.logprob_threshold) {
            needs_fallback = false;  // silence - accept it
        }

        if (!needs_fallback) {
            out.result = std::move(result);
            out.avg_logprob = avg_logprob;
            out.temperature = temperature;
            out.compression_ratio = compression_ratio;
            out.ok = true;
            return out;
        }
    }

    // All temperatures failed: pick highest avg_logprob among below-cr results,
    // else among all results; report the final temperature tried.
    if (has_below) {
        out.result = std::move(below_res);
        out.avg_logprob = best_below_logprob;
        out.compression_ratio = below_cr;
        out.ok = true;
    } else if (has_all) {
        out.result = std::move(all_res);
        out.avg_logprob = best_all_logprob;
        out.compression_ratio = all_cr;
        out.ok = true;
    }
    if (out.ok) {
        out.temperature = ctx.temps[ctx.temp_count - 1];
    }
    return out;
}

static double median_of(std::vector<double> v) {
    if (v.empty()) {
        return 0.0;
    }
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    if (n % 2 == 1) {
        return v[n / 2];
    }
    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static float round2(float x) {
    return static_cast<float>(std::round(static_cast<double>(x) * 100.0) / 100.0);
}

// Port of faster-whisper's find_alignment (transcribe.py:1698-1766) for one
// window's text tokens. Returns per-word timings (relative to the window start).
static std::vector<word_timing_t> find_alignment(
    whisper_model* model,
    const std::vector<size_t>& sot_sequence,
    const std::string& language_code,
    const std::vector<size_t>& text_tokens,
    const ctranslate2::StorageView& encoder_output,
    int num_frames,
    int median_filter_width = 7
) {
    std::vector<word_timing_t> out;
    if (text_tokens.empty()) {
        return out;
    }

    std::vector<std::vector<size_t>> batch = {text_tokens};
    std::vector<size_t> num_frames_vec = {static_cast<size_t>(num_frames)};
    auto futures = model->model->align(encoder_output, sot_sequence, batch,
                                       num_frames_vec, median_filter_width);
    if (futures.empty()) {
        return out;
    }
    auto result = futures[0].get();
    const auto& alignments = result.alignments;       // (text_index, time_index)
    const auto& probs = result.text_token_probs;
    if (alignments.empty()) {
        return out;
    }

    std::vector<size_t> tk = text_tokens;
    tk.push_back(model->tokenizer->eot_id());
    auto split = model->tokenizer->split_to_word_tokens(tk, language_code);
    const auto& words = split.first;
    const auto& word_tokens = split.second;
    const size_t n_words = word_tokens.size();
    if (n_words <= 1) {
        return out;
    }

    // word_boundaries = cumsum(len(word_tokens[:-1])) padded with leading 0.
    std::vector<size_t> boundaries(n_words, 0);
    for (size_t i = 1; i < n_words; ++i) {
        boundaries[i] = boundaries[i - 1] + word_tokens[i - 1].size();
    }

    // jump_times in seconds, one per change in text index (including the first).
    std::vector<double> jump_times;
    jump_times.reserve(alignments.size());
    for (size_t i = 0; i < alignments.size(); ++i) {
        const bool jump = (i == 0) || (alignments[i].first != alignments[i - 1].first);
        if (jump) {
            jump_times.push_back(static_cast<double>(alignments[i].second) / TOKENS_PER_SECOND);
        }
    }
    if (jump_times.empty()) {
        return out;
    }

    for (size_t w = 0; w + 1 < n_words; ++w) {  // exclude the trailing eot word
        const size_t bi = std::min(boundaries[w], jump_times.size() - 1);
        const size_t bj = std::min(boundaries[w + 1], jump_times.size() - 1);
        word_timing_t wt;
        wt.word = words[w];
        wt.tokens = word_tokens[w];
        wt.start = static_cast<float>(jump_times[bi]);
        wt.end = static_cast<float>(jump_times[bj]);
        double sum = 0.0;
        size_t cnt = 0;
        for (size_t k = boundaries[w]; k < boundaries[w + 1] && k < probs.size(); ++k) {
            sum += probs[k];
            ++cnt;
        }
        wt.probability = cnt ? static_cast<float>(sum / cnt) : 0.0f;
        out.push_back(std::move(wt));
    }
    return out;
}

// Port of faster-whisper's merge_punctuations (transcribe.py:1910-1941).
static void merge_punctuations(std::vector<word_timing_t>& alignment,
                               const std::string& prepended,
                               const std::string& appended) {
    if (alignment.size() < 2) {
        return;
    }

    long i = static_cast<long>(alignment.size()) - 2;
    long j = static_cast<long>(alignment.size()) - 1;
    while (i >= 0) {
        word_timing_t& previous = alignment[i];
        word_timing_t& following = alignment[j];
        const bool starts_space = !previous.word.empty() && previous.word.front() == ' ';
        const std::string stripped = trim_ascii_copy(previous.word);
        if (starts_space && prepended.find(stripped) != std::string::npos) {
            following.word = previous.word + following.word;
            following.tokens.insert(following.tokens.begin(),
                                    previous.tokens.begin(), previous.tokens.end());
            previous.word.clear();
            previous.tokens.clear();
        } else {
            j = i;
        }
        --i;
    }

    i = 0;
    j = 1;
    while (j < static_cast<long>(alignment.size())) {
        word_timing_t& previous = alignment[i];
        word_timing_t& following = alignment[j];
        const bool ends_space = !previous.word.empty() && previous.word.back() == ' ';
        if (!ends_space && !following.word.empty() &&
            appended.find(following.word) != std::string::npos) {
            previous.word += following.word;
            previous.tokens.insert(previous.tokens.end(),
                                   following.tokens.begin(), following.tokens.end());
            following.word.clear();
            following.tokens.clear();
        } else {
            i = j;
        }
        ++j;
    }
}

// Port of faster-whisper's add_word_timestamps (transcribe.py:1567-1696) applied
// to one window. Treats the window's subsegments as a single segment group,
// aligns once, then distributes words and adjusts subsegment boundaries.
static void add_word_timestamps_window(
    whisper_model* model,
    const std::vector<size_t>& sot_sequence,
    const std::string& language_code,
    const ctranslate2::StorageView& encoder_output,
    int num_frames,
    float time_offset,
    std::vector<split_segment_t>& current,
    double& last_speech_timestamp,
    const std::string& prepend_punct,
    const std::string& append_punct
) {
    if (current.empty()) {
        return;
    }

    const size_t eot = model->tokenizer->eot_id();
    std::vector<std::vector<size_t>> text_tokens_per_subseg;
    std::vector<size_t> text_tokens;
    for (const auto& sub : current) {
        std::vector<size_t> filtered;
        for (size_t t : sub.tokens) {
            if (t < eot) {
                filtered.push_back(t);
            }
        }
        text_tokens.insert(text_tokens.end(), filtered.begin(), filtered.end());
        text_tokens_per_subseg.push_back(std::move(filtered));
    }

    std::vector<word_timing_t> alignment = find_alignment(
        model, sot_sequence, language_code, text_tokens, encoder_output, num_frames);

    std::vector<double> nonzero_durations;
    for (const auto& w : alignment) {
        const double d = static_cast<double>(w.end) - static_cast<double>(w.start);
        if (d != 0.0) {
            nonzero_durations.push_back(d);
        }
    }
    double median_duration = nonzero_durations.empty() ? 0.0 : median_of(nonzero_durations);
    median_duration = std::min(0.7, median_duration);
    const double max_duration = median_duration * 2.0;

    // Truncate over-long words at sentence boundaries.
    static const std::vector<std::string> sentence_end_marks =
        {".", "\xE3\x80\x82", "!", "\xEF\xBC\x81", "?", "\xEF\xBC\x9F"};  // . 。 ! ！ ? ？
    auto is_sentence_end = [](const std::string& w) {
        for (const auto& m : sentence_end_marks) {
            if (w == m) return true;
        }
        return false;
    };
    if (!nonzero_durations.empty()) {
        for (size_t k = 1; k < alignment.size(); ++k) {
            if (alignment[k].end - alignment[k].start > max_duration) {
                if (is_sentence_end(alignment[k].word)) {
                    alignment[k].end = alignment[k].start + static_cast<float>(max_duration);
                } else if (is_sentence_end(alignment[k - 1].word)) {
                    alignment[k].start = alignment[k].end - static_cast<float>(max_duration);
                }
            }
        }
    }

    merge_punctuations(alignment, prepend_punct, append_punct);

    size_t word_index = 0;
    for (size_t subseg_idx = 0; subseg_idx < current.size(); ++subseg_idx) {
        split_segment_t& sub = current[subseg_idx];
        size_t saved_tokens = 0;
        std::vector<word_timing_t> words;

        while (word_index < alignment.size() &&
               saved_tokens < text_tokens_per_subseg[subseg_idx].size()) {
            const word_timing_t& timing = alignment[word_index];
            if (!timing.word.empty()) {
                word_timing_t wt;
                wt.word = timing.word;
                wt.tokens = timing.tokens;
                wt.start = round2(time_offset + timing.start);
                wt.end = round2(time_offset + timing.end);
                wt.probability = timing.probability;
                words.push_back(std::move(wt));
            }
            saved_tokens += timing.tokens.size();
            ++word_index;
        }

        if (!words.empty()) {
            // Truncate over-long first words after a pause.
            if (words[0].end - last_speech_timestamp > median_duration * 4 &&
                (words[0].end - words[0].start > max_duration ||
                 (words.size() > 1 &&
                  words[1].end - words[0].start > max_duration * 2))) {
                if (words.size() > 1 && words[1].end - words[1].start > max_duration) {
                    const float boundary = std::max(words[1].end / 2.0f,
                                                    words[1].end - static_cast<float>(max_duration));
                    words[0].end = boundary;
                    words[1].start = boundary;
                }
                words[0].start = std::max(0.0f, words[0].end - static_cast<float>(max_duration));
            }

            // Prefer segment-level start if the first word is too long.
            if (sub.start < words[0].end && sub.start - 0.5f > words[0].start) {
                words[0].start = std::max(0.0f,
                    std::min(words[0].end - static_cast<float>(median_duration), sub.start));
            } else {
                sub.start = words[0].start;
            }

            // Prefer segment-level end if the last word is too long.
            word_timing_t& last = words.back();
            if (sub.end > last.start && sub.end + 0.5f < last.end) {
                last.end = std::max(last.start + static_cast<float>(median_duration), sub.end);
            } else {
                sub.end = last.end;
            }

            last_speech_timestamp = sub.end;
        }

        sub.words = std::move(words);
    }
}

// Core seek loop over a mel matrix. Port of faster-whisper's generate_segments
// (transcribe.py:1103-1389). Appends finalized segments to all_segments. When
// time_map is non-null, segment times are mapped back to the original timeline.
static void run_generate_segments(
    decode_ctx_t& ctx,
    const std::vector<std::vector<float>>& mel,
    std::string& detected_language,
    float& language_prob,
    bool& language_checked,
    std::vector<whisper_segment_t>& all_segments,
    const SpeechTimestampsMap* time_map
) {
    whisper_model* model = ctx.model;
    const auto& opts = *ctx.opts;
    const int n_mels = model->n_mels;
    const int total_frames = mel.empty() ? 0 : static_cast<int>(mel[0].size());
    const int content_frames = total_frames - 1;  // faster-whisper drops final frame
    if (content_frames <= 0) {
        return;
    }
    const int chunk_frames = AudioProcessor::N_FRAMES_PER_CHUNK;
    const size_t timestamp_begin = model->tokenizer->timestamp_begin_id();
    const size_t max_length = static_cast<size_t>(opts.max_length);

    // Seed accumulated tokens with the initial prompt (transcribe.py:1143-1149).
    std::vector<size_t> all_tokens;
    size_t prompt_reset_since = 0;
    if (opts.initial_prompt && opts.initial_prompt[0] != '\0') {
        auto seed = model->tokenizer->encode(" " + trim_ascii_copy(opts.initial_prompt));
        all_tokens.insert(all_tokens.end(), seed.begin(), seed.end());
    }

    // Default punctuation sets, matching faster-whisper TranscriptionOptions.
    static const std::string kPrependPunct = "\"'\xE2\x80\x9C\xC2\xBF([{-";
    static const std::string kAppendPunct =
        "\"'.\xE3\x80\x82,\xEF\xBC\x8C!\xEF\xBC\x81?\xEF\xBC\x9F:\xEF\xBC\x9A\xE2\x80\x9D)]}\xE3\x80\x81";
    double last_speech_timestamp = 0.0;

    int seek = 0;
    bool first_window = true;
    while (seek < content_frames) {
        ++ctx.profile->chunk_count;
        const int segment_size = std::min(chunk_frames, content_frames - seek);
        const float time_offset = static_cast<float>(seek * TIME_PER_FRAME);
        const float segment_duration = static_cast<float>(segment_size * TIME_PER_FRAME);

        // Slice the mel window and pad/trim to a full 30s chunk.
        std::vector<std::vector<float>> chunk(n_mels);
        for (int m = 0; m < n_mels; ++m) {
            chunk[m].assign(mel[m].begin() + seek, mel[m].begin() + seek + segment_size);
        }
        std::vector<float> flat;
        {
            profile_scope_timer_t timer(ctx.profile->enabled ? &ctx.profile->chunk_prep_ms : nullptr);
            chunk = AudioProcessor::pad_or_trim(chunk, chunk_frames);
            flat = AudioProcessor::flatten(chunk);
        }
        ctranslate2::Shape shape = {1, static_cast<ctranslate2::dim_t>(n_mels),
                                    static_cast<ctranslate2::dim_t>(chunk_frames)};
        ctranslate2::StorageView features(shape, flat, ctranslate2::Device::CPU);

        decltype(model->model->encode(features, false).get()) encoder_output;
        {
            profile_scope_timer_t timer(ctx.profile->enabled ? &ctx.profile->encode_ms : nullptr);
            encoder_output = model->model->encode(features, /* to_cpu */ false).get();
        }

        if (first_window && !language_checked && model->is_multilingual) {
            profile_scope_timer_t timer(ctx.profile->enabled ? &ctx.profile->language_detect_ms : nullptr);
            auto lang_futures = model->model->detect_language(encoder_output);
            if (!lang_futures.empty()) {
                auto lang_results = lang_futures[0].get();
                if (!lang_results.empty()) {
                    detected_language = extract_language_code(lang_results[0].first);
                    language_prob = lang_results[0].second;
                }
            }
            language_checked = true;
        }

        std::vector<size_t> previous_tokens(
            all_tokens.begin() + static_cast<std::ptrdiff_t>(prompt_reset_since),
            all_tokens.end());

        std::vector<size_t> prompt;
        {
            profile_scope_timer_t timer(ctx.profile->enabled ? &ctx.profile->prompt_ms : nullptr);
            prompt = build_prompt(
                *model->tokenizer,
                detected_language.empty() ? nullptr : detected_language.c_str(),
                opts.task,
                model->is_multilingual,
                previous_tokens,
                opts.hotwords,
                (seek == 0) ? opts.prefix : nullptr,  // prefix only on first window
                opts.without_timestamps,
                max_length);
        }

        fallback_result_t fb = generate_with_fallback(ctx, encoder_output, prompt);
        if (!fb.ok || fb.result.sequences_ids.empty()) {
            seek += segment_size;
            first_window = false;
            continue;
        }

        // No-speech / voice-activity skip (transcribe.py:1215-1235).
        if (opts.no_speech_threshold > 0.0f) {
            bool should_skip = fb.result.no_speech_prob > opts.no_speech_threshold;
            if (ctx.use_logprob_threshold && fb.avg_logprob > opts.logprob_threshold) {
                should_skip = false;
            }
            if (should_skip) {
                seek += segment_size;
                first_window = false;
                continue;
            }
        }

        const std::vector<size_t>& tokens = fb.result.sequences_ids[0];
        bool single_timestamp_ending = false;
        auto current = split_segments_by_timestamps(
            tokens, timestamp_begin, time_offset, segment_size, segment_duration,
            seek, single_timestamp_ending);

        if (opts.word_timestamps) {
            std::vector<size_t> sot_sequence;
            sot_sequence.push_back(model->tokenizer->start_of_transcript_id());
            if (model->is_multilingual && !detected_language.empty() &&
                detected_language != "auto") {
                sot_sequence.push_back(
                    model->tokenizer->token_to_id("<|" + detected_language + "|>"));
            }
            if (model->is_multilingual) {
                sot_sequence.push_back(opts.task && std::string(opts.task) == "translate"
                                           ? model->tokenizer->translate_id()
                                           : model->tokenizer->transcribe_id());
            }

            add_word_timestamps_window(model, sot_sequence, detected_language,
                                       encoder_output, segment_size, time_offset,
                                       current, last_speech_timestamp,
                                       kPrependPunct, kAppendPunct);

            // Advance seek to the last word end when the window did not end on a
            // single timestamp (transcribe.py:1288-1291).
            if (!single_timestamp_ending) {
                float last_word_end = 0.0f;
                bool have_word_end = false;
                for (const auto& seg : current) {
                    if (!seg.words.empty()) {
                        last_word_end = seg.words.back().end;
                        have_word_end = true;
                    }
                }
                if (have_word_end && last_word_end > time_offset) {
                    seek = static_cast<int>(std::llround(last_word_end * FRAMES_PER_SECOND));
                }
            }
        }

        const float seg_score = opts.return_scores ? fb.avg_logprob : 0.0f;
        const float seg_nsp = opts.return_no_speech_prob ? fb.result.no_speech_prob : 0.0f;

        {
            profile_scope_timer_t timer(ctx.profile->enabled ? &ctx.profile->result_process_ms : nullptr);
            for (auto& seg : current) {
                // Keep the leading space: it is what separates segments, and
                // languages written without spaces do not have one.
                const std::string text =
                    decode_tokens(seg.tokens, *model->tokenizer, model->eot_token_id);
                if (seg.start == seg.end || trim_ascii_copy(text).empty()) {
                    continue;
                }
                all_tokens.insert(all_tokens.end(), seg.tokens.begin(), seg.tokens.end());

                float start_t = seg.start;
                float end_t = seg.end < seg.start ? seg.start : seg.end;
                if (time_map && !seg.words.empty()) {
                    for (auto& word : seg.words) {
                        time_map->restore_word(word.start, word.end);
                    }
                    start_t = seg.words.front().start;
                    end_t = seg.words.back().end;
                } else if (time_map) {
                    start_t = static_cast<float>(time_map->get_original_time(start_t, false));
                    end_t = static_cast<float>(time_map->get_original_time(end_t, true));
                }

                // Append first so the owner of all_segments frees partial results.
                all_segments.push_back(whisper_segment_t{});
                whisper_segment_t& out_seg = all_segments.back();
                out_seg.text = strdup_safe(text);
                out_seg.start_time = start_t;
                out_seg.end_time = end_t;
                out_seg.score = seg_score;
                out_seg.no_speech_prob = seg_nsp;
                out_seg.words = nullptr;
                out_seg.word_count = 0;

                if (opts.word_timestamps && !seg.words.empty()) {
                    auto* word_buf = static_cast<whisper_word_t*>(
                        malloc(seg.words.size() * sizeof(whisper_word_t)));
                    if (word_buf) {
                        out_seg.words = word_buf;
                        out_seg.word_count = seg.words.size();
                        for (size_t wi = 0; wi < seg.words.size(); ++wi) {
                            word_buf[wi].word = strdup_safe(seg.words[wi].word);
                            word_buf[wi].start = seg.words[wi].start;
                            word_buf[wi].end = seg.words[wi].end;
                            word_buf[wi].probability = seg.words[wi].probability;
                        }
                    }
                }

            }
        }

        // Reset prompt context on disabled conditioning or high temperature
        // (transcribe.py:1372-1383).
        if (!opts.condition_on_previous_text ||
            fb.temperature > opts.prompt_reset_on_temperature) {
            prompt_reset_since = all_tokens.size();
        }
        first_window = false;
    }
}

static void free_segment(whisper_segment_t& segment) {
    free(segment.text);
    if (segment.words) {
        for (size_t w = 0; w < segment.word_count; ++w) {
            free(segment.words[w].word);
        }
        free(segment.words);
    }
}

// Owns segments until they are handed to the caller's result.
struct segment_list_t {
    std::vector<whisper_segment_t> segments;

    segment_list_t() = default;
    segment_list_t(const segment_list_t&) = delete;
    segment_list_t& operator=(const segment_list_t&) = delete;
    ~segment_list_t() {
        for (auto& segment : segments) {
            free_segment(segment);
        }
    }
};

// Returns a description of the first invalid option, or an empty string. Values
// are signed here but unsigned in CTranslate2, so negatives must stop here.
static std::string validate_options(const whisper_model& model,
                                    const whisper_transcribe_options_t& opts) {
    const auto non_negative = [](float x) { return std::isfinite(x) && x >= 0.0f; };
    if (opts.beam_size < 1) return "beam_size must be at least 1";
    if (opts.best_of < 1) return "best_of must be at least 1";
    if (!(opts.patience > 0.0f) || !std::isfinite(opts.patience)) return "patience must be positive";
    if (!std::isfinite(opts.length_penalty)) return "length_penalty must be finite";
    if (!(opts.repetition_penalty > 0.0f) || !std::isfinite(opts.repetition_penalty)) {
        return "repetition_penalty must be positive";
    }
    if (opts.no_repeat_ngram_size < 0) return "no_repeat_ngram_size must not be negative";
    if (opts.max_length < 1 || opts.max_length > 448) return "max_length must be between 1 and 448";
    if (opts.sampling_topk < 0) return "sampling_topk must not be negative";
    if (!non_negative(opts.sampling_temperature)) return "sampling_temperature must not be negative";
    if (opts.max_initial_timestamp_index < 0) return "max_initial_timestamp_index must not be negative";
    if (opts.temperature_fallback) {
        for (size_t i = 0; i < opts.temperature_fallback_count; ++i) {
            if (!non_negative(opts.temperature_fallback[i])) {
                return "temperature_fallback values must not be negative";
            }
        }
    }
    if (opts.vad_filter) {
        if (!(opts.vad_threshold >= 0.0f && opts.vad_threshold <= 1.0f)) {
            return "vad_threshold must be between 0 and 1";
        }
        if (opts.vad_min_silence_ms < 0 || opts.vad_min_speech_ms < 0 || opts.vad_speech_pad_ms < 0) {
            return "VAD durations must not be negative";
        }
    }
    if (opts.task && std::strcmp(opts.task, "transcribe") != 0 &&
        std::strcmp(opts.task, "translate") != 0) {
        return std::string("unknown task '") + opts.task + "' (use transcribe or translate)";
    }
    if (model.is_multilingual && opts.language && opts.language[0] != '\0' &&
        std::strcmp(opts.language, "auto") != 0 &&
        !model.tokenizer->contains_token("<|" + std::string(opts.language) + "|>")) {
        return std::string("unknown language '") + opts.language + "'";
    }
    return {};
}

// Helper: Transcribe audio samples (core implementation)
static whisper_error_t transcribe_samples(
    whisper_model_t model,
    const std::vector<float>& samples,
    const whisper_transcribe_options_t* options,
    whisper_result_t* out_result,
    double input_prep_ms = 0.0,
    const char* input_kind = "pcm"
) {
    clear_error();
    const auto total_start = steady_clock::now();
    transcription_profile_t profile;
    profile.enabled = profiling_enabled();
    profile.input_prep_ms = input_prep_ms;
    profile.input_kind = input_kind;

    // Use default options if not provided
    whisper_transcribe_options_t opts;
    if (options) {
        opts = *options;
    } else {
        whisper_transcribe_options_init(&opts);
    }

    try {
        const std::string invalid = validate_options(*model, opts);
        if (!invalid.empty()) {
            set_error(WHISPER_ERROR_INVALID_ARGUMENT, invalid);
            return WHISPER_ERROR_INVALID_ARGUMENT;
        }

        const float duration = AudioProcessor::get_duration(samples.size());

        segment_list_t segment_list;
        std::vector<whisper_segment_t>& all_segments = segment_list.segments;

        // Build generation options
        ctranslate2::models::WhisperOptions gen_opts;
        gen_opts.beam_size = opts.beam_size;
        // Note: num_hypotheses is set dynamically in the temperature fallback loop
        gen_opts.patience = opts.patience;
        gen_opts.length_penalty = opts.length_penalty;
        gen_opts.repetition_penalty = opts.repetition_penalty;
        gen_opts.no_repeat_ngram_size = opts.no_repeat_ngram_size;
        gen_opts.max_length = opts.max_length;
        gen_opts.sampling_topk = opts.sampling_topk;
        gen_opts.sampling_temperature = opts.sampling_temperature;
        gen_opts.suppress_blank = opts.suppress_blank;
        gen_opts.return_scores = opts.return_scores;
        gen_opts.max_initial_timestamp_index = opts.max_initial_timestamp_index;
        // Auto-enable no_speech_prob if using threshold
        gen_opts.return_no_speech_prob = opts.return_no_speech_prob || (opts.no_speech_threshold > 0.0f);

        if (opts.suppress_tokens && opts.suppress_tokens_count > 0) {
            gen_opts.suppress_tokens.assign(
                opts.suppress_tokens,
                opts.suppress_tokens + opts.suppress_tokens_count
            );
        }

        // Detect language if needed
        std::string detected_language;
        float language_prob = 0.0f;
        const bool auto_language = !opts.language || opts.language[0] == '\0' ||
                                   std::string(opts.language) == "auto";
        bool language_checked = false;

        if (!model->is_multilingual) {
            // Match faster-whisper: English-only models always use "en".
            detected_language = "en";
            language_prob = 1.0f;
            language_checked = true;
        } else if (!auto_language) {
            detected_language = opts.language;
            language_prob = 1.0f;
            language_checked = true;
        }

        const bool use_logprob_threshold = opts.logprob_threshold != 0.0f;

        // An explicit list wins. Otherwise sampling makes one attempt at its own
        // temperature, an empty list one beam search, and NULL the default ladder.
        std::vector<float> temps;
        if (opts.temperature_fallback && opts.temperature_fallback_count > 0) {
            temps.assign(opts.temperature_fallback,
                         opts.temperature_fallback + opts.temperature_fallback_count);
        } else if (opts.sampling_topk != 1) {
            temps = {opts.sampling_temperature};
        } else if (opts.temperature_fallback) {
            temps = {0.0f};
        } else {
            temps = {0.0f, 0.2f, 0.4f, 0.6f, 0.8f, 1.0f};
        }

        decode_ctx_t ctx;
        ctx.model = model;
        ctx.opts = &opts;
        ctx.base_gen_opts = &gen_opts;
        ctx.temps = temps.data();
        ctx.temp_count = temps.size();
        ctx.use_logprob_threshold = use_logprob_threshold;
        ctx.profile = &profile;

        if (!opts.vad_filter) {
            std::vector<std::vector<float>> mel;
            {
                profile_scope_timer_t timer(profile.enabled ? &profile.mel_ms : nullptr);
                mel = AudioProcessor::compute_mel_spectrogram(samples, model->n_mels);
            }
            run_generate_segments(ctx, mel, detected_language, language_prob,
                                  language_checked, all_segments, nullptr);
        } else {
            std::vector<sample_range_t> speech_ranges;
            {
                profile_scope_timer_t timer(profile.enabled ? &profile.vad_ms : nullptr);
                speech_ranges = compute_speech_ranges(samples, opts);
            }
            profile.speech_range_count = speech_ranges.size();

            // Collapse speech ranges into one contiguous buffer, remembering the
            // dropped silence so segment timestamps can be restored afterwards.
            size_t total = 0;
            for (const auto& r : speech_ranges) {
                total += r.end_sample - r.start_sample;
            }
            std::vector<float> collapsed;
            collapsed.reserve(total);
            for (const auto& r : speech_ranges) {
                collapsed.insert(collapsed.end(),
                                 samples.begin() + static_cast<std::ptrdiff_t>(r.start_sample),
                                 samples.begin() + static_cast<std::ptrdiff_t>(r.end_sample));
            }

            if (!collapsed.empty()) {
                SpeechTimestampsMap map =
                    SpeechTimestampsMap::build(speech_ranges, AudioProcessor::SAMPLE_RATE);
                std::vector<std::vector<float>> mel;
                {
                    profile_scope_timer_t timer(profile.enabled ? &profile.mel_ms : nullptr);
                    mel = AudioProcessor::compute_mel_spectrogram(collapsed, model->n_mels);
                }
                run_generate_segments(ctx, mel, detected_language, language_prob,
                                      language_checked, all_segments, &map);
            }
        }

        // Populate result
        out_result->detected_language = strdup_safe(detected_language);
        out_result->language_probability = language_prob;
        out_result->duration = duration;
        out_result->segment_count = all_segments.size();
        profile.segment_count = all_segments.size();

        if (!all_segments.empty()) {
            out_result->segments = static_cast<whisper_segment_t*>(
                malloc(all_segments.size() * sizeof(whisper_segment_t))
            );
            if (!out_result->segments) {
                whisper_result_free(out_result);
                set_error(WHISPER_ERROR_OUT_OF_MEMORY, "Failed to allocate segments");
                return WHISPER_ERROR_OUT_OF_MEMORY;
            }
            std::copy(all_segments.begin(), all_segments.end(), out_result->segments);
            all_segments.clear();  // now owned by out_result
        } else {
            out_result->segments = nullptr;
        }

        profile.total_ms = elapsed_ms(total_start);
        print_profile_report(profile, WHISPER_OK);
        return WHISPER_OK;

    } catch (const std::bad_alloc&) {
        set_error(WHISPER_ERROR_OUT_OF_MEMORY, "Out of memory during transcription");
        return WHISPER_ERROR_OUT_OF_MEMORY;
    } catch (const std::exception& e) {
        set_error(WHISPER_ERROR_TRANSCRIPTION_FAILED, e.what());
        profile.total_ms = elapsed_ms(total_start);
        print_profile_report(profile, WHISPER_ERROR_TRANSCRIPTION_FAILED);
        return WHISPER_ERROR_TRANSCRIPTION_FAILED;
    }
}

// ============================================================================
// C API Implementation
// ============================================================================

extern "C" {

const char* whisper_error_message(whisper_error_t error) {
    switch (error) {
        case WHISPER_OK: return "Success";
        case WHISPER_ERROR_INVALID_ARGUMENT: return "Invalid argument";
        case WHISPER_ERROR_MODEL_NOT_FOUND: return "Model not found";
        case WHISPER_ERROR_MODEL_LOAD_FAILED: return "Failed to load model";
        case WHISPER_ERROR_AUDIO_LOAD_FAILED: return "Failed to load audio";
        case WHISPER_ERROR_TRANSCRIPTION_FAILED: return "Transcription failed";
        case WHISPER_ERROR_OUT_OF_MEMORY: return "Out of memory";
        case WHISPER_ERROR_INVALID_MODEL: return "Invalid model handle";
        case WHISPER_ERROR_NOT_MULTILINGUAL: return "Model is not multilingual";
        case WHISPER_ERROR_UNSUPPORTED_AUDIO_FORMAT: return "Unsupported audio format";
        case WHISPER_ERROR_INTERNAL: return "Internal error";
        default: return "Unknown error";
    }
}

whisper_error_t whisper_get_last_error(void) {
    return g_last_error;
}

const char* whisper_get_last_error_message(void) {
    return g_last_error_message.c_str();
}

void whisper_clear_error(void) {
    clear_error();
}

void whisper_model_config_init(whisper_model_config_t* config) {
    if (config) {
        config->device = "cpu";
        config->compute_type = "default";
        config->inter_threads = 1;
        config->intra_threads = 0;  // Auto
    }
}

whisper_error_t whisper_model_load(
    const char* model_path,
    const whisper_model_config_t* config,
    whisper_model_t* out_model
) {
    clear_error();

    if (!model_path || !out_model) {
        set_error(WHISPER_ERROR_INVALID_ARGUMENT, "Null argument");
        return WHISPER_ERROR_INVALID_ARGUMENT;
    }

    if (config && config->device && config->device[0] != '\0' &&
        std::strcmp(config->device, "cpu") != 0) {
        set_error(WHISPER_ERROR_INVALID_ARGUMENT,
                  std::string("Unsupported device '") + config->device + "' (only cpu is supported)");
        return WHISPER_ERROR_INVALID_ARGUMENT;
    }

    try {
        const std::string model_dir = model_path;
        if (!std::ifstream(model_dir + "/model.bin").good()) {
            set_error(WHISPER_ERROR_MODEL_NOT_FOUND, "No readable model.bin in '" + model_dir + "'");
            return WHISPER_ERROR_MODEL_NOT_FOUND;
        }

        auto model = std::make_unique<whisper_model>();

        // Parse configuration
        ctranslate2::ComputeType compute_type = ctranslate2::ComputeType::DEFAULT;
        size_t inter_threads = 1;
        size_t intra_threads = 0;

        if (config) {
            try {
                compute_type = parse_compute_type(config->compute_type);
            } catch (const std::invalid_argument& e) {
                set_error(WHISPER_ERROR_INVALID_ARGUMENT, e.what());
                return WHISPER_ERROR_INVALID_ARGUMENT;
            }
            inter_threads = config->inter_threads > 0 ? config->inter_threads : 1;
            intra_threads = config->intra_threads >= 0 ? config->intra_threads : 0;
        }

        // As in the Python binding, inter_threads is the number of workers and
        // intra_threads the OpenMP threads each one uses. Workers share weights.
        ctranslate2::ReplicaPoolConfig pool_config;
        pool_config.num_threads_per_replica = intra_threads;

        ctranslate2::models::ModelLoader loader(model_dir);
        loader.device = ctranslate2::Device::CPU;
        loader.compute_type = compute_type;
        loader.num_replicas_per_device = inter_threads;

        model->model = std::make_unique<ctranslate2::models::Whisper>(loader, pool_config);

        model->is_multilingual = model->model->is_multilingual();
        model->n_mels = model->model->n_mels();

        // Load vocabulary from model directory (Python-free!)
        // Current converters write vocabulary.json (large-v3), older ones vocabulary.txt.
        std::ifstream vocab_json(model_dir + "/vocabulary.json");
        std::ifstream vocab_text(model_dir + "/vocabulary.txt");
        if (vocab_json.is_open()) {
            model->vocabulary = std::make_unique<ctranslate2::Vocabulary>(
                ctranslate2::Vocabulary::from_json_file(vocab_json));
        } else if (vocab_text.is_open()) {
            model->vocabulary = std::make_unique<ctranslate2::Vocabulary>(
                ctranslate2::Vocabulary::from_text_file(vocab_text));
        } else {
            set_error(WHISPER_ERROR_MODEL_LOAD_FAILED,
                     "No vocabulary.json or vocabulary.txt in '" + model_dir + "'");
            return WHISPER_ERROR_MODEL_LOAD_FAILED;
        }

        std::string tokenizer_file_path = std::string(model_path) + "/tokenizer.json";
        model->tokenizer = std::make_unique<ByteLevelBPETokenizer>(
            ByteLevelBPETokenizer::load(tokenizer_file_path, *model->vocabulary)
        );

        // Store EOT token ID for filtering (matching Python's approach)
        // Whisper uses token 50257 as EOT (<|endoftext|>)
        model->eot_token_id = model->tokenizer->token_to_id("<|endoftext|>");

        *out_model = model.release();
        return WHISPER_OK;

    } catch (const std::exception& e) {
        set_error(WHISPER_ERROR_MODEL_LOAD_FAILED, e.what());
        return WHISPER_ERROR_MODEL_LOAD_FAILED;
    }
}

void whisper_model_free(whisper_model_t model) {
    delete model;
}

bool whisper_model_is_multilingual(whisper_model_t model) {
    return model ? model->is_multilingual : false;
}

int32_t whisper_model_n_mels(whisper_model_t model) {
    return model ? model->n_mels : 0;
}

int32_t whisper_model_num_workers(whisper_model_t model) {
    return model ? static_cast<int32_t>(model->model->num_replicas()) : 0;
}

void whisper_transcribe_options_init(whisper_transcribe_options_t* options) {
    if (options) {
        options->beam_size = 5;
        options->best_of = 5;  // Match faster-whisper default
        options->patience = 1.0f;
        options->length_penalty = 1.0f;
        options->repetition_penalty = 1.0f;
        options->no_repeat_ngram_size = 0;
        options->max_length = 448;
        options->sampling_topk = 1;
        options->sampling_temperature = 1.0f;
        options->max_initial_timestamp_index = 50;
        options->suppress_blank = true;
        options->without_timestamps = false;  // New: get timestamps by default
        options->suppress_tokens = nullptr;
        options->suppress_tokens_count = 0;
        options->language = "auto";
        options->task = "transcribe";
        // New prompt options
        options->initial_prompt = nullptr;
        options->prefix = nullptr;
        options->hotwords = nullptr;
        options->return_scores = false;
        options->return_no_speech_prob = false;
        options->word_timestamps = false;
        options->no_speech_threshold = 0.6f;  // Match faster-whisper default
        options->condition_on_previous_text = true;
        options->compression_ratio_threshold = 2.4f;  // Match faster-whisper default
        options->logprob_threshold = -1.0f;  // Match faster-whisper default
        options->prompt_reset_on_temperature = 0.5f;  // Match faster-whisper default
        options->temperature_fallback = nullptr;  // Use default array if nullptr
        options->temperature_fallback_count = 0;
        // VAD options
        options->vad_filter = false;
        options->vad_mode = WHISPER_VAD_MODE_SILERO;  // Match faster-whisper (Silero)
        options->vad_model_path = nullptr;
        options->vad_threshold = 0.5f;
        options->vad_min_silence_ms = 2000;
        options->vad_min_speech_ms = 0;
        options->vad_speech_pad_ms = 400;
    }
}

void whisper_result_free(whisper_result_t* result) {
    if (result) {
        free(result->detected_language);
        result->detected_language = nullptr;

        if (result->segments) {
            for (size_t i = 0; i < result->segment_count; ++i) {
                free_segment(result->segments[i]);
            }
            free(result->segments);
            result->segments = nullptr;
        }
        result->segment_count = 0;
    }
}

whisper_error_t whisper_transcribe_file(
    whisper_model_t model,
    const char* audio_path,
    const whisper_transcribe_options_t* options,
    whisper_result_t* out_result
) {
    clear_error();

    if (!model) {
        set_error(WHISPER_ERROR_INVALID_MODEL, "Null model handle");
        return WHISPER_ERROR_INVALID_MODEL;
    }
    if (!audio_path || !out_result) {
        set_error(WHISPER_ERROR_INVALID_ARGUMENT, "Null argument");
        return WHISPER_ERROR_INVALID_ARGUMENT;
    }

    // Initialize result
    std::memset(out_result, 0, sizeof(*out_result));

    try {
        // Load audio
        const auto load_start = steady_clock::now();
        auto samples = AudioProcessor::load_audio(audio_path);
        return transcribe_samples(
            model,
            samples,
            options,
            out_result,
            elapsed_ms(load_start),
            "file"
        );

    } catch (const std::exception& e) {
        set_error(WHISPER_ERROR_AUDIO_LOAD_FAILED, e.what());
        return WHISPER_ERROR_AUDIO_LOAD_FAILED;
    }
}

whisper_error_t whisper_transcribe_pcm(
    whisper_model_t model,
    const float* samples,
    size_t sample_count,
    const whisper_transcribe_options_t* options,
    whisper_result_t* out_result
) {
    clear_error();

    if (!model) {
        set_error(WHISPER_ERROR_INVALID_MODEL, "Null model handle");
        return WHISPER_ERROR_INVALID_MODEL;
    }
    if (!samples || !out_result) {
        set_error(WHISPER_ERROR_INVALID_ARGUMENT, "Null argument");
        return WHISPER_ERROR_INVALID_ARGUMENT;
    }
    if (sample_count == 0) {
        set_error(WHISPER_ERROR_INVALID_ARGUMENT, "Empty audio");
        return WHISPER_ERROR_INVALID_ARGUMENT;
    }

    // Initialize result
    std::memset(out_result, 0, sizeof(*out_result));

    try {
        // Copy samples and transcribe
        const auto copy_start = steady_clock::now();
        std::vector<float> audio(samples, samples + sample_count);
        return transcribe_samples(
            model,
            audio,
            options,
            out_result,
            elapsed_ms(copy_start),
            "pcm"
        );
    } catch (const std::exception& e) {
        set_error(WHISPER_ERROR_OUT_OF_MEMORY, e.what());
        return WHISPER_ERROR_OUT_OF_MEMORY;
    }
}

whisper_error_t whisper_detect_language_file(
    whisper_model_t model,
    const char* audio_path,
    whisper_language_prob_t** out_probs,
    size_t* out_count
) {
    clear_error();

    if (!model) {
        set_error(WHISPER_ERROR_INVALID_MODEL, "Null model handle");
        return WHISPER_ERROR_INVALID_MODEL;
    }
    if (!audio_path || !out_probs || !out_count) {
        set_error(WHISPER_ERROR_INVALID_ARGUMENT, "Null argument");
        return WHISPER_ERROR_INVALID_ARGUMENT;
    }
    if (!model->is_multilingual) {
        set_error(WHISPER_ERROR_NOT_MULTILINGUAL, "Model is not multilingual");
        return WHISPER_ERROR_NOT_MULTILINGUAL;
    }

    try {
        // Load audio
        auto samples = AudioProcessor::load_audio(audio_path);

        // Compute mel spectrogram (first 30 seconds only)
        if (samples.size() > static_cast<size_t>(AudioProcessor::N_SAMPLES_PER_CHUNK)) {
            samples.resize(AudioProcessor::N_SAMPLES_PER_CHUNK);
        }
        auto mel = AudioProcessor::compute_mel_spectrogram(samples, model->n_mels);
        mel = AudioProcessor::pad_or_trim(mel, AudioProcessor::N_FRAMES_PER_CHUNK);

        // Create StorageView
        auto flat = AudioProcessor::flatten(mel);
        ctranslate2::Shape shape = {1, static_cast<ctranslate2::dim_t>(model->n_mels),
                                    static_cast<ctranslate2::dim_t>(AudioProcessor::N_FRAMES_PER_CHUNK)};
        ctranslate2::StorageView features(shape, flat, ctranslate2::Device::CPU);

        // Detect language
        auto lang_futures = model->model->detect_language(features);

        if (lang_futures.empty()) {
            *out_probs = nullptr;
            *out_count = 0;
            return WHISPER_OK;
        }

        auto probs = lang_futures[0].get();
        if (probs.empty()) {
            *out_probs = nullptr;
            *out_count = 0;
            return WHISPER_OK;
        }
        *out_count = probs.size();
        *out_probs = static_cast<whisper_language_prob_t*>(
            malloc(probs.size() * sizeof(whisper_language_prob_t))
        );

        if (!*out_probs) {
            set_error(WHISPER_ERROR_OUT_OF_MEMORY, "Failed to allocate language probabilities");
            return WHISPER_ERROR_OUT_OF_MEMORY;
        }

        for (size_t i = 0; i < probs.size(); ++i) {
            (*out_probs)[i].language = strdup_safe(extract_language_code(probs[i].first));
            (*out_probs)[i].probability = probs[i].second;
        }

        return WHISPER_OK;

    } catch (const std::exception& e) {
        set_error(WHISPER_ERROR_AUDIO_LOAD_FAILED, e.what());
        return WHISPER_ERROR_AUDIO_LOAD_FAILED;
    }
}

whisper_error_t whisper_detect_language_pcm(
    whisper_model_t model,
    const float* samples,
    size_t sample_count,
    whisper_language_prob_t** out_probs,
    size_t* out_count
) {
    clear_error();

    if (!model) {
        set_error(WHISPER_ERROR_INVALID_MODEL, "Null model handle");
        return WHISPER_ERROR_INVALID_MODEL;
    }
    if (!samples || sample_count == 0 || !out_probs || !out_count) {
        set_error(WHISPER_ERROR_INVALID_ARGUMENT, "Null or empty argument");
        return WHISPER_ERROR_INVALID_ARGUMENT;
    }
    if (!model->is_multilingual) {
        set_error(WHISPER_ERROR_NOT_MULTILINGUAL, "Model is not multilingual");
        return WHISPER_ERROR_NOT_MULTILINGUAL;
    }

    try {
        // Copy samples (limit to first 30 seconds)
        size_t max_samples = static_cast<size_t>(AudioProcessor::N_SAMPLES_PER_CHUNK);
        size_t actual_samples = std::min(sample_count, max_samples);
        std::vector<float> audio(samples, samples + actual_samples);

        // Compute mel spectrogram
        auto mel = AudioProcessor::compute_mel_spectrogram(audio, model->n_mels);
        mel = AudioProcessor::pad_or_trim(mel, AudioProcessor::N_FRAMES_PER_CHUNK);

        // Create StorageView
        auto flat = AudioProcessor::flatten(mel);
        ctranslate2::Shape shape = {1, static_cast<ctranslate2::dim_t>(model->n_mels),
                                    static_cast<ctranslate2::dim_t>(AudioProcessor::N_FRAMES_PER_CHUNK)};
        ctranslate2::StorageView features(shape, flat, ctranslate2::Device::CPU);

        // Detect language
        auto lang_futures = model->model->detect_language(features);

        if (lang_futures.empty()) {
            *out_probs = nullptr;
            *out_count = 0;
            return WHISPER_OK;
        }

        auto probs = lang_futures[0].get();
        if (probs.empty()) {
            *out_probs = nullptr;
            *out_count = 0;
            return WHISPER_OK;
        }
        *out_count = probs.size();
        *out_probs = static_cast<whisper_language_prob_t*>(
            malloc(probs.size() * sizeof(whisper_language_prob_t))
        );

        if (!*out_probs) {
            set_error(WHISPER_ERROR_OUT_OF_MEMORY, "Failed to allocate language probabilities");
            return WHISPER_ERROR_OUT_OF_MEMORY;
        }

        for (size_t i = 0; i < probs.size(); ++i) {
            (*out_probs)[i].language = strdup_safe(extract_language_code(probs[i].first));
            (*out_probs)[i].probability = probs[i].second;
        }

        return WHISPER_OK;

    } catch (const std::exception& e) {
        set_error(WHISPER_ERROR_TRANSCRIPTION_FAILED, e.what());
        return WHISPER_ERROR_TRANSCRIPTION_FAILED;
    }
}

void whisper_language_probs_free(whisper_language_prob_t* probs, size_t count) {
    if (probs) {
        for (size_t i = 0; i < count; ++i) {
            free(probs[i].language);
        }
        free(probs);
    }
}

whisper_error_t whisper_compute_mel_file(
    const char* audio_path,
    int32_t n_mels,
    float** out_features,
    size_t* out_n_mels,
    size_t* out_n_frames
) {
    clear_error();

    if (!audio_path || !out_features || !out_n_mels || !out_n_frames) {
        set_error(WHISPER_ERROR_INVALID_ARGUMENT, "Null argument");
        return WHISPER_ERROR_INVALID_ARGUMENT;
    }
    if (n_mels != 80 && n_mels != 128) {
        set_error(WHISPER_ERROR_INVALID_ARGUMENT, "n_mels must be 80 or 128");
        return WHISPER_ERROR_INVALID_ARGUMENT;
    }

    *out_features = nullptr;
    *out_n_mels = 0;
    *out_n_frames = 0;

    try {
        auto samples = AudioProcessor::load_audio(audio_path);
        auto mel = AudioProcessor::compute_mel_spectrogram(samples, static_cast<int>(n_mels));
        if (mel.empty()) {
            *out_n_mels = static_cast<size_t>(n_mels);
            *out_n_frames = 0;
            return WHISPER_OK;
        }

        const size_t rows = mel.size();
        const size_t cols = mel[0].size();
        auto flat = AudioProcessor::flatten(mel);
        float* buffer = static_cast<float*>(malloc(flat.size() * sizeof(float)));
        if (!buffer) {
            set_error(WHISPER_ERROR_OUT_OF_MEMORY, "Failed to allocate mel feature buffer");
            return WHISPER_ERROR_OUT_OF_MEMORY;
        }

        std::memcpy(buffer, flat.data(), flat.size() * sizeof(float));
        *out_features = buffer;
        *out_n_mels = rows;
        *out_n_frames = cols;

        return WHISPER_OK;

    } catch (const std::exception& e) {
        set_error(WHISPER_ERROR_AUDIO_LOAD_FAILED, e.what());
        return WHISPER_ERROR_AUDIO_LOAD_FAILED;
    }
}

whisper_error_t whisper_tokenize_text(
    whisper_model_t model,
    const char* text,
    uint32_t** out_tokens,
    size_t* out_count
) {
    clear_error();

    if (!model) {
        set_error(WHISPER_ERROR_INVALID_MODEL, "Null model handle");
        return WHISPER_ERROR_INVALID_MODEL;
    }
    if (!text || !out_tokens || !out_count) {
        set_error(WHISPER_ERROR_INVALID_ARGUMENT, "Null argument");
        return WHISPER_ERROR_INVALID_ARGUMENT;
    }

    *out_tokens = nullptr;
    *out_count = 0;

    try {
        const auto ids = model->tokenizer->encode(text);
        auto* buffer = static_cast<uint32_t*>(malloc(ids.size() * sizeof(uint32_t)));
        if (!buffer && !ids.empty()) {
            set_error(WHISPER_ERROR_OUT_OF_MEMORY, "Failed to allocate token buffer");
            return WHISPER_ERROR_OUT_OF_MEMORY;
        }

        for (size_t i = 0; i < ids.size(); ++i) {
            buffer[i] = static_cast<uint32_t>(ids[i]);
        }

        *out_tokens = buffer;
        *out_count = ids.size();
        return WHISPER_OK;
    } catch (const std::exception& e) {
        set_error(WHISPER_ERROR_INTERNAL, e.what());
        return WHISPER_ERROR_INTERNAL;
    }
}

whisper_error_t whisper_decode_tokens(
    whisper_model_t model,
    const uint32_t* tokens,
    size_t token_count,
    char** out_text
) {
    clear_error();

    if (!model) {
        set_error(WHISPER_ERROR_INVALID_MODEL, "Null model handle");
        return WHISPER_ERROR_INVALID_MODEL;
    }
    if ((!tokens && token_count > 0) || !out_text) {
        set_error(WHISPER_ERROR_INVALID_ARGUMENT, "Null argument");
        return WHISPER_ERROR_INVALID_ARGUMENT;
    }

    *out_text = nullptr;

    try {
        std::vector<size_t> ids(token_count);
        for (size_t i = 0; i < token_count; ++i) {
            ids[i] = tokens[i];
        }

        auto decoded = model->tokenizer->decode(ids, model->eot_token_id);
        *out_text = strdup_safe(decoded);
        if (!*out_text) {
            set_error(WHISPER_ERROR_OUT_OF_MEMORY, "Failed to allocate decoded text");
            return WHISPER_ERROR_OUT_OF_MEMORY;
        }
        return WHISPER_OK;
    } catch (const std::exception& e) {
        set_error(WHISPER_ERROR_INTERNAL, e.what());
        return WHISPER_ERROR_INTERNAL;
    }
}

void whisper_buffer_free(void* ptr) {
    free(ptr);
}

void whisper_string_free(char* ptr) {
    free(ptr);
}

const char* whisper_ct2_version(void) {
    return VERSION;
}

const char* whisper_ct2_ctranslate2_version(void) {
    return WHISPER_CT2_CTRANSLATE2_VERSION;
}

const char* whisper_ct2_supported_audio_formats(void) {
    return "wav,flac,ogg,mp3,aiff,au";
}

} // extern "C"
