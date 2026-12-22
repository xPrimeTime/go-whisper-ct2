#include "vad_silero.h"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>

namespace whisper_ct2 {

namespace {

constexpr int kWindowSize = 512;
constexpr int kContextSize = 64;
constexpr int kStateSize = 128;
constexpr int kEncoderBatch = 10000;

// Wraps a cached Silero ONNX session and runs windowed inference.
class SileroModel {
public:
    explicit SileroModel(const std::string& path)
        : _env(ORT_LOGGING_LEVEL_ERROR, "silero_vad"), _session(nullptr) {
        Ort::SessionOptions so;
        so.SetIntraOpNumThreads(1);
        so.SetInterOpNumThreads(1);
        so.DisableCpuMemArena();
        so.SetLogSeverityLevel(4);
        _session = Ort::Session(_env, path.c_str(), so);

        Ort::AllocatorWithDefaultOptions alloc;
        for (size_t i = 0; i < _session.GetInputCount(); ++i) {
            _input_names_str.push_back(_session.GetInputNameAllocated(i, alloc).get());
        }
        for (size_t i = 0; i < _session.GetOutputCount(); ++i) {
            _output_names_str.push_back(_session.GetOutputNameAllocated(i, alloc).get());
        }
        for (auto& s : _input_names_str) _input_names.push_back(s.c_str());
        for (auto& s : _output_names_str) _output_names.push_back(s.c_str());
    }

    // Returns one speech probability per 512-sample window. `audio` length must
    // be a multiple of kWindowSize.
    std::vector<float> infer(const std::vector<float>& audio) {
        const int width = kContextSize + kWindowSize;  // 576
        const size_t num_windows = audio.size() / kWindowSize;
        std::vector<float> probs;
        probs.reserve(num_windows);

        std::vector<float> h(kStateSize, 0.0f);
        std::vector<float> c(kStateSize, 0.0f);
        auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        for (size_t b0 = 0; b0 < num_windows; b0 += kEncoderBatch) {
            const size_t bn = std::min(static_cast<size_t>(kEncoderBatch), num_windows - b0);

            std::vector<float> input(bn * width);
            for (size_t i = 0; i < bn; ++i) {
                const size_t gi = b0 + i;  // global window index
                // Context = last kContextSize samples of the previous window
                // (zeros for the very first window).
                for (int k = 0; k < kContextSize; ++k) {
                    input[i * width + k] =
                        (gi == 0) ? 0.0f
                                  : audio[(gi - 1) * kWindowSize + (kWindowSize - kContextSize) + k];
                }
                for (int k = 0; k < kWindowSize; ++k) {
                    input[i * width + kContextSize + k] = audio[gi * kWindowSize + k];
                }
            }

            std::array<int64_t, 2> in_shape{static_cast<int64_t>(bn), width};
            std::array<int64_t, 3> st_shape{1, 1, kStateSize};

            Ort::Value in_t = Ort::Value::CreateTensor<float>(
                mem, input.data(), input.size(), in_shape.data(), in_shape.size());
            Ort::Value h_t = Ort::Value::CreateTensor<float>(
                mem, h.data(), h.size(), st_shape.data(), st_shape.size());
            Ort::Value c_t = Ort::Value::CreateTensor<float>(
                mem, c.data(), c.size(), st_shape.data(), st_shape.size());

            // Feed inputs in the model's declared name order.
            std::vector<Ort::Value> inputs;
            inputs.reserve(_input_names.size());
            for (const auto& name : _input_names_str) {
                if (name == "input") {
                    inputs.push_back(std::move(in_t));
                } else if (name == "h") {
                    inputs.push_back(std::move(h_t));
                } else if (name == "c") {
                    inputs.push_back(std::move(c_t));
                } else {
                    throw std::runtime_error("Unexpected Silero VAD input: " + name);
                }
            }

            auto outputs = _session.Run(Ort::RunOptions{nullptr},
                                        _input_names.data(), inputs.data(), inputs.size(),
                                        _output_names.data(), _output_names.size());

            // Match outputs by name: with 128 windows the probabilities have as
            // many elements as each LSTM state, so size cannot tell them apart.
            const float* prob_data = nullptr;
            for (size_t o = 0; o < outputs.size(); ++o) {
                const std::string& name = _output_names_str[o];
                const float* data = outputs[o].GetTensorData<float>();
                const size_t count = outputs[o].GetTensorTypeAndShapeInfo().GetElementCount();
                const size_t expected = name == "speech_probs" ? bn : static_cast<size_t>(kStateSize);
                if (count != expected) {
                    throw std::runtime_error("Unexpected Silero VAD output size: " + name);
                }
                if (name == "speech_probs") {
                    prob_data = data;
                } else if (name == "hn") {
                    std::copy(data, data + kStateSize, h.begin());
                } else if (name == "cn") {
                    std::copy(data, data + kStateSize, c.begin());
                }
            }
            if (!prob_data) {
                throw std::runtime_error("Silero VAD produced no speech_probs output");
            }
            probs.insert(probs.end(), prob_data, prob_data + bn);
        }

        return probs;
    }

private:
    Ort::Env _env;
    Ort::Session _session;
    std::vector<std::string> _input_names_str;
    std::vector<std::string> _output_names_str;
    std::vector<const char*> _input_names;
    std::vector<const char*> _output_names;
};

SileroModel& get_model(const std::string& path) {
    static std::mutex mu;
    static std::map<std::string, std::unique_ptr<SileroModel>> cache;
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(path);
    if (it == cache.end()) {
        it = cache.emplace(path, std::make_unique<SileroModel>(path)).first;
    }
    return *it->second;
}

}  // namespace

// Port of faster-whisper's get_speech_timestamps (vad.py:45-183).
std::vector<SileroSpeechChunk> silero_get_speech_timestamps(
    const std::string& model_path,
    const std::vector<float>& audio,
    const VadOptions& opts,
    int sampling_rate
) {
    std::vector<SileroSpeechChunk> result;
    if (audio.empty()) {
        return result;
    }

    const double threshold = opts.threshold;
    const double min_speech_samples =
        static_cast<double>(sampling_rate) * opts.min_speech_duration_ms / 1000.0;
    const double speech_pad_samples =
        static_cast<double>(sampling_rate) * opts.speech_pad_ms / 1000.0;
    const double max_speech_samples =
        std::isinf(opts.max_speech_duration_s)
            ? std::numeric_limits<double>::infinity()
            : (static_cast<double>(sampling_rate) * opts.max_speech_duration_s -
               kWindowSize - 2 * speech_pad_samples);
    const double min_silence_samples =
        static_cast<double>(sampling_rate) * opts.min_silence_duration_ms / 1000.0;
    const double min_silence_samples_at_max_speech =
        static_cast<double>(sampling_rate) * 98 / 1000.0;

    const size_t audio_length = audio.size();
    double neg_threshold = opts.neg_threshold;
    if (neg_threshold < 0.0f) {
        neg_threshold = std::max(threshold - 0.15, 0.01);
    }

    // Pad audio up to a multiple of the window size, then run the model.
    std::vector<float> padded = audio;
    const size_t remainder = padded.size() % kWindowSize;
    if (remainder != 0) {
        padded.resize(padded.size() + (kWindowSize - remainder), 0.0f);
    }
    const std::vector<float> speech_probs = get_model(model_path).infer(padded);

    bool triggered = false;
    std::vector<SileroSpeechChunk> speeches;
    SileroSpeechChunk current{0, 0};
    bool have_current_start = false;

    long temp_end = 0;
    long prev_end = 0;
    long next_start = 0;

    auto pos = [&](size_t i) { return static_cast<long>(kWindowSize * i); };

    for (size_t i = 0; i < speech_probs.size(); ++i) {
        const double sp = speech_probs[i];

        if (sp >= threshold && temp_end) {
            temp_end = 0;
            if (next_start < prev_end) {
                next_start = pos(i);
            }
        }

        if (sp >= threshold && !triggered) {
            triggered = true;
            current.start = static_cast<size_t>(pos(i));
            have_current_start = true;
            continue;
        }

        if (triggered &&
            (pos(i) - static_cast<long>(current.start)) > max_speech_samples) {
            if (prev_end) {
                current.end = static_cast<size_t>(prev_end);
                speeches.push_back(current);
                current = SileroSpeechChunk{0, 0};
                have_current_start = false;
                if (next_start < prev_end) {
                    triggered = false;
                } else {
                    current.start = static_cast<size_t>(next_start);
                    have_current_start = true;
                }
                prev_end = next_start = temp_end = 0;
            } else {
                current.end = static_cast<size_t>(pos(i));
                speeches.push_back(current);
                current = SileroSpeechChunk{0, 0};
                have_current_start = false;
                prev_end = next_start = temp_end = 0;
                triggered = false;
                continue;
            }
        }

        if (sp < neg_threshold && triggered) {
            if (!temp_end) {
                temp_end = pos(i);
            }
            if (pos(i) - temp_end > min_silence_samples_at_max_speech) {
                prev_end = temp_end;
            }
            if (pos(i) - temp_end < min_silence_samples) {
                continue;
            } else {
                current.end = static_cast<size_t>(temp_end);
                if (static_cast<double>(current.end - current.start) > min_speech_samples) {
                    speeches.push_back(current);
                }
                current = SileroSpeechChunk{0, 0};
                have_current_start = false;
                prev_end = next_start = temp_end = 0;
                triggered = false;
                continue;
            }
        }
    }

    if (have_current_start &&
        static_cast<double>(audio_length - current.start) > min_speech_samples) {
        current.end = audio_length;
        speeches.push_back(current);
    }

    // Pad and merge neighbouring chunks (vad.py:161-181).
    for (size_t i = 0; i < speeches.size(); ++i) {
        if (i == 0) {
            const long s = static_cast<long>(speeches[i].start) -
                           static_cast<long>(speech_pad_samples);
            speeches[i].start = static_cast<size_t>(std::max(0L, s));
        }
        if (i != speeches.size() - 1) {
            const long silence =
                static_cast<long>(speeches[i + 1].start) - static_cast<long>(speeches[i].end);
            if (silence < 2 * speech_pad_samples) {
                speeches[i].end += static_cast<size_t>(silence / 2);
                const long ns = static_cast<long>(speeches[i + 1].start) - (silence / 2);
                speeches[i + 1].start = static_cast<size_t>(std::max(0L, ns));
            } else {
                speeches[i].end = std::min(
                    audio_length,
                    speeches[i].end + static_cast<size_t>(speech_pad_samples));
                const long ns = static_cast<long>(speeches[i + 1].start) -
                                static_cast<long>(speech_pad_samples);
                speeches[i + 1].start = static_cast<size_t>(std::max(0L, ns));
            }
        } else {
            speeches[i].end = std::min(
                audio_length,
                speeches[i].end + static_cast<size_t>(speech_pad_samples));
        }
    }

    return speeches;
}

}  // namespace whisper_ct2
