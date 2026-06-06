#ifndef WHISPER_CT2_VAD_SILERO_H
#define WHISPER_CT2_VAD_SILERO_H

#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace whisper_ct2 {

// Options for the Silero VAD, mirroring faster-whisper's VadOptions (vad.py:14-42).
struct VadOptions {
    float threshold = 0.5f;
    float neg_threshold = -1.0f;  // < 0 => auto = max(threshold - 0.15, 0.01)
    int min_speech_duration_ms = 0;
    float max_speech_duration_s = std::numeric_limits<float>::infinity();
    int min_silence_duration_ms = 2000;
    int speech_pad_ms = 400;
};

// A detected speech region in samples [start, end).
struct SileroSpeechChunk {
    size_t start;
    size_t end;
};

// Runs the bundled Silero v6 ONNX VAD over 16kHz mono audio and returns padded
// speech chunks. The ONNX session is cached per model path across calls.
// Throws std::runtime_error if the model cannot be loaded or run.
std::vector<SileroSpeechChunk> silero_get_speech_timestamps(
    const std::string& model_path,
    const std::vector<float>& audio,
    const VadOptions& opts,
    int sampling_rate = 16000);

}  // namespace whisper_ct2

#endif  // WHISPER_CT2_VAD_SILERO_H
