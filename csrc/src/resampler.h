#ifndef WHISPER_CT2_RESAMPLER_H
#define WHISPER_CT2_RESAMPLER_H

#include <vector>

namespace whisper_ct2 {

// Converts mono audio between sample rates with a Kaiser-windowed sinc filter. The filter
// has the same design as FFmpeg's default resampler, which faster-whisper uses, so both
// produce nearly the same samples.
std::vector<float> resample(const std::vector<float>& input, int input_rate, int output_rate);

} // namespace whisper_ct2

#endif // WHISPER_CT2_RESAMPLER_H
