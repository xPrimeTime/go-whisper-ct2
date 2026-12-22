#include "resampler.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>

namespace whisper_ct2 {

namespace {

// FFmpeg's defaults: 32 taps at full bandwidth, 97% of the lower Nyquist frequency.
constexpr double kPi = 3.14159265358979323846;
constexpr double kBaseTaps = 32.0;
constexpr double kCutoff = 0.97;
constexpr double kKaiserBeta = 9.0;

// Modified Bessel function of the first kind, order 0.
double bessel_i0(double x) {
    const double quarter = x * x / 4.0;
    double term = 1.0;
    double sum = 1.0;
    for (int k = 1; term > sum * 1e-17; ++k) {
        term *= quarter / (static_cast<double>(k) * k);
        sum += term;
    }
    return sum;
}

// One filter per output phase, each normalized to unit gain.
std::vector<float> build_filters(int64_t phases, int64_t taps, double factor) {
    std::vector<float> filters(static_cast<size_t>(phases * taps));
    std::vector<double> row(static_cast<size_t>(taps));
    const int64_t center = (taps - 1) / 2;
    for (int64_t phase = 0; phase < phases; ++phase) {
        double sum = 0.0;
        for (int64_t i = 0; i < taps; ++i) {
            const double offset =
                static_cast<double>(i - center) - static_cast<double>(phase) / phases;
            const double x = kPi * offset * factor;
            const double w = 2.0 * offset / taps;
            const double sinc = x == 0.0 ? 1.0 : std::sin(x) / x;
            row[i] = sinc * bessel_i0(kKaiserBeta * std::sqrt(std::max(1.0 - w * w, 0.0)));
            sum += row[i];
        }
        for (int64_t i = 0; i < taps; ++i) {
            filters[phase * taps + i] = static_cast<float>(row[i] / sum);
        }
    }
    return filters;
}

// Separate partial sums let the compiler vectorize without reordering float additions.
float dot(const float* a, const float* b, int64_t n) {
    constexpr int64_t kLanes = 8;
    float lanes[kLanes] = {};
    int64_t i = 0;
    for (; i + kLanes <= n; i += kLanes) {
        for (int64_t j = 0; j < kLanes; ++j) {
            lanes[j] += a[i + j] * b[i + j];
        }
    }
    float sum = 0.0f;
    for (float lane : lanes) {
        sum += lane;
    }
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

} // namespace

std::vector<float> resample(const std::vector<float>& input, int input_rate, int output_rate) {
    if (input_rate <= 0 || output_rate <= 0) {
        throw std::invalid_argument("Invalid sample rate");
    }
    if (input.empty() || input_rate == output_rate) {
        return input;
    }

    // Output sample k lies at input position k * step / phases.
    const int64_t divisor = std::gcd(input_rate, output_rate);
    const int64_t phases = output_rate / divisor;
    const int64_t step = input_rate / divisor;
    const double factor = std::min(kCutoff * output_rate / input_rate, 1.0);
    const int64_t taps = static_cast<int64_t>(std::ceil(kBaseTaps / factor));
    const int64_t center = (taps - 1) / 2;
    const std::vector<float> filters = build_filters(phases, taps, factor);

    // Mirror both ends so the filter always has samples to work on.
    const int64_t length = static_cast<int64_t>(input.size());
    std::vector<float> padded(static_cast<size_t>(length + 2 * taps));
    std::copy(input.begin(), input.end(), padded.begin() + taps);
    for (int64_t i = 0; i < taps; ++i) {
        padded[taps - 1 - i] = input[std::min(i, length - 1)];
        padded[taps + length + i] = input[std::max<int64_t>(length - 1 - i, 0)];
    }

    std::vector<float> output(static_cast<size_t>((length * phases + step - 1) / step));
    for (size_t k = 0; k < output.size(); ++k) {
        const int64_t position = static_cast<int64_t>(k) * step;
        output[k] = dot(padded.data() + taps + position / phases - center,
                        filters.data() + (position % phases) * taps, taps);
    }
    return output;
}

} // namespace whisper_ct2
