#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace cuda_helper {

struct TimingStatistics {
    std::size_t count;
    double mean;
    double median;
    double min;
    double max;
    double stddev;
};

// All results retain the input duration unit. Uses population standard deviation
// (divisor N), including zero deviation for one sample. No samples are discarded.
inline TimingStatistics timing_statistics(std::span<const double> samples) {
    if (samples.empty()) {
        throw std::invalid_argument("Timing samples must not be empty");
    }
    for (double sample : samples) {
        if (!std::isfinite(sample) || sample <= 0.0) {
            throw std::invalid_argument("Timing samples must be finite and positive");
        }
    }

    std::vector<double> sorted(samples.begin(), samples.end());
    std::sort(sorted.begin(), sorted.end());
    const std::size_t count = sorted.size();
    const double median = count % 2 ? sorted[count / 2]
        : std::midpoint(sorted[count / 2 - 1], sorted[count / 2]);

    // Scale before summation/squaring to avoid overflow for large finite inputs.
    const long double scale = sorted.back();
    long double mean = 0.0L;
    for (double sample : samples) mean += sample / scale;
    mean /= count;
    long double variance = 0.0L;
    for (double sample : samples) {
        const long double delta = sample / scale - mean;
        variance += delta * delta;
    }
    variance /= count;

    return {count, static_cast<double>(mean * scale), median, sorted.front(),
        sorted.back(), static_cast<double>(std::sqrt(variance) * scale)};
}

}  // namespace cuda_helper
