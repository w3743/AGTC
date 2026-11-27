#pragma once

#include <algorithm>
#include <cmath>

namespace diff_routing_v5 {

inline constexpr int kind = 5;

template<bool Tanh = false>
inline float update(float state, float drive, float gain) {
    const float candidate = Tanh ? std::tanh(drive) : drive / (1.f + std::abs(drive));
    // Contain FP32 roundoff at the interval endpoints.
    return std::clamp(state + gain * (candidate - state), -1.f, 1.f);
}

}  // namespace diff_routing_v5
