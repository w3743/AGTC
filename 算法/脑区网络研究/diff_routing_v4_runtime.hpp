#pragma once

#include "edge_scale_v1_world.hpp"

namespace diff_routing_v4 {

inline constexpr int kind = 4;
inline constexpr float drive_limit = 2.f;

inline edge_scale::Frame centered_input(const edge_scale::Frame& input,
                                        const edge_scale::Context& prototype,
                                        const edge_scale::Context& nominal) {
    auto local = input;
    for (int axis = 0, start = 0; axis < 4; ++axis) {
        const float offset = prototype[axis] - nominal[axis];
        const int end = start + (axis < 2 ? 6 : 3);
        for (; start < end; ++start) local[start] -= offset;
    }
    return local;
}

}  // namespace diff_routing_v4
