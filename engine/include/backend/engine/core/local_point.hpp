#pragma once

#include <cmath>

// 2D projected position in local metres (no timestamp; trajectories store separate SoA columns).

namespace core {

struct LocalPoint {
    double x;
    double y;
};

inline double distance(const LocalPoint &a, const LocalPoint &b) {
    return std::hypot(a.x - b.x, a.y - b.y);
}

} // namespace core