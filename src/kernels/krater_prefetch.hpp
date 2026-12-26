// krater_prefetch.hpp - KRATER: how much of the next weights a launch pulls ahead (kernels/cuda/krater_prefetch.cuh)
#pragma once

#include <cstdio>
#include <cstdlib>

namespace basalt::kernels {

// BASALT_KRATER_PREFETCH=a,b: place 0 the GDN recurrence, MB of the output projection; place 1 the router, matrices (0 to 2) of the
// shared expert
inline int krater_prefetch(int place) {
    static const auto t = [] {
        struct { int v[2] = {3, 1}; } r;
        if (const char* e = std::getenv("BASALT_KRATER_PREFETCH")) std::sscanf(e, "%d,%d", &r.v[0], &r.v[1]);
        for (int& v : r.v) v = v < 0 ? 0 : v > 64 ? 64 : v;
        return r;
    }();
    return t.v[place];
}

}  // namespace basalt::kernels
