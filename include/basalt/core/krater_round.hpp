#pragma once
// include/basalt/core/krater_round.hpp - Krater: the host's clock over a decode round (BASALT_KRATER_ROUND_TIME=1), graphs and all.
#include "basalt/log.hpp"

#include <chrono>
#include <cstdlib>
#include <string>

namespace basalt::core {

/// at(i, name): the time since the call before belongs to stretch i. A line in the log every 500 rounds (calls of stretch 0).
class KraterRound {
public:
    static KraterRound& get() { static KraterRound t; return t; }
    void at(int i, const char* name) {
        if (!on_) return;
        const auto now = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(now - last_).count();
        last_ = now;
        if (us < 100000.0) us_[i] += us, ++n_[i], name_[i] = name;   // longer: a pause between replies
        if (i != 0 || ++rounds_ % 500) return;
        std::string s;
        for (int k = 0; k < kMost; ++k) {
            if (n_[k]) s += std::string(k ? " | " : "") + name_[k] + " " + std::to_string((int) (us_[k] / 500.0));
            us_[k] = 0, n_[k] = 0;
        }
        basalt::log::info("basalt", "krater round, us a round: %s", s.c_str());
    }
private:
    static constexpr int kMost = 16;
    const bool on_ = std::getenv("BASALT_KRATER_ROUND_TIME") != nullptr;
    std::chrono::steady_clock::time_point last_ = std::chrono::steady_clock::now();
    double us_[kMost] = {};
    int n_[kMost] = {};
    const char* name_[kMost] = {};
    long long rounds_ = 0;
};

}  // namespace basalt::core
