// src/models/museglimmer/stage_clock.hpp - Krater: a window's or a chunk's stages on the card's clock (BASALT_KRATER_TIME=4).
#pragma once

#include "basalt/core/krater_time.hpp"

namespace basalt::models::museglimmer {

inline void stage_time(const char* name, cudaStream_t st) {
    auto& z = core::KraterTime::get();
    if (z.fine()) z.event(name, st);
}

}  // namespace basalt::models::museglimmer
