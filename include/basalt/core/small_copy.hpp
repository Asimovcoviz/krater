#pragma once
// include/basalt/core/small_copy.hpp - Krater: small transfers by a kernel instead of the driver's copy.
#include "basalt/gpu/runtime.hpp"

#include <cstddef>
#include <initializer_list>

namespace basalt::core {

/// `bytes` (whole 4-byte words) from `src` to `dst`: the card's memory or pinned host memory, either way.
struct SmallCopy {
    void* dst = nullptr;
    const void* src = nullptr;
    size_t bytes = 0;
};
constexpr int kSmallCopies = 4;

/// Up to kSmallCopies of them in one launch on the stream, in place of a cudaMemcpyAsync each: on Windows a driver copy takes 100 us and
/// more however small, and waits behind every large one queued before it on any stream. For up to about a megabyte.
/// (BASALT_KRATER_SMALL_COPY=0: the driver's copies.)
cudaError_t small_copy(std::initializer_list<SmallCopy> jobs, cudaStream_t stream);

}  // namespace basalt::core
