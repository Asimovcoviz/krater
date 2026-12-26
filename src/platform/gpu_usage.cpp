// src/platform/gpu_usage.cpp - LOCAL PATCH: the VRAM other programs hold, as Windows counts it.
//
// NVML answers this for NVIDIA; the HIP runtime's hipMemGetInfo counts this process alone, so a plan made from it hands
// out memory the desktop, a browser or a stream already holds, and Windows then pages the engine's own memory out.
#include "basalt/platform/memory.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winternl.h>
#include <d3dkmthk.h>

#include <cstring>

namespace basalt::platform {

bool other_vram_usage(uint64_t& bytes, const char* luid) {
    bytes = 0;
    using Fn = NTSTATUS(APIENTRY*)(const D3DKMT_QUERYSTATISTICS*);
    static const Fn query = [] {
        const HMODULE gdi = LoadLibraryExW(L"gdi32.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        return gdi ? reinterpret_cast<Fn>(reinterpret_cast<void*>(GetProcAddress(gdi, "D3DKMTQueryStatistics"))) : nullptr;
    }();
    if (!query || !luid) return false;
    D3DKMT_QUERYSTATISTICS s;
    const auto ask = [&](D3DKMT_QUERYSTATISTICS_TYPE type) {
        std::memset(&s, 0, sizeof s);
        s.Type = type;
        std::memcpy(&s.AdapterLuid, luid, sizeof s.AdapterLuid);
    };
    ask(D3DKMT_QUERYSTATISTICS_ADAPTER);
    if (query(&s) != 0) return false;
    const ULONG segments = s.QueryResult.AdapterInformation.NbSegments;
    uint64_t all = 0, own = 0;
    for (ULONG i = 0; i < segments; ++i) {
        ask(D3DKMT_QUERYSTATISTICS_SEGMENT);
        s.QuerySegment.SegmentId = i;
        if (query(&s) != 0) return false;
        if (s.QueryResult.SegmentInformation.Aperture) continue;   // system memory
        all += s.QueryResult.SegmentInformation.BytesResident;
        ask(D3DKMT_QUERYSTATISTICS_PROCESS_SEGMENT);
        s.hProcess = GetCurrentProcess();
        s.QueryProcessSegment.SegmentId = i;
        if (query(&s) != 0) return false;
        own += s.QueryResult.ProcessSegmentInformation.BytesCommitted;
    }
    bytes = all > own ? all - own : 0;
    return true;
}

}  // namespace basalt::platform
#else
namespace basalt::platform {
bool other_vram_usage(uint64_t& bytes, const char*) { bytes = 0; return false; }
}  // namespace basalt::platform
#endif
