#pragma once
#include <cstdint>

namespace vpx::profile_color {
    constexpr uint32_t Renderer = 0x22D3EE; // 🔵 Cyan (Main Engine & Render Loop)
    constexpr uint32_t GpuMesh  = 0xEF4444; // 🔴 Crimson (GPU Meshlet Rasterization)
    constexpr uint32_t Sync     = 0xF59E0B; // 🟡 Amber (Timeline Semaphore Wait)
    constexpr uint32_t Present  = 0x10B981; // 🟢 Emerald (Queue Submit & Present)
    constexpr uint32_t Pipeline = 0x8B5CF6; // 🟣 Violet (Pipeline & Shader Creation)
    constexpr uint32_t Compute  = 0x3B82F6; // 🔵 Blue (Compute Dispatches & Async Work)
} // End of namespace vpx::profile_color

#ifdef TRACY_ENABLE
    #include <tracy/Tracy.hpp>

    #define VPX_PROFILE_FRAME(name)             FrameMarkNamed(name)
    #define VPX_PROFILE_FRAME_END()             FrameMark
    #define VPX_PROFILE_ZONE()                  ZoneScoped
    #define VPX_PROFILE_ZONE_NAMED(name)        ZoneScopedN(name)
    #define VPX_PROFILE_ZONE_COLOR(name, color) ZoneScopedNC(name, color)
    #define VPX_PROFILE_ALLOC(ptr, size)        TracyAlloc(ptr, size)
    #define VPX_PROFILE_FREE(ptr)               TracyFree(ptr)
    #define VPX_PROFILE_THREAD_NAME(name)       tracy::SetThreadName(name)
#else
    #define VPX_PROFILE_FRAME(name)             (void)0
    #define VPX_PROFILE_FRAME_END()             (void)0
    #define VPX_PROFILE_ZONE()                  (void)0
    #define VPX_PROFILE_ZONE_NAMED(name)        (void)0
    #define VPX_PROFILE_ZONE_COLOR(name, color) (void)0
    #define VPX_PROFILE_ALLOC(ptr, size)        (void)0
    #define VPX_PROFILE_FREE(ptr)               (void)0
    #define VPX_PROFILE_THREAD_NAME(name)       (void)(name)
#endif
