#pragma once

#include <volk.h>

#ifdef TRACY_ENABLE
    #include <tracy/TracyVulkan.hpp>

    #define VPX_GPU_PROFILE_ZONE(ctx, cmd, name)              TracyVkZone(ctx, cmd, name)
    #define VPX_GPU_PROFILE_ZONE_COLOR(ctx, cmd, name, color) TracyVkZoneC(ctx, cmd, name, color)
    #define VPX_GPU_PROFILE_COLLECT(ctx, cmd)                 TracyVkCollect(ctx, cmd)
#else
    using TracyVkCtx = void*;

    #define VPX_GPU_PROFILE_ZONE(ctx, cmd, name)              (void)0
    #define VPX_GPU_PROFILE_ZONE_COLOR(ctx, cmd, name, color) (void)0
    #define VPX_GPU_PROFILE_COLLECT(ctx, cmd)                 (void)0
#endif

namespace vpx::rhi {

#ifdef TRACY_ENABLE
    [[nodiscard]] inline TracyVkCtx CreateGpuProfilerContext(
        VkPhysicalDevice physicalDevice,
        VkDevice device,
        VkQueue queue,
        VkCommandBuffer resetCmd
    ) noexcept {
        // Pass Volk's dynamic function pointer loaders directly into Tracy
        return TracyVkContext(
            physicalDevice,
            device,
            queue,
            resetCmd
        );
    }

    inline void DestroyGpuProfilerContext(TracyVkCtx ctx) noexcept {
        if (ctx) {
            TracyVkDestroy(ctx);
        }
    }
#else
    [[nodiscard]] inline TracyVkCtx CreateGpuProfilerContext(
        VkPhysicalDevice physicalDevice,
        VkDevice device,
        VkQueue queue,
        VkCommandBuffer resetCmd
    ) noexcept {
        (void)physicalDevice;
        (void)device;
        (void)queue;
        (void)resetCmd;
        return nullptr;
    }

    inline void DestroyGpuProfilerContext(TracyVkCtx ctx) noexcept {
        (void)ctx;
    }
#endif

} // namespace vpx::rhi
