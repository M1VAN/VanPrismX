#pragma once

#include "rhi/vulkan/context.h"

#include <volk.h>

#include <expected>
#include <vector>

namespace vpx::rhi {

// Single source of truth for Vulkan 1.0/1.2/1.3 + Mesh Shader + optional RT features enabled on VkDevice.
struct RequiredDeviceFeatureChain {
    VkPhysicalDeviceAccelerationStructureFeaturesKHR accelStruct{};
    VkPhysicalDeviceRayQueryFeaturesKHR rayQuery{};
    VkPhysicalDeviceRayTracingMaintenance1FeaturesKHR rtMaintenance1{};
    VkPhysicalDeviceRayTracingPositionFetchFeaturesKHR rtPositionFetch{};
    VkPhysicalDeviceMeshShaderFeaturesEXT meshShader{};
    VkPhysicalDeviceVulkan13Features features13{};
    VkPhysicalDeviceVulkan12Features features12{};
    VkPhysicalDeviceFeatures features10{};

    bool enableRayQuery = false;
    bool enableRtMaintenance1 = false;
    bool enableRtPositionFetch = false;

    // Links pNext chain (features12 -> features13 -> meshShader [-> optional RT]) and returns &features12.
    [[nodiscard]] void* LinkChain() noexcept;
};

struct SelectedPhysicalDevice {
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    QueueFamilyIndices queueFamilies{};
    GpuDeviceInfo gpuInfo{};
};

[[nodiscard]] std::vector<const char*> GetRequiredDeviceExtensions(bool headless) noexcept;
void AppendOptionalDeviceExtensions(const GpuDeviceInfo& gpuInfo, std::vector<const char*>& outExtensions) noexcept;

[[nodiscard]] RequiredDeviceFeatureChain BuildEnabledDeviceFeatureChain(const GpuDeviceInfo& gpuInfo) noexcept;

[[nodiscard]] std::expected<SelectedPhysicalDevice, ContextError> SelectPhysicalDevice(
    VkInstance instance,
    VkSurfaceKHR surface,
    bool headless,
    bool enableRayTracing = true
) noexcept;

} // namespace vpx::rhi
