#include "rhi/vulkan/physical_device_selector.h"

#include "core/logging.h"
#include "rhi/vulkan/vk_check.h"

#include <algorithm>
#include <span>
#include <string_view>
#include <vector>

namespace vpx::rhi {

namespace {

[[nodiscard]] QueueFamilyIndices FindQueueFamilies(VkPhysicalDevice device, VkSurfaceKHR surface) noexcept {
    QueueFamilyIndices indices;
    uint32_t queueFamilyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(device, &queueFamilyCount, nullptr);
    std::vector<VkQueueFamilyProperties> queueFamilies(queueFamilyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(device, &queueFamilyCount, queueFamilies.data());

    // 1. Graphics & Present Search
    for (uint32_t i = 0; i < queueFamilyCount; ++i) {
        if (queueFamilies[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
            VkBool32 presentSupport = VK_FALSE;
            if (surface != VK_NULL_HANDLE) {
                VkResult surfRes = vkGetPhysicalDeviceSurfaceSupportKHR(device, i, surface, &presentSupport);
                VPX_VK_CHECK(surfRes, "vkGetPhysicalDeviceSurfaceSupportKHR");
                if (surfRes != VK_SUCCESS) {
                    presentSupport = VK_FALSE;
                }
            } else {
                presentSupport = VK_TRUE;
            }

            if (presentSupport) {
                indices.graphics = i;
                indices.present = i;
                break;
            }
        }
    }

    // 2. Dedicated Compute Search (Compute without Graphics)
    for (uint32_t i = 0; i < queueFamilyCount; ++i) {
        if ((queueFamilies[i].queueFlags & VK_QUEUE_COMPUTE_BIT) &&
            !(queueFamilies[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
            indices.compute = i;
            break;
        }
    }
    if (!indices.compute.has_value() && indices.graphics.has_value()) {
        indices.compute = indices.graphics;
    }

    // 3. Dedicated Transfer Search (Transfer without Graphics and without Compute)
    for (uint32_t i = 0; i < queueFamilyCount; ++i) {
        if ((queueFamilies[i].queueFlags & VK_QUEUE_TRANSFER_BIT) &&
            !(queueFamilies[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) &&
            !(queueFamilies[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
            indices.transfer = i;
            break;
        }
    }
    if (!indices.transfer.has_value()) {
        indices.transfer = indices.compute;
    }

    return indices;
}

[[nodiscard]] bool HasExtension(std::span<const VkExtensionProperties> available, std::string_view name) noexcept {
    for (const auto& ext : available) {
        if (std::string_view(ext.extensionName) == name) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] std::vector<VkExtensionProperties> EnumerateDeviceExtensions(VkPhysicalDevice device) noexcept {
    uint32_t extCount = 0;
    VkResult countRes = vkEnumerateDeviceExtensionProperties(device, nullptr, &extCount, nullptr);
    VPX_VK_CHECK(countRes, "vkEnumerateDeviceExtensionProperties (count)");
    if (countRes != VK_SUCCESS || extCount == 0) {
        return {};
    }

    std::vector<VkExtensionProperties> available(extCount);
    VkResult listRes = vkEnumerateDeviceExtensionProperties(device, nullptr, &extCount, available.data());
    VPX_VK_CHECK(listRes, "vkEnumerateDeviceExtensionProperties (list)");
    if (listRes != VK_SUCCESS) {
        return {};
    }
    return available;
}

[[nodiscard]] bool SupportsRequiredDeviceExtensions(VkPhysicalDevice device, bool headless) noexcept {
    const std::vector<VkExtensionProperties> available = EnumerateDeviceExtensions(device);
    if (available.empty()) {
        return false;
    }

    const std::vector<const char*> requiredExts = GetRequiredDeviceExtensions(headless);
    for (const char* req : requiredExts) {
        if (!HasExtension(available, req)) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] bool SupportsRequiredFeatures(VkPhysicalDevice device, bool headless) noexcept {
    if (!SupportsRequiredDeviceExtensions(device, headless)) {
        return false;
    }

    VkPhysicalDeviceMeshShaderFeaturesEXT meshFeatures{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT
    };
    VkPhysicalDeviceVulkan13Features features13{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .pNext = &meshFeatures
    };
    VkPhysicalDeviceVulkan12Features features12{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &features13
    };
    VkPhysicalDeviceFeatures2 features2{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &features12
    };
    vkGetPhysicalDeviceFeatures2(device, &features2);

    return features2.features.shaderInt64 == VK_TRUE &&
           features2.features.geometryShader == VK_TRUE &&
           features2.features.shaderSampledImageArrayDynamicIndexing == VK_TRUE &&
           features2.features.samplerAnisotropy == VK_TRUE &&
           features12.drawIndirectCount == VK_TRUE &&
           features12.shaderInt8 == VK_TRUE &&
           features12.descriptorIndexing == VK_TRUE &&
           features12.shaderSampledImageArrayNonUniformIndexing == VK_TRUE &&
           features12.descriptorBindingSampledImageUpdateAfterBind == VK_TRUE &&
           features12.descriptorBindingPartiallyBound == VK_TRUE &&
           features12.descriptorBindingUpdateUnusedWhilePending == VK_TRUE &&
           features12.runtimeDescriptorArray == VK_TRUE &&
           features12.scalarBlockLayout == VK_TRUE &&
           features12.timelineSemaphore == VK_TRUE &&
           features12.bufferDeviceAddress == VK_TRUE &&
           features13.shaderDemoteToHelperInvocation == VK_TRUE &&
           features13.inlineUniformBlock == VK_TRUE &&
           features13.synchronization2 == VK_TRUE &&
           features13.dynamicRendering == VK_TRUE &&
           meshFeatures.taskShader == VK_TRUE &&
           meshFeatures.meshShader == VK_TRUE;
}

[[nodiscard]] GpuRayTracingInfo QueryRayTracingInfo(VkPhysicalDevice physicalDevice, bool enableRayTracing) noexcept {
    GpuRayTracingInfo rtInfo{};
    if (!enableRayTracing) {
        return rtInfo;
    }

    const std::vector<VkExtensionProperties> available = EnumerateDeviceExtensions(physicalDevice);
    const bool hasBaselineExts =
        HasExtension(available, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) &&
        HasExtension(available, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME) &&
        HasExtension(available, VK_KHR_RAY_QUERY_EXTENSION_NAME);
    if (!hasBaselineExts) {
        return rtInfo;
    }

    const bool hasMaint1Ext = HasExtension(available, VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME);
    const bool hasPosFetchExt = HasExtension(available, VK_KHR_RAY_TRACING_POSITION_FETCH_EXTENSION_NAME);

    VkPhysicalDeviceRayTracingPositionFetchFeaturesKHR posFetchFeats{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_POSITION_FETCH_FEATURES_KHR,
        .pNext = nullptr
    };
    VkPhysicalDeviceRayTracingMaintenance1FeaturesKHR maint1Feats{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_MAINTENANCE_1_FEATURES_KHR,
        .pNext = hasPosFetchExt ? &posFetchFeats : nullptr
    };
    VkPhysicalDeviceRayQueryFeaturesKHR rqFeats{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
        .pNext = hasMaint1Ext ? static_cast<void*>(&maint1Feats)
               : hasPosFetchExt ? static_cast<void*>(&posFetchFeats) : nullptr
    };
    VkPhysicalDeviceAccelerationStructureFeaturesKHR asFeats{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
        .pNext = &rqFeats
    };
    VkPhysicalDeviceFeatures2 rtFeatures2{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &asFeats
    };
    vkGetPhysicalDeviceFeatures2(physicalDevice, &rtFeatures2);

    if (asFeats.accelerationStructure != VK_TRUE || rqFeats.rayQuery != VK_TRUE) {
        return rtInfo;
    }

    VkPhysicalDeviceAccelerationStructurePropertiesKHR asProps{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR,
        .pNext = nullptr
    };
    VkPhysicalDeviceProperties2 rtProps2{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &asProps
    };
    vkGetPhysicalDeviceProperties2(physicalDevice, &rtProps2);

    rtInfo.rayQuerySupported = true;
    rtInfo.maintenance1Supported = hasMaint1Ext && (maint1Feats.rayTracingMaintenance1 == VK_TRUE);
    rtInfo.positionFetchSupported = hasPosFetchExt && (posFetchFeats.rayTracingPositionFetch == VK_TRUE);
    rtInfo.minScratchOffsetAlignment = std::max(128u, asProps.minAccelerationStructureScratchOffsetAlignment);
    rtInfo.maxGeometryCount = asProps.maxGeometryCount;
    rtInfo.maxInstanceCount = asProps.maxInstanceCount;
    rtInfo.maxPrimitiveCount = asProps.maxPrimitiveCount;
    return rtInfo;
}

[[nodiscard]] GpuDeviceInfo QueryGpuDeviceInfo(VkPhysicalDevice physicalDevice, bool enableRayTracing) noexcept {
    VkPhysicalDeviceSubgroupProperties subgroupProps{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
        .pNext = nullptr
    };
    VkPhysicalDeviceMeshShaderPropertiesEXT meshProps{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT,
        .pNext = &subgroupProps
    };
    VkPhysicalDeviceDescriptorIndexingProperties indexingProps{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES,
        .pNext = &meshProps
    };
    VkPhysicalDeviceProperties2 props2{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &indexingProps
    };
    vkGetPhysicalDeviceProperties2(physicalDevice, &props2);

    VkPhysicalDeviceVulkan12Features supported12{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = nullptr
    };
    VkPhysicalDeviceFeatures2 features2{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &supported12
    };
    vkGetPhysicalDeviceFeatures2(physicalDevice, &features2);

    VkFormatProperties3 fmtProps3{
        .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3,
        .pNext = nullptr
    };
    VkFormatProperties2 fmtProps2{
        .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
        .pNext = &fmtProps3
    };
    vkGetPhysicalDeviceFormatProperties2(physicalDevice, VK_FORMAT_R32_SFLOAT, &fmtProps2);

    VkPhysicalDeviceMemoryProperties memProps{};
    vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memProps);

    // ReBAR VRAM Calculation Fix: Query max size among DEVICE_LOCAL heaps
    VkDeviceSize maxVram = 0;
    for (uint32_t h = 0; h < memProps.memoryHeapCount; ++h) {
        if ((memProps.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) &&
            memProps.memoryHeaps[h].size > maxVram) {
            maxVram = memProps.memoryHeaps[h].size;
        }
    }

    constexpr uint32_t k_DesiredMaxTextures = 65536u;
    constexpr uint32_t k_DesiredMaxSamplers = 16u;
    const uint32_t hwMaxSampled = std::min(
        indexingProps.maxDescriptorSetUpdateAfterBindSampledImages,
        indexingProps.maxPerStageDescriptorUpdateAfterBindSampledImages
    );

    const bool hasSamplerFilterMinmax = (supported12.samplerFilterMinmax == VK_TRUE);
    const VkFormatFeatureFlags2 requiredMinmaxFlags =
        VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_MINMAX_BIT |
        VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    const bool hasR32FloatMinmax = hasSamplerFilterMinmax &&
        ((fmtProps3.optimalTilingFeatures & requiredMinmaxFlags) == requiredMinmaxFlags);
    const bool hasQuadAllStages = (subgroupProps.quadOperationsInAllStages == VK_TRUE) &&
        ((subgroupProps.supportedOperations & VK_SUBGROUP_FEATURE_QUAD_BIT) != 0);

    return GpuDeviceInfo{
        .name = props2.properties.deviceName,
        .deviceType = props2.properties.deviceType,
        .driverVersion = props2.properties.driverVersion,
        .apiVersion = props2.properties.apiVersion,
        .vramBytes = maxVram,
        .maxSamplerAnisotropy = props2.properties.limits.maxSamplerAnisotropy,
        .optimalBufferCopyOffsetAlignment = std::max<VkDeviceSize>(
            16u, props2.properties.limits.optimalBufferCopyOffsetAlignment
        ),
        .maxBindlessTextures = std::min(k_DesiredMaxTextures, hwMaxSampled),
        .maxBindlessSamplers = std::min(
            k_DesiredMaxSamplers,
            std::min(
                indexingProps.maxDescriptorSetUpdateAfterBindSamplers,
                indexingProps.maxPerStageDescriptorUpdateAfterBindSamplers
            )
        ),
        .maxMeshWorkGroupCountX = meshProps.maxMeshWorkGroupCount[0],
        .textureCompressionBC = (features2.features.textureCompressionBC == VK_TRUE),
        .samplerFilterMinmax = hasSamplerFilterMinmax,
        .r32FloatFilterMinmax = hasR32FloatMinmax,
        .quadOperationsInAllStages = hasQuadAllStages,
        .rayTracing = QueryRayTracingInfo(physicalDevice, enableRayTracing)
    };
}

} // namespace

void* RequiredDeviceFeatureChain::LinkChain() noexcept {
    void* tail = nullptr;
    if (enableRayQuery) {
        if (enableRtPositionFetch) {
            rtPositionFetch.pNext = tail;
            tail = &rtPositionFetch;
        }
        if (enableRtMaintenance1) {
            rtMaintenance1.pNext = tail;
            tail = &rtMaintenance1;
        }
        rayQuery.pNext = tail;
        accelStruct.pNext = &rayQuery;
        tail = &accelStruct;
    }
    meshShader.pNext = tail;
    features13.pNext = &meshShader;
    features12.pNext = &features13;
    return &features12;
}

std::vector<const char*> GetRequiredDeviceExtensions(bool headless) noexcept {
    std::vector<const char*> exts = {
        VK_EXT_MESH_SHADER_EXTENSION_NAME,
        VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME
    };
    if (!headless) {
        exts.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    }
    return exts;
}

void AppendOptionalDeviceExtensions(const GpuDeviceInfo& gpuInfo, std::vector<const char*>& outExtensions) noexcept {
    if (!gpuInfo.rayTracing.rayQuerySupported) {
        return;
    }
    outExtensions.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
    outExtensions.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
    outExtensions.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
    if (gpuInfo.rayTracing.maintenance1Supported) {
        outExtensions.push_back(VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME);
    }
    if (gpuInfo.rayTracing.positionFetchSupported) {
        outExtensions.push_back(VK_KHR_RAY_TRACING_POSITION_FETCH_EXTENSION_NAME);
    }
}

RequiredDeviceFeatureChain BuildEnabledDeviceFeatureChain(const GpuDeviceInfo& gpuInfo) noexcept {
    RequiredDeviceFeatureChain chain{};
    if (gpuInfo.rayTracing.rayQuerySupported) {
        chain.enableRayQuery = true;
        chain.accelStruct = VkPhysicalDeviceAccelerationStructureFeaturesKHR{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
            .pNext = nullptr,
            .accelerationStructure = VK_TRUE
        };
        chain.rayQuery = VkPhysicalDeviceRayQueryFeaturesKHR{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
            .pNext = nullptr,
            .rayQuery = VK_TRUE
        };
        if (gpuInfo.rayTracing.maintenance1Supported) {
            chain.enableRtMaintenance1 = true;
            chain.rtMaintenance1 = VkPhysicalDeviceRayTracingMaintenance1FeaturesKHR{
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_MAINTENANCE_1_FEATURES_KHR,
                .pNext = nullptr,
                .rayTracingMaintenance1 = VK_TRUE
            };
        }
        if (gpuInfo.rayTracing.positionFetchSupported) {
            chain.enableRtPositionFetch = true;
            chain.rtPositionFetch = VkPhysicalDeviceRayTracingPositionFetchFeaturesKHR{
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_POSITION_FETCH_FEATURES_KHR,
                .pNext = nullptr,
                .rayTracingPositionFetch = VK_TRUE
            };
        }
    }
    chain.meshShader = VkPhysicalDeviceMeshShaderFeaturesEXT{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
        .pNext = nullptr,
        .taskShader = VK_TRUE,
        .meshShader = VK_TRUE
    };
    chain.features13 = VkPhysicalDeviceVulkan13Features{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .pNext = nullptr,
        .inlineUniformBlock = VK_TRUE,
        .shaderDemoteToHelperInvocation = VK_TRUE,
        .synchronization2 = VK_TRUE,
        .dynamicRendering = VK_TRUE
    };
    chain.features12 = VkPhysicalDeviceVulkan12Features{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = nullptr,
        .drawIndirectCount = VK_TRUE,
        .shaderInt8 = VK_TRUE,
        .descriptorIndexing = VK_TRUE,
        .shaderSampledImageArrayNonUniformIndexing = VK_TRUE,
        .descriptorBindingSampledImageUpdateAfterBind = VK_TRUE,
        .descriptorBindingUpdateUnusedWhilePending = VK_TRUE,
        .descriptorBindingPartiallyBound = VK_TRUE,
        .runtimeDescriptorArray = VK_TRUE,
        .samplerFilterMinmax = gpuInfo.samplerFilterMinmax ? VK_TRUE : VK_FALSE,
        .scalarBlockLayout = VK_TRUE,
        .timelineSemaphore = VK_TRUE,
        .bufferDeviceAddress = VK_TRUE
    };
    chain.features10 = VkPhysicalDeviceFeatures{
        .geometryShader = VK_TRUE,
        .samplerAnisotropy = VK_TRUE,
        .textureCompressionBC = gpuInfo.textureCompressionBC ? VK_TRUE : VK_FALSE,
        .shaderSampledImageArrayDynamicIndexing = VK_TRUE,
        .shaderInt64 = VK_TRUE
    };
    return chain;
}

std::expected<SelectedPhysicalDevice, ContextError> SelectPhysicalDevice(
    VkInstance instance,
    VkSurfaceKHR surface,
    bool headless,
    bool enableRayTracing
) noexcept {
    uint32_t deviceCount = 0;
    VkResult countRes = vkEnumeratePhysicalDevices(instance, &deviceCount, nullptr);
    VPX_VK_CHECK(countRes, "vkEnumeratePhysicalDevices (count)");
    if (countRes != VK_SUCCESS || deviceCount == 0) {
        VPX_LOG_FATAL(RHI, "Failed to find GPUs with Vulkan support");
        return std::unexpected(ContextError::NoSuitableGpuFound);
    }

    std::vector<VkPhysicalDevice> devices(deviceCount);
    VkResult listRes = vkEnumeratePhysicalDevices(instance, &deviceCount, devices.data());
    VPX_VK_CHECK(listRes, "vkEnumeratePhysicalDevices (list)");
    if (listRes != VK_SUCCESS) {
        return std::unexpected(ContextError::NoSuitableGpuFound);
    }

    VkPhysicalDevice selectedDevice = VK_NULL_HANDLE;
    QueueFamilyIndices selectedIndices{};

    // Pass 1: Search specifically for a DISCRETE GPU
    for (const auto& device : devices) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(device, &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
            props.apiVersion >= VK_API_VERSION_1_3) {
            QueueFamilyIndices indices = FindQueueFamilies(device, surface);
            if (indices.IsComplete() && SupportsRequiredFeatures(device, headless)) {
                selectedDevice = device;
                selectedIndices = indices;
                break;
            }
        }
    }

    // Pass 2: Fallback to Integrated or Software GPU if no Discrete GPU exists
    if (selectedDevice == VK_NULL_HANDLE) {
        VPX_LOG_WARN(RHI, "No Discrete GPU found. Falling back to Integrated or Software GPU...");
        for (const auto& device : devices) {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(device, &props);
            if (props.apiVersion >= VK_API_VERSION_1_3) {
                QueueFamilyIndices indices = FindQueueFamilies(device, surface);
                if (indices.IsComplete() && SupportsRequiredFeatures(device, headless)) {
                    selectedDevice = device;
                    selectedIndices = indices;
                    break;
                }
            }
        }
    }

    if (selectedDevice == VK_NULL_HANDLE) {
        VPX_LOG_FATAL(RHI, "Failed to find a suitable Vulkan 1.3 GPU");
        return std::unexpected(ContextError::NoSuitableGpuFound);
    }

    SelectedPhysicalDevice result{
        .physicalDevice = selectedDevice,
        .queueFamilies = selectedIndices,
        .gpuInfo = QueryGpuDeviceInfo(selectedDevice, enableRayTracing)
    };

    const double vramGB = static_cast<double>(result.gpuInfo.vramBytes) / (1024.0 * 1024.0 * 1024.0);
    VPX_LOG_INFO(
        RHI,
        "Selected GPU: {} (VRAM: {:.2f} GB) [Driver: {}.{}.{}] (Bindless: {}/{} tex/samp, BCn: {}, MinmaxR32F: {}, QuadAll: {}, MaxMeshWG.x: {})",
        result.gpuInfo.name, vramGB,
        VK_VERSION_MAJOR(result.gpuInfo.driverVersion),
        VK_VERSION_MINOR(result.gpuInfo.driverVersion),
        VK_VERSION_PATCH(result.gpuInfo.driverVersion),
        result.gpuInfo.maxBindlessTextures,
        result.gpuInfo.maxBindlessSamplers,
        result.gpuInfo.textureCompressionBC ? "ON" : "OFF",
        result.gpuInfo.r32FloatFilterMinmax ? "ON" : "OFF",
        result.gpuInfo.quadOperationsInAllStages ? "ON" : "OFF",
        result.gpuInfo.maxMeshWorkGroupCountX
    );
    if (result.gpuInfo.rayTracing.rayQuerySupported) {
        VPX_LOG_INFO(
            RHI,
            "RT: ON (scratchAlign={}B, maint1={}, posFetch={})",
            result.gpuInfo.rayTracing.minScratchOffsetAlignment,
            result.gpuInfo.rayTracing.maintenance1Supported ? "ON" : "OFF",
            result.gpuInfo.rayTracing.positionFetchSupported ? "ON" : "OFF"
        );
    } else {
        VPX_LOG_INFO(RHI, "RT: OFF");
    }

    return result;
}

} // namespace vpx::rhi
