#include "rhi/vulkan/context.h"

#include "core/logging.h"
#include "rhi/vulkan/debug_utils.h"
#include "rhi/vulkan/vk_check.h"

#include <GLFW/glfw3.h>

#include <array>
#include <cstdlib>
#include <cstring>
#include <set>
#include <vector>

namespace vpx::rhi {

std::string_view ContextErrorToString(ContextError error) noexcept {
    switch (error) {
        case ContextError::VolkInitFailed: return "Volk Initialization Failed";
        case ContextError::InstanceCreationFailed: return "VkInstance Creation Failed";
        case ContextError::ValidationLayerMissing: return "Requested Vulkan Validation Layer Not Found";
        case ContextError::DebugMessengerFailed: return "VkDebugUtilsMessengerEXT Setup Failed";
        case ContextError::SurfaceCreationFailed: return "VkSurfaceKHR Creation Failed";
        case ContextError::NoSuitableGpuFound: return "No Suitable Vulkan 1.3 GPU Found";
        case ContextError::LogicalDeviceCreationFailed: return "VkDevice Creation Failed";
        case ContextError::AllocatorInitFailed: return "Vulkan Memory Allocator (VMA) Initialization Failed";
    }
    return "Unknown Context Error";
}

// Move Constructors & Move Assignment

Context::Context(Context&& other) noexcept
    : m_instance(other.m_instance)
    , m_surface(other.m_surface)
    , m_physicalDevice(other.m_physicalDevice)
    , m_device(other.m_device)
    , m_allocator(other.m_allocator)
    , m_queueFamilies(other.m_queueFamilies)
    , m_gpuInfo(std::move(other.m_gpuInfo))
    , m_graphicsQueue(other.m_graphicsQueue)
    , m_presentQueue(other.m_presentQueue)
    , m_computeQueue(other.m_computeQueue)
    , m_transferQueue(other.m_transferQueue)
    , m_validation(std::move(other.m_validation))
    , m_externalValidationErrorCounter(other.m_externalValidationErrorCounter)
    , m_headless(other.m_headless) {

    other.m_instance = VK_NULL_HANDLE;
    other.m_surface = VK_NULL_HANDLE;
    other.m_physicalDevice = VK_NULL_HANDLE;
    other.m_device = VK_NULL_HANDLE;
    other.m_allocator = VK_NULL_HANDLE;
    other.m_graphicsQueue = VK_NULL_HANDLE;
    other.m_presentQueue = VK_NULL_HANDLE;
    other.m_computeQueue = VK_NULL_HANDLE;
    other.m_transferQueue = VK_NULL_HANDLE;
    other.m_queueFamilies = {};
    other.m_externalValidationErrorCounter = nullptr;
    other.m_headless = false;
}

Context& Context::operator=(Context&& other) noexcept {
    if (this != &other) {
        Destroy();

        m_instance = other.m_instance;
        m_surface = other.m_surface;
        m_physicalDevice = other.m_physicalDevice;
        m_device = other.m_device;
        m_allocator = other.m_allocator;
        m_queueFamilies = other.m_queueFamilies;
        m_gpuInfo = std::move(other.m_gpuInfo);
        m_graphicsQueue = other.m_graphicsQueue;
        m_presentQueue = other.m_presentQueue;
        m_computeQueue = other.m_computeQueue;
        m_transferQueue = other.m_transferQueue;
        m_validation = std::move(other.m_validation);
        m_externalValidationErrorCounter = other.m_externalValidationErrorCounter;
        m_headless = other.m_headless;

        other.m_instance = VK_NULL_HANDLE;
        other.m_surface = VK_NULL_HANDLE;
        other.m_physicalDevice = VK_NULL_HANDLE;
        other.m_device = VK_NULL_HANDLE;
        other.m_allocator = VK_NULL_HANDLE;
        other.m_graphicsQueue = VK_NULL_HANDLE;
        other.m_presentQueue = VK_NULL_HANDLE;
        other.m_computeQueue = VK_NULL_HANDLE;
        other.m_transferQueue = VK_NULL_HANDLE;
        other.m_queueFamilies = {};
        other.m_externalValidationErrorCounter = nullptr;
        other.m_headless = false;
    }
    return *this;
}

// Factory & Initialization

std::expected<std::unique_ptr<Context>, ContextError>
Context::Create(const ContextCreateInfo& info) noexcept {
    auto context = std::make_unique<Context>(PrivateToken{});

    auto result = context->InitInternal(info);
    if (!result.has_value()) {
        return std::unexpected(result.error()); // Pass exact error up
    }

    return context;
}

std::expected<void, ContextError> Context::InitInternal(const ContextCreateInfo& info) noexcept {
    m_headless = (info.window == nullptr);
    m_externalValidationErrorCounter = info.validationErrorCounter;
    if (volkInitialize() != VK_SUCCESS) {
        VPX_LOG_FATAL(RHI, "Failed to initialize volk Vulkan meta-loader!");
        return std::unexpected(ContextError::VolkInitFailed);
    }

    if (auto res = CreateInstance(info); !res) {
        return std::unexpected(res.error());
    }

    if (auto res = m_validation.CreateMessenger(m_instance); !res) {
        return std::unexpected(ContextError::DebugMessengerFailed);
    }

    if (info.window && !CreateSurface(*info.window)) return std::unexpected(ContextError::SurfaceCreationFailed);

    if (!SelectPhysicalDevice()) return std::unexpected(ContextError::NoSuitableGpuFound);

    if (!CreateLogicalDevice()) return std::unexpected(ContextError::LogicalDeviceCreationFailed);

    if (!InitAllocator()) return std::unexpected(ContextError::AllocatorInitFailed);

    VPX_LOG_INFO(RHI, "Vulkan 1.3 Context initialized successfully for GPU: {}", m_gpuInfo.name);
    return {};
}

std::expected<void, ContextError> Context::CreateInstance(const ContextCreateInfo& info) noexcept {
    std::string appNameStr(info.appName);
    VkApplicationInfo appInfo{
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = appNameStr.c_str(),
        .applicationVersion = VK_MAKE_VERSION(0, 1, 0),
        .pEngineName = "VanPrismX Engine",
        .engineVersion = VK_MAKE_VERSION(0, 1, 0),
        .apiVersion = VK_API_VERSION_1_3
    };

    std::vector<const char*> extensions;
    if (info.window != nullptr) {
        uint32_t glfwExtCount = 0;
        const char** glfwExtensions = glfwGetRequiredInstanceExtensions(&glfwExtCount);
        if (glfwExtensions && glfwExtCount > 0) {
            extensions.assign(glfwExtensions, glfwExtensions + glfwExtCount);
        }
    }

    std::vector<const char*> layers;
    ValidationInstanceChain validationChain;
    const ValidationConfig valConfig{
        .enableValidationLayers = info.enableValidationLayers,
        .forceValidationInRelease = info.forceValidationInRelease,
        .requireValidationLayers = info.requireValidationLayers,
        .enableSyncValidation = info.enableSyncValidation,
        .enableGpuAssistedValidation = info.enableGpuAssistedValidation,
        .enableShaderPrintf = info.enableShaderPrintf,
        .externalErrorCounter = info.validationErrorCounter
    };

    if (auto res = m_validation.PrepareInstanceChain(valConfig, extensions, layers, validationChain); !res) {
        return std::unexpected(ContextError::ValidationLayerMissing);
    }

    VkInstanceCreateInfo instanceInfo{
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pNext = validationChain.pNext,
        .pApplicationInfo = &appInfo,
        .enabledLayerCount = static_cast<uint32_t>(layers.size()),
        .ppEnabledLayerNames = layers.data(),
        .enabledExtensionCount = static_cast<uint32_t>(extensions.size()),
        .ppEnabledExtensionNames = extensions.data()
    };

    VkResult res = vkCreateInstance(&instanceInfo, nullptr, &m_instance);
    VPX_VK_CHECK(res, "vkCreateInstance");
    if (res != VK_SUCCESS) return std::unexpected(ContextError::InstanceCreationFailed);

    volkLoadInstance(m_instance);
    VPX_LOG_INFO(RHI, "Created VkInstance (Vulkan 1.3) [Validation: {}]", m_validation.IsEnabled() ? "ON" : "OFF");
    return {};
}

bool Context::CreateSurface(const core::Window& window) noexcept {
    VkResult res = window.CreateVulkanSurface(m_instance, &m_surface);
    VPX_VK_CHECK(res, "CreateVulkanSurface");
    return res == VK_SUCCESS;
}

// Priority Search Algorithm for Queue Families

QueueFamilyIndices Context::FindQueueFamilies(VkPhysicalDevice device) noexcept {
    QueueFamilyIndices indices;
    uint32_t queueFamilyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(device, &queueFamilyCount, nullptr);
    std::vector<VkQueueFamilyProperties> queueFamilies(queueFamilyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(device, &queueFamilyCount, queueFamilies.data());

    // 1. Graphics & Present Search
    for (uint32_t i = 0; i < queueFamilyCount; ++i) {
        if (queueFamilies[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
            VkBool32 presentSupport = VK_FALSE;
            if (m_surface != VK_NULL_HANDLE) {
                VkResult surfRes = vkGetPhysicalDeviceSurfaceSupportKHR(device, i, m_surface, &presentSupport);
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
        indices.compute = indices.graphics; // Fallback to Graphics family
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
        indices.transfer = indices.compute; // Fallback to Compute or Graphics family
    }

    return indices;
}

namespace {

[[nodiscard]] bool SupportsRequiredDeviceExtensions(VkPhysicalDevice device, bool requireSwapchain) noexcept {
    uint32_t extCount = 0;
    VkResult countRes = vkEnumerateDeviceExtensionProperties(device, nullptr, &extCount, nullptr);
    VPX_VK_CHECK(countRes, "vkEnumerateDeviceExtensionProperties (count)");
    if (countRes != VK_SUCCESS || extCount == 0) return false;
    std::vector<VkExtensionProperties> available(extCount);
    VkResult listRes = vkEnumerateDeviceExtensionProperties(device, nullptr, &extCount, available.data());
    VPX_VK_CHECK(listRes, "vkEnumerateDeviceExtensionProperties (list)");
    if (listRes != VK_SUCCESS) return false;

    std::vector<const char*> requiredExts = {
        VK_EXT_MESH_SHADER_EXTENSION_NAME,
        VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME
    };
    if (requireSwapchain) {
        requiredExts.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    }

    for (const char* req : requiredExts) {
        bool found = false;
        for (const auto& ext : available) {
            if (std::strcmp(ext.extensionName, req) == 0) {
                found = true;
                break;
            }
        }
        if (!found) return false;
    }
    return true;
}

[[nodiscard]] bool SupportsRequiredFeatures(VkPhysicalDevice device, bool requireSwapchain) noexcept {
    if (!SupportsRequiredDeviceExtensions(device, requireSwapchain)) return false;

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

} // namespace

// Two-Pass Discrete-First GPU Selection Algorithm
bool Context::SelectPhysicalDevice() noexcept {
    uint32_t deviceCount = 0;
    VkResult countRes = vkEnumeratePhysicalDevices(m_instance, &deviceCount, nullptr);
    VPX_VK_CHECK(countRes, "vkEnumeratePhysicalDevices (count)");

    if (countRes != VK_SUCCESS || deviceCount == 0) {
        VPX_LOG_FATAL(RHI, "Failed to find GPUs with Vulkan support");
        return false;
    }

    std::vector<VkPhysicalDevice> devices(deviceCount);
    VkResult listRes = vkEnumeratePhysicalDevices(m_instance, &deviceCount, devices.data());
    VPX_VK_CHECK(listRes, "vkEnumeratePhysicalDevices (list)");
    if (listRes != VK_SUCCESS) {
        return false;
    }

    VkPhysicalDevice selectedDevice = VK_NULL_HANDLE;
    QueueFamilyIndices selectedIndices;

    // Pass 1: Search specifically for a DISCRETE GPU
    for (const auto& device : devices) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(device, &props);

        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
            props.apiVersion >= VK_API_VERSION_1_3) {

            QueueFamilyIndices indices = FindQueueFamilies(device);
            if (indices.IsComplete() && SupportsRequiredFeatures(device, !m_headless)) {
                selectedDevice = device;
                selectedIndices = indices;
                break; // Found a valid Discrete GPU, stop searching immediately
            }
        }
    }

    // Pass 2: Fallback to Integrated or Software GPU if no Discrete GPU exists
    if (selectedDevice == VK_NULL_HANDLE) {
        VPX_LOG_WARN(RHI, "No Discrete GPU found. Falling back to Integrated or Software GPU...");

        for (const auto& device : devices) {
            VkPhysicalDeviceProperties props;
            vkGetPhysicalDeviceProperties(device, &props);

            if (props.apiVersion >= VK_API_VERSION_1_3) {
                QueueFamilyIndices indices = FindQueueFamilies(device);
                if (indices.IsComplete() && SupportsRequiredFeatures(device, !m_headless)) {
                    selectedDevice = device;
                    selectedIndices = indices;
                    break;
                }
            }
        }
    }

    if (selectedDevice != VK_NULL_HANDLE) {
        m_physicalDevice = selectedDevice;
        m_queueFamilies = selectedIndices;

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
        vkGetPhysicalDeviceProperties2(m_physicalDevice, &props2);

        VkPhysicalDeviceVulkan12Features supported12{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
            .pNext = nullptr
        };
        VkPhysicalDeviceFeatures2 features2{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            .pNext = &supported12
        };
        vkGetPhysicalDeviceFeatures2(m_physicalDevice, &features2);

        VkFormatProperties3 fmtProps3{
            .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3,
            .pNext = nullptr
        };
        VkFormatProperties2 fmtProps2{
            .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
            .pNext = &fmtProps3
        };
        vkGetPhysicalDeviceFormatProperties2(m_physicalDevice, VK_FORMAT_R32_SFLOAT, &fmtProps2);

        VkPhysicalDeviceMemoryProperties memProps;
        vkGetPhysicalDeviceMemoryProperties(m_physicalDevice, &memProps);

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

        m_gpuInfo = GpuDeviceInfo{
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
            .quadOperationsInAllStages = hasQuadAllStages
        };

        double vramGB = static_cast<double>(maxVram) / (1024.0 * 1024.0 * 1024.0);
        VPX_LOG_INFO(RHI, "Selected GPU: {} (VRAM: {:.2f} GB) [Driver: {}.{}.{}] (Bindless: {}/{} tex/samp, BCn: {}, MinmaxR32F: {}, QuadAll: {}, MaxMeshWG.x: {})",
                     m_gpuInfo.name, vramGB,
                     VK_VERSION_MAJOR(m_gpuInfo.driverVersion),
                     VK_VERSION_MINOR(m_gpuInfo.driverVersion),
                     VK_VERSION_PATCH(m_gpuInfo.driverVersion),
                     m_gpuInfo.maxBindlessTextures,
                     m_gpuInfo.maxBindlessSamplers,
                     m_gpuInfo.textureCompressionBC ? "ON" : "OFF",
                     m_gpuInfo.r32FloatFilterMinmax ? "ON" : "OFF",
                     m_gpuInfo.quadOperationsInAllStages ? "ON" : "OFF",
                     m_gpuInfo.maxMeshWorkGroupCountX);
        return true;
    }

    VPX_LOG_FATAL(RHI, "Failed to find a suitable Vulkan 1.3 GPU");
    return false;
}

bool Context::CreateLogicalDevice() noexcept {
    std::set<uint32_t> uniqueFamilies = {
        m_queueFamilies.graphics.value(),
        m_queueFamilies.present.value(),
        m_queueFamilies.compute.value(),
        m_queueFamilies.transfer.value()
    };

    std::vector<VkDeviceQueueCreateInfo> queueCreateInfos;
    float queuePriority = 1.0f;

    for (uint32_t family : uniqueFamilies) {
        queueCreateInfos.push_back(VkDeviceQueueCreateInfo{
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = family,
            .queueCount = 1,
            .pQueuePriorities = &queuePriority
        });
    }

    // Mesh Shader Features (VK_EXT_mesh_shader)
    VkPhysicalDeviceMeshShaderFeaturesEXT meshShaderFeature{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
        .pNext = nullptr,
        .taskShader = VK_TRUE,
        .meshShader = VK_TRUE
    };

    // Vulkan 1.3 & 1.2 Feature Chains
    VkPhysicalDeviceVulkan13Features features13{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .pNext = &meshShaderFeature,
        .inlineUniformBlock = VK_TRUE,
        .shaderDemoteToHelperInvocation = VK_TRUE, // Enables OpDemoteToHelperInvocation for alpha-mask discard
        .synchronization2 = VK_TRUE,
        .dynamicRendering = VK_TRUE
    };

    VkPhysicalDeviceVulkan12Features features12{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &features13,
        .drawIndirectCount = VK_TRUE, // GPU-driven indirect draw count
        .shaderInt8 = VK_TRUE, // SPIR-V Int8 capability
        .descriptorIndexing = VK_TRUE,
        .shaderSampledImageArrayNonUniformIndexing = VK_TRUE,
        .descriptorBindingSampledImageUpdateAfterBind = VK_TRUE,
        .descriptorBindingUpdateUnusedWhilePending = VK_TRUE,
        .descriptorBindingPartiallyBound = VK_TRUE,
        .runtimeDescriptorArray = VK_TRUE,
        .samplerFilterMinmax = m_gpuInfo.samplerFilterMinmax ? VK_TRUE : VK_FALSE,
        .scalarBlockLayout = VK_TRUE, // scalar struct layout
        .timelineSemaphore = VK_TRUE,
        .bufferDeviceAddress = VK_TRUE
    };

    std::vector<const char*> deviceExtensions = {
        VK_EXT_MESH_SHADER_EXTENSION_NAME,
        VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME
    };
    if (!m_headless) {
        deviceExtensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    }

    // Enable Vulkan 1.0 Core Features
    VkPhysicalDeviceFeatures deviceFeatures10{};
    deviceFeatures10.shaderInt64 = VK_TRUE; // Enables 64-bit integer instructions in SPIR-V
    deviceFeatures10.geometryShader = VK_TRUE; // Enables OpCapability Geometry for PrimitiveId in Fragment Shaders
    deviceFeatures10.shaderSampledImageArrayDynamicIndexing = VK_TRUE;
    deviceFeatures10.samplerAnisotropy = VK_TRUE;
    deviceFeatures10.textureCompressionBC = m_gpuInfo.textureCompressionBC ? VK_TRUE : VK_FALSE;

    VkDeviceCreateInfo deviceCreateInfo{
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &features12,
        .queueCreateInfoCount = static_cast<uint32_t>(queueCreateInfos.size()),
        .pQueueCreateInfos = queueCreateInfos.data(),
        .enabledExtensionCount = static_cast<uint32_t>(deviceExtensions.size()),
        .ppEnabledExtensionNames = deviceExtensions.data(),
        .pEnabledFeatures = &deviceFeatures10
    };

    VkResult res = vkCreateDevice(m_physicalDevice, &deviceCreateInfo, nullptr, &m_device);
    VPX_VK_CHECK(res, "vkCreateDevice");
    if (res != VK_SUCCESS) return false;

    // Load device functions directly into volk for driver dispatch
    volkLoadDevice(m_device);

    // Retrieve Queues
    vkGetDeviceQueue(m_device, m_queueFamilies.graphics.value(), 0, &m_graphicsQueue);
    vkGetDeviceQueue(m_device, m_queueFamilies.present.value(), 0, &m_presentQueue);
    vkGetDeviceQueue(m_device, m_queueFamilies.compute.value(), 0, &m_computeQueue);
    vkGetDeviceQueue(m_device, m_queueFamilies.transfer.value(), 0, &m_transferQueue);

    SetDebugObjectName(m_device, VK_OBJECT_TYPE_DEVICE, m_device, "VanPrismX_Device");
    SetDebugObjectName(m_device, VK_OBJECT_TYPE_QUEUE, m_graphicsQueue, "GraphicsQueue");
    if (m_presentQueue != m_graphicsQueue) {
        SetDebugObjectName(m_device, VK_OBJECT_TYPE_QUEUE, m_presentQueue, "PresentQueue");
    }
    if (m_computeQueue != m_graphicsQueue && m_computeQueue != m_presentQueue) {
        SetDebugObjectName(m_device, VK_OBJECT_TYPE_QUEUE, m_computeQueue, "ComputeQueue");
    }
    if (m_transferQueue != m_graphicsQueue && m_transferQueue != m_presentQueue && m_transferQueue != m_computeQueue) {
        SetDebugObjectName(m_device, VK_OBJECT_TYPE_QUEUE, m_transferQueue, "TransferQueue");
    }

    return true;
}

bool Context::InitAllocator() noexcept {
    VmaVulkanFunctions vulkanFunctions{
        .vkGetInstanceProcAddr = vkGetInstanceProcAddr,
        .vkGetDeviceProcAddr = vkGetDeviceProcAddr
    };

    VmaAllocatorCreateInfo allocatorInfo{
        .flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT,
        .physicalDevice = m_physicalDevice,
        .device = m_device,
        .pVulkanFunctions = &vulkanFunctions,
        .instance = m_instance,
        .vulkanApiVersion = VK_API_VERSION_1_3
    };

    VkResult res = vmaCreateAllocator(&allocatorInfo, &m_allocator);
    VPX_VK_CHECK(res, "vmaCreateAllocator");
    return res == VK_SUCCESS;
}

void Context::Destroy() noexcept {
    if (m_device != VK_NULL_HANDLE) {
        // Ensure GPU is idle before freeing memory or device handles
        VPX_VK_CHECK(vkDeviceWaitIdle(m_device), "vkDeviceWaitIdle (Context::Destroy)");

        if (m_allocator != VK_NULL_HANDLE) {
            AuditVmaZeroLeaksBeforeDestroy();
            vmaDestroyAllocator(m_allocator);
            m_allocator = VK_NULL_HANDLE;
        }

        vkDestroyDevice(m_device, nullptr);
        m_device = VK_NULL_HANDLE;
    }

    if (m_surface != VK_NULL_HANDLE) {
        vkDestroySurfaceKHR(m_instance, m_surface, nullptr);
        m_surface = VK_NULL_HANDLE;
    }

    m_validation.DestroyMessenger(m_instance);

    if (m_instance != VK_NULL_HANDLE) {
        vkDestroyInstance(m_instance, nullptr);
        m_instance = VK_NULL_HANDLE;
    }
}

void Context::AuditVmaZeroLeaksBeforeDestroy() const noexcept {
    VmaTotalStatistics totalStats{};
    vmaCalculateStatistics(m_allocator, &totalStats);
    if (totalStats.total.statistics.allocationCount > 0u) {
        char* statsJson = nullptr;
        vmaBuildStatsString(m_allocator, &statsJson, VK_TRUE);
        VPX_LOG_ERROR(RHI, "VMA VRAM LEAK DETECTED at shutdown: {} live allocation(s), {} bytes!\n{}",
                      totalStats.total.statistics.allocationCount,
                      totalStats.total.statistics.allocationBytes,
                      statsJson ? statsJson : "<unavailable>");
        if (statsJson != nullptr) {
            vmaFreeStatsString(m_allocator, statsJson);
        }
        if (m_externalValidationErrorCounter != nullptr) {
            m_externalValidationErrorCounter->fetch_add(1u, std::memory_order_relaxed);
        }
    }
}

} // End of namespace vpx::rhi
