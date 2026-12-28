#include "rhi/vulkan/context.h"

#include "core/logging.h"
#include "core/profiler.h"
#include "rhi/vulkan/debug_utils.h"
#include "rhi/vulkan/physical_device_selector.h"
#include "rhi/vulkan/vk_check.h"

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
    , m_headless(other.m_headless)
    , m_enableRayTracing(other.m_enableRayTracing) {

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
    other.m_enableRayTracing = true;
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
        m_enableRayTracing = other.m_enableRayTracing;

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
        other.m_enableRayTracing = true;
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
    VPX_PROFILE_ZONE_COLOR("Context::InitInternal", ::vpx::profile_color::k_Pipeline);
    m_headless = (info.window == nullptr);
    m_enableRayTracing = info.enableRayTracing;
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

    VPX_LOG_INFO(RHI, "Vulkan 1.3 Context initialized successfully");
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

    std::vector<const char*> extensions(
        info.requiredInstanceExtensions.begin(),
        info.requiredInstanceExtensions.end()
    );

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

bool Context::SelectPhysicalDevice() noexcept {
    auto selected = rhi::SelectPhysicalDevice(m_instance, m_surface, m_headless, m_enableRayTracing);
    if (!selected.has_value()) {
        return false;
    }
    m_physicalDevice = selected->physicalDevice;
    m_queueFamilies = selected->queueFamilies;
    m_gpuInfo = std::move(selected->gpuInfo);
    return true;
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

    RequiredDeviceFeatureChain featureChain = BuildEnabledDeviceFeatureChain(m_gpuInfo);
    std::vector<const char*> deviceExtensions = GetRequiredDeviceExtensions(m_headless);
    AppendOptionalDeviceExtensions(m_gpuInfo, deviceExtensions);

    VkDeviceCreateInfo deviceCreateInfo{
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = featureChain.LinkChain(),
        .queueCreateInfoCount = static_cast<uint32_t>(queueCreateInfos.size()),
        .pQueueCreateInfos = queueCreateInfos.data(),
        .enabledExtensionCount = static_cast<uint32_t>(deviceExtensions.size()),
        .ppEnabledExtensionNames = deviceExtensions.data(),
        .pEnabledFeatures = &featureChain.features10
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
