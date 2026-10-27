#define VMA_IMPLEMENTATION
#include "rhi/vulkan/context.h"
#include "rhi/vulkan/vk_check.h"

#include <GLFW/glfw3.h>
#include <set>
#include <vector>

namespace vpx::rhi {

std::string_view ContextErrorToString(ContextError error) noexcept {
    switch (error) {
        case ContextError::VolkInitFailed: return "Volk Initialization Failed";
        case ContextError::InstanceCreationFailed: return "VkInstance Creation Failed";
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
    , m_debugMessenger(other.m_debugMessenger)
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
    , m_validationEnabled(other.m_validationEnabled) {

    other.m_instance = VK_NULL_HANDLE;
    other.m_debugMessenger = VK_NULL_HANDLE;
    other.m_surface = VK_NULL_HANDLE;
    other.m_physicalDevice = VK_NULL_HANDLE;
    other.m_device = VK_NULL_HANDLE;
    other.m_allocator = VK_NULL_HANDLE;
    other.m_graphicsQueue = VK_NULL_HANDLE;
    other.m_presentQueue = VK_NULL_HANDLE;
    other.m_computeQueue = VK_NULL_HANDLE;
    other.m_transferQueue = VK_NULL_HANDLE;
    other.m_queueFamilies = {};
    other.m_validationEnabled = false;
}

Context& Context::operator=(Context&& other) noexcept {
    if (this != &other) {
        Destroy();

        m_instance = other.m_instance;
        m_debugMessenger = other.m_debugMessenger;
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
        m_validationEnabled = other.m_validationEnabled;

        other.m_instance = VK_NULL_HANDLE;
        other.m_debugMessenger = VK_NULL_HANDLE;
        other.m_surface = VK_NULL_HANDLE;
        other.m_physicalDevice = VK_NULL_HANDLE;
        other.m_device = VK_NULL_HANDLE;
        other.m_allocator = VK_NULL_HANDLE;
        other.m_graphicsQueue = VK_NULL_HANDLE;
        other.m_presentQueue = VK_NULL_HANDLE;
        other.m_computeQueue = VK_NULL_HANDLE;
        other.m_transferQueue = VK_NULL_HANDLE;
        other.m_queueFamilies = {};
        other.m_validationEnabled = false;
    }
    return *this;
}

// Factory & Initialization

std::expected<std::unique_ptr<Context>, ContextError>
Context::Create(const ContextCreateInfo& info) noexcept {
    // Direct call to private constructor from static member function
    std::unique_ptr<Context> context(new Context());

    auto result = context->InitInternal(info);
    if (!result.has_value()) {
        return std::unexpected(result.error()); // Pass exact error up
    }

    return context;
}

std::expected<void, ContextError> Context::InitInternal(const ContextCreateInfo& info) noexcept {
    if (volkInitialize() != VK_SUCCESS) {
        VPX_LOG_FATAL(RHI, "Failed to initialize volk Vulkan meta-loader!");
        return std::unexpected(ContextError::VolkInitFailed);
    }

    if (!CreateInstance(info)) return std::unexpected(ContextError::InstanceCreationFailed);

    if (m_validationEnabled && !SetupDebugMessenger()) return std::unexpected(ContextError::DebugMessengerFailed);

    if (info.window && !CreateSurface(*info.window)) return std::unexpected(ContextError::SurfaceCreationFailed);

    if (!SelectPhysicalDevice()) return std::unexpected(ContextError::NoSuitableGpuFound);

    if (!CreateLogicalDevice()) return std::unexpected(ContextError::LogicalDeviceCreationFailed);

    if (!InitAllocator()) return std::unexpected(ContextError::AllocatorInitFailed);

    VPX_LOG_INFO(RHI, "Vulkan 1.3 Context initialized successfully for GPU: {}", m_gpuInfo.name);
    return {};
}

bool Context::CreateInstance(const ContextCreateInfo& info) noexcept {
#ifndef NDEBUG
    m_validationEnabled = info.enableValidationLayers;
#else
    m_validationEnabled = false;
#endif

    // Check if Validation Layer is actually installed on the system
    if (m_validationEnabled) {
        uint32_t layerCount = 0;
        vkEnumerateInstanceLayerProperties(&layerCount, nullptr);
        std::vector<VkLayerProperties> availableLayers(layerCount);
        vkEnumerateInstanceLayerProperties(&layerCount, availableLayers.data());

        bool layerFound = false;
        for (const auto& layer : availableLayers) {
            if (std::strcmp(layer.layerName, "VK_LAYER_KHRONOS_validation") == 0) {
                layerFound = true;
                break;
            }
        }

        if (!layerFound) {
            VPX_LOG_WARN(RHI, "VK_LAYER_KHRONOS_validation requested but not installed. Disabling validation layers.");
            m_validationEnabled = false;
        }
    }

    std::string appNameStr(info.appName);

    VkApplicationInfo appInfo{
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = appNameStr.c_str(),
        .applicationVersion = VK_MAKE_VERSION(0, 1, 0),
        .pEngineName = "VanPrismX Engine",
        .engineVersion = VK_MAKE_VERSION(0, 1, 0),
        .apiVersion = VK_API_VERSION_1_3
    };

    uint32_t glfwExtCount = 0;
    const char** glfwExtensions = glfwGetRequiredInstanceExtensions(&glfwExtCount);

    std::vector<const char*> extensions;
    if (glfwExtensions && glfwExtCount > 0) {
        extensions.assign(glfwExtensions, glfwExtensions + glfwExtCount);
    }

    std::vector<const char*> layers;
    if (m_validationEnabled) {
        extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        layers.push_back("VK_LAYER_KHRONOS_validation");
    }

    VkInstanceCreateInfo instanceInfo{
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &appInfo,
        .enabledLayerCount = static_cast<uint32_t>(layers.size()),
        .ppEnabledLayerNames = layers.data(),
        .enabledExtensionCount = static_cast<uint32_t>(extensions.size()),
        .ppEnabledExtensionNames = extensions.data()
    };

    VkResult res = vkCreateInstance(&instanceInfo, nullptr, &m_instance);
    VPX_VK_CHECK(res, "vkCreateInstance");
    if (res != VK_SUCCESS) return false;

    volkLoadInstance(m_instance);
    VPX_LOG_INFO(RHI, "Created VkInstance (Vulkan 1.3) [Validation: {}]", m_validationEnabled ? "ON" : "OFF");
    return true;
}


bool Context::SetupDebugMessenger() noexcept {
    VkDebugUtilsMessengerCreateInfoEXT debugInfo{
        .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
        .messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                           VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
        .messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                       VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                       VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT,
        .pfnUserCallback = DebugCallback
    };

    VkResult res = vkCreateDebugUtilsMessengerEXT(m_instance, &debugInfo, nullptr, &m_debugMessenger);
    return res == VK_SUCCESS;
}

bool Context::CreateSurface(const core::Window& window) noexcept {
    VkResult res = window.CreateVulkanSurface(m_instance, &m_surface);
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
                vkGetPhysicalDeviceSurfaceSupportKHR(device, i, m_surface, &presentSupport);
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

// Two-Pass Discrete-First GPU Selection Algorithm

bool Context::SelectPhysicalDevice() noexcept {
    uint32_t deviceCount = 0;
    vkEnumeratePhysicalDevices(m_instance, &deviceCount, nullptr);

    if (deviceCount == 0) {
        VPX_LOG_FATAL(RHI, "Failed to find GPUs with Vulkan support");
        return false;
    }

    std::vector<VkPhysicalDevice> devices(deviceCount);
    vkEnumeratePhysicalDevices(m_instance, &deviceCount, devices.data());

    VkPhysicalDevice selectedDevice = VK_NULL_HANDLE;
    QueueFamilyIndices selectedIndices;

    // Pass 1: Search specifically for a DISCRETE GPU
    for (const auto& device : devices) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(device, &props);

        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
            props.apiVersion >= VK_API_VERSION_1_3) {

            QueueFamilyIndices indices = FindQueueFamilies(device);
            if (indices.IsComplete()) {
                selectedDevice = device;
                selectedIndices = indices;
                break; // Found a valid Discrete GPU, stop searching immediately
            }
        }
    }

    // Pass 2: Fallback to Integrated GPU if no Discrete GPU exists
    if (selectedDevice == VK_NULL_HANDLE) {
        VPX_LOG_WARN(RHI, "No Discrete GPU found. Falling back to Integrated GPU...");

        for (const auto& device : devices) {
            VkPhysicalDeviceProperties props;
            vkGetPhysicalDeviceProperties(device, &props);

            if (props.apiVersion >= VK_API_VERSION_1_3) {
                QueueFamilyIndices indices = FindQueueFamilies(device);
                if (indices.IsComplete()) {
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

        VkPhysicalDeviceProperties props;
        VkPhysicalDeviceMemoryProperties memProps;
        vkGetPhysicalDeviceProperties(m_physicalDevice, &props);
        vkGetPhysicalDeviceMemoryProperties(m_physicalDevice, &memProps);

        // ReBAR VRAM Calculation Fix: Query max size among DEVICE_LOCAL heaps
        VkDeviceSize maxVram = 0;
        for (uint32_t h = 0; h < memProps.memoryHeapCount; ++h) {
            if ((memProps.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) &&
                memProps.memoryHeaps[h].size > maxVram) {
                maxVram = memProps.memoryHeaps[h].size;
            }
        }

        m_gpuInfo = GpuDeviceInfo{
            .name = props.deviceName,
            .deviceType = props.deviceType,
            .driverVersion = props.driverVersion,
            .apiVersion = props.apiVersion,
            .vramBytes = maxVram
        };

        double vramGB = static_cast<double>(maxVram) / (1024.0 * 1024.0 * 1024.0);
        VPX_LOG_INFO(RHI, "Selected GPU: {} (VRAM: {:.2f} GB) [Driver: {}.{}.{}]",
                     m_gpuInfo.name, vramGB,
                     VK_VERSION_MAJOR(props.driverVersion),
                     VK_VERSION_MINOR(props.driverVersion),
                     VK_VERSION_PATCH(props.driverVersion));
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
        .synchronization2 = VK_TRUE,
        .dynamicRendering = VK_TRUE
    };

    VkPhysicalDeviceVulkan12Features features12{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &features13,
        .shaderInt8 = VK_TRUE, // SPIR-V Int8 capability
        .descriptorIndexing = VK_TRUE,
        .scalarBlockLayout = VK_TRUE, // scalar struct layout
        .timelineSemaphore = VK_TRUE,
        .bufferDeviceAddress = VK_TRUE,
    };

    const std::vector<const char*> deviceExtensions = {
        VK_KHR_SWAPCHAIN_EXTENSION_NAME,
        VK_EXT_MESH_SHADER_EXTENSION_NAME,
        VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME
    };

    // Enable Vulkan 1.0 COre Features (shaderInt64 for 74-bit BDA pointer arithmetic)
    VkPhysicalDeviceFeatures deviceFeatures10{};
    deviceFeatures10.shaderInt64 = VK_TRUE; // Enables 64-bit integer instructuins in SPIR-V
    deviceFeatures10.geometryShader = VK_TRUE; // Enables OpCapability Geometry for PrimitiveId in Fragment Shaders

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
    return res == VK_SUCCESS;
}

void Context::Destroy() noexcept {
    if (m_device != VK_NULL_HANDLE) {
        // Ensure GPU is idle before freeing memory or device handles
        vkDeviceWaitIdle(m_device);

        if (m_allocator != VK_NULL_HANDLE) {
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

    if (m_debugMessenger != VK_NULL_HANDLE) {
        vkDestroyDebugUtilsMessengerEXT(m_instance, m_debugMessenger, nullptr);
        m_debugMessenger = VK_NULL_HANDLE;
    }

    if (m_instance != VK_NULL_HANDLE) {
        vkDestroyInstance(m_instance, nullptr);
        m_instance = VK_NULL_HANDLE;
    }
}

VKAPI_ATTR VkBool32 VKAPI_CALL Context::DebugCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT type,
    const VkDebugUtilsMessengerCallbackDataEXT* callbackData,
    void* userData) noexcept {

    (void)type;
    (void)userData;

    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        VPX_LOG_ERROR(RHI, "[Vulkan Validation] {}", callbackData->pMessage);
    } else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        VPX_LOG_WARN(RHI, "[Vulkan Validation] {}", callbackData->pMessage);
    }

    return VK_FALSE;
}

} // End of namespace vpx::rhi
