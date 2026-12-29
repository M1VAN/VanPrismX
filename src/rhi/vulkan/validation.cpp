#include "rhi/vulkan/validation.h"

#include "core/logging.h"
#include "rhi/vulkan/vk_check.h"

#include <cstring>
#include <utility>

namespace vpx::rhi {

namespace {

constexpr const char* k_ValidationLayerName = "VK_LAYER_KHRONOS_validation";
constexpr VkBool32 k_VkTrue = VK_TRUE;
constexpr VkBool32 k_VkFalse = VK_FALSE;

[[nodiscard]] bool HasValidationLayer() noexcept {
    uint32_t layerCount = 0;
    VkResult countRes = vkEnumerateInstanceLayerProperties(&layerCount, nullptr);
    VPX_VK_CHECK(countRes, "vkEnumerateInstanceLayerProperties (count)");
    if (countRes != VK_SUCCESS || layerCount == 0) {
        return false;
    }
    std::vector<VkLayerProperties> availableLayers(layerCount);
    VkResult listRes = vkEnumerateInstanceLayerProperties(&layerCount, availableLayers.data());
    VPX_VK_CHECK(listRes, "vkEnumerateInstanceLayerProperties (list)");
    if (listRes != VK_SUCCESS) {
        return false;
    }
    for (const auto& layer : availableLayers) {
        if (std::strcmp(layer.layerName, k_ValidationLayerName) == 0) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] bool HasInstanceExtension(std::string_view extensionName) noexcept {
    uint32_t extCount = 0;
    VkResult countRes = vkEnumerateInstanceExtensionProperties(nullptr, &extCount, nullptr);
    VPX_VK_CHECK(countRes, "vkEnumerateInstanceExtensionProperties (count)");
    if (countRes != VK_SUCCESS || extCount == 0) {
        return false;
    }
    std::vector<VkExtensionProperties> availableExts(extCount);
    VkResult listRes = vkEnumerateInstanceExtensionProperties(nullptr, &extCount, availableExts.data());
    VPX_VK_CHECK(listRes, "vkEnumerateInstanceExtensionProperties (list)");
    if (listRes != VK_SUCCESS) {
        return false;
    }
    for (const auto& ext : availableExts) {
        if (std::string_view(ext.extensionName) == extensionName) {
            return true;
        }
    }
    return false;
}

} // namespace

std::string_view ValidationErrorToString(ValidationError error) noexcept {
    switch (error) {
        case ValidationError::LayerMissing:            return "Requested Vulkan Validation Layer Not Found";
        case ValidationError::MessengerCreationFailed: return "VkDebugUtilsMessengerEXT Setup Failed";
    }
    return "Unknown Validation Error";
}

ValidationLayer::ValidationLayer(ValidationLayer&& other) noexcept
    : m_debugMessenger(std::exchange(other.m_debugMessenger, VK_NULL_HANDLE))
    , m_state(std::move(other.m_state))
    , m_enabled(std::exchange(other.m_enabled, false))
    , m_syncValidationEnabled(std::exchange(other.m_syncValidationEnabled, false))
    , m_shaderPrintfEnabled(std::exchange(other.m_shaderPrintfEnabled, false)) {}

ValidationLayer& ValidationLayer::operator=(ValidationLayer&& other) noexcept {
    if (this != &other) {
        m_debugMessenger = std::exchange(other.m_debugMessenger, VK_NULL_HANDLE);
        m_state = std::move(other.m_state);
        m_enabled = std::exchange(other.m_enabled, false);
        m_syncValidationEnabled = std::exchange(other.m_syncValidationEnabled, false);
        m_shaderPrintfEnabled = std::exchange(other.m_shaderPrintfEnabled, false);
    }
    return *this;
}

std::expected<void, ValidationError> ValidationLayer::PrepareInstanceChain(
    const ValidationConfig& config,
    std::vector<const char*>& outExtensions,
    std::vector<const char*>& outLayers,
    ValidationInstanceChain& outChain
) noexcept {
    m_state = std::make_unique<DebugCallbackState>();
    m_state->externalErrors = config.externalErrorCounter;
    m_syncValidationEnabled = false;
    m_shaderPrintfEnabled = false;
    outChain.pNext = nullptr;

#ifndef NDEBUG
    m_enabled = config.enableValidationLayers;
#else
    m_enabled = config.forceValidationInRelease ? config.enableValidationLayers : false;
#endif

    if (!m_enabled) {
        return {};
    }

    if (!HasValidationLayer()) {
        m_enabled = false;
        if (config.requireValidationLayers) {
            VPX_LOG_FATAL(RHI, "VK_LAYER_KHRONOS_validation is required but not installed.");
            return std::unexpected(ValidationError::LayerMissing);
        }
        VPX_LOG_WARN(RHI, "VK_LAYER_KHRONOS_validation requested but not installed. Disabling validation layers.");
        return {};
    }

    outExtensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    outLayers.push_back(k_ValidationLayerName);

    outChain.pNext = &outChain.debugMessengerInfo;

    // Attach VK_EXT_layer_settings whenever validation is enabled so thread_safety and --shader-printf
    // work even when --sync-val and --gpu-av are off.
    if (HasInstanceExtension(VK_EXT_LAYER_SETTINGS_EXTENSION_NAME)) {
        outChain.layerSettings.clear();
        outChain.layerSettings.push_back({ k_ValidationLayerName, "thread_safety", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &k_VkTrue });

        if (config.enableSyncValidation) {
            outChain.layerSettings.push_back({ k_ValidationLayerName, "validate_sync",                     VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &k_VkTrue });
            outChain.layerSettings.push_back({ k_ValidationLayerName, "syncval_full_validation",           VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &k_VkTrue });
            outChain.layerSettings.push_back({ k_ValidationLayerName, "syncval_shader_accesses_heuristic", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &k_VkTrue });
            outChain.layerSettings.push_back({ k_ValidationLayerName, "syncval_message_extra_properties",  VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &k_VkTrue });
            m_syncValidationEnabled = true;
            VPX_LOG_INFO(RHI, "Vulkan Synchronization Validation (SyncVal) enabled via VK_EXT_layer_settings");
        }
        const bool enableGpuAv = config.enableGpuAssistedValidation && !config.enableShaderPrintf;
        if (config.enableGpuAssistedValidation && config.enableShaderPrintf) {
            VPX_LOG_WARN(RHI, "GPU-AV and Shader DebugPrintf are mutually exclusive in VVL; prioritizing --shader-printf");
        }
        if (enableGpuAv) {
            // Avoid core+GPU-AV double-check slowdown unless SyncVal is also active
            if (!config.enableSyncValidation) {
                outChain.layerSettings.push_back({ k_ValidationLayerName, "validate_core", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &k_VkFalse });
                VPX_LOG_INFO(RHI, "Vulkan GPU-AV active (validate_core disabled for speed; pass --sync-val to keep core checks)");
            } else {
                VPX_LOG_INFO(RHI, "Vulkan GPU-Assisted Validation (GPU-AV) enabled via VK_EXT_layer_settings");
            }
            outChain.layerSettings.push_back({ k_ValidationLayerName, "gpuav_enable",                         VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &k_VkTrue });
            outChain.layerSettings.push_back({ k_ValidationLayerName, "gpuav_shader_instrumentation",         VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &k_VkTrue });
            outChain.layerSettings.push_back({ k_ValidationLayerName, "gpuav_descriptor_checks",              VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &k_VkTrue });
            outChain.layerSettings.push_back({ k_ValidationLayerName, "gpuav_buffers_validation",             VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &k_VkTrue });
            outChain.layerSettings.push_back({ k_ValidationLayerName, "gpuav_indirect_draws_buffers",         VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &k_VkTrue });
            outChain.layerSettings.push_back({ k_ValidationLayerName, "gpuav_post_process_descriptor_indexing", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &k_VkTrue });
        }
        if (config.enableShaderPrintf) {
            outChain.layerSettings.push_back({ k_ValidationLayerName, "printf_enable", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &k_VkTrue });
            m_shaderPrintfEnabled = true;
            VPX_LOG_INFO(RHI, "Vulkan Shader DebugPrintf enabled via VK_EXT_layer_settings");
        }
        outChain.layerSettingsInfo = VkLayerSettingsCreateInfoEXT{
            .sType = VK_STRUCTURE_TYPE_LAYER_SETTINGS_CREATE_INFO_EXT,
            .pNext = &outChain.debugMessengerInfo,
            .settingCount = static_cast<uint32_t>(outChain.layerSettings.size()),
            .pSettings = outChain.layerSettings.data()
        };
        outExtensions.push_back(VK_EXT_LAYER_SETTINGS_EXTENSION_NAME);
        outChain.pNext = &outChain.layerSettingsInfo;
    }

    // Build after layer settings are resolved so m_shaderPrintfEnabled is reflected in severityFlags
    outChain.debugMessengerInfo = BuildMessengerCreateInfo();

    return {};
}

std::expected<void, ValidationError> ValidationLayer::CreateMessenger(VkInstance instance) noexcept {
    if (!m_enabled || instance == VK_NULL_HANDLE) {
        return {};
    }

    VkDebugUtilsMessengerCreateInfoEXT debugInfo = BuildMessengerCreateInfo();
    VkResult res = vkCreateDebugUtilsMessengerEXT(instance, &debugInfo, nullptr, &m_debugMessenger);
    VPX_VK_CHECK(res, "vkCreateDebugUtilsMessengerEXT");
    if (res != VK_SUCCESS) {
        return std::unexpected(ValidationError::MessengerCreationFailed);
    }
    return {};
}

void ValidationLayer::DestroyMessenger(VkInstance instance) noexcept {
    if (m_debugMessenger != VK_NULL_HANDLE && instance != VK_NULL_HANDLE) {
        vkDestroyDebugUtilsMessengerEXT(instance, m_debugMessenger, nullptr);
        m_debugMessenger = VK_NULL_HANDLE;
    }
}

VkDebugUtilsMessengerCreateInfoEXT ValidationLayer::BuildMessengerCreateInfo() const noexcept {
    VkDebugUtilsMessageSeverityFlagsEXT severityFlags =
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    if (m_shaderPrintfEnabled) {
        severityFlags |= VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT;
    }

    return VkDebugUtilsMessengerCreateInfoEXT{
        .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
        .messageSeverity = severityFlags,
        .messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                       VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                       VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT,
        .pfnUserCallback = DebugCallback,
        .pUserData = m_state.get()
    };
}

VKAPI_ATTR VkBool32 VKAPI_CALL ValidationLayer::DebugCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT type,
    const VkDebugUtilsMessengerCallbackDataEXT* callbackData,
    void* userData) noexcept {

    (void)type;

    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        VPX_LOG_ERROR(RHI, "[Vulkan Validation] {}", callbackData->pMessage);
        if (userData != nullptr) {
            auto* state = static_cast<DebugCallbackState*>(userData);
            state->localErrors.fetch_add(1, std::memory_order_relaxed);
            if (state->externalErrors != nullptr) {
                state->externalErrors->fetch_add(1, std::memory_order_relaxed);
            }
        }
    } else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        VPX_LOG_WARN(RHI, "[Vulkan Validation] {}", callbackData->pMessage);
    } else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT) {
        VPX_LOG_INFO(RHI, "[Vulkan Validation Info] {}", callbackData->pMessage);
    }

    return VK_FALSE;
}

} // End of namespace vpx::rhi
