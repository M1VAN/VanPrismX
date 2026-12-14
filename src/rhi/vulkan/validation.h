#pragma once

#include <volk.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <expected>
#include <memory>
#include <string_view>
#include <vector>

namespace vpx::rhi {

enum class ValidationError : uint8_t {
    LayerMissing,
    MessengerCreationFailed
};

[[nodiscard]] std::string_view ValidationErrorToString(ValidationError error) noexcept;

struct ValidationConfig {
    bool enableValidationLayers = true;
    bool forceValidationInRelease = false;
    bool requireValidationLayers = false;
    bool enableSyncValidation = false;
    bool enableGpuAssistedValidation = false;
    bool enableShaderPrintf = false;
    std::atomic<uint32_t>* externalErrorCounter = nullptr;
};

// Stack-pinned pNext chain for vkCreateInstance. Non-movable so internal pointers never dangle.
struct ValidationInstanceChain final {
    ValidationInstanceChain() = default;
    ValidationInstanceChain(const ValidationInstanceChain&) = delete;
    ValidationInstanceChain& operator=(const ValidationInstanceChain&) = delete;
    ValidationInstanceChain(ValidationInstanceChain&&) = delete;
    ValidationInstanceChain& operator=(ValidationInstanceChain&&) = delete;

    VkDebugUtilsMessengerCreateInfoEXT debugMessengerInfo{};
    std::vector<VkLayerSettingEXT> layerSettings;
    VkLayerSettingsCreateInfoEXT layerSettingsInfo{};
    const void* pNext = nullptr;
};

class ValidationLayer final {
public:
    ValidationLayer() = default;
    ~ValidationLayer() = default;

    // Move-only RAII (caller must invoke DestroyMessenger(instance) before vkDestroyInstance)
    ValidationLayer(const ValidationLayer&) = delete;
    ValidationLayer& operator=(const ValidationLayer&) = delete;

    ValidationLayer(ValidationLayer&& other) noexcept;
    ValidationLayer& operator=(ValidationLayer&& other) noexcept;

    // Resolves validation/SyncVal availability, appends required layers/extensions, and builds outChain.
    [[nodiscard]] std::expected<void, ValidationError> PrepareInstanceChain(
        const ValidationConfig& config,
        std::vector<const char*>& outExtensions,
        std::vector<const char*>& outLayers,
        ValidationInstanceChain& outChain
    ) noexcept;

    // Creates persistent VkDebugUtilsMessengerEXT after volkLoadInstance(instance).
    [[nodiscard]] std::expected<void, ValidationError> CreateMessenger(VkInstance instance) noexcept;

    // Destroys VkDebugUtilsMessengerEXT; intentionally keeps m_state alive for vkDestroyInstance callbacks.
    void DestroyMessenger(VkInstance instance) noexcept;

    [[nodiscard]] bool IsEnabled() const noexcept { return m_enabled; }
    [[nodiscard]] bool IsSyncValidationEnabled() const noexcept { return m_syncValidationEnabled; }
    [[nodiscard]] uint32_t GetErrorCount() const noexcept {
        return m_state ? m_state->localErrors.load(std::memory_order_relaxed) : 0;
    }

private:
    struct DebugCallbackState {
        std::atomic<uint32_t> localErrors{0};
        std::atomic<uint32_t>* externalErrors = nullptr;
    };

    [[nodiscard]] VkDebugUtilsMessengerCreateInfoEXT BuildMessengerCreateInfo() const noexcept;

    static VKAPI_ATTR VkBool32 VKAPI_CALL DebugCallback(
        VkDebugUtilsMessageSeverityFlagBitsEXT severity,
        VkDebugUtilsMessageTypeFlagsEXT type,
        const VkDebugUtilsMessengerCallbackDataEXT* callbackData,
        void* userData) noexcept;

    VkDebugUtilsMessengerEXT m_debugMessenger = VK_NULL_HANDLE;
    std::unique_ptr<DebugCallbackState> m_state;
    bool m_enabled = false;
    bool m_syncValidationEnabled = false;
    bool m_shaderPrintfEnabled = false;
};

} // End of namespace vpx::rhi
