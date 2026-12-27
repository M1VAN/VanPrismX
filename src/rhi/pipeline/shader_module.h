#pragma once

#include <volk.h>

#include <cstdint>
#include <expected>
#include <filesystem>
#include <string_view>

namespace vpx::rhi {

enum class ShaderModuleError : uint8_t {
    InvalidDevice,
    FileNotFound,
    InvalidBytecode,
    CreationFailed
};

[[nodiscard]] std::string_view ShaderModuleErrorToString(ShaderModuleError error) noexcept;

// Move-only RAII wrapper for a temporary VkShaderModule loaded from SPIR-V on disk.
class ShaderModule final {
public:
    ShaderModule() noexcept = default;
    ~ShaderModule() { Destroy(); }

    ShaderModule(const ShaderModule&) = delete;
    ShaderModule& operator=(const ShaderModule&) = delete;

    ShaderModule(ShaderModule&& other) noexcept;
    ShaderModule& operator=(ShaderModule&& other) noexcept;

    [[nodiscard]] static std::expected<ShaderModule, ShaderModuleError> Create(
        VkDevice device,
        const std::filesystem::path& path,
        std::string_view debugName = {}
    ) noexcept;

    void Destroy() noexcept;

    [[nodiscard]] VkShaderModule GetHandle() const noexcept { return m_module; }
    [[nodiscard]] bool IsValid() const noexcept { return m_module != VK_NULL_HANDLE; }

private:
    ShaderModule(VkDevice device, VkShaderModule module) noexcept
        : m_device(device), m_module(module) {}

    VkDevice m_device = VK_NULL_HANDLE;
    VkShaderModule m_module = VK_NULL_HANDLE;
};

} // namespace vpx::rhi
