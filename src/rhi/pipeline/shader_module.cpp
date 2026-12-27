#include "rhi/pipeline/shader_module.h"

#include "core/logging.h"
#include "rhi/vulkan/debug_utils.h"
#include "rhi/vulkan/vk_check.h"

#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace vpx::rhi {

std::string_view ShaderModuleErrorToString(ShaderModuleError error) noexcept {
    switch (error) {
        case ShaderModuleError::InvalidDevice:   return "Invalid VkDevice";
        case ShaderModuleError::FileNotFound:    return "SPIR-V Shader File Not Found";
        case ShaderModuleError::InvalidBytecode: return "Invalid or Empty SPIR-V Bytecode";
        case ShaderModuleError::CreationFailed:  return "VkShaderModule Creation Failed";
    }
    return "Unknown ShaderModule Error";
}

ShaderModule::ShaderModule(ShaderModule&& other) noexcept
    : m_device(std::exchange(other.m_device, VK_NULL_HANDLE))
    , m_module(std::exchange(other.m_module, VK_NULL_HANDLE)) {}

ShaderModule& ShaderModule::operator=(ShaderModule&& other) noexcept {
    if (this != &other) {
        Destroy();
        m_device = std::exchange(other.m_device, VK_NULL_HANDLE);
        m_module = std::exchange(other.m_module, VK_NULL_HANDLE);
    }
    return *this;
}

void ShaderModule::Destroy() noexcept {
    if (m_device != VK_NULL_HANDLE && m_module != VK_NULL_HANDLE) {
        vkDestroyShaderModule(m_device, m_module, nullptr);
    }
    m_module = VK_NULL_HANDLE;
    m_device = VK_NULL_HANDLE;
}

std::expected<ShaderModule, ShaderModuleError> ShaderModule::Create(
    VkDevice device,
    const std::filesystem::path& path,
    std::string_view debugName
) noexcept {
    if (device == VK_NULL_HANDLE) {
        return std::unexpected(ShaderModuleError::InvalidDevice);
    }

    std::ifstream file(path, std::ios::ate | std::ios::binary);
    if (!file.is_open()) {
        VPX_LOG_ERROR(RHI, "Failed to open SPIR-V shader file: {}", path.string());
        return std::unexpected(ShaderModuleError::FileNotFound);
    }

    const std::streampos filePos = file.tellg();
    if (filePos <= 0 || (static_cast<size_t>(filePos) % 4u) != 0u) {
        VPX_LOG_ERROR(RHI, "Invalid SPIR-V bytecode size ({}) in file: {}", static_cast<long long>(filePos), path.string());
        return std::unexpected(ShaderModuleError::InvalidBytecode);
    }

    const size_t fileSize = static_cast<size_t>(filePos);
    std::vector<uint32_t> bytecode(fileSize / sizeof(uint32_t));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(bytecode.data()), static_cast<std::streamsize>(fileSize));
    if (!file.good()) {
        VPX_LOG_ERROR(RHI, "Failed reading SPIR-V bytecode from file: {}", path.string());
        return std::unexpected(ShaderModuleError::InvalidBytecode);
    }

    const VkShaderModuleCreateInfo createInfo{
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .codeSize = fileSize,
        .pCode = bytecode.data()
    };

    VkShaderModule shaderModule = VK_NULL_HANDLE;
    const VkResult res = vkCreateShaderModule(device, &createInfo, nullptr, &shaderModule);
    VPX_VK_CHECK(res, "vkCreateShaderModule");
    if (res != VK_SUCCESS) {
        return std::unexpected(ShaderModuleError::CreationFailed);
    }

#ifndef NDEBUG
    if (!debugName.empty()) {
        SetDebugObjectName(device, VK_OBJECT_TYPE_SHADER_MODULE, shaderModule, debugName);
    } else {
        const std::string fallbackName = path.filename().string();
        SetDebugObjectName(device, VK_OBJECT_TYPE_SHADER_MODULE, shaderModule, fallbackName);
    }
#else
    (void)debugName;
#endif

    return ShaderModule(device, shaderModule);
}

} // namespace vpx::rhi
