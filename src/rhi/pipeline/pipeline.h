#pragma once

#include "rhi/vulkan/context.h"

#include <volk.h>

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <string_view>

namespace vpx::rhi {

enum class PipelineError : uint8_t {
    InvalidContext,
    ShaderFileNotFound,
    ShaderModuleCreationFailed,
    PipelineLayoutCreationFailed,
    PipelineCreationFailed
};

[[nodiscard]] std::string_view PipelineErrorToString(PipelineError error) noexcept;

struct PipelineCreateInfo {
    const Context* context = nullptr;

    // SPIR-V Shader File Paths
    std::filesystem::path meshShaderPath;
    std::filesystem::path fragmentShaderPath;
    std::filesystem::path taskShaderPath;

    // Optional Descriptor Set Layout (for storage buffers / textures / bindless)
    VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;

    // Dynamic Rendering Formats
    VkFormat colorFormat = VK_FORMAT_B8G8R8A8_SRGB;
    VkFormat depthFormat = VK_FORMAT_UNDEFINED;

    VkFrontFace frontFace = VK_FRONT_FACE_CLOCKWISE;
    // Rasterization Configuration
    VkCullModeFlags cullMode = VK_CULL_MODE_NONE; // VK_CULL_MODE_NONE for 2D/triangle test
    VkPolygonMode polygonMode = VK_POLYGON_MODE_FILL;
    bool depthTest = false;
    bool depthWrite = false;
    VkCompareOp depthCompareOp = VK_COMPARE_OP_GREATER_OR_EQUAL; // Reverse-Z

    // Push Constants (up to 128 bytes)
    uint32_t pushConstantSize = 0;
    VkShaderStageFlags pushConstantStages = VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT;
};

class Pipeline final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    explicit Pipeline(PrivateToken) noexcept;
    ~Pipeline() { Destroy(); }

    // Move-only RAII semantics
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;

    Pipeline(Pipeline&& other) noexcept;
    Pipeline& operator=(Pipeline&& other) noexcept;

    // Factory Method
    [[nodiscard]] static std::expected<std::unique_ptr<Pipeline>, PipelineError>
    Create(const PipelineCreateInfo& info) noexcept;

    void Destroy() noexcept;

    // Getters
    [[nodiscard]] VkPipeline GetHandle() const noexcept { return m_pipeline; }
    [[nodiscard]] VkPipelineLayout GetLayout() const noexcept { return m_pipelineLayout; }
    [[nodiscard]] VkPipelineBindPoint GetBindPoint() const noexcept { return VK_PIPELINE_BIND_POINT_GRAPHICS; }

private:
    std::expected<void, PipelineError> InitInternal(const PipelineCreateInfo& info) noexcept;
    static std::expected<VkShaderModule, PipelineError> CreateShaderModule(VkDevice device, const std::filesystem::path& path) noexcept;

    const Context* m_context = nullptr;
    VkPipeline m_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
};

} // End of namespace vpx::rhi
