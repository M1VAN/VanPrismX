#pragma once

#include "rhi/vulkan/context.h"

#include <volk.h>

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace vpx::rhi {

enum class ComputePipelineError : uint8_t {
    ShaderFileNotFound,
    ShaderModuleCreationFailed,
    PipelineLayoutCreationFailed,
    PipelineCreationFailed,
    DescriptorSetLayoutCreationFailed
};

[[nodiscard]] std::string_view ComputePipelineErrorToString(ComputePipelineError error) noexcept;

struct ComputePipelineCreateInfo {
    std::filesystem::path shaderPath;
    std::string_view entryPoint = "main";

    // Automatic Internal Ownership: Define bindings here, ComputePipeline manages the layout
    bool usePushDescriptors = true;
    std::vector<VkDescriptorSetLayoutBinding> descriptorBindings{};

    // Pre-existing external layouts
    std::vector<VkDescriptorSetLayout> externalDescriptorSetLayouts{};

    uint32_t pushConstantSize = 0;
    std::string_view debugName = "ComputePipeline";
};

class ComputePipeline final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    explicit ComputePipeline(PrivateToken) noexcept;
    ~ComputePipeline() { Destroy(); }

    // Move-only RAII
    ComputePipeline(const ComputePipeline&) = delete;
    ComputePipeline& operator=(const ComputePipeline&) = delete;

    ComputePipeline(ComputePipeline&& other) noexcept;
    ComputePipeline& operator=(ComputePipeline&& other) noexcept;

    // Factory method (Context passed by reference)
    [[nodiscard]] static std::expected<std::unique_ptr<ComputePipeline>, ComputePipelineError>
    Create(const Context& context, const ComputePipelineCreateInfo& info) noexcept;

    void Destroy() noexcept;

    // Getters
    [[nodiscard]] VkPipeline GetHandle() const noexcept { return m_pipeline; }
    [[nodiscard]] VkPipelineLayout GetLayout() const noexcept { return m_layout; }
    [[nodiscard]] VkDescriptorSetLayout GetDescriptorSetLayout() const noexcept { return m_ownedDescriptorSetLayout; }
    [[nodiscard]] static constexpr VkPipelineBindPoint GetBindPoint() noexcept { return VK_PIPELINE_BIND_POINT_COMPUTE; }
    [[nodiscard]] std::string_view GetDebugName() const noexcept { return m_debugName; }

private:
    [[nodiscard]] std::expected<void, ComputePipelineError> InitInternal(
        const Context& context,
        const ComputePipelineCreateInfo& info
    ) noexcept;

    static std::expected<VkShaderModule, ComputePipelineError> CreateShaderModule(
        VkDevice device,
        const std::filesystem::path& path
    ) noexcept;

    const Context* m_context = nullptr;
    VkDescriptorSetLayout m_ownedDescriptorSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_layout = VK_NULL_HANDLE;
    VkPipeline m_pipeline = VK_NULL_HANDLE;
    std::string m_debugName;
};

} // End of namespace vpx::rhi
