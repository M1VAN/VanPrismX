#pragma once

#include "rhi/vulkan/context.h"
#include "rhi/vulkan/tracy_gpu.h"
#include "rhi/pipeline/compute_pipeline.h"
#include "renderer/targets/visibility_buffer.h"
#include "renderer/targets/hdr_color_buffer.h"

#include <volk.h>
#include <glm/glm.hpp>

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <string_view>
#include <string>

namespace vpx::renderer {

enum class ResolvePassError : uint8_t {
    DescriptorSetLayoutCreationFailed,
    PipelineCreationFailed
};

[[nodiscard]] std::string_view ResolvePassErrorToString(ResolvePassError error) noexcept;

// Execution payload passed each frame
struct ResolvePassParams {
    VisibilityBuffer& visibilityBuffer;
    HdrColorBuffer& hdrColorBuffer;

    VkDescriptorSet bindlessDescriptorSet = VK_NULL_HANDLE;
    VkDeviceAddress frameUniformsAddress = 0;
    VkExtent2D screenExtent{ 0, 0 };
    uint32_t hizTexIdx = 0;
    int32_t hizMipPreview = -1; // -1 = off, >= 0 = preview mip level
    VkExtent2D hizExtent{ 0, 0 };
    uint32_t shadowMaskTexIdx = 0;
    uint32_t restirDiTexIdx = 0;
    uint32_t restirDupTexIdx = 0;
    uint32_t diffuseGiTexIdx = 0;
    uint32_t specularGiTexIdx = 0;
    uint32_t guideNormalDepthTexIdx = 0;
    VkImage accumImage = VK_NULL_HANDLE;
    VkImageView accumImageView = VK_NULL_HANDLE;
    uint32_t accumFrameCount = 0; // 0 = progressive accumulation disabled; >= 1 = active sample count
    bool visBufferAlreadyShaderRead = false;
    TracyVkCtx gpuProfileCtx = nullptr;
};

struct alignas(8) ResolvePushConstants {
    uint64_t frameUniformsAddr = 0;
    glm::uvec2 screenExtent{ 0, 0 };
    uint32_t hizTexIdx = 0;
    int32_t hizMipPreview = -1;
    glm::uvec2 hizExtent{ 0, 0 };
    uint32_t shadowMaskTexIdx = 0;
    uint32_t restirDiTexIdx = 0;
    uint32_t restirDupTexIdx = 0;
    uint32_t diffuseGiTexIdx = 0;
    uint32_t specularGiTexIdx = 0;
    uint32_t guideNormalDepthTexIdx = 0;
    uint32_t accumFrameCount = 0;
    uint32_t _pad = 0;
};
static_assert(sizeof(ResolvePushConstants) == 64, "ResolvePushConstants must be exactly 64 bytes");

// Pass Creation Info
struct ResolvePassCreateInfo {
    std::filesystem::path shaderPath = "shaders/visbuffer_resolve.comp.spv";
    VkDescriptorSetLayout bindlessSetLayout = VK_NULL_HANDLE;
    std::string_view debugName = "VisibilityResolvePass";
};

class ResolvePass final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    explicit ResolvePass(PrivateToken) noexcept;
    ~ResolvePass() { Destroy(); }

    // Move-only RAII
    ResolvePass(const ResolvePass&) = delete;
    ResolvePass& operator=(const ResolvePass&) = delete;

    ResolvePass(ResolvePass&& other) noexcept;
    ResolvePass& operator=(ResolvePass&& other) noexcept;

    // Factory method
    [[nodiscard]] static std::expected<std::unique_ptr<ResolvePass>, ResolvePassError>
    Create(const rhi::Context& context, const ResolvePassCreateInfo& info = {}) noexcept;

    void Destroy() noexcept;

    // non-virtual execution
    void Execute(VkCommandBuffer cmd, const ResolvePassParams& params) noexcept;

    // Getters
    [[nodiscard]] VkPipeline GetPipeline() const noexcept {
        return m_pipeline ? m_pipeline->GetHandle() : VK_NULL_HANDLE;
    }
    [[nodiscard]] VkPipelineLayout GetPipelineLayout() const noexcept {
        return m_pipeline ? m_pipeline->GetLayout() : VK_NULL_HANDLE;
    }
    [[nodiscard]] VkDescriptorSetLayout GetDescriptorSetLayout() const noexcept {
        return m_pipeline ? m_pipeline->GetDescriptorSetLayout() : VK_NULL_HANDLE;
    }
    [[nodiscard]] std::string_view GetDebugName() const noexcept { return m_debugName; }

private:
    [[nodiscard]] std::expected<void, ResolvePassError> InitInternal(
        const rhi::Context& context,
        const ResolvePassCreateInfo& info
    ) noexcept;

    const rhi::Context* m_context = nullptr;
    std::unique_ptr<rhi::ComputePipeline> m_pipeline;
    std::string m_debugName;
};

} // End of namespace vpx::renderer
