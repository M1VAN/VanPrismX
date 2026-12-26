#pragma once

#include "renderer/targets/hiz_pyramid.h"
#include "rhi/pipeline/compute_pipeline.h"
#include "rhi/vulkan/context.h"
#include "rhi/vulkan/tracy_gpu.h"

#include <volk.h>
#include <glm/glm.hpp>

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>

namespace vpx::renderer {

enum class HiZPassError : uint8_t {
    PipelineCreationFailed
};

[[nodiscard]] std::string_view HiZPassErrorToString(HiZPassError error) noexcept;

struct alignas(8) HiZPassPushConstants {
    glm::uvec2 srcExtent{ 0, 0 };
    glm::uvec2 dstExtent{ 0, 0 };
};
static_assert(sizeof(HiZPassPushConstants) == 16, "HiZPassPushConstants must be 16 bytes");

struct HiZPassCreateInfo {
    std::filesystem::path mip0ShaderPath = "shaders/hiz_mip0.comp.spv";
    std::filesystem::path downsampleShaderPath = "shaders/hiz_downsample.comp.spv";
    std::string_view debugName = "HiZPass";
};

struct HiZPassParams {
    VkImage depthImage = VK_NULL_HANDLE;
    VkImageView depthImageView = VK_NULL_HANDLE;
    VkExtent2D depthExtent{ 0, 0 };
    HiZPyramid& hizPyramid;
    TracyVkCtx gpuProfileCtx = nullptr;
    bool transitionDepthToReadOnly = true; // Caller can batch or let HiZPass transition D32
};

// Multi-Pass Reverse-Z MIN Hi-Z Pyramid generator using Push Descriptors + Sync2 barriers.
// Post-condition: all mips 0..mipCount-1 of hizPyramid are left in VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL.
class HiZPass final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    explicit HiZPass(PrivateToken) noexcept;
    ~HiZPass() { Destroy(); }

    // Move-only RAII
    HiZPass(const HiZPass&) = delete;
    HiZPass& operator=(const HiZPass&) = delete;
    HiZPass(HiZPass&& other) noexcept;
    HiZPass& operator=(HiZPass&& other) noexcept;

    [[nodiscard]] static std::expected<std::unique_ptr<HiZPass>, HiZPassError>
    Create(const rhi::Context& context, const HiZPassCreateInfo& info = {}) noexcept;

    void Destroy() noexcept;

    void Execute(VkCommandBuffer cmd, const HiZPassParams& params) noexcept;

    [[nodiscard]] std::string_view GetDebugName() const noexcept { return m_debugName; }

private:
    [[nodiscard]] std::expected<void, HiZPassError> InitInternal(
        const rhi::Context& context,
        const HiZPassCreateInfo& info
    ) noexcept;

    const rhi::Context* m_context = nullptr;
    std::unique_ptr<rhi::ComputePipeline> m_mip0Pipeline;
    std::unique_ptr<rhi::ComputePipeline> m_downsamplePipeline;
    std::string m_debugName;
};

} // namespace vpx::renderer
