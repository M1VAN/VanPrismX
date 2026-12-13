#pragma once

#include "renderer/targets/hdr_color_buffer.h"
#include "rhi/pipeline/pipeline.h"
#include "rhi/resources/sampler.h"
#include "rhi/vulkan/context.h"
#include "rhi/vulkan/tracy_gpu.h"

#include <volk.h>

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>

namespace vpx::renderer {

enum class ToneMapPassError : uint8_t {
    DescriptorSetLayoutFailed,
    SamplerCreationFailed,
    PipelineCreationFailed
};

[[nodiscard]] std::string_view ToneMapPassErrorToString(ToneMapPassError error) noexcept;

struct alignas(16) ToneMapPushConstants {
    float exposureEV = 0.0f;
    uint32_t toneMapMode = 0; // 0: Khronos PBR Neutral, 1: AgX, 2: ACES
    uint32_t applyManualSrgb = 0;
    uint32_t _pad = 0;
};
static_assert(sizeof(ToneMapPushConstants) == 16, "ToneMapPushConstants must be 16 bytes");

struct ToneMapPassCreateInfo {
    std::filesystem::path meshShaderPath = "shaders/fullscreen.mesh.spv";
    std::filesystem::path fragmentShaderPath = "shaders/tonemap.frag.spv";
    VkFormat colorFormat = VK_FORMAT_B8G8R8A8_SRGB;
    std::string_view debugName = "ToneMapPass";
};

struct ToneMapPassParams {
    HdrColorBuffer& srcHdrColor;
    VkImage dstSwapchainImage = VK_NULL_HANDLE;
    VkImageView dstSwapchainImageView = VK_NULL_HANDLE;
    VkExtent2D dstExtent{ 0, 0 };
    float exposureEV = 0.0f;
    uint32_t toneMapMode = 0;
    TracyVkCtx gpuProfileCtx = nullptr;
};

class ToneMapPass final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    explicit ToneMapPass(PrivateToken) noexcept;
    ~ToneMapPass() { Destroy(); }

    ToneMapPass(const ToneMapPass&) = delete;
    ToneMapPass& operator=(const ToneMapPass&) = delete;
    ToneMapPass(ToneMapPass&& other) noexcept;
    ToneMapPass& operator=(ToneMapPass&& other) noexcept;

    [[nodiscard]] static std::expected<std::unique_ptr<ToneMapPass>, ToneMapPassError>
    Create(const rhi::Context& context, const ToneMapPassCreateInfo& info = {}) noexcept;

    void Destroy() noexcept;

    void Execute(VkCommandBuffer cmd, const ToneMapPassParams& params) noexcept;

private:
    [[nodiscard]] std::expected<void, ToneMapPassError> InitInternal(
        const rhi::Context& context,
        const ToneMapPassCreateInfo& info
    ) noexcept;

    const rhi::Context* m_context = nullptr;
    VkDescriptorSetLayout m_pushDescLayout = VK_NULL_HANDLE;
    std::unique_ptr<rhi::Sampler> m_linearClampSampler;
    std::unique_ptr<rhi::Pipeline> m_pipeline;
    bool m_isSrgbTarget = true;
    std::string m_debugName;
};

} // namespace vpx::renderer
