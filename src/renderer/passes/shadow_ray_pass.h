#pragma once

#include "renderer/targets/shadow_mask_buffer.h"
#include "renderer/targets/visibility_buffer.h"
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

enum class ShadowRayPassError : uint8_t {
    UnsupportedHardware,
    PipelineCreationFailed
};

[[nodiscard]] std::string_view ShadowRayPassErrorToString(ShadowRayPassError error) noexcept;

struct alignas(8) ShadowRayPushConstants {
    uint64_t frameUniformsAddr = 0;
    glm::uvec2 screenExtent{ 0, 0 };
    float terminatorStrength = 0.5f;
    uint32_t _pad = 0;
};
static_assert(sizeof(ShadowRayPushConstants) == 24, "ShadowRayPushConstants must be 24 bytes");

struct ShadowRayPassCreateInfo {
    std::filesystem::path shaderPath = "shaders/shadow_ray.comp.spv";
    VkDescriptorSetLayout bindlessSetLayout = VK_NULL_HANDLE;
    std::string_view debugName = "ShadowRayPass";
};

struct ShadowRayPassParams {
    VisibilityBuffer& visibilityBuffer;
    ShadowMaskBuffer& shadowMask;
    VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;
    VkDescriptorSet bindlessDescriptorSet = VK_NULL_HANDLE;
    VkDeviceAddress frameUniformsAddress = 0;
    VkExtent2D screenExtent{ 0, 0 };
    float terminatorStrength = 0.5f;
    TracyVkCtx gpuProfileCtx = nullptr;
};

class ShadowRayPass final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    explicit ShadowRayPass(PrivateToken) noexcept;
    ~ShadowRayPass() { Destroy(); }

    ShadowRayPass(const ShadowRayPass&) = delete;
    ShadowRayPass& operator=(const ShadowRayPass&) = delete;
    ShadowRayPass(ShadowRayPass&& other) noexcept;
    ShadowRayPass& operator=(ShadowRayPass&& other) noexcept;

    [[nodiscard]] static std::expected<std::unique_ptr<ShadowRayPass>, ShadowRayPassError>
    Create(const rhi::Context& context, const ShadowRayPassCreateInfo& info = {}) noexcept;

    void Destroy() noexcept;

    // Transitions VisibilityBuffer (COLOR_ATTACHMENT_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL)
    // and ShadowMask (UNDEFINED -> GENERAL -> SHADER_READ_ONLY_OPTIMAL).
    void Execute(VkCommandBuffer cmd, const ShadowRayPassParams& params) noexcept;

private:
    [[nodiscard]] std::expected<void, ShadowRayPassError>
    InitInternal(const rhi::Context& context, const ShadowRayPassCreateInfo& info) noexcept;

    const rhi::Context* m_context = nullptr;
    std::unique_ptr<rhi::ComputePipeline> m_pipeline;
    std::string m_debugName;
};

} // namespace vpx::renderer
