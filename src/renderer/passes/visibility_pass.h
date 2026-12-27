#pragma once

#include "rhi/vulkan/context.h"
#include "rhi/vulkan/tracy_gpu.h"
#include "rhi/pipeline/pipeline.h"
#include "renderer/targets/visibility_buffer.h"

#include <volk.h>

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>

namespace vpx::renderer {

enum class VisibilityPassError : uint8_t {
    PipelineCreationFailed
};

[[nodiscard]] std::string_view VisibilityPassErrorToString(VisibilityPassError error) noexcept;

// Compact 32-byte push constants for Direct Mesh Shaders (all geometry/culling BDA lives in GpuFrameUniforms)
struct alignas(8) MeshletPushConstants {
    uint64_t frameUniformsAddr = 0;
    uint64_t cullCountersAddr = 0;
    uint32_t counterSlot = 0; // GpuCullCounters index: 0=P1 Opaque, 1=P1 Mask, 3=P2 Opaque, 4=P2 Mask
    uint32_t isMaskPass = 0;  // 0=visibleOpaqueIdsAddr, 1=visibleMaskIdsAddr
    uint32_t isPhase2 = 0;    // 0=Phase 1, 1=Phase 2
    uint32_t _pad = 0;
};
static_assert(sizeof(MeshletPushConstants) == 32, "MeshletPushConstants must be 32 bytes");

enum class VisibilityPassPhase : uint8_t {
    Phase1Clear,
    Phase2Load
};

struct VisibilityPassParams {
    VisibilityBuffer& visibilityBuffer;
    VkImage depthImage = VK_NULL_HANDLE;
    VkImageView depthImageView = VK_NULL_HANDLE;
    VkExtent2D screenExtent{ 0, 0 };
    VkDescriptorSet bindlessDescriptorSet = VK_NULL_HANDLE;
    MeshletPushConstants pushConstants{};
    uint32_t opaqueMeshletCount = 0;
    uint32_t maskMeshletCount = 0;
    TracyVkCtx gpuProfileCtx = nullptr;

    // GPU-Driven Direct Mesh Indirect Drawing (Slot 0/1 = Phase 1 Opaque/Mask, Slot 2/3 = Phase 2 Opaque/Mask)
    VkBuffer indirectBuffer = VK_NULL_HANDLE;
    VkDeviceSize opaqueIndirectOffset = 0;
    VkDeviceSize maskIndirectOffset = sizeof(VkDrawMeshTasksIndirectCommandEXT);
    uint32_t stride = sizeof(VkDrawMeshTasksIndirectCommandEXT);
    VisibilityPassPhase phase = VisibilityPassPhase::Phase1Clear;
    bool depthWasReadByCompute = true; // Phase2Load only: true after Mid-Frame HiZPass, false if skipped (freezeView)
};

struct VisibilityPassCreateInfo {
    std::filesystem::path meshShaderPath = "shaders/meshlet.mesh.spv";
    std::filesystem::path fragmentShaderPath = "shaders/meshlet.frag.spv";
    std::filesystem::path maskMeshShaderPath = "shaders/meshlet_mask.mesh.spv";
    std::filesystem::path maskFragmentShaderPath = "shaders/meshlet_mask.frag.spv";
    VkDescriptorSetLayout bindlessSetLayout = VK_NULL_HANDLE;
    VkFormat colorFormat = VisibilityBuffer::k_Format;
    VkFormat depthFormat = VK_FORMAT_D32_SFLOAT;
    std::string_view debugName = "VisibilityPass";
};

class VisibilityPass final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    explicit VisibilityPass(PrivateToken) noexcept;
    ~VisibilityPass() { Destroy(); }

    // Move-only RAII
    VisibilityPass(const VisibilityPass&) = delete;
    VisibilityPass& operator=(const VisibilityPass&) = delete;

    VisibilityPass(VisibilityPass&& other) noexcept;
    VisibilityPass& operator=(VisibilityPass&& other) noexcept;

    [[nodiscard]] static std::expected<std::unique_ptr<VisibilityPass>, VisibilityPassError>
    Create(const rhi::Context& context, const VisibilityPassCreateInfo& info = {}) noexcept;

    void Destroy() noexcept;

    void Execute(VkCommandBuffer cmd, const VisibilityPassParams& params) noexcept;

    [[nodiscard]] VkPipeline GetPipeline() const noexcept {
        return m_opaquePipeline ? m_opaquePipeline->GetHandle() : VK_NULL_HANDLE;
    }
    [[nodiscard]] VkPipelineLayout GetPipelineLayout() const noexcept {
        return m_opaquePipeline ? m_opaquePipeline->GetLayout() : VK_NULL_HANDLE;
    }
    [[nodiscard]] std::string_view GetDebugName() const noexcept { return m_debugName; }

private:
    [[nodiscard]] std::expected<void, VisibilityPassError> InitInternal(
        const rhi::Context& context,
        const VisibilityPassCreateInfo& info
    ) noexcept;

    const rhi::Context* m_context = nullptr;
    std::unique_ptr<rhi::Pipeline> m_opaquePipeline;
    std::unique_ptr<rhi::Pipeline> m_maskPipeline;
    std::string m_debugName;
};

} // End of namespace vpx::renderer
