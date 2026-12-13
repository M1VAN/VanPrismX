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

// Compact 24-byte push constants (all geometry/material/culling BDA lives in GpuFrameUniforms)
struct alignas(8) MeshletPushConstants {
    uint64_t frameUniformsAddr = 0;
    uint32_t meshletOffset = 0;
    uint32_t meshletCount = 0;
    uint32_t cullingFlags = 0;
    uint32_t _pad = 0;
};
static_assert(sizeof(MeshletPushConstants) == 24, "MeshletPushConstants must be 24 bytes");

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

    // GPU-Driven Indirect Drawing parameters (Slot 0 = Opaque, Slot 1 = Mask)
    VkBuffer indirectBuffer = VK_NULL_HANDLE;
    VkDeviceSize opaqueIndirectOffset = 0;
    VkDeviceSize maskIndirectOffset = 0;
    VkBuffer countBuffer = VK_NULL_HANDLE;
    VkDeviceSize opaqueCountOffset = 0;
    VkDeviceSize maskCountOffset = 0;
    uint32_t stride = sizeof(VkDrawMeshTasksIndirectCommandEXT);
};

struct VisibilityPassCreateInfo {
    std::filesystem::path taskShaderPath = "shaders/meshlet.task.spv";
    std::filesystem::path meshShaderPath = "shaders/meshlet.mesh.spv";
    std::filesystem::path fragmentShaderPath = "shaders/meshlet.frag.spv";
    std::filesystem::path maskMeshShaderPath = "shaders/meshlet_mask.mesh.spv";
    std::filesystem::path maskFragmentShaderPath = "shaders/meshlet_mask.frag.spv";
    VkDescriptorSetLayout bindlessSetLayout = VK_NULL_HANDLE;
    VkFormat colorFormat = VisibilityBuffer::Format;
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
