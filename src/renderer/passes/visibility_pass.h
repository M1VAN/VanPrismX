#pragma once

#include "rhi/vulkan/context.h"
#include "rhi/vulkan/tracy_gpu.h"
#include "rhi/pipeline/pipeline.h"
#include "renderer/targets/visibility_buffer.h"

#include <volk.h>
#include <glm/glm.hpp>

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

struct alignas(16) MeshletPushConstants {
    glm::mat4 modelViewProjection;
    glm::mat4 modelMatrix;
    uint64_t vertexBufferAddress;
    uint64_t meshletBufferAddress;
    uint64_t meshletVerticesAddress;
    uint64_t meshletTrianglesAddress;
    uint64_t meshletBoundsAddress;
    uint64_t cullingParamsAddress;
    uint64_t cullingOutputAddress;
    float time;
    uint32_t totalMeshlets;
    uint32_t instanceID;
    uint32_t materialID;
    uint32_t cullingFlags;
    uint32_t _pad;
};
static_assert(sizeof(MeshletPushConstants) == 208, "MeshletPushConstants must be 208 bytes");

struct VisibilityPassParams {
    VisibilityBuffer& visibilityBuffer;
    VkImage depthImage = VK_NULL_HANDLE;
    VkImageView depthImageView = VK_NULL_HANDLE;
    VkExtent2D screenExtent{ 0, 0 };
    MeshletPushConstants pushConstants{};
    TracyVkCtx gpuProfileCtx = nullptr;

    // GPU-Driven Indirect Drawing parameters
    VkBuffer indirectBuffer = VK_NULL_HANDLE;
    VkDeviceSize indirectOffset = 0;
    VkBuffer countBuffer = VK_NULL_HANDLE;
    VkDeviceSize countOffset = 0;
    uint32_t maxDrawCount = 1;
    uint32_t stride = sizeof(VkDrawMeshTasksIndirectCommandEXT);
};

struct VisibilityPassCreateInfo {
    std::filesystem::path taskShaderPath = "shaders/meshlet.task.spv";
    std::filesystem::path meshShaderPath = "shaders/meshlet.mesh.spv";
    std::filesystem::path fragmentShaderPath = "shaders/meshlet.frag.spv";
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

    // Factory Method
    [[nodiscard]] static std::expected<std::unique_ptr<VisibilityPass>, VisibilityPassError>
    Create(const rhi::Context& context, const VisibilityPassCreateInfo& info = {}) noexcept;

    void Destroy() noexcept;

    // Non-virtual execution
    void Execute(VkCommandBuffer cmd, const VisibilityPassParams& params) noexcept;

    // Getters
    [[nodiscard]] VkPipeline GetPipeline() const noexcept {
        return m_pipeline ? m_pipeline->GetHandle() : VK_NULL_HANDLE;
    }
    [[nodiscard]] VkPipelineLayout GetPipelineLayout() const noexcept {
        return m_pipeline ? m_pipeline->GetLayout() : VK_NULL_HANDLE;
    }
    [[nodiscard]] std::string_view GetDebugName() const noexcept { return m_debugName; }

private:
    [[nodiscard]] std::expected<void, VisibilityPassError> InitInternal(
        const rhi::Context& context,
        const VisibilityPassCreateInfo& info
    ) noexcept;

    const rhi::Context* m_context = nullptr;
    std::unique_ptr<rhi::Pipeline> m_pipeline;
    std::string m_debugName;
};

} // End of namespace vpx::renderer
