#pragma once

#include "rhi/vulkan/context.h"
#include "rhi/resources/buffer.h"
#include "renderer/scene/camera.h"
#include "renderer/scene/meshlet_model.h"
#include "renderer/passes/visibility_pass.h"

#include <volk.h>
#include <glm/glm.hpp>

#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <string_view>

namespace vpx::renderer {

struct alignas(16) GpuCullingParams {
    glm::vec4 frustumPlanes[6];
    glm::vec4 cameraPos;
    glm::vec4 _pad{ 0.0f }; // Rounds to 128
};
static_assert(sizeof(GpuCullingParams) == 128, "GpuCullingParams must be 128 bytes");

struct alignas(4) GpuCullingOutputs {
    uint32_t visibleMeshlets = 0;
};
static_assert(sizeof(GpuCullingOutputs) == 4, "GpuCullingOutputs must be 4 bytes");

enum class MeshletCullerError : uint8_t {
    BufferAllocationFailed
};

[[nodiscard]] std::string_view MeshletCullerErrorToString(MeshletCullerError error) noexcept;

struct MeshletCullerSettings {
    bool enableFrustum = true;
    bool enableCone = true;
    bool freezeView = false;
};

struct MeshletCullerCreateInfo {
    uint32_t maxDrawCount = 2; // Slot 0: Opaque, Slot 1: Alpha-Mask
    std::string_view debugName = "MeshletCuller";
};

class MeshletCuller final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    static constexpr size_t k_SlotAlignment = 64;

    explicit MeshletCuller(PrivateToken) noexcept;
    ~MeshletCuller() { Destroy(); }

    // Move-only RAII
    MeshletCuller(const MeshletCuller&) = delete;
    MeshletCuller& operator=(const MeshletCuller&) = delete;

    MeshletCuller(MeshletCuller&& other) noexcept;
    MeshletCuller& operator=(MeshletCuller&& other) noexcept;

    [[nodiscard]] static std::expected<std::unique_ptr<MeshletCuller>, MeshletCullerError>
    Create(const rhi::Context& context, const MeshletCullerCreateInfo& info = {}) noexcept;

    void Destroy() noexcept;

    [[nodiscard]] uint32_t ReadbackTelemetry(uint32_t frameIndex) noexcept;

    void RecordTelemetryCopy(VkCommandBuffer cmd, uint32_t frameIndex) const noexcept;

    [[nodiscard]] MeshletPushConstants Prepare(
        VkCommandBuffer cmd,
        uint32_t frameIndex,
        const Camera& camera,
        const MeshletModel& model,
        VkDeviceAddress frameUniformsAddr
    ) noexcept;

    // Buffers for vkCmdDrawMeshTasksIndirectCountEXT (slot 0 = Opaque, slot 1 = Mask)
    [[nodiscard]] VkBuffer GetIndirectCommandBuffer() const noexcept {
        return m_indirectBuffer ? m_indirectBuffer->GetHandle() : VK_NULL_HANDLE;
    }
    [[nodiscard]] VkBuffer GetCountBuffer() const noexcept {
        return m_countBuffer ? m_countBuffer->GetHandle() : VK_NULL_HANDLE;
    }
    [[nodiscard]] VkDeviceSize GetIndirectOffset(uint32_t frameIndex, uint32_t slot = 0) const noexcept {
        return (static_cast<VkDeviceSize>(frameIndex) * m_maxDrawCount + slot) * sizeof(VkDrawMeshTasksIndirectCommandEXT);
    }
    [[nodiscard]] VkDeviceSize GetCountOffset(uint32_t frameIndex, uint32_t slot = 0) const noexcept {
        return (static_cast<VkDeviceSize>(frameIndex) * m_maxDrawCount + slot) * k_SlotAlignment;
    }
    [[nodiscard]] uint32_t GetMaxDrawCount() const noexcept { return m_maxDrawCount; }

    // Settings & Telemetry
    [[nodiscard]] MeshletCullerSettings& GetSettings() noexcept { return m_settings; }
    [[nodiscard]] const MeshletCullerSettings& GetSettings() const noexcept { return m_settings; }
    [[nodiscard]] uint32_t GetLastVisibleMeshlets() const noexcept { return m_lastVisibleMeshlets; }
    [[nodiscard]] std::string_view GetDebugName() const noexcept { return m_debugName; }

    // BDA Addresses for shaders (Inlined for zero-overhead in DrawFrame)
    [[nodiscard]] VkDeviceAddress GetCullingParamsAddress(uint32_t frameIndex) const noexcept {
        return m_cullingParamsBuffer ? m_cullingParamsBuffer->GetDeviceAddress() + (frameIndex * sizeof(GpuCullingParams)) : 0;
    }
    [[nodiscard]] VkDeviceAddress GetCullingOutputAddress(uint32_t frameIndex) const noexcept {
        return m_cullingOutputBuffer ? m_cullingOutputBuffer->GetDeviceAddress() + (frameIndex * k_SlotAlignment) : 0;
    }

private:
    [[nodiscard]] std::expected<void, MeshletCullerError> AllocateBuffers(const rhi::Context& context) noexcept;

    const rhi::Context* m_context = nullptr;

    // Culling Parameters & Outputs
    std::unique_ptr<rhi::Buffer> m_cullingParamsBuffer;
    std::unique_ptr<rhi::Buffer> m_cullingOutputBuffer; // DeviceLocal VRAM (fast GPU L2 atomics)
    std::unique_ptr<rhi::Buffer> m_cullingReadbackBuffer; // Host-Cached RAM (CPU readback target)

    // Indirect Command & Count Buffers
    std::unique_ptr<rhi::Buffer> m_indirectBuffer;
    std::unique_ptr<rhi::Buffer> m_countBuffer;

    GpuCullingParams m_frozenCullingParams{};
    MeshletCullerSettings m_settings{};
    uint32_t m_lastVisibleMeshlets = 0;
    uint32_t m_maxDrawCount = 1;
    std::string m_debugName;
};

} // End of namespace vpx::renderer
