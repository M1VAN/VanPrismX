#pragma once

#include "rhi/pipeline/compute_pipeline.h"
#include "rhi/resources/buffer.h"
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

class Camera;

struct alignas(16) GpuCullingParams {
    glm::vec4 frustumPlanes[6];
    glm::vec4 cameraPos;
    glm::vec4 _pad{ 0.0f }; // Rounds to 128
};
static_assert(sizeof(GpuCullingParams) == 128, "GpuCullingParams must be 128 bytes");

struct alignas(16) GpuCullingOutputs {
    uint32_t visibleMeshlets = 0; // Offset 0  (finalVisible = phase1Visible + phase2Rescued)
    uint32_t frustumCulled = 0;   // Offset 4
    uint32_t coneCulled = 0;      // Offset 8
    uint32_t phase1Occluded = 0;  // Offset 12 (sent to Phase 2 candidates when two-phase enabled)
    uint32_t phase1Visible = 0;   // Offset 16
    uint32_t phase2Rescued = 0;   // Offset 20
    uint32_t _pad[10]{};          // Offset 24..63 -> 64 bytes
};
static_assert(sizeof(GpuCullingOutputs) == 64, "GpuCullingOutputs must be 64 bytes");

struct alignas(16) GpuCullCounters {
    uint32_t phase1VisibleOpaque = 0;  // Slot 0
    uint32_t phase1VisibleMask = 0;    // Slot 1
    uint32_t phase2CandidateCount = 0; // Slot 2
    uint32_t phase2VisibleOpaque = 0;  // Slot 3
    uint32_t phase2VisibleMask = 0;    // Slot 4
    uint32_t _pad[3]{ 0, 0, 0 };       // Offset 20..31 -> 32 bytes
};
static_assert(sizeof(GpuCullCounters) == 32, "GpuCullCounters must be 32 bytes");

struct alignas(8) ComputeCullPushConstants {
    uint64_t frameUniformsAddr = 0;
    uint64_t cullCountersAddr = 0;
    uint32_t cullingFlags = 0; // bit 0: frustum, bit 1: cone
    uint32_t isPhase2 = 0;     // 0 = Phase 1, 1 = Phase 2
    uint32_t _pad0 = 0;
    uint32_t _pad1 = 0;
};
static_assert(sizeof(ComputeCullPushConstants) == 32, "ComputeCullPushConstants must be 32 bytes");

struct alignas(8) CullFinalizePushConstants {
    uint64_t cullCountersAddr = 0;
    uint64_t indirectCmdAddr = 0;
    uint64_t phase2DispatchIndirectAddr = 0;
    uint32_t isPhase2 = 0;
    uint32_t _pad = 0;
};
static_assert(sizeof(CullFinalizePushConstants) == 32, "CullFinalizePushConstants must be 32 bytes");

enum class MeshletCullerError : uint8_t {
    BufferAllocationFailed,
    PipelineCreationFailed
};

[[nodiscard]] std::string_view MeshletCullerErrorToString(MeshletCullerError error) noexcept;

struct MeshletCullerSettings {
    bool enableFrustum = true;
    bool enableCone = true;
    bool freezeView = false;
};

struct MeshletCullerCreateInfo {
    std::filesystem::path cullShaderPath = "shaders/meshlet_cull.comp.spv";
    std::filesystem::path finalizeShaderPath = "shaders/meshlet_cull_finalize.comp.spv";
    VkDescriptorSetLayout bindlessSetLayout = VK_NULL_HANDLE;
    uint32_t initialCapacity = 65536u;
    std::string_view debugName = "MeshletCuller";
};

class MeshletCuller final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    static constexpr size_t k_SlotAlignment = 256;
    static constexpr uint32_t k_IndirectSlotCount = 4; // 0=P1 Opaque, 1=P1 Mask, 2=P2 Opaque, 3=P2 Mask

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

    // Ensures visible/candidate ID buffers hold at least totalMeshlets entries.
    [[nodiscard]] std::expected<void, MeshletCullerError> EnsureCapacity(uint32_t totalMeshlets) noexcept;

    const GpuCullingOutputs& ReadbackTelemetry(uint32_t frameIndex) noexcept;
    void RecordTelemetryCopy(VkCommandBuffer cmd, uint32_t frameIndex) const noexcept;

    // Uploads GpuCullingParams for the frame (respecting freezeView) and returns active cullingFlags.
    [[nodiscard]] uint32_t UpdateCullingParams(uint32_t frameIndex, const Camera& camera) noexcept;

    // Phase 1 Compute Cull -> B1f -> Finalize (Slots 0/1 + phase2DispatchIndirect) -> B2
    void RecordPhase1Cull(
        VkCommandBuffer cmd,
        uint32_t frameIndex,
        VkDescriptorSet bindlessSet,
        VkDeviceAddress frameUniformsAddr,
        uint32_t totalMeshlets,
        uint32_t cullingFlags,
        TracyVkCtx gpuProfileCtx = nullptr
    ) noexcept;

    // Phase 2 Compute Cull (vkCmdDispatchIndirect) -> B4f -> Finalize (Slots 2/3) -> B5c
    void RecordPhase2Cull(
        VkCommandBuffer cmd,
        uint32_t frameIndex,
        VkDescriptorSet bindlessSet,
        VkDeviceAddress frameUniformsAddr,
        uint32_t cullingFlags,
        TracyVkCtx gpuProfileCtx = nullptr
    ) noexcept;

    // Buffers for vkCmdDrawMeshTasksIndirectEXT (Slots 0..3)
    [[nodiscard]] VkBuffer GetIndirectCommandBuffer() const noexcept {
        return m_indirectBuffer ? m_indirectBuffer->GetHandle() : VK_NULL_HANDLE;
    }
    [[nodiscard]] static constexpr VkDeviceSize GetIndirectOffset(uint32_t slot) noexcept {
        return static_cast<VkDeviceSize>(slot) * sizeof(VkDrawMeshTasksIndirectCommandEXT);
    }

    // Settings & Telemetry
    [[nodiscard]] MeshletCullerSettings& GetSettings() noexcept { return m_settings; }
    [[nodiscard]] const MeshletCullerSettings& GetSettings() const noexcept { return m_settings; }
    [[nodiscard]] const GpuCullingOutputs& GetLastTelemetry() const noexcept { return m_lastTelemetry; }
    [[nodiscard]] uint32_t GetLastVisibleMeshlets() const noexcept { return m_lastTelemetry.visibleMeshlets; }
    [[nodiscard]] uint32_t GetCapacity() const noexcept { return m_meshletCapacity; }
    [[nodiscard]] std::string_view GetDebugName() const noexcept { return m_debugName; }

    // BDA Addresses for shaders
    [[nodiscard]] VkDeviceAddress GetCullingParamsAddress(uint32_t frameIndex) const noexcept {
        return m_cullingParamsBuffer ? m_cullingParamsBuffer->GetDeviceAddress() + (frameIndex * sizeof(GpuCullingParams)) : 0;
    }
    [[nodiscard]] VkDeviceAddress GetCullingOutputAddress(uint32_t frameIndex) const noexcept {
        return m_cullingOutputBuffer ? m_cullingOutputBuffer->GetDeviceAddress() + (frameIndex * k_SlotAlignment) : 0;
    }
    [[nodiscard]] VkDeviceAddress GetCullCountersAddress() const noexcept {
        return m_cullCountersBuffer ? m_cullCountersBuffer->GetDeviceAddress() : 0;
    }
    [[nodiscard]] VkDeviceAddress GetVisibleOpaqueIdsAddress() const noexcept {
        return m_visibleOpaqueIdsBuffer ? m_visibleOpaqueIdsBuffer->GetDeviceAddress() : 0;
    }
    [[nodiscard]] VkDeviceAddress GetVisibleMaskIdsAddress() const noexcept {
        return m_visibleMaskIdsBuffer ? m_visibleMaskIdsBuffer->GetDeviceAddress() : 0;
    }
    [[nodiscard]] VkDeviceAddress GetPhase2CandidateIdsAddress() const noexcept {
        return m_phase2CandidateIdsBuffer ? m_phase2CandidateIdsBuffer->GetDeviceAddress() : 0;
    }

private:
    [[nodiscard]] std::expected<void, MeshletCullerError> InitInternal(
        const rhi::Context& context,
        const MeshletCullerCreateInfo& info
    ) noexcept;
    [[nodiscard]] std::expected<void, MeshletCullerError> AllocateStaticBuffers(const rhi::Context& context) noexcept;
    [[nodiscard]] std::expected<void, MeshletCullerError> AllocateIdBuffers(
        const rhi::Context& context,
        uint32_t capacity
    ) noexcept;
    void RecordFinalizeDispatch(VkCommandBuffer cmd, bool isPhase2) const noexcept;
    void RecordPostFinalizeBarriers(VkCommandBuffer cmd) const noexcept;

    const rhi::Context* m_context = nullptr;

    std::unique_ptr<rhi::ComputePipeline> m_cullPipeline;
    std::unique_ptr<rhi::ComputePipeline> m_finalizePipeline;

    // Ring-buffered CPU-visible params & GPU->CPU telemetry
    std::unique_ptr<rhi::Buffer> m_cullingParamsBuffer;
    std::unique_ptr<rhi::Buffer> m_cullingOutputBuffer;
    std::unique_ptr<rhi::Buffer> m_cullingReadbackBuffer;

    // GPU-only compute culling & indirect draw buffers
    std::unique_ptr<rhi::Buffer> m_cullCountersBuffer;
    std::unique_ptr<rhi::Buffer> m_indirectBuffer;
    std::unique_ptr<rhi::Buffer> m_phase2DispatchIndirectBuffer;
    std::unique_ptr<rhi::Buffer> m_visibleOpaqueIdsBuffer;
    std::unique_ptr<rhi::Buffer> m_visibleMaskIdsBuffer;
    std::unique_ptr<rhi::Buffer> m_phase2CandidateIdsBuffer;

    GpuCullingParams m_frozenCullingParams{};
    GpuCullingOutputs m_lastTelemetry{};
    MeshletCullerSettings m_settings{};
    uint32_t m_meshletCapacity = 0;
    std::string m_debugName;
};

} // End of namespace vpx::renderer
