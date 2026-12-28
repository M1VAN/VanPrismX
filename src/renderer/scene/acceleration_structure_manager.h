#pragma once

#include "rhi/resources/acceleration_structure.h"
#include "rhi/resources/buffer.h"
#include "rhi/vulkan/context.h"
#include "rhi/vulkan/tracy_gpu.h"

#include <volk.h>
#include <glm/mat4x4.hpp>

#include <cstdint>
#include <deque>
#include <expected>
#include <memory>
#include <string_view>

namespace vpx::renderer {

class MeshletModel;

enum class AsManagerError : uint8_t {
    InvalidContext,
    UnsupportedHardware,
    QueryPoolCreationFailed,
    BufferAllocationFailed,
    AsCreationFailed
};

[[nodiscard]] std::string_view AsManagerErrorToString(AsManagerError error) noexcept;

class AccelerationStructureManager final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    explicit AccelerationStructureManager(PrivateToken) noexcept;
    ~AccelerationStructureManager() { Destroy(); }

    // Move-only RAII semantics
    AccelerationStructureManager(const AccelerationStructureManager&) = delete;
    AccelerationStructureManager& operator=(const AccelerationStructureManager&) = delete;

    AccelerationStructureManager(AccelerationStructureManager&& other) noexcept;
    AccelerationStructureManager& operator=(AccelerationStructureManager&& other) noexcept;

    [[nodiscard]] static std::expected<std::unique_ptr<AccelerationStructureManager>, AsManagerError>
    Create(const rhi::Context& context) noexcept;

    void Destroy() noexcept;

    void RequestBlasBuild() noexcept {
        m_blasDirty = true;
        m_tlasDirty = true;
    }

    void CollectGarbage(uint64_t completedTimeline) noexcept;

    void RecordBuildsAndCompaction(
        VkCommandBuffer cmd,
        uint32_t frameIndex,
        uint64_t currentTimeline,
        uint64_t completedTimeline,
        const MeshletModel& model,
        const glm::mat4& modelMatrix,
        TracyVkCtx gpuProfileCtx = nullptr
    ) noexcept;

    [[nodiscard]] VkAccelerationStructureKHR GetTlasHandle() const noexcept {
        return m_tlas ? m_tlas->GetHandle() : VK_NULL_HANDLE;
    }
    [[nodiscard]] VkAccelerationStructureKHR GetBlasHandle() const noexcept {
        return m_blas ? m_blas->GetHandle() : VK_NULL_HANDLE;
    }
    [[nodiscard]] bool HasValidTlas() const noexcept { return m_tlas != nullptr; }

    [[nodiscard]] VkDeviceSize GetUncompactedBlasBytes() const noexcept { return m_uncompactedBlasBytes; }
    [[nodiscard]] VkDeviceSize GetCompactedBlasBytes() const noexcept { return m_compactedBlasBytes; }
    [[nodiscard]] bool IsBlasCompacted() const noexcept { return m_blasCompacted; }

private:
    struct RetiredAs {
        std::unique_ptr<rhi::AccelerationStructure> as;
        uint64_t retirementTimeline = 0;
    };
    struct RetiredBuffer {
        std::unique_ptr<rhi::Buffer> buffer;
        uint64_t retirementTimeline = 0;
    };

    [[nodiscard]] std::expected<void, AsManagerError> InitInternal(const rhi::Context& context) noexcept;
    [[nodiscard]] bool EnsureScratchBuffer(VkDeviceSize requiredBytes, uint64_t currentTimeline) noexcept;
    bool RecordBlasBuild(
        VkCommandBuffer cmd,
        uint32_t frameIndex,
        uint64_t currentTimeline,
        const MeshletModel& model,
        TracyVkCtx gpuProfileCtx
    ) noexcept;
    void RecordCompactionIfReady(
        VkCommandBuffer cmd,
        uint64_t currentTimeline,
        uint64_t completedTimeline,
        TracyVkCtx gpuProfileCtx
    ) noexcept;
    void RecordTlasBuild(
        VkCommandBuffer cmd,
        uint32_t frameIndex,
        uint64_t currentTimeline,
        bool blasBuiltThisCmd,
        const glm::mat4& modelMatrix,
        TracyVkCtx gpuProfileCtx
    ) noexcept;

    const rhi::Context* m_context = nullptr;
    std::unique_ptr<rhi::AccelerationStructure> m_blas;
    std::unique_ptr<rhi::AccelerationStructure> m_tlas;
    std::unique_ptr<rhi::Buffer> m_scratchBuffer;
    std::unique_ptr<rhi::Buffer> m_instanceBuffer;
    std::deque<RetiredAs> m_retiredAs;
    std::deque<RetiredBuffer> m_retiredBuffers;

    VkQueryPool m_compactionQueryPool = VK_NULL_HANDLE;
    VkDeviceSize m_uncompactedBlasBytes = 0;
    VkDeviceSize m_compactedBlasBytes = 0;
    uint64_t m_compactionBuildTimeline = 0;
    uint32_t m_compactionQuerySlot = 0;
    bool m_blasCompacted = false;
    bool m_blasDirty = false;
    bool m_tlasDirty = false;
    bool m_compactionPending = false;
};

} // namespace vpx::renderer
