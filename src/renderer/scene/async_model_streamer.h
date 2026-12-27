#pragma once

#include "renderer/scene/meshlet_model.h"
#include "rhi/vulkan/frame_data.h"
#include "rhi/vulkan/transfer_manager.h"

#include <volk.h>

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace vpx::core {
class JobSystem;
} // namespace vpx::core

namespace vpx::rhi {
class BindlessHeap;
class Context;
} // namespace vpx::rhi

namespace vpx::renderer {

// Manages 4-stage asynchronous glTF model streaming, deferred model retirement, and QFOT acquire barriers.
class AsyncModelStreamer final {
public:
    AsyncModelStreamer(
        const rhi::Context& context,
        rhi::TransferManager& transferManager,
        rhi::BindlessHeap* bindlessHeap,
        core::JobSystem* jobSystem
    ) noexcept;
    ~AsyncModelStreamer() {
        DrainInFlight();
        ClearGpuResources();
    }

    AsyncModelStreamer(const AsyncModelStreamer&) = delete;
    AsyncModelStreamer& operator=(const AsyncModelStreamer&) = delete;
    AsyncModelStreamer(AsyncModelStreamer&&) = delete;
    AsyncModelStreamer& operator=(AsyncModelStreamer&&) = delete;

    void EnqueueInitialAcquires(
        rhi::TransferReceipt&& bufferReceipt,
        rhi::ImageTransferReceipt&& imageReceipt
    ) noexcept;

    void RequestLoadAsync(const std::filesystem::path& gltfPath) noexcept;

    void ReleaseRetiredModels(uint64_t completedTimeline) noexcept;

    // Swaps completed async model into activeModel when its DMA timeline completes.
    // Returns true if activeModel was replaced.
    [[nodiscard]] bool PollCompletedSwap(
        uint64_t retirementTimeline,
        std::unique_ptr<MeshletModel>& activeModel
    ) noexcept;

    // Must be called after Swapchain::AcquireNextImage succeeds so cmd is guaranteed to be submitted.
    void RecordPendingAcquireBarriers(VkCommandBuffer cmd) noexcept;

    // Blocks until all background I/O tasks finish (call BEFORE vkDeviceWaitIdle during shutdown).
    void DrainInFlight() noexcept;

    // Releases GPU-resident pending/retired models while VMA allocator is still alive.
    void ClearGpuResources() noexcept;

private:
    struct PendingModelSwap {
        std::unique_ptr<MeshletModel> model;
        rhi::TransferReceipt receipt;
        rhi::ImageTransferReceipt imageReceipt;
    };

    struct RetiredModel {
        std::unique_ptr<MeshletModel> model;
        uint64_t retirementTimeline = 0;
    };

    const rhi::Context* m_context = nullptr;
    rhi::TransferManager* m_transferManager = nullptr;
    rhi::BindlessHeap* m_bindlessHeap = nullptr;
    core::JobSystem* m_jobSystem = nullptr;

    std::mutex m_mutex;
    std::condition_variable m_cv;
    uint32_t m_inFlight = 0;
    std::optional<PendingModelSwap> m_pendingSwap;

    std::deque<RetiredModel> m_retiredModels;
    std::vector<VkBuffer> m_pendingAcquireBuffers;
    std::vector<rhi::PendingImageAcquire> m_pendingAcquireImages;
};

} // namespace vpx::renderer
