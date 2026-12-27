#include "renderer/scene/async_model_streamer.h"

#include "core/logging.h"
#include "core/threading/job_system.h"
#include "rhi/pipeline/bindless_heap.h"
#include "rhi/vulkan/context.h"

#include <algorithm>
#include <utility>

namespace vpx::renderer {

AsyncModelStreamer::AsyncModelStreamer(
    const rhi::Context& context,
    rhi::TransferManager& transferManager,
    rhi::BindlessHeap* bindlessHeap,
    core::JobSystem* jobSystem
) noexcept
    : m_context(&context)
    , m_transferManager(&transferManager)
    , m_bindlessHeap(bindlessHeap)
    , m_jobSystem(jobSystem) {}

void AsyncModelStreamer::EnqueueInitialAcquires(
    rhi::TransferReceipt&& bufferReceipt,
    rhi::ImageTransferReceipt&& imageReceipt
) noexcept {
    m_pendingAcquireBuffers.insert(
        m_pendingAcquireBuffers.end(),
        bufferReceipt.buffersNeedingAcquire.begin(),
        bufferReceipt.buffersNeedingAcquire.end()
    );
    m_pendingAcquireImages.insert(
        m_pendingAcquireImages.end(),
        imageReceipt.imagesNeedingCommit.begin(),
        imageReceipt.imagesNeedingCommit.end()
    );
}

void AsyncModelStreamer::RequestLoadAsync(const std::filesystem::path& gltfPath) noexcept {
    if (!m_jobSystem || !m_context || !m_transferManager) {
        VPX_LOG_WARN(Render, "RequestModelLoadAsync ignored: JobSystem or TransferManager unavailable");
        return;
    }

    {
        std::lock_guard<std::mutex> lock(m_mutex);
        ++m_inFlight;
    }

    m_jobSystem->SubmitIoTask([this, path = gltfPath]() noexcept {
        auto bakedRes = MeshletModel::BakeFromFile(path, m_jobSystem, m_context->GetGpuInfo().textureCompressionBC);
        if (bakedRes.has_value()) {
            auto uploadRes = MeshletModel::CreateFromBakedScene(
                *m_context, *m_transferManager, m_bindlessHeap, bakedRes.value()
            );
            if (uploadRes.has_value()) {
                std::optional<PendingModelSwap> superseded;
                {
                    std::lock_guard<std::mutex> lock(m_mutex);
                    superseded = std::move(m_pendingSwap);
                    m_pendingSwap = PendingModelSwap{
                        .model = std::move(uploadRes->model),
                        .receipt = std::move(uploadRes->receipt),
                        .imageReceipt = std::move(uploadRes->imageReceipt)
                    };
                }
                if (superseded.has_value()) {
                    const uint64_t waitTimeline = std::max(
                        superseded->receipt.timelineValue,
                        superseded->imageReceipt.timelineValue
                    );
                    if (waitTimeline > 0) {
                        m_transferManager->WaitUntilComplete(waitTimeline);
                    }
                    if (superseded->model && m_bindlessHeap) {
                        superseded->model->RetireTextures(*m_bindlessHeap, 0);
                    }
                    superseded.reset();
                }
            }
        }

        {
            std::lock_guard<std::mutex> lock(m_mutex);
            if (m_inFlight > 0) {
                --m_inFlight;
            }
            // Notify while holding m_mutex so DrainInFlight() cannot destroy m_cv before notify_all() returns.
            m_cv.notify_all();
        }
    });
}

void AsyncModelStreamer::ReleaseRetiredModels(uint64_t completedTimeline) noexcept {
    while (!m_retiredModels.empty() && m_retiredModels.front().retirementTimeline <= completedTimeline) {
        m_retiredModels.pop_front();
    }
}

bool AsyncModelStreamer::PollCompletedSwap(
    uint64_t retirementTimeline,
    std::unique_ptr<MeshletModel>& activeModel
) noexcept {
    if (!m_transferManager) {
        return false;
    }

    std::optional<PendingModelSwap> readySwap;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_pendingSwap.has_value()) {
            const uint64_t reqTimeline = std::max(
                m_pendingSwap->receipt.timelineValue,
                m_pendingSwap->imageReceipt.timelineValue
            );
            if (reqTimeline == 0 || m_transferManager->IsComplete(reqTimeline)) {
                readySwap = std::move(m_pendingSwap);
                m_pendingSwap.reset();
            }
        }
    }

    if (!readySwap.has_value()) {
        return false;
    }

    if (activeModel) {
        if (m_bindlessHeap) {
            activeModel->RetireTextures(*m_bindlessHeap, retirementTimeline);
        }
        m_retiredModels.push_back(RetiredModel{
            .model = std::move(activeModel),
            .retirementTimeline = retirementTimeline
        });
    }
    activeModel = std::move(readySwap->model);
    EnqueueInitialAcquires(std::move(readySwap->receipt), std::move(readySwap->imageReceipt));
    return true;
}

void AsyncModelStreamer::RecordPendingAcquireBarriers(VkCommandBuffer cmd) noexcept {
    if (!m_transferManager) {
        return;
    }
    if (!m_pendingAcquireBuffers.empty()) {
        m_transferManager->RecordAcquireBarriers(cmd, m_pendingAcquireBuffers);
        m_pendingAcquireBuffers.clear();
    }
    if (!m_pendingAcquireImages.empty()) {
        m_transferManager->RecordImageAcquireAndMipgen(cmd, m_pendingAcquireImages);
        m_pendingAcquireImages.clear();
    }
}

void AsyncModelStreamer::DrainInFlight() noexcept {
    std::unique_lock<std::mutex> lock(m_mutex);
    m_cv.wait(lock, [this] { return m_inFlight == 0; });
}

void AsyncModelStreamer::ClearGpuResources() noexcept {
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_pendingSwap.reset();
    }
    m_retiredModels.clear();
    m_pendingAcquireBuffers.clear();
    m_pendingAcquireImages.clear();
}

} // namespace vpx::renderer
