#include "rhi/vulkan/frame_data.h"

#include "core/profiler.h"
#include "rhi/vulkan/debug_utils.h"
#include "rhi/vulkan/vk_check.h"

#include <format>
#include <mutex>

namespace vpx::rhi {

std::string_view FrameErrorToString(FrameError error) noexcept {
    switch (error) {
        case FrameError::InvalidContext: return "Invalid Context Pointer Provided";
        case FrameError::CommandPoolCreationFailed: return "VkCommandPool Creation Failed";
        case FrameError::CommandBufferAllocationFailed: return "VkCommandBuffer Allocation Failed";
        case FrameError::SemaphoreCreationFailed: return "VkSemaphore Creation Failed";
        case FrameError::WaitTimelineFailed: return "vkWaitSemaphores Timeline Wait Failed";
    }
    return "Unknown Frame Error";
}

FrameManager::FrameManager(PrivateToken) noexcept {}

FrameManager::FrameManager(FrameManager&& other) noexcept
    : m_context(other.m_context)
    , m_frames(other.m_frames)
    , m_timelineSemaphore(other.m_timelineSemaphore)
    , m_timelineCounter(other.m_timelineCounter)
    , m_currentFrameIndex(other.m_currentFrameIndex) {

    other.m_context = nullptr;
    other.m_timelineSemaphore = VK_NULL_HANDLE;
    other.m_frames = {};
    other.m_timelineCounter = 0;
    other.m_currentFrameIndex = 0;
}

FrameManager& FrameManager::operator=(FrameManager&& other) noexcept {
    if (this != &other) {
        Destroy();

        m_context = other.m_context;
        m_frames = other.m_frames;
        m_timelineSemaphore = other.m_timelineSemaphore;
        m_timelineCounter = other.m_timelineCounter;
        m_currentFrameIndex = other.m_currentFrameIndex;

        other.m_context = nullptr;
        other.m_timelineSemaphore = VK_NULL_HANDLE;
        other.m_frames = {};
        other.m_timelineCounter = 0;
        other.m_currentFrameIndex = 0;
    }
    return *this;
}

std::expected<std::unique_ptr<FrameManager>, FrameError>
FrameManager::Create(const Context* context) noexcept {
    if (!context) {
        VPX_LOG_ERROR(RHI, "FrameManager::Create failed: Null context provided");
        return std::unexpected(FrameError::InvalidContext);
    }

    auto manager = std::make_unique<FrameManager>(PrivateToken{});
    auto result = manager->InitInternal(context);
    if (!result.has_value()) {
        return std::unexpected(result.error());
    }

    return manager;
}

std::expected<void, FrameError> FrameManager::InitInternal(const Context* context) noexcept {
    m_context = context;
    VkDevice device = m_context->GetDevice();

    // 1. Create Monotonic Timeline Semaphore for CPU-GPU Frame Sync
    VkSemaphoreTypeCreateInfo typeInfo{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
        .initialValue = 0 // Initial value 0 is immediately signaled
    };

    VkSemaphoreCreateInfo timelineCreateInfo{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        .pNext = &typeInfo
    };

    VkResult res = vkCreateSemaphore(device, &timelineCreateInfo, nullptr, &m_timelineSemaphore);
    VPX_VK_CHECK(res, "vkCreateSemaphore (Timeline)");
    if (res != VK_SUCCESS) return std::unexpected(FrameError::SemaphoreCreationFailed);
    SetDebugObjectName(device, VK_OBJECT_TYPE_SEMAPHORE, m_timelineSemaphore, "FrameManager_TimelineSemaphore");

    // 2. Create Per-Frame Resources for Double Buffering (k_MaxFramesInFlight = 2)
    VkSemaphoreCreateInfo binarySemaphoreInfo{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO
    };

    for (uint32_t i = 0; i < k_MaxFramesInFlight; ++i) {
        // Create Command Pool
        VkCommandPoolCreateInfo poolInfo {
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            .queueFamilyIndex = m_context->GetQueueFamilies().graphics.value()
        };

        res = vkCreateCommandPool(device, &poolInfo, nullptr, &m_frames[i].commandPool);
        VPX_VK_CHECK(res, "vkCreateCommandPool");
        if (res != VK_SUCCESS) return std::unexpected(FrameError::CommandPoolCreationFailed);

        // Allocate Primary Command Buffer
        VkCommandBufferAllocateInfo allocInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = m_frames[i].commandPool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1
        };

        res = vkAllocateCommandBuffers(device, &allocInfo, &m_frames[i].mainCommandBuffer);
        VPX_VK_CHECK(res, "vkAllocateCommandBuffers");
        if (res != VK_SUCCESS) return std::unexpected(FrameError::CommandBufferAllocationFailed);

        // Create WSI Binary Semaphores
        res = vkCreateSemaphore(device, &binarySemaphoreInfo, nullptr, &m_frames[i].imageAvailableSemaphore);
        VPX_VK_CHECK(res, "vkCreateSemaphore (ImageAvailable)");
        if (res != VK_SUCCESS) return std::unexpected(FrameError::SemaphoreCreationFailed);

    #ifndef NDEBUG
        SetDebugObjectName(device, VK_OBJECT_TYPE_COMMAND_POOL, m_frames[i].commandPool, std::format("Frame_{}_CmdPool", i));
        SetDebugObjectName(device, VK_OBJECT_TYPE_COMMAND_BUFFER, m_frames[i].mainCommandBuffer, std::format("Frame_{}_MainCmd", i));
        SetDebugObjectName(device, VK_OBJECT_TYPE_SEMAPHORE, m_frames[i].imageAvailableSemaphore, std::format("Frame_{}_ImageAvailableSem", i));
    #endif

        m_frames[i].timelineTargetValue = 0;
    }

    VPX_LOG_INFO(RHI, "Initialized FrameManager [Frames In Flight: {}, Timeline Semaphore Active]", k_MaxFramesInFlight);
    return {};
}

std::expected<void, FrameError> FrameManager::BeginFrame() noexcept {
    VPX_PROFILE_ZONE_COLOR("FrameManager::BeginFrame (Timeline Wait)", ::vpx::profile_color::k_Sync); // Profile timeline wait

    FrameData& currentFrame = GetCurrentFrame();

    // 1. CPU Wait for Previous Frame GPU Execution using Timeline Semaphore
    if (currentFrame.timelineTargetValue > 0) {
        uint64_t timelineWaitValue = currentFrame.timelineTargetValue;
        VkSemaphoreWaitInfo waitInfo{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            .semaphoreCount = 1,
            .pSemaphores = &m_timelineSemaphore,
            .pValues = &timelineWaitValue
        };

        VkResult timelineWaitRes = vkWaitSemaphores(m_context->GetDevice(), &waitInfo, UINT64_MAX);
        VPX_VK_CHECK(timelineWaitRes, "vkWaitSemaphores");
        if (timelineWaitRes != VK_SUCCESS) {
            VPX_LOG_ERROR(RHI, "vkWaitSemaphores timeline wait failed for value {}", timelineWaitValue);
            return std::unexpected(FrameError::WaitTimelineFailed);
        }
    }

    // 2. Reset Command Pool for zero-allocation command buffer recycling
    VkResult resetRes = vkResetCommandPool(m_context->GetDevice(), currentFrame.commandPool, 0);
    VPX_VK_CHECK(resetRes, "vkResetCommandPool");
    if (resetRes != VK_SUCCESS) return std::unexpected(FrameError::CommandPoolCreationFailed);

    // 3. Begin Recording Main Command Buffer
    VkCommandBufferBeginInfo beginInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };

    VkResult res = vkBeginCommandBuffer(currentFrame.mainCommandBuffer, &beginInfo);
    VPX_VK_CHECK(res, "vkBeginCommandBuffer");
    if (res != VK_SUCCESS) return std::unexpected(FrameError::CommandBufferAllocationFailed);

    return {};
}

VkResult FrameManager::SubmitFrame(VkQueue graphicsQueue, VkSemaphore renderFinishedSemaphore) noexcept {
    VPX_PROFILE_ZONE_COLOR("FrameManager::SubmitFrame", ::vpx::profile_color::k_Present); // Profile queue submit

    FrameData& currentFrame = GetCurrentFrame();

    VkResult endRes = vkEndCommandBuffer(currentFrame.mainCommandBuffer);
    VPX_VK_CHECK(endRes, "vkEndCommandBuffer");
    if (endRes != VK_SUCCESS) return endRes;

    // Increment Monotonic Timeline Counter
    m_timelineCounter++;
    currentFrame.timelineTargetValue = m_timelineCounter;

    // Wait for Swapchain Image Available before ToneMapPass transitions/writes the swapchain image
    VkSemaphoreSubmitInfo waitSemaphoreInfo{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        .semaphore = currentFrame.imageAvailableSemaphore,
        .value = 0,
        .stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT
    };

    // Signal Both Per-Image Binary Semaphore (for WSI Present) and Timeline Semaphore (for CPU Sync)
    VkSemaphoreSubmitInfo signalSemaphores[2]{
        {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = renderFinishedSemaphore,
            .value = 0, // Binary Semaphore for WSI Present
            .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT
        },
        {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = m_timelineSemaphore,
            .value = currentFrame.timelineTargetValue,
            .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT
        }
    };

    VkCommandBufferSubmitInfo cmdBufferInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = currentFrame.mainCommandBuffer
    };

    VkSubmitInfo2 submitInfo{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .waitSemaphoreInfoCount = 1,
        .pWaitSemaphoreInfos = &waitSemaphoreInfo,
        .commandBufferInfoCount = 1,
        .pCommandBufferInfos = &cmdBufferInfo,
        .signalSemaphoreInfoCount = 2,
        .pSignalSemaphoreInfos = signalSemaphores
    };

    // Submit via Vulkan 1.3 Synchronization2 API (guard only if transfer queue aliases graphics queue)
    VkResult res = VK_SUCCESS;
    if (std::mutex* sharedMutex = m_context->GetSharedQueueSubmitMutex()) {
        std::lock_guard<std::mutex> lock(*sharedMutex);
        res = vkQueueSubmit2(graphicsQueue, 1, &submitInfo, VK_NULL_HANDLE);
    } else {
        res = vkQueueSubmit2(graphicsQueue, 1, &submitInfo, VK_NULL_HANDLE);
    }
    VPX_VK_CHECK(res, "vkQueueSubmit2");

    // Rotate frame index for next iteration
    m_currentFrameIndex = (m_currentFrameIndex + 1) % k_MaxFramesInFlight;

    return res;
}

void FrameManager::Destroy() noexcept {
    if (!m_context) return;

    VkDevice device = m_context->GetDevice();
    if (device != VK_NULL_HANDLE) {
        VPX_VK_CHECK(vkDeviceWaitIdle(device), "vkDeviceWaitIdle (FrameManager::Destroy)");

        for (auto& frame : m_frames) {
            if (frame.imageAvailableSemaphore != VK_NULL_HANDLE) {
                vkDestroySemaphore(device, frame.imageAvailableSemaphore, nullptr);
                frame.imageAvailableSemaphore = VK_NULL_HANDLE;
            }
            if (frame.commandPool != VK_NULL_HANDLE) {
                vkDestroyCommandPool(device, frame.commandPool, nullptr);
                frame.commandPool = VK_NULL_HANDLE;
            }
        }

        if (m_timelineSemaphore != VK_NULL_HANDLE) {
            vkDestroySemaphore(device, m_timelineSemaphore, nullptr);
            m_timelineSemaphore = VK_NULL_HANDLE;
        }
    }

    m_context = nullptr;
}

} // End of namespace vpx::rhi
