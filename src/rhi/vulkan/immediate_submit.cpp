#include "rhi/vulkan/immediate_submit.h"

#include "rhi/vulkan/debug_utils.h"
#include "rhi/vulkan/vk_check.h"

#include <mutex>
#include <string>

namespace vpx::rhi {

namespace {

struct ScopedImmediateResources {
    VkDevice device = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkSemaphore timeline = VK_NULL_HANDLE;

    explicit ScopedImmediateResources(VkDevice dev) noexcept : device(dev) {}

    ~ScopedImmediateResources() {
        if (device != VK_NULL_HANDLE) {
            if (timeline != VK_NULL_HANDLE) {
                vkDestroySemaphore(device, timeline, nullptr);
            }
            if (pool != VK_NULL_HANDLE) {
                vkDestroyCommandPool(device, pool, nullptr);
            }
        }
    }
    ScopedImmediateResources(const ScopedImmediateResources&) = delete;
    ScopedImmediateResources& operator=(const ScopedImmediateResources&) = delete;
};

} // namespace

std::string_view ImmediateSubmitErrorToString(ImmediateSubmitError error) noexcept {
    switch (error) {
        case ImmediateSubmitError::InvalidContext:                  return "Invalid Context or Queue";
        case ImmediateSubmitError::CommandPoolCreationFailed:       return "Transient VkCommandPool creation failed";
        case ImmediateSubmitError::CommandBufferAllocationFailed:   return "Transient VkCommandBuffer allocation failed";
        case ImmediateSubmitError::SemaphoreCreationFailed:         return "Timeline VkSemaphore creation failed";
        case ImmediateSubmitError::RecordingFailed:                 return "Command buffer begin/end failed";
        case ImmediateSubmitError::SubmitFailed:                    return "vkQueueSubmit2 failed";
        case ImmediateSubmitError::WaitFailed:                      return "vkWaitSemaphores failed";
    }
    return "Unknown ImmediateSubmit Error";
}

namespace detail {

std::expected<void, ImmediateSubmitError> ImmediateSubmitImpl(
    const Context& context,
    VkQueue queue,
    uint32_t queueFamilyIndex,
    std::string_view debugName,
    void (*recordFn)(VkCommandBuffer, void*) noexcept,
    void* userData
) noexcept {
    VkDevice device = context.GetDevice();
    if (device == VK_NULL_HANDLE || queue == VK_NULL_HANDLE || recordFn == nullptr) {
        return std::unexpected(ImmediateSubmitError::InvalidContext);
    }

    ScopedImmediateResources res(device);

    const VkCommandPoolCreateInfo poolInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
        .queueFamilyIndex = queueFamilyIndex
    };
    VkResult vkRes = vkCreateCommandPool(device, &poolInfo, nullptr, &res.pool);
    VPX_VK_CHECK(vkRes, "vkCreateCommandPool (ImmediateSubmit)");
    if (vkRes != VK_SUCCESS) {
        return std::unexpected(ImmediateSubmitError::CommandPoolCreationFailed);
    }

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    const VkCommandBufferAllocateInfo allocInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = res.pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1u
    };
    vkRes = vkAllocateCommandBuffers(device, &allocInfo, &cmd);
    VPX_VK_CHECK(vkRes, "vkAllocateCommandBuffers (ImmediateSubmit)");
    if (vkRes != VK_SUCCESS) {
        return std::unexpected(ImmediateSubmitError::CommandBufferAllocationFailed);
    }

    const VkSemaphoreTypeCreateInfo timelineType{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
        .initialValue = 0u
    };
    const VkSemaphoreCreateInfo semInfo{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        .pNext = &timelineType
    };
    vkRes = vkCreateSemaphore(device, &semInfo, nullptr, &res.timeline);
    VPX_VK_CHECK(vkRes, "vkCreateSemaphore (ImmediateSubmit)");
    if (vkRes != VK_SUCCESS) {
        return std::unexpected(ImmediateSubmitError::SemaphoreCreationFailed);
    }

#ifndef NDEBUG
    if (!debugName.empty()) {
        const std::string base(debugName);
        SetDebugObjectName(device, VK_OBJECT_TYPE_COMMAND_POOL, res.pool, base + "_Pool");
        SetDebugObjectName(device, VK_OBJECT_TYPE_COMMAND_BUFFER, cmd, base + "_Cmd");
        SetDebugObjectName(device, VK_OBJECT_TYPE_SEMAPHORE, res.timeline, base + "_TimelineSem");
    }
#else
    (void)debugName;
#endif

    const VkCommandBufferBeginInfo beginInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    vkRes = vkBeginCommandBuffer(cmd, &beginInfo);
    VPX_VK_CHECK(vkRes, "vkBeginCommandBuffer (ImmediateSubmit)");
    if (vkRes != VK_SUCCESS) {
        return std::unexpected(ImmediateSubmitError::RecordingFailed);
    }

    recordFn(cmd, userData);

    vkRes = vkEndCommandBuffer(cmd);
    VPX_VK_CHECK(vkRes, "vkEndCommandBuffer (ImmediateSubmit)");
    if (vkRes != VK_SUCCESS) {
        return std::unexpected(ImmediateSubmitError::RecordingFailed);
    }

    constexpr uint64_t k_SignalValue = 1u;
    const VkCommandBufferSubmitInfo cmdSubmit{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = cmd
    };
    const VkSemaphoreSubmitInfo semSignal{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        .semaphore = res.timeline,
        .value = k_SignalValue,
        .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT
    };
    const VkSubmitInfo2 submitInfo{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .commandBufferInfoCount = 1u,
        .pCommandBufferInfos = &cmdSubmit,
        .signalSemaphoreInfoCount = 1u,
        .pSignalSemaphoreInfos = &semSignal
    };

    if (std::mutex* sharedMutex = context.GetSharedQueueSubmitMutex()) {
        std::lock_guard<std::mutex> lock(*sharedMutex);
        vkRes = vkQueueSubmit2(queue, 1u, &submitInfo, VK_NULL_HANDLE);
    } else {
        vkRes = vkQueueSubmit2(queue, 1u, &submitInfo, VK_NULL_HANDLE);
    }
    VPX_VK_CHECK(vkRes, "vkQueueSubmit2 (ImmediateSubmit)");
    if (vkRes != VK_SUCCESS) {
        return std::unexpected(ImmediateSubmitError::SubmitFailed);
    }

    const VkSemaphoreWaitInfo waitInfo{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
        .semaphoreCount = 1u,
        .pSemaphores = &res.timeline,
        .pValues = &k_SignalValue
    };
    vkRes = vkWaitSemaphores(device, &waitInfo, UINT64_MAX);
    VPX_VK_CHECK(vkRes, "vkWaitSemaphores (ImmediateSubmit)");
    if (vkRes != VK_SUCCESS) {
        return std::unexpected(ImmediateSubmitError::WaitFailed);
    }

    return {};
}

} // namespace detail

} // namespace vpx::rhi
