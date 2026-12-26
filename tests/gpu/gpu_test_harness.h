#pragma once

#include "gpu_test_env.h"
#include "rhi/resources/buffer.h"
#include "rhi/vulkan/vk_check.h"

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

namespace vpx::test {

class GpuTestHarness final {
public:
    template <typename Fn>
        requires std::invocable<Fn&, VkCommandBuffer>
    [[nodiscard]] static bool SubmitAndWait(Fn&& recordFn) noexcept {
        rhi::Context* ctx = GpuTestEnvironment::GetContext();
        if (ctx == nullptr) {
            return false;
        }
        const VkDevice device = ctx->GetDevice();
        const VkCommandBuffer cmd = GpuTestEnvironment::GetCommandBuffer();
        const VkSemaphore timeline = GpuTestEnvironment::GetTimelineSemaphore();

        VkResult res = vkResetCommandBuffer(cmd, 0u);
        VPX_VK_CHECK(res, "vkResetCommandBuffer(GpuTestHarness)");
        if (res != VK_SUCCESS) {
            return false;
        }

        const VkCommandBufferBeginInfo beginInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
        };
        res = vkBeginCommandBuffer(cmd, &beginInfo);
        VPX_VK_CHECK(res, "vkBeginCommandBuffer(GpuTestHarness)");
        if (res != VK_SUCCESS) {
            return false;
        }

        recordFn(cmd);

        res = vkEndCommandBuffer(cmd);
        VPX_VK_CHECK(res, "vkEndCommandBuffer(GpuTestHarness)");
        if (res != VK_SUCCESS) {
            return false;
        }

        const uint64_t signalValue = GpuTestEnvironment::NextTimelineValue();
        const VkCommandBufferSubmitInfo cmdInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
            .commandBuffer = cmd
        };
        const VkSemaphoreSubmitInfo signalInfo{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = timeline,
            .value = signalValue,
            .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT
        };
        const VkSubmitInfo2 submitInfo{
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
            .commandBufferInfoCount = 1u,
            .pCommandBufferInfos = &cmdInfo,
            .signalSemaphoreInfoCount = 1u,
            .pSignalSemaphoreInfos = &signalInfo
        };

        {
            std::mutex* queueMutex = ctx->GetSharedQueueSubmitMutex();
            std::unique_lock<std::mutex> lock;
            if (queueMutex != nullptr) {
                lock = std::unique_lock<std::mutex>(*queueMutex);
            }
            res = vkQueueSubmit2(ctx->GetGraphicsQueue(), 1u, &submitInfo, VK_NULL_HANDLE);
        }
        VPX_VK_CHECK(res, "vkQueueSubmit2(GpuTestHarness)");
        if (res != VK_SUCCESS) {
            return false;
        }

        const VkSemaphoreWaitInfo waitInfo{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            .semaphoreCount = 1u,
            .pSemaphores = &timeline,
            .pValues = &signalValue
        };
        res = vkWaitSemaphores(device, &waitInfo, UINT64_MAX);
        VPX_VK_CHECK(res, "vkWaitSemaphores(GpuTestHarness)");
        return res == VK_SUCCESS;
    }

    template <typename T>
    [[nodiscard]] static std::vector<T> ReadbackBuffer(const rhi::Buffer& src, size_t count) {
        std::vector<T> result;
        rhi::Context* ctx = GpuTestEnvironment::GetContext();
        if (ctx == nullptr || count == 0u) {
            return result;
        }

        const size_t byteSize = count * sizeof(T);
        auto readbackRes = rhi::Buffer::Create(rhi::BufferCreateInfo{
            .context = ctx,
            .size = byteSize,
            .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            .memoryType = rhi::BufferMemoryType::Readback,
            .debugName = "GpuTest_ReadbackBuffer"
        });
        if (!readbackRes.has_value()) {
            return result;
        }
        auto& readback = *readbackRes.value();

        const bool ok = SubmitAndWait([&](VkCommandBuffer cmd) {
            // Ensure prior GPU writes to src are visible to the transfer copy
            const VkBufferMemoryBarrier2 preCopy{
                .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .buffer = src.GetHandle(),
                .offset = 0u,
                .size = byteSize
            };
            const VkDependencyInfo preDep{
                .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                .bufferMemoryBarrierCount = 1u,
                .pBufferMemoryBarriers = &preCopy
            };
            vkCmdPipelineBarrier2(cmd, &preDep);

            const VkBufferCopy2 region{
                .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2,
                .srcOffset = 0u,
                .dstOffset = 0u,
                .size = byteSize
            };
            const VkCopyBufferInfo2 copyInfo{
                .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
                .srcBuffer = src.GetHandle(),
                .dstBuffer = readback.GetHandle(),
                .regionCount = 1u,
                .pRegions = &region
            };
            vkCmdCopyBuffer2(cmd, &copyInfo);

            // Make copied bytes visible to host reads
            const VkBufferMemoryBarrier2 postCopy{
                .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
                .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .buffer = readback.GetHandle(),
                .offset = 0u,
                .size = byteSize
            };
            const VkDependencyInfo postDep{
                .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                .bufferMemoryBarrierCount = 1u,
                .pBufferMemoryBarriers = &postCopy
            };
            vkCmdPipelineBarrier2(cmd, &postDep);
        });

        if (!ok) {
            return result;
        }

        readback.Invalidate(byteSize);
        result.resize(count);
        std::memcpy(result.data(), readback.GetMappedData(), byteSize);
        return result;
    }

    [[nodiscard]] static std::vector<uint8_t> ReadbackImage(
        VkImage src,
        VkImageLayout currentLayout,
        VkImageAspectFlags aspect,
        VkExtent2D extent,
        size_t bytesPerTexel,
        uint32_t mipLevel = 0u
    ) {
        std::vector<uint8_t> result;
        rhi::Context* ctx = GpuTestEnvironment::GetContext();
        if (ctx == nullptr || src == VK_NULL_HANDLE || extent.width == 0u || extent.height == 0u) {
            return result;
        }

        const size_t byteSize = static_cast<size_t>(extent.width) * extent.height * bytesPerTexel;
        auto readbackRes = rhi::Buffer::Create(rhi::BufferCreateInfo{
            .context = ctx,
            .size = byteSize,
            .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            .memoryType = rhi::BufferMemoryType::Readback,
            .debugName = "GpuTest_ReadbackImage"
        });
        if (!readbackRes.has_value()) {
            return result;
        }
        auto& readback = *readbackRes.value();

        const bool ok = SubmitAndWait([&](VkCommandBuffer cmd) {
            // Transition src image into TRANSFER_SRC_OPTIMAL for copy
            const VkImageMemoryBarrier2 toSrc{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
                .oldLayout = currentLayout,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = src,
                .subresourceRange = {
                    .aspectMask = aspect,
                    .baseMipLevel = mipLevel,
                    .levelCount = 1u,
                    .baseArrayLayer = 0u,
                    .layerCount = 1u
                }
            };
            const VkDependencyInfo toSrcDep{
                .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                .imageMemoryBarrierCount = 1u,
                .pImageMemoryBarriers = &toSrc
            };
            vkCmdPipelineBarrier2(cmd, &toSrcDep);

            const VkBufferImageCopy2 region{
                .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
                .bufferOffset = 0u,
                .bufferRowLength = 0u,
                .bufferImageHeight = 0u,
                .imageSubresource = {
                    .aspectMask = aspect,
                    .mipLevel = mipLevel,
                    .baseArrayLayer = 0u,
                    .layerCount = 1u
                },
                .imageOffset = { 0, 0, 0 },
                .imageExtent = { extent.width, extent.height, 1u }
            };
            const VkCopyImageToBufferInfo2 copyInfo{
                .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2,
                .srcImage = src,
                .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                .dstBuffer = readback.GetHandle(),
                .regionCount = 1u,
                .pRegions = &region
            };
            vkCmdCopyImageToBuffer2(cmd, &copyInfo);

            // Make copied texels visible to host reads
            const VkBufferMemoryBarrier2 postCopy{
                .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
                .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .buffer = readback.GetHandle(),
                .offset = 0u,
                .size = byteSize
            };
            const VkImageMemoryBarrier2 restoreLayout{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                .srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                .newLayout = currentLayout,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = src,
                .subresourceRange = {
                    .aspectMask = aspect,
                    .baseMipLevel = mipLevel,
                    .levelCount = 1u,
                    .baseArrayLayer = 0u,
                    .layerCount = 1u
                }
            };
            const VkDependencyInfo postDep{
                .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                .bufferMemoryBarrierCount = 1u,
                .pBufferMemoryBarriers = &postCopy,
                .imageMemoryBarrierCount = 1u,
                .pImageMemoryBarriers = &restoreLayout
            };
            vkCmdPipelineBarrier2(cmd, &postDep);
        });

        if (!ok) {
            return result;
        }

        readback.Invalidate(byteSize);
        result.resize(byteSize);
        std::memcpy(result.data(), readback.GetMappedData(), byteSize);
        return result;
    }
};

} // namespace vpx::test
