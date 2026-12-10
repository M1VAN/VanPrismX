#include "rhi/vulkan/transfer_manager.h"

#include "core/profiler.h"
#include "rhi/vulkan/vk_check.h"

#include <algorithm>
#include <mutex>
#include <utility>
#include <vector>

namespace vpx::rhi {

namespace {

struct FormatBlockInfo {
    uint32_t blockWidth = 1;
    uint32_t blockHeight = 1;
    uint32_t blockBytes = 4;
};

FormatBlockInfo GetFormatBlockInfo(VkFormat format) noexcept {
    switch (format) {
        case VK_FORMAT_BC1_RGB_UNORM_BLOCK:
        case VK_FORMAT_BC1_RGB_SRGB_BLOCK:
        case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
        case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
        case VK_FORMAT_BC4_UNORM_BLOCK:
        case VK_FORMAT_BC4_SNORM_BLOCK:
            return { 4u, 4u, 8u };
        case VK_FORMAT_BC3_UNORM_BLOCK:
        case VK_FORMAT_BC3_SRGB_BLOCK:
        case VK_FORMAT_BC5_UNORM_BLOCK:
        case VK_FORMAT_BC5_SNORM_BLOCK:
        case VK_FORMAT_BC6H_UFLOAT_BLOCK:
        case VK_FORMAT_BC6H_SFLOAT_BLOCK:
        case VK_FORMAT_BC7_SRGB_BLOCK:
        case VK_FORMAT_BC7_UNORM_BLOCK:
            return { 4u, 4u, 16u };
        case VK_FORMAT_R16G16B16A16_SFLOAT:
            return { 1u, 1u, 8u };
        case VK_FORMAT_R8G8B8A8_SRGB:
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_R16G16_SFLOAT:
        default:
            return { 1u, 1u, 4u };
    }
}

void TransitionImageRange(
    VkCommandBuffer cmd,
    VkImage image,
    uint32_t baseMip,
    uint32_t levelCount,
    VkImageLayout oldLayout,
    VkImageLayout newLayout,
    VkPipelineStageFlags2 srcStage,
    VkAccessFlags2 srcAccess,
    VkPipelineStageFlags2 dstStage,
    VkAccessFlags2 dstAccess
) noexcept {
    VkImageMemoryBarrier2 barrier{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask = srcStage,
        .srcAccessMask = srcAccess,
        .dstStageMask = dstStage,
        .dstAccessMask = dstAccess,
        .oldLayout = oldLayout,
        .newLayout = newLayout,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image,
        .subresourceRange = VkImageSubresourceRange{
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = baseMip,
            .levelCount = levelCount,
            .baseArrayLayer = 0,
            .layerCount = 1
        }
    };
    VkDependencyInfo depInfo{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = 1,
        .pImageMemoryBarriers = &barrier
    };
    vkCmdPipelineBarrier2(cmd, &depInfo);
}

void GenerateImageMipsBlit(
    VkCommandBuffer cmd,
    VkImage image,
    uint32_t width,
    uint32_t height,
    uint32_t mipLevels
) noexcept {
    int32_t mipW = static_cast<int32_t>(width);
    int32_t mipH = static_cast<int32_t>(height);

    for (uint32_t mip = 1; mip < mipLevels; ++mip) {
        // Barrier: mip (mip - 1), TRANSFER_DST_OPTIMAL -> TRANSFER_SRC_OPTIMAL, make prior copy/blit writes visible for linear downsample read
        const VkAccessFlags2 srcAccess = (mip == 1u)
            ? (VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT)
            : VK_ACCESS_2_TRANSFER_WRITE_BIT;
        TransitionImageRange(
            cmd, image, mip - 1u, 1u,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_PIPELINE_STAGE_2_BLIT_BIT, srcAccess,
            VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT
        );

        const int32_t nextW = std::max(1, mipW / 2);
        const int32_t nextH = std::max(1, mipH / 2);

        VkImageBlit2 region{
            .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
            .srcSubresource = VkImageSubresourceLayers{ VK_IMAGE_ASPECT_COLOR_BIT, mip - 1u, 0, 1 },
            .srcOffsets = { { 0, 0, 0 }, { mipW, mipH, 1 } },
            .dstSubresource = VkImageSubresourceLayers{ VK_IMAGE_ASPECT_COLOR_BIT, mip, 0, 1 },
            .dstOffsets = { { 0, 0, 0 }, { nextW, nextH, 1 } }
        };
        VkBlitImageInfo2 blitInfo{
            .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
            .srcImage = image,
            .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .dstImage = image,
            .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .regionCount = 1,
            .pRegions = &region,
            .filter = VK_FILTER_LINEAR
        };
        vkCmdBlitImage2(cmd, &blitInfo);

        // Barrier: mip (mip - 1), TRANSFER_SRC_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL, transition finished source mip for shader sampling
        TransitionImageRange(
            cmd, image, mip - 1u, 1u,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
        );

        mipW = nextW;
        mipH = nextH;
    }

    // Barrier: final mip (mipLevels - 1), TRANSFER_DST_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL, expose last blitted mip to fragment/compute shaders
    TransitionImageRange(
        cmd, image, mipLevels - 1u, 1u,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
    );
}

} // namespace

std::expected<uint64_t, TransferError> TransferManager::SubmitImageBatch(
    CommandBatch& batch,
    std::span<const PendingImageAcquire> releaseImages
) noexcept {
    if (!releaseImages.empty()) {
        std::vector<VkImageMemoryBarrier2> barriers;
        barriers.reserve(releaseImages.size());

        for (const auto& img : releaseImages) {
            const VkImageLayout finalLayout = img.needsGpuMipgen
                ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
                : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

            if (!m_sharedGraphicsQueue) {
                // Barrier: streamed image, QFOT Release (transfer -> graphics) + layout transition after DMA copy
                barriers.push_back(VkImageMemoryBarrier2{
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                    .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    .dstStageMask = VK_PIPELINE_STAGE_2_NONE,
                    .dstAccessMask = VK_ACCESS_2_NONE,
                    .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    .newLayout = finalLayout,
                    .srcQueueFamilyIndex = m_transferFamily,
                    .dstQueueFamilyIndex = m_graphicsFamily,
                    .image = img.image,
                    .subresourceRange = VkImageSubresourceRange{
                        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                        .baseMipLevel = 0,
                        .levelCount = img.mipLevels,
                        .baseArrayLayer = 0,
                        .layerCount = 1
                    }
                });
            } else if (!img.needsGpuMipgen) {
                // Barrier: streamed image (shared queue, pre-mipped), TRANSFER_DST_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL
                barriers.push_back(VkImageMemoryBarrier2{
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                    .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = img.image,
                    .subresourceRange = VkImageSubresourceRange{
                        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                        .baseMipLevel = 0,
                        .levelCount = img.mipLevels,
                        .baseArrayLayer = 0,
                        .layerCount = 1
                    }
                });
            }
        }

        if (!barriers.empty()) {
            VkDependencyInfo depInfo{
                .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                .imageMemoryBarrierCount = static_cast<uint32_t>(barriers.size()),
                .pImageMemoryBarriers = barriers.data()
            };
            vkCmdPipelineBarrier2(batch.cmd, &depInfo);
        }
    }

    VkResult endRes = vkEndCommandBuffer(batch.cmd);
    VPX_VK_CHECK(endRes, "vkEndCommandBuffer (Transfer Image)");
    if (endRes != VK_SUCCESS) {
        return std::unexpected(TransferError::SubmitFailed);
    }

    const uint64_t signalValue = m_timelineCounter + 1u;
    VkSemaphoreSubmitInfo signalInfo{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        .semaphore = m_transferTimeline,
        .value = signalValue,
        .stageMask = m_sharedGraphicsQueue ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_2_COPY_BIT
    };
    VkCommandBufferSubmitInfo cmdInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = batch.cmd
    };
    VkSubmitInfo2 submitInfo{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .commandBufferInfoCount = 1,
        .pCommandBufferInfos = &cmdInfo,
        .signalSemaphoreInfoCount = 1,
        .pSignalSemaphoreInfos = &signalInfo
    };

    VkResult submitRes = VK_SUCCESS;
    if (std::mutex* sharedMutex = m_context->GetSharedQueueSubmitMutex()) {
        std::lock_guard<std::mutex> lock(*sharedMutex);
        submitRes = vkQueueSubmit2(m_transferQueue, 1, &submitInfo, VK_NULL_HANDLE);
    } else {
        submitRes = vkQueueSubmit2(m_transferQueue, 1, &submitInfo, VK_NULL_HANDLE);
    }
    VPX_VK_CHECK(submitRes, "vkQueueSubmit2 (Transfer Image)");
    if (submitRes != VK_SUCCESS) {
        return std::unexpected(TransferError::SubmitFailed);
    }

    m_timelineCounter = signalValue;
    batch.timelineValue = signalValue;
    m_ring.Retire(signalValue);
    return signalValue;
}

std::expected<ImageTransferReceipt, TransferError>
TransferManager::UploadImages(std::span<const ImageUploadDesc> uploads) noexcept {
    VPX_PROFILE_ZONE_COLOR("TransferManager::UploadImages", ::vpx::profile_color::Compute);

    if (!m_context || !m_stagingBuffer) {
        return std::unexpected(TransferError::InvalidContext);
    }

    const size_t maxChunk = m_ring.GetMaxChunkSize();
    if (maxChunk == 0) {
        return std::unexpected(TransferError::StagingAllocationFailed);
    }

    const size_t stagingAlign = std::max<size_t>(
        16u, static_cast<size_t>(m_context->GetGpuInfo().optimalBufferCopyOffsetAlignment)
    );

    std::vector<PendingImageAcquire> imagesToCommit;
    imagesToCommit.reserve(uploads.size());

    CommandBatch* activeBatch = nullptr;

    for (const auto& upload : uploads) {
        if (upload.dstImage == VK_NULL_HANDLE || upload.mipLevels == 0 ||
            upload.pixelBytes.empty() || upload.mips.empty()) {
            continue;
        }

        const FormatBlockInfo blk = GetFormatBlockInfo(upload.format);
        bool transitionedInitial = false;

        const uint32_t mipCount = std::min<uint32_t>(
            upload.mipLevels, static_cast<uint32_t>(upload.mips.size())
        );
        for (uint32_t mipIdx = 0; mipIdx < mipCount; ++mipIdx) {
            const ImageMipRegion& mip = upload.mips[mipIdx];
            if (mip.byteSize == 0 || mip.width == 0 || mip.height == 0 ||
                mip.byteOffset > upload.pixelBytes.size() ||
                mip.byteSize > upload.pixelBytes.size() - mip.byteOffset) {
                continue;
            }

            const uint32_t blocksX = std::max(1u, (mip.width + blk.blockWidth - 1u) / blk.blockWidth);
            const uint32_t blocksY = std::max(1u, (mip.height + blk.blockHeight - 1u) / blk.blockHeight);
            const size_t rowBytes = static_cast<size_t>(blocksX) * blk.blockBytes;
            const uint32_t maxBandBlockRows = std::max<uint32_t>(1u, static_cast<uint32_t>(maxChunk / rowBytes));

            uint32_t blockRowStart = 0;
            while (blockRowStart < blocksY) {
                const uint32_t bandBlockRows = std::min(maxBandBlockRows, blocksY - blockRowStart);
                const size_t bandBytes = (mip.byteSize <= maxChunk && blockRowStart == 0)
                    ? mip.byteSize
                    : (static_cast<size_t>(bandBlockRows) * rowBytes);
                const uint32_t texelY = blockRowStart * blk.blockHeight;
                const uint32_t texelH = std::min(bandBlockRows * blk.blockHeight, mip.height - texelY);
                const size_t srcByteOffset = mip.byteOffset + static_cast<size_t>(blockRowStart) * rowBytes;

                if (srcByteOffset > upload.pixelBytes.size() ||
                    bandBytes > upload.pixelBytes.size() - srcByteOffset) {
                    return std::unexpected(TransferError::SubmitFailed);
                }

                m_ring.Reclaim(QueryCompletedTimeline());
                core::RingAllocation alloc{};
                for (;;) {
                    auto allocRes = m_ring.Allocate(bandBytes, stagingAlign);
                    if (allocRes.has_value()) {
                        alloc = allocRes.value();
                        break;
                    }
                    if (allocRes.error() != core::RingAllocatorError::RingFull) {
                        return std::unexpected(TransferError::SubmitFailed);
                    }
                    if (activeBatch != nullptr) {
                        auto midSubmitRes = SubmitImageBatch(*activeBatch, {});
                        if (!midSubmitRes.has_value()) {
                            return std::unexpected(midSubmitRes.error());
                        }
                        activeBatch = nullptr;
                    }
                    const uint64_t waitVal = m_ring.GetOldestPendingTimelineValue();
                    if (waitVal == 0) {
                        return std::unexpected(TransferError::SubmitFailed);
                    }
                    WaitUntilComplete(waitVal);
                    if (srcByteOffset > upload.pixelBytes.size() ||
                    bandBytes > upload.pixelBytes.size() - srcByteOffset) {
                    return std::unexpected(TransferError::SubmitFailed);
                }

                m_ring.Reclaim(QueryCompletedTimeline());
                }

                if (activeBatch == nullptr) {
                    auto batchRes = BeginBatch();
                    if (!batchRes.has_value()) {
                        return std::unexpected(batchRes.error());
                    }
                    activeBatch = batchRes.value();
                }

                if (!transitionedInitial) {
                    // Barrier: dstImage (all mips), UNDEFINED -> TRANSFER_DST_OPTIMAL, prepare for staging copy
                    TransitionImageRange(
                        activeBatch->cmd,
                        upload.dstImage,
                        0u,
                        upload.mipLevels,
                        VK_IMAGE_LAYOUT_UNDEFINED,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        VK_PIPELINE_STAGE_2_NONE,
                        VK_ACCESS_2_NONE,
                        VK_PIPELINE_STAGE_2_COPY_BIT,
                        VK_ACCESS_2_TRANSFER_WRITE_BIT
                    );
                    transitionedInitial = true;
                }

                m_stagingBuffer->Upload(upload.pixelBytes.data() + srcByteOffset, bandBytes, alloc.offset);

                VkBufferImageCopy2 region{
                    .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
                    .bufferOffset = alloc.offset,
                    .imageSubresource = VkImageSubresourceLayers{ VK_IMAGE_ASPECT_COLOR_BIT, mipIdx, 0, 1 },
                    .imageOffset = VkOffset3D{ 0, static_cast<int32_t>(texelY), 0 },
                    .imageExtent = VkExtent3D{ mip.width, texelH, 1u }
                };
                VkCopyBufferToImageInfo2 copyInfo{
                    .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
                    .srcBuffer = m_stagingBuffer->GetHandle(),
                    .dstImage = upload.dstImage,
                    .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    .regionCount = 1,
                    .pRegions = &region
                };
                vkCmdCopyBufferToImage2(activeBatch->cmd, &copyInfo);

                blockRowStart += bandBlockRows;
            }
        }

        if (transitionedInitial) {
            imagesToCommit.push_back(PendingImageAcquire{
                .image = upload.dstImage,
                .format = upload.format,
                .width = upload.width,
                .height = upload.height,
                .mipLevels = upload.mipLevels,
                .needsGpuMipgen = upload.needsGpuMipgen
            });
        }
    }

    uint64_t finalTimeline = 0;
    if (activeBatch != nullptr) {
        auto submitRes = SubmitImageBatch(*activeBatch, imagesToCommit);
        if (!submitRes.has_value()) {
            return std::unexpected(submitRes.error());
        }
        finalTimeline = submitRes.value();
    }

    return ImageTransferReceipt{
        .timelineValue = finalTimeline,
        .imagesNeedingCommit = std::move(imagesToCommit)
    };
}

void TransferManager::RecordImageAcquireAndMipgen(
    VkCommandBuffer graphicsCmd,
    std::span<const PendingImageAcquire> images
) const noexcept {
    VPX_PROFILE_ZONE_COLOR("TransferManager::RecordImageAcquireAndMipgen", ::vpx::profile_color::Compute);

    if (!m_context || images.empty() || graphicsCmd == VK_NULL_HANDLE) {
        return;
    }

    std::vector<VkImageMemoryBarrier2> acquireBarriers;
    acquireBarriers.reserve(images.size());

    for (const auto& img : images) {
        if (img.image == VK_NULL_HANDLE) {
            continue;
        }
        if (!m_sharedGraphicsQueue) {
            const VkImageLayout acquiredLayout = img.needsGpuMipgen
                ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
                : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

            // Barrier: streamed image, QFOT Acquire (transfer -> graphics) into BLIT (read+write) or SHADER_READ_ONLY_OPTIMAL
            acquireBarriers.push_back(VkImageMemoryBarrier2{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
                .srcAccessMask = VK_ACCESS_2_NONE,
                .dstStageMask = img.needsGpuMipgen
                    ? VK_PIPELINE_STAGE_2_BLIT_BIT
                    : (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT),
                .dstAccessMask = img.needsGpuMipgen
                    ? (VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT)
                    : VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .newLayout = acquiredLayout,
                .srcQueueFamilyIndex = m_transferFamily,
                .dstQueueFamilyIndex = m_graphicsFamily,
                .image = img.image,
                .subresourceRange = VkImageSubresourceRange{
                    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                    .baseMipLevel = 0,
                    .levelCount = img.mipLevels,
                    .baseArrayLayer = 0,
                    .layerCount = 1
                }
            });
        } else if (img.needsGpuMipgen) {
            // Barrier: streamed image (shared queue), COPY_BIT/TRANSFER_WRITE -> BLIT_BIT/(TRANSFER_READ|TRANSFER_WRITE) before mipgen
            acquireBarriers.push_back(VkImageMemoryBarrier2{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_BLIT_BIT,
                .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = img.image,
                .subresourceRange = VkImageSubresourceRange{
                    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                    .baseMipLevel = 0,
                    .levelCount = img.mipLevels,
                    .baseArrayLayer = 0,
                    .layerCount = 1
                }
            });
        }
    }

    if (!acquireBarriers.empty()) {
        VkDependencyInfo depInfo{
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = static_cast<uint32_t>(acquireBarriers.size()),
            .pImageMemoryBarriers = acquireBarriers.data()
        };
        vkCmdPipelineBarrier2(graphicsCmd, &depInfo);
    }

    for (const auto& img : images) {
        if (!img.needsGpuMipgen || img.image == VK_NULL_HANDLE) {
            continue;
        }
        VkFormatProperties fmtProps{};
        vkGetPhysicalDeviceFormatProperties(m_context->GetPhysicalDevice(), img.format, &fmtProps);
        constexpr VkFormatFeatureFlags k_RequiredBlitFeatures =
            VK_FORMAT_FEATURE_BLIT_SRC_BIT |
            VK_FORMAT_FEATURE_BLIT_DST_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
        const bool canBlit = (fmtProps.optimalTilingFeatures & k_RequiredBlitFeatures) == k_RequiredBlitFeatures;

        if (canBlit && img.mipLevels > 1u) {
            GenerateImageMipsBlit(graphicsCmd, img.image, img.width, img.height, img.mipLevels);
        } else {
            // Barrier: non-blittable or single-mip image, TRANSFER_DST_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL
            TransitionImageRange(
                graphicsCmd,
                img.image,
                0u,
                img.mipLevels,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_BLIT_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
            );
        }
    }
}

} // namespace vpx::rhi
