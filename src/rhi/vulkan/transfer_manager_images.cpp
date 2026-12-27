#include "rhi/vulkan/transfer_manager.h"

#include "core/profiler.h"
#include "rhi/vulkan/barriers.h"
#include "rhi/vulkan/image_upload_utils.h"
#include "rhi/vulkan/vk_check.h"

#include <algorithm>
#include <utility>
#include <vector>

namespace vpx::rhi {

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

        CmdImageBarriers(batch.cmd, barriers);
    }

    return SubmitAndRetireBatch(batch);
}

std::expected<ImageTransferReceipt, TransferError>
TransferManager::UploadImages(std::span<const ImageUploadDesc> uploads) noexcept {
    VPX_PROFILE_ZONE_COLOR("TransferManager::UploadImages", ::vpx::profile_color::k_Compute);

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

                auto allocRes = AllocateStagingOrFlush(bandBytes, stagingAlign, activeBatch);
                if (!allocRes.has_value()) {
                    return std::unexpected(allocRes.error());
                }
                const core::RingAllocation alloc = allocRes.value();

                if (activeBatch == nullptr) {
                    auto batchRes = BeginBatch();
                    if (!batchRes.has_value()) {
                        return std::unexpected(batchRes.error());
                    }
                    activeBatch = batchRes.value();
                }

                if (!transitionedInitial) {
                    // Barrier: dstImage (all mips), UNDEFINED -> TRANSFER_DST_OPTIMAL, prepare for staging copy
                    CmdImageBarrier(
                        activeBatch->cmd,
                        upload.dstImage,
                        VK_IMAGE_LAYOUT_UNDEFINED,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        VK_PIPELINE_STAGE_2_NONE,
                        VK_ACCESS_2_NONE,
                        VK_PIPELINE_STAGE_2_COPY_BIT,
                        VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        VkImageSubresourceRange{
                            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                            .baseMipLevel = 0u,
                            .levelCount = upload.mipLevels,
                            .baseArrayLayer = 0u,
                            .layerCount = 1u
                        }
                    );
                    transitionedInitial = true;
                }

                m_stagingBuffer->Upload(upload.pixelBytes.subspan(srcByteOffset, bandBytes), alloc.offset);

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
    VPX_PROFILE_ZONE_COLOR("TransferManager::RecordImageAcquireAndMipgen", ::vpx::profile_color::k_Compute);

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
        CmdImageBarriers(graphicsCmd, acquireBarriers);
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
            CmdImageBarrier(
                graphicsCmd,
                img.image,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_BLIT_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                VkImageSubresourceRange{
                    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                    .baseMipLevel = 0u,
                    .levelCount = img.mipLevels,
                    .baseArrayLayer = 0u,
                    .layerCount = 1u
                }
            );
        }
    }
}

} // namespace vpx::rhi
