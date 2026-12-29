#include "renderer/passes/hdri_cubemap_generator.h"

#include "core/logging.h"
#include "core/profiler.h"
#include "rhi/pipeline/compute_pipeline.h"
#include "rhi/resources/sampler.h"
#include "rhi/vulkan/barriers.h"
#include "rhi/vulkan/debug_utils.h"
#include "rhi/vulkan/immediate_submit.h"
#include "rhi/vulkan/vk_check.h"

#include <array>
#include <span>

namespace vpx::renderer {

namespace {

struct ScopedImageView {
    VkDevice device = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;

    explicit ScopedImageView(VkDevice dev) noexcept : device(dev) {}
    ~ScopedImageView() {
        if (device != VK_NULL_HANDLE && view != VK_NULL_HANDLE) {
            vkDestroyImageView(device, view, nullptr);
        }
    }
    ScopedImageView(const ScopedImageView&) = delete;
    ScopedImageView& operator=(const ScopedImageView&) = delete;
};

} // namespace

std::string_view HdriGenErrorToString(HdriGenError error) noexcept {
    switch (error) {
        case HdriGenError::InvalidInput:               return "Invalid HdriData or faceResolution";
        case HdriGenError::ImageCreationFailed:        return "Failed to create equirectangular or cubemap image";
        case HdriGenError::StorageViewCreationFailed:  return "Failed to create temporary 2D_ARRAY cubemap storage view";
        case HdriGenError::BufferAllocationFailed:     return "Failed to allocate HDRI staging or SAT BDA buffers";
        case HdriGenError::PipelineCreationFailed:     return "Failed to create equirect_to_cubemap compute pipeline";
        case HdriGenError::DispatchFailed:             return "Failed to record or submit HDRI conversion";
        case HdriGenError::BindlessRegistrationFailed: return "Failed to register HDRI cubemap in BindlessHeap";
    }
    return "Unknown HdriGenError";
}

std::expected<HdriEnvironmentAsset, HdriGenError> GenerateHdriEnvironment(
    const rhi::Context& context,
    rhi::BindlessHeap& bindlessHeap,
    const assets::HdriData& hdriData,
    const std::filesystem::path& shaderPath,
    uint32_t faceResolution
) noexcept {
    VPX_PROFILE_ZONE_COLOR("GenerateHdriEnvironment", ::vpx::profile_color::k_Compute);

    if (hdriData.width == 0 || hdriData.height == 0 || hdriData.rgba16fPixels.empty() ||
        hdriData.sat.satRects.empty() || hdriData.sat.splitTree.empty() || faceResolution == 0) {
        return std::unexpected(HdriGenError::InvalidInput);
    }

    // 1. Allocate temporary equirectangular FP16 image + staging upload buffer
    auto eqImgRes = rhi::Image::Create({
        .context = &context,
        .width = hdriData.width,
        .height = hdriData.height,
        .mipLevels = 1u,
        .format = VK_FORMAT_R16G16B16A16_SFLOAT,
        .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .debugName = "HDRI_EquirectTemp"
    });
    if (!eqImgRes.has_value()) {
        return std::unexpected(HdriGenError::ImageCreationFailed);
    }

    const size_t eqBytes = hdriData.rgba16fPixels.size() * sizeof(uint16_t);
    auto eqStagingRes = rhi::Buffer::Create({
        .context = &context,
        .size = eqBytes,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .memoryType = rhi::BufferMemoryType::Upload,
        .debugName = "HDRI_EquirectStaging"
    });
    if (!eqStagingRes.has_value()) {
        return std::unexpected(HdriGenError::BufferAllocationFailed);
    }
    eqStagingRes.value()->Upload(std::span<const uint16_t>(hdriData.rgba16fPixels));

    // 2. Allocate target TextureCube (VK_IMAGE_VIEW_TYPE_CUBE for sampling in BindlessHeap)
    auto cubeRes = rhi::Image::Create({
        .context = &context,
        .width = faceResolution,
        .height = faceResolution,
        .mipLevels = 1u,
        .arrayLayers = 6u,
        .format = VK_FORMAT_R16G16B16A16_SFLOAT,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        .viewType = VK_IMAGE_VIEW_TYPE_CUBE,
        .flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
        .dedicatedAllocation = true,
        .debugName = "HDRI_EnvironmentCubemap"
    });
    if (!cubeRes.has_value()) {
        return std::unexpected(HdriGenError::ImageCreationFailed);
    }

    // VUID: VK_IMAGE_VIEW_TYPE_CUBE cannot be bound as STORAGE_IMAGE; create a temporary 2D_ARRAY storage view.
    const VkImageViewCreateInfo storageViewInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = cubeRes.value()->GetHandle(),
        .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
        .format = VK_FORMAT_R16G16B16A16_SFLOAT,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0u,
            .levelCount = 1u,
            .baseArrayLayer = 0u,
            .layerCount = 6u
        }
    };
    ScopedImageView cubeStorageView(context.GetDevice());
    const VkResult viewRes = vkCreateImageView(context.GetDevice(), &storageViewInfo, nullptr, &cubeStorageView.view);
    VPX_VK_CHECK(viewRes, "vkCreateImageView (HDRI 2D_ARRAY storage)");
    if (viewRes != VK_SUCCESS) {
        return std::unexpected(HdriGenError::StorageViewCreationFailed);
    }
    rhi::SetDebugObjectName(
        context.GetDevice(), VK_OBJECT_TYPE_IMAGE_VIEW, cubeStorageView.view, "HDRI_CubemapStorage2DArrayView"
    );

    // 3. Allocate DeviceLocal BDA buffers + staging for 64 KiB SAT rects and 32 KiB split tree
    const size_t rectsBytes = hdriData.sat.satRects.size() * sizeof(glm::vec4);
    const size_t treeBytes = hdriData.sat.splitTree.size() * sizeof(assets::HdriSplitNode);

    auto rectsBufRes = rhi::Buffer::Create({
        .context = &context,
        .size = rectsBytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .memoryType = rhi::BufferMemoryType::DeviceLocal,
        .debugName = "HDRI_SatRectsBuffer"
    });
    auto treeBufRes = rhi::Buffer::Create({
        .context = &context,
        .size = treeBytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .memoryType = rhi::BufferMemoryType::DeviceLocal,
        .debugName = "HDRI_SplitTreeBuffer"
    });
    auto satStagingRes = rhi::Buffer::Create({
        .context = &context,
        .size = rectsBytes + treeBytes,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .memoryType = rhi::BufferMemoryType::Upload,
        .debugName = "HDRI_SatStaging"
    });
    if (!rectsBufRes.has_value() || !treeBufRes.has_value() || !satStagingRes.has_value()) {
        return std::unexpected(HdriGenError::BufferAllocationFailed);
    }
    satStagingRes.value()->Upload(std::span<const glm::vec4>(hdriData.sat.satRects), 0u);
    satStagingRes.value()->Upload(std::span<const assets::HdriSplitNode>(hdriData.sat.splitTree), rectsBytes);

    // 4. Create temporary linear sampler & equirect_to_cubemap compute pipeline
    auto samplerRes = rhi::Sampler::Create({
        .context = &context,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .maxAnisotropy = 1.0f,
        .minLod = 0.0f,
        .maxLod = 0.0f,
        .debugName = "HDRI_EquirectSampler"
    });
    rhi::ComputePipelineCreateInfo pipeInfo{
        .shaderPath = shaderPath,
        .entryPoint = "main",
        .usePushDescriptors = true,
        .descriptorBindings = {
            {
                .binding = 0u,
                .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                .descriptorCount = 1u,
                .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT
            },
            {
                .binding = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
                .descriptorCount = 1u,
                .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT
            },
            {
                .binding = 2u,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                .descriptorCount = 1u,
                .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT
            }
        },
        .pushConstantSize = sizeof(uint32_t),
        .debugName = "HDRI_EquirectToCubemapPipeline"
    };
    auto pipeRes = rhi::ComputePipeline::Create(context, pipeInfo);
    if (!samplerRes.has_value() || !pipeRes.has_value()) {
        return std::unexpected(HdriGenError::PipelineCreationFailed);
    }

    const VkImageSubresourceRange cubeRange{
        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
        .baseMipLevel = 0u,
        .levelCount = 1u,
        .baseArrayLayer = 0u,
        .layerCount = 6u
    };
    const uint32_t groups = (faceResolution + 7u) / 8u;

    auto submitRes = rhi::ImmediateSubmit(
        context,
        context.GetGraphicsQueue(),
        context.GetQueueFamilies().graphics.value(),
        "HdriEnvGen",
        [&](VkCommandBuffer cmd) noexcept {
            // Upload equirectangular image + SAT BDA buffers
            rhi::CmdImageBarrier(
                cmd, eqImgRes.value()->GetHandle(),
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT
            );
            const VkBufferImageCopy2 eqCopy{
                .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
                .imageSubresource = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .layerCount = 1u },
                .imageExtent = { hdriData.width, hdriData.height, 1u }
            };
            const VkCopyBufferToImageInfo2 eqCopyInfo{
                .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
                .srcBuffer = eqStagingRes.value()->GetHandle(),
                .dstImage = eqImgRes.value()->GetHandle(),
                .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .regionCount = 1u,
                .pRegions = &eqCopy
            };
            vkCmdCopyBufferToImage2(cmd, &eqCopyInfo);

            const VkBufferCopy2 rectsRegion{
                .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2,
                .srcOffset = 0u,
                .dstOffset = 0u,
                .size = rectsBytes
            };
            const VkCopyBufferInfo2 rectsCopyInfo{
                .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
                .srcBuffer = satStagingRes.value()->GetHandle(),
                .dstBuffer = rectsBufRes.value()->GetHandle(),
                .regionCount = 1u,
                .pRegions = &rectsRegion
            };
            vkCmdCopyBuffer2(cmd, &rectsCopyInfo);

            const VkBufferCopy2 treeRegion{
                .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2,
                .srcOffset = rectsBytes,
                .dstOffset = 0u,
                .size = treeBytes
            };
            const VkCopyBufferInfo2 treeCopyInfo{
                .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
                .srcBuffer = satStagingRes.value()->GetHandle(),
                .dstBuffer = treeBufRes.value()->GetHandle(),
                .regionCount = 1u,
                .pRegions = &treeRegion
            };
            vkCmdCopyBuffer2(cmd, &treeCopyInfo);

            // Make SAT rects & split tree BDA buffers visible to future compute shader reads.
            rhi::CmdBufferBarrier(
                cmd, rectsBufRes.value()->GetHandle(),
                VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT
            );
            rhi::CmdBufferBarrier(
                cmd, treeBufRes.value()->GetHandle(),
                VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT
            );

            // Transition equirect -> SHADER_READ_ONLY_OPTIMAL, cubemap (6 layers) -> GENERAL
            const std::array<VkImageMemoryBarrier2, 2> preBarriers = {{
                rhi::MakeImageBarrier(
                    eqImgRes.value()->GetHandle(),
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
                ),
                rhi::MakeImageBarrier(
                    cubeRes.value()->GetHandle(),
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                    VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    cubeRange
                )
            }};
            rhi::CmdImageBarriers(cmd, preBarriers);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeRes.value()->GetHandle());
            const VkDescriptorImageInfo eqInfo{
                .imageView = eqImgRes.value()->GetView(),
                .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
            };
            const VkDescriptorImageInfo sampInfo{ .sampler = samplerRes.value()->GetHandle() };
            const VkDescriptorImageInfo cubeOutInfo{
                .imageView = cubeStorageView.view,
                .imageLayout = VK_IMAGE_LAYOUT_GENERAL
            };
            const std::array<VkWriteDescriptorSet, 3> writes = {{
                {
                    .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    .dstBinding = 0u,
                    .descriptorCount = 1u,
                    .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                    .pImageInfo = &eqInfo
                },
                {
                    .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    .dstBinding = 1u,
                    .descriptorCount = 1u,
                    .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
                    .pImageInfo = &sampInfo
                },
                {
                    .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    .dstBinding = 2u,
                    .descriptorCount = 1u,
                    .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    .pImageInfo = &cubeOutInfo
                }
            }};
            vkCmdPushDescriptorSetKHR(
                cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeRes.value()->GetLayout(),
                0u, static_cast<uint32_t>(writes.size()), writes.data()
            );
            vkCmdPushConstants(
                cmd, pipeRes.value()->GetLayout(), VK_SHADER_STAGE_COMPUTE_BIT,
                0u, sizeof(uint32_t), &faceResolution
            );
            vkCmdDispatch(cmd, groups, groups, 6u);

            // Transition cubemap (6 layers) -> SHADER_READ_ONLY_OPTIMAL for BindlessHeap sampling
            rhi::CmdImageBarrier(
                cmd, cubeRes.value()->GetHandle(),
                VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                cubeRange
            );
        }
    );

    if (!submitRes.has_value()) {
        return std::unexpected(HdriGenError::DispatchFailed);
    }

    auto regRes = bindlessHeap.RegisterCubemap(cubeRes.value()->GetView());
    if (!regRes.has_value()) {
        return std::unexpected(HdriGenError::BindlessRegistrationFailed);
    }

    VPX_LOG_INFO(Render, "Generated {}x{}x6 HDRI Environment Cubemap (cubemap slot {}) + {} KiB SAT",
                 faceResolution, faceResolution, regRes.value().GetIndex(), (rectsBytes + treeBytes) / 1024u);

    HdriEnvironmentAsset asset;
    asset.cubemap = std::move(cubeRes.value());
    asset.cubemapHandle = regRes.value();
    asset.satRectsBuffer = std::move(rectsBufRes.value());
    asset.splitTreeBuffer = std::move(treeBufRes.value());
    return asset;
}

} // namespace vpx::renderer
