#include "renderer/passes/dfg_lut_generator.h"

#include "core/logging.h"
#include "core/profiler.h"
#include "rhi/pipeline/compute_pipeline.h"
#include "rhi/vulkan/barriers.h"
#include "rhi/vulkan/immediate_submit.h"

namespace vpx::renderer {

std::string_view DfgLutErrorToString(DfgLutError error) noexcept {
    switch (error) {
        case DfgLutError::ImageCreationFailed:        return "Failed to allocate DFG LUT image";
        case DfgLutError::PipelineCreationFailed:     return "Failed to create DFG LUT compute pipeline";
        case DfgLutError::DispatchFailed:             return "Failed to record or submit DFG LUT compute dispatch";
        case DfgLutError::BindlessRegistrationFailed: return "Failed to register DFG LUT in BindlessHeap";
    }
    return "Unknown DfgLut Error";
}

std::expected<DfgLutAsset, DfgLutError> GenerateDfgLut(
    const rhi::Context& context,
    rhi::BindlessHeap& bindlessHeap,
    const std::filesystem::path& shaderPath,
    uint32_t resolution
) noexcept {
    VPX_PROFILE_ZONE_COLOR("GenerateDfgLut", ::vpx::profile_color::k_Compute);

    auto imgRes = rhi::Image::Create({
        .context = &context,
        .width = resolution,
        .height = resolution,
        .mipLevels = 1,
        .format = VK_FORMAT_R16G16_SFLOAT,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        .debugName = "IBL_DfgBrdfLut"
    });
    if (!imgRes.has_value()) {
        return std::unexpected(DfgLutError::ImageCreationFailed);
    }

    rhi::ComputePipelineCreateInfo pipeInfo{
        .shaderPath = shaderPath,
        .entryPoint = "main",
        .usePushDescriptors = true,
        .descriptorBindings = {
            {
                .binding = 0,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                .descriptorCount = 1,
                .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
                .pImmutableSamplers = nullptr
            }
        },
        .pushConstantSize = 0,
        .debugName = "DfgLutComputePipeline"
    };
    auto pipeRes = rhi::ComputePipeline::Create(context, pipeInfo);
    if (!pipeRes.has_value()) {
        return std::unexpected(DfgLutError::PipelineCreationFailed);
    }

    const VkImage lutImage = imgRes.value()->GetHandle();
    const VkImageView lutView = imgRes.value()->GetView();
    const VkPipeline pipeline = pipeRes.value()->GetHandle();
    const VkPipelineLayout layout = pipeRes.value()->GetLayout();
    const uint32_t groups = (resolution + 7u) / 8u;

    auto submitRes = rhi::ImmediateSubmit(
        context,
        context.GetGraphicsQueue(),
        context.GetQueueFamilies().graphics.value(),
        "DfgLut",
        [&](VkCommandBuffer cmd) noexcept {
            // Barrier: DFG LUT, UNDEFINED -> GENERAL, prepare for compute storage image write
            rhi::CmdImageBarrier(
                cmd,
                lutImage,
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_NONE,
                VK_ACCESS_2_NONE,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
            );

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

            VkDescriptorImageInfo lutInfo{
                .sampler = VK_NULL_HANDLE,
                .imageView = lutView,
                .imageLayout = VK_IMAGE_LAYOUT_GENERAL
            };
            VkWriteDescriptorSet write{
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = VK_NULL_HANDLE,
                .dstBinding = 0,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                .pImageInfo = &lutInfo
            };
            vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0u, 1u, &write);
            vkCmdDispatch(cmd, groups, groups, 1u);

            // Barrier: DFG LUT, GENERAL -> SHADER_READ_ONLY_OPTIMAL, expose integrated LUT to PBR resolve
            rhi::CmdImageBarrier(
                cmd,
                lutImage,
                VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
            );
        }
    );
    if (!submitRes.has_value()) {
        return std::unexpected(DfgLutError::DispatchFailed);
    }

    auto regRes = bindlessHeap.RegisterTexture(lutView);
    if (!regRes.has_value()) {
        return std::unexpected(DfgLutError::BindlessRegistrationFailed);
    }

    VPX_LOG_INFO(Render, "Generated {}x{} GGX DFG BRDF LUT (bindless slot {})",
                 resolution, resolution, regRes.value().GetIndex());

    return DfgLutAsset{
        .image = std::move(imgRes.value()),
        .handle = regRes.value()
    };
}

} // namespace vpx::renderer
