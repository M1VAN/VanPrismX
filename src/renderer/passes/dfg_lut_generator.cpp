#include "renderer/passes/dfg_lut_generator.h"

#include "core/logging.h"
#include "core/profiler.h"
#include "rhi/pipeline/compute_pipeline.h"
#include "rhi/vulkan/debug_utils.h"
#include "rhi/vulkan/vk_check.h"

#include <mutex>

namespace vpx::renderer {

namespace {

// Local RAII guard for the transient one-shot DFG LUT command pool.
struct ScopedCommandPool {
    VkDevice device = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;

    ScopedCommandPool() = default;
    ScopedCommandPool(VkDevice dev, VkCommandPool p) noexcept : device(dev), pool(p) {}
    ~ScopedCommandPool() {
        if (device != VK_NULL_HANDLE && pool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device, pool, nullptr);
        }
    }
    ScopedCommandPool(const ScopedCommandPool&) = delete;
    ScopedCommandPool& operator=(const ScopedCommandPool&) = delete;
};

} // namespace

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
    VPX_PROFILE_ZONE_COLOR("GenerateDfgLut", ::vpx::profile_color::Compute);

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

    VkDevice device = context.GetDevice();
    const uint32_t graphicsFamily = context.GetQueueFamilies().graphics.value();

    VkCommandPool rawPool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo poolInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
        .queueFamilyIndex = graphicsFamily
    };
    VkResult poolRes = vkCreateCommandPool(device, &poolInfo, nullptr, &rawPool);
    VPX_VK_CHECK(poolRes, "vkCreateCommandPool (DfgLut)");
    if (poolRes != VK_SUCCESS) {
        return std::unexpected(DfgLutError::DispatchFailed);
    }
    ScopedCommandPool poolGuard(device, rawPool);
    rhi::SetDebugObjectName(device, VK_OBJECT_TYPE_COMMAND_POOL, rawPool, "DfgLut_TransientPool");

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cmdAlloc{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = rawPool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1
    };
    VkResult allocRes = vkAllocateCommandBuffers(device, &cmdAlloc, &cmd);
    VPX_VK_CHECK(allocRes, "vkAllocateCommandBuffers (DfgLut)");
    if (allocRes != VK_SUCCESS) {
        return std::unexpected(DfgLutError::DispatchFailed);
    }
    rhi::SetDebugObjectName(device, VK_OBJECT_TYPE_COMMAND_BUFFER, cmd, "DfgLut_Cmd");

    VkCommandBufferBeginInfo beginInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    VkResult beginRes = vkBeginCommandBuffer(cmd, &beginInfo);
    VPX_VK_CHECK(beginRes, "vkBeginCommandBuffer (DfgLut)");
    if (beginRes != VK_SUCCESS) {
        return std::unexpected(DfgLutError::DispatchFailed);
    }

    // Barrier: DFG LUT, UNDEFINED -> GENERAL, prepare for compute storage image write
    VkImageMemoryBarrier2 toGeneral{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
        .srcAccessMask = VK_ACCESS_2_NONE,
        .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = imgRes.value()->GetHandle(),
        .subresourceRange = VkImageSubresourceRange{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 }
    };
    VkDependencyInfo preDep{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = 1,
        .pImageMemoryBarriers = &toGeneral
    };
    vkCmdPipelineBarrier2(cmd, &preDep);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeRes.value()->GetHandle());

    VkDescriptorImageInfo lutInfo{
        .sampler = VK_NULL_HANDLE,
        .imageView = imgRes.value()->GetView(),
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
    vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeRes.value()->GetLayout(), 0, 1, &write);

    const uint32_t groups = (resolution + 7u) / 8u;
    vkCmdDispatch(cmd, groups, groups, 1u);

    // Barrier: DFG LUT, GENERAL -> SHADER_READ_ONLY_OPTIMAL, expose integrated LUT to PBR resolve
    VkImageMemoryBarrier2 toRead{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
        .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = imgRes.value()->GetHandle(),
        .subresourceRange = VkImageSubresourceRange{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 }
    };
    VkDependencyInfo postDep{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = 1,
        .pImageMemoryBarriers = &toRead
    };
    vkCmdPipelineBarrier2(cmd, &postDep);

    VkResult endRes = vkEndCommandBuffer(cmd);
    VPX_VK_CHECK(endRes, "vkEndCommandBuffer (DfgLut)");
    if (endRes != VK_SUCCESS) {
        return std::unexpected(DfgLutError::DispatchFailed);
    }

    VkCommandBufferSubmitInfo cmdInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = cmd
    };
    VkSubmitInfo2 submitInfo{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .commandBufferInfoCount = 1,
        .pCommandBufferInfos = &cmdInfo
    };

    VkResult submitRes = VK_SUCCESS;
    VkResult waitRes = VK_SUCCESS;
    if (std::mutex* sharedMutex = context.GetSharedQueueSubmitMutex()) {
        std::lock_guard<std::mutex> lock(*sharedMutex);
        submitRes = vkQueueSubmit2(context.GetGraphicsQueue(), 1, &submitInfo, VK_NULL_HANDLE);
        if (submitRes == VK_SUCCESS) {
            waitRes = vkQueueWaitIdle(context.GetGraphicsQueue());
        }
    } else {
        submitRes = vkQueueSubmit2(context.GetGraphicsQueue(), 1, &submitInfo, VK_NULL_HANDLE);
        if (submitRes == VK_SUCCESS) {
            waitRes = vkQueueWaitIdle(context.GetGraphicsQueue());
        }
    }
    VPX_VK_CHECK(submitRes, "vkQueueSubmit2 (DfgLut)");
    if (submitRes == VK_SUCCESS) {
        VPX_VK_CHECK(waitRes, "vkQueueWaitIdle (DfgLut)");
    }

    if (submitRes != VK_SUCCESS || waitRes != VK_SUCCESS) {
        return std::unexpected(DfgLutError::DispatchFailed);
    }

    auto regRes = bindlessHeap.RegisterTexture(imgRes.value()->GetView());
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
