#include "renderer/targets/visibility_buffer.h"
#include "core/logging.h"
#include "core/profiler.h"
#include "rhi/vulkan/vk_check.h"

namespace vpx::renderer {

std::string_view VisibilityBufferErrorToString(VisibilityBufferError error) noexcept {
    switch (error) {
        case VisibilityBufferError::InvalidDimensions: return "Visibility Buffer Dimensions Must Be Greater Than 0";
        case VisibilityBufferError::ImageCreationFailed: return "Failed To Allocate Visibility Buffer Image via VMA";
        case VisibilityBufferError::ImageViewCreationFailed: return "Failed To Create Visibility Buffer ImageView";
    }
    return "Unknown VisibilityBuffer Error";
}

VisibilityBuffer::VisibilityBuffer(PrivateToken) noexcept {}

VisibilityBuffer::VisibilityBuffer(VisibilityBuffer&& other) noexcept
    : m_context(other.m_context)
    , m_image(other.m_image)
    , m_allocation(other.m_allocation)
    , m_imageView(other.m_imageView)
    , m_extent(other.m_extent)
    , m_currentLayout(other.m_currentLayout)
    , m_debugName(std::move(other.m_debugName)) {

    other.m_context = nullptr;
    other.m_image = VK_NULL_HANDLE;
    other.m_allocation = VK_NULL_HANDLE;
    other.m_imageView = VK_NULL_HANDLE;
    other.m_extent = { 0, 0 };
    other.m_currentLayout = VK_IMAGE_LAYOUT_UNDEFINED;
}

VisibilityBuffer& VisibilityBuffer::operator=(VisibilityBuffer&& other) noexcept {
    if (this != &other) {
        Destroy();

        m_context = other.m_context;
        m_image = other.m_image;
        m_allocation = other.m_allocation;
        m_imageView = other.m_imageView;
        m_extent = other.m_extent;
        m_currentLayout = other.m_currentLayout;
        m_debugName = std::move(other.m_debugName);

        other.m_context = nullptr;
        other.m_image = VK_NULL_HANDLE;
        other.m_allocation = VK_NULL_HANDLE;
        other.m_imageView = VK_NULL_HANDLE;
        other.m_extent = { 0, 0 };
        other.m_currentLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    }
    return *this;
}

std::expected<std::unique_ptr<VisibilityBuffer>, VisibilityBufferError>
VisibilityBuffer::Create(const rhi::Context& context, const VisibilityBufferCreateInfo& info) noexcept {
    VPX_PROFILE_ZONE_COLOR("VisibilityBuffer::Create", ::vpx::profile_color::Renderer);

    if (info.width == 0 || info.height == 0) {
        VPX_LOG_ERROR(Render, "VisibilityBuffer::Create failed: Invalid Dimensions ({}x{})", info.width, info.height);
        return std::unexpected(VisibilityBufferError::InvalidDimensions);
    }

    auto buffer = std::make_unique<VisibilityBuffer>(PrivateToken{});
    buffer->m_context = &context;
    buffer->m_extent = { info.width, info.height };
    buffer->m_debugName = info.debugName;

    auto result = buffer->CreateInternal();
    if (!result.has_value()) {
        return std::unexpected(result.error());
    }

    VPX_LOG_INFO(Render, "Create Visibility Buffer ({}x{}, format: VK_FORMAT_R32G32_UINT) [{}]", info.width, info.height, info.debugName);
    return buffer;
}

std::expected<void, VisibilityBufferError> VisibilityBuffer::CreateInternal() noexcept {
    VkDevice device = m_context->GetDevice();

    VkImageCreateInfo imageInfo {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = Format,
        .extent = { .width = m_extent.width, .height = m_extent.height, .depth = 1 },
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_SAMPLED_BIT |
                  VK_IMAGE_USAGE_STORAGE_BIT |
                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED
    };

    VmaAllocationCreateInfo allocInfo{
        .flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT,
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE
    };

    VkResult res = vmaCreateImage(
        m_context->GetAllocator(),
        &imageInfo,
        &allocInfo,
        &m_image,
        &m_allocation,
        nullptr
    );

    VPX_VK_CHECK(res, "vmaCreateImage (VisibilityBuffer)");
    if (res != VK_SUCCESS) {
        return std::unexpected(VisibilityBufferError::ImageCreationFailed);
    }

    VkImageViewCreateInfo viewInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = m_image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = Format,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1
        }
    };

    res = vkCreateImageView(device, &viewInfo, nullptr, &m_imageView);
    VPX_VK_CHECK(res, "vkCreateImageView (VisibilityBuffer)");
    if (res != VK_SUCCESS) {
        vmaDestroyImage(m_context->GetAllocator(), m_image, m_allocation);
        m_image = VK_NULL_HANDLE;
        m_allocation = VK_NULL_HANDLE;
        return std::unexpected(VisibilityBufferError::ImageViewCreationFailed);
    }

    m_currentLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    return {};
}

std::expected<void, VisibilityBufferError> VisibilityBuffer::Resize(uint32_t width, uint32_t height) noexcept {
    if (width == 0 || height == 0) {
        return std::unexpected(VisibilityBufferError::InvalidDimensions);
    }

    if (m_extent.width == width && m_extent.height == height) {
        return {};
    }

    Destroy();

    m_extent = { width, height };
    auto res = CreateInternal();
    if (res.has_value()) {
        VPX_LOG_INFO(Render, "Resized Visibility Buffer to {}x{}", width, height);
    }
    return res;
}

void VisibilityBuffer::TransitionLayout(VkCommandBuffer cmd, VkImageLayout newLayout) noexcept {
    if (m_currentLayout == newLayout) return;

    VkImageMemoryBarrier2 barrier{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .pNext = nullptr,
        .oldLayout = m_currentLayout,
        .newLayout = newLayout,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = m_image,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1
        }
    };

    bool isCurrentReadOnly = (m_currentLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL ||
                              m_currentLayout == VK_IMAGE_LAYOUT_GENERAL);
    bool isNewReadOnly = (newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL ||
                          newLayout == VK_IMAGE_LAYOUT_GENERAL);

    constexpr VkAccessFlags2 k_ComputeReadAccess = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT;

    // 1. Initial Acquire / Clear -> Color Attachment Write (Rasterizer)
    if (m_currentLayout == VK_IMAGE_LAYOUT_UNDEFINED && newLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
        barrier.srcAccessMask = VK_ACCESS_2_NONE;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    }
    // 2. Color Attachment Write (Rasterizer) -> Compute Shader Read (Resolve Pass)
    else if (m_currentLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL && isNewReadOnly) {
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        barrier.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        barrier.dstAccessMask = k_ComputeReadAccess;
    }
    // 3. Compute Shader Read (Resolve Pass) -> Color Attachment Write (Next Frame Rasterizer)
    else if (isCurrentReadOnly && newLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        barrier.srcAccessMask = k_ComputeReadAccess;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    }
    // 4. Safe fallback for other transitions
    else {
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        barrier.srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    }

    VkDependencyInfo dependencyInfo{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = 1,
        .pImageMemoryBarriers = &barrier
    };

    vkCmdPipelineBarrier2(cmd, &dependencyInfo);
    m_currentLayout = newLayout;
}

VkRenderingAttachmentInfo VisibilityBuffer::GetColorAttachmentInfo(
    VkAttachmentLoadOp loadOp,
    VkAttachmentStoreOp storeOp
) const noexcept {
    return VkRenderingAttachmentInfo{
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = m_imageView,
        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .loadOp = loadOp,
        .storeOp = storeOp,
        .clearValue = {
            .color = {
                // 0xFFFFFFFF for both meshletID and primitiveID (empty/background sentinel)
                .uint32 = { 0xFFFFFFFF, 0xFFFFFFFF, 0, 0 }
            }
        }
    };
}

void VisibilityBuffer::Destroy() noexcept {
    if (!m_context) return;

    VkDevice device = m_context->GetDevice();
    VmaAllocator allocator = m_context->GetAllocator();

    if (m_imageView != VK_NULL_HANDLE) {
        vkDestroyImageView(device, m_imageView, nullptr);
        m_imageView = VK_NULL_HANDLE;
    }

    if (m_image != VK_NULL_HANDLE && m_allocation != VK_NULL_HANDLE) {
        vmaDestroyImage(allocator, m_image, m_allocation);
        m_image = VK_NULL_HANDLE;
        m_allocation = VK_NULL_HANDLE;
    }

    m_currentLayout = VK_IMAGE_LAYOUT_UNDEFINED;
}

} // End of namespace vpx::renderer
