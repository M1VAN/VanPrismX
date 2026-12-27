#include "renderer/targets/hdr_color_buffer.h"
#include "core/logging.h"
#include "core/profiler.h"
#include "rhi/vulkan/debug_utils.h"
#include "rhi/vulkan/vk_check.h"

namespace vpx::renderer {

std::string_view HdrColorBufferErrorToString(HdrColorBufferError error) noexcept {
    switch (error) {
        case HdrColorBufferError::InvalidDimensions: return "HDR Color Buffer Dimensions Must Be Greater Than 0";
        case HdrColorBufferError::ImageCreationFailed: return "Failed To Allocate HDR Color Buffer Image via VMA";
        case HdrColorBufferError::ImageViewCreationFailed: return "Failed To Create HDR Color Buffer ImageView";
    }
    return "Unknown HdrColorBuffer Error";
}

HdrColorBuffer::HdrColorBuffer(PrivateToken) noexcept {}

HdrColorBuffer::HdrColorBuffer(HdrColorBuffer&& other) noexcept
    : m_context(other.m_context)
    , m_image(other.m_image)
    , m_allocation(other.m_allocation)
    , m_imageView(other.m_imageView)
    , m_extent(other.m_extent)
    , m_debugName(std::move(other.m_debugName)) {

    other.m_context = nullptr;
    other.m_image = VK_NULL_HANDLE;
    other.m_allocation = VK_NULL_HANDLE;
    other.m_imageView = VK_NULL_HANDLE;
    other.m_extent = { 0, 0 };
}

HdrColorBuffer& HdrColorBuffer::operator=(HdrColorBuffer&& other) noexcept {
    if (this != &other) {
        Destroy();

        m_context = other.m_context;
        m_image = other.m_image;
        m_allocation = other.m_allocation;
        m_imageView = other.m_imageView;
        m_extent = other.m_extent;
        m_debugName = std::move(other.m_debugName);

        other.m_context = nullptr;
        other.m_image = VK_NULL_HANDLE;
        other.m_allocation = VK_NULL_HANDLE;
        other.m_imageView = VK_NULL_HANDLE;
        other.m_extent = { 0, 0 };
    }
    return *this;
}

std::expected<std::unique_ptr<HdrColorBuffer>, HdrColorBufferError>
HdrColorBuffer::Create(const rhi::Context& context, const HdrColorBufferCreateInfo& info) noexcept {
    VPX_PROFILE_ZONE_COLOR("HdrColorBuffer::Create", ::vpx::profile_color::Renderer);

    if (info.width == 0 || info.height == 0) {
        VPX_LOG_ERROR(Render, "HdrColorBuffer::Create failed: Invalid Dimensions ({}x{})", info.width, info.height);
        return std::unexpected(HdrColorBufferError::InvalidDimensions);
    }

    auto buffer = std::make_unique<HdrColorBuffer>(PrivateToken{});
    buffer->m_context = &context;
    buffer->m_extent = { info.width, info.height };
    buffer->m_debugName = info.debugName;

    auto result = buffer->CreateInternal();
    if (!result.has_value()) {
        return std::unexpected(result.error());
    }

    VPX_LOG_INFO(Render, "Create HDR Color Buffer ({}x{}, format: VK_FORMAT_R16G16B16A16_SFLOAT) [{}]", info.width, info.height, info.debugName);
    return buffer;
}

std::expected<void, HdrColorBufferError> HdrColorBuffer::CreateInternal() noexcept {
    VkDevice device = m_context->GetDevice();

    VkImageCreateInfo imageInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = Format,
        .extent = { .width = m_extent.width, .height = m_extent.height, .depth = 1 },
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT |
                 VK_IMAGE_USAGE_SAMPLED_BIT |
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED
    };

    VmaAllocationCreateInfo allocInfo{
        .flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT,
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        .requiredFlags = 0,
        .preferredFlags = 0,
        .memoryTypeBits = 0,
        .pool = VK_NULL_HANDLE,
        .pUserData = nullptr,
        .priority = 0.0f
    };

    VkResult res = vmaCreateImage(
        m_context->GetAllocator(),
        &imageInfo,
        &allocInfo,
        &m_image,
        &m_allocation,
        nullptr
    );

    VPX_VK_CHECK(res, "vmaCreateImage (HdrColorBuffer)");
    if (res != VK_SUCCESS) {
        return std::unexpected(HdrColorBufferError::ImageCreationFailed);
    }

    VkImageViewCreateInfo viewInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .image = m_image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = Format,
        .components = {
            VK_COMPONENT_SWIZZLE_IDENTITY,
            VK_COMPONENT_SWIZZLE_IDENTITY,
            VK_COMPONENT_SWIZZLE_IDENTITY,
            VK_COMPONENT_SWIZZLE_IDENTITY
        },
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1
        }
    };

    res = vkCreateImageView(device, &viewInfo, nullptr, &m_imageView);
    VPX_VK_CHECK(res, "vkCreateImageView (HdrColorBuffer)");
    if (res != VK_SUCCESS) {
        vmaDestroyImage(m_context->GetAllocator(), m_image, m_allocation);
        m_image = VK_NULL_HANDLE;
        m_allocation = VK_NULL_HANDLE;
        return std::unexpected(HdrColorBufferError::ImageViewCreationFailed);
    }

#ifndef NDEBUG
    rhi::SetDebugObjectName(device, VK_OBJECT_TYPE_IMAGE, m_image, m_debugName);
    rhi::SetDebugObjectName(device, VK_OBJECT_TYPE_IMAGE_VIEW, m_imageView, m_debugName + "_View");
#endif

    return {};
}

std::expected<void, HdrColorBufferError> HdrColorBuffer::Resize(uint32_t width, uint32_t height) noexcept {
    if (width == 0 || height == 0) {
        return std::unexpected(HdrColorBufferError::InvalidDimensions);
    }

    if (m_extent.width == width && m_extent.height == height) {
        return {};
    }

    Destroy();

    m_extent = { width, height };
    auto res = CreateInternal();
    if (res.has_value()) {
        VPX_LOG_INFO(Render, "Resized HDR Color Buffer to {}x{}", width, height);
    }
    return res;
}

void HdrColorBuffer::Destroy() noexcept {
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
}

} // End of namespace vpx::renderer
