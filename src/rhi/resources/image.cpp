#include "rhi/resources/image.h"

#include "core/logging.h"
#include "core/profiler.h"
#include "rhi/vulkan/vk_check.h"

#include <string>
#include <utility>

namespace vpx::rhi {

namespace {

void SetImageDebugName(
    VkDevice device,
    VkObjectType type,
    uint64_t handle,
    const char* name
) noexcept {
#ifndef NDEBUG
    if (vkSetDebugUtilsObjectNameEXT != nullptr && handle != 0 && name != nullptr) {
        VkDebugUtilsObjectNameInfoEXT nameInfo{
            .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT,
            .objectType = type,
            .objectHandle = handle,
            .pObjectName = name
        };
        vkSetDebugUtilsObjectNameEXT(device, &nameInfo);
    }
#else
    (void)device;
    (void)type;
    (void)handle;
    (void)name;
#endif
}

} // namespace

std::string_view ImageErrorToString(ImageError error) noexcept {
    switch (error) {
        case ImageError::InvalidContext:     return "Invalid Context provided to Image";
        case ImageError::InvalidDimensions:  return "Image dimensions, mipLevels, and arrayLayers must be > 0";
        case ImageError::AllocationFailed:   return "vmaCreateImage allocation failed";
        case ImageError::ViewCreationFailed: return "vkCreateImageView failed";
    }
    return "Unknown Image Error";
}

Image::Image(PrivateToken) noexcept {}

Image::Image(Image&& other) noexcept
    : m_context(other.m_context)
    , m_image(other.m_image)
    , m_view(other.m_view)
    , m_allocation(other.m_allocation)
    , m_format(other.m_format)
    , m_width(other.m_width)
    , m_height(other.m_height)
    , m_mipLevels(other.m_mipLevels)
    , m_arrayLayers(other.m_arrayLayers) {
    other.m_context = nullptr;
    other.m_image = VK_NULL_HANDLE;
    other.m_view = VK_NULL_HANDLE;
    other.m_allocation = VK_NULL_HANDLE;
    other.m_format = VK_FORMAT_UNDEFINED;
    other.m_width = 0;
    other.m_height = 0;
    other.m_mipLevels = 1;
    other.m_arrayLayers = 1;
}

Image& Image::operator=(Image&& other) noexcept {
    if (this != &other) {
        Destroy();
        m_context = other.m_context;
        m_image = other.m_image;
        m_view = other.m_view;
        m_allocation = other.m_allocation;
        m_format = other.m_format;
        m_width = other.m_width;
        m_height = other.m_height;
        m_mipLevels = other.m_mipLevels;
        m_arrayLayers = other.m_arrayLayers;

        other.m_context = nullptr;
        other.m_image = VK_NULL_HANDLE;
        other.m_view = VK_NULL_HANDLE;
        other.m_allocation = VK_NULL_HANDLE;
        other.m_format = VK_FORMAT_UNDEFINED;
        other.m_width = 0;
        other.m_height = 0;
        other.m_mipLevels = 1;
        other.m_arrayLayers = 1;
    }
    return *this;
}

std::expected<std::unique_ptr<Image>, ImageError>
Image::Create(const ImageCreateInfo& info) noexcept {
    VPX_PROFILE_ZONE_COLOR("Image::Create", ::vpx::profile_color::Pipeline);

    if (!info.context || info.context->GetDevice() == VK_NULL_HANDLE) {
        return std::unexpected(ImageError::InvalidContext);
    }
    if (info.width == 0 || info.height == 0 || info.mipLevels == 0 || info.arrayLayers == 0) {
        return std::unexpected(ImageError::InvalidDimensions);
    }

    auto image = std::make_unique<Image>(PrivateToken{});
    auto initRes = image->InitInternal(info);
    if (!initRes.has_value()) {
        return std::unexpected(initRes.error());
    }
    return image;
}

std::expected<void, ImageError> Image::InitInternal(const ImageCreateInfo& info) noexcept {
    m_context = info.context;
    m_format = info.format;
    m_width = info.width;
    m_height = info.height;
    m_mipLevels = info.mipLevels;
    m_arrayLayers = info.arrayLayers;

    VkImageCreateInfo imageInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .flags = info.flags,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = m_format,
        .extent = VkExtent3D{ m_width, m_height, 1u },
        .mipLevels = m_mipLevels,
        .arrayLayers = m_arrayLayers,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = info.usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED
    };

    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

    VkResult allocRes = vmaCreateImage(
        m_context->GetAllocator(),
        &imageInfo,
        &allocInfo,
        &m_image,
        &m_allocation,
        nullptr
    );
    VPX_VK_CHECK(allocRes, "vmaCreateImage");
    if (allocRes != VK_SUCCESS) {
        VPX_LOG_ERROR(RHI, "vmaCreateImage failed for '{}' ({}x{}, mips={})",
                      info.debugName, m_width, m_height, m_mipLevels);
        return std::unexpected(ImageError::AllocationFailed);
    }

    VkImageViewCreateInfo viewInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = m_image,
        .viewType = info.viewType,
        .format = m_format,
        .subresourceRange = VkImageSubresourceRange{
            .aspectMask = info.aspectFlags,
            .baseMipLevel = 0,
            .levelCount = m_mipLevels,
            .baseArrayLayer = 0,
            .layerCount = m_arrayLayers
        }
    };

    VkResult viewRes = vkCreateImageView(m_context->GetDevice(), &viewInfo, nullptr, &m_view);
    VPX_VK_CHECK(viewRes, "vkCreateImageView");
    if (viewRes != VK_SUCCESS) {
        Destroy();
        return std::unexpected(ImageError::ViewCreationFailed);
    }

    if (!info.debugName.empty()) {
        std::string nameStr(info.debugName);
        vmaSetAllocationName(m_context->GetAllocator(), m_allocation, nameStr.c_str());
        SetImageDebugName(m_context->GetDevice(), VK_OBJECT_TYPE_IMAGE, reinterpret_cast<uint64_t>(m_image),
                          nameStr.c_str());
        std::string viewName = nameStr + "_View";
        SetImageDebugName(m_context->GetDevice(), VK_OBJECT_TYPE_IMAGE_VIEW, reinterpret_cast<uint64_t>(m_view),
                          viewName.c_str());
    }

    return {};
}

void Image::Destroy() noexcept {
    if (!m_context || m_context->GetDevice() == VK_NULL_HANDLE) {
        return;
    }

    if (m_view != VK_NULL_HANDLE) {
        vkDestroyImageView(m_context->GetDevice(), m_view, nullptr);
        m_view = VK_NULL_HANDLE;
    }
    if (m_image != VK_NULL_HANDLE && m_allocation != VK_NULL_HANDLE) {
        vmaDestroyImage(m_context->GetAllocator(), m_image, m_allocation);
        m_image = VK_NULL_HANDLE;
        m_allocation = VK_NULL_HANDLE;
    }
    m_format = VK_FORMAT_UNDEFINED;
    m_width = 0;
    m_height = 0;
    m_mipLevels = 1;
    m_arrayLayers = 1;
    m_context = nullptr;
}

} // namespace vpx::rhi
