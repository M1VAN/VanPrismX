#pragma once

#include "rhi/vulkan/context.h"

#include <volk.h>
#include <vk_mem_alloc.h>

#include <cstdint>
#include <expected>
#include <memory>
#include <string_view>

namespace vpx::rhi {

enum class ImageError : uint8_t {
    InvalidContext,
    InvalidDimensions,
    AllocationFailed,
    ViewCreationFailed
};

[[nodiscard]] std::string_view ImageErrorToString(ImageError error) noexcept;

struct ImageCreateInfo {
    const Context* context = nullptr;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mipLevels = 1;
    uint32_t arrayLayers = 1;
    VkFormat format = VK_FORMAT_R8G8B8A8_SRGB;
    VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    VkImageViewType viewType = VK_IMAGE_VIEW_TYPE_2D;
    VkImageCreateFlags flags = 0;
    VkImageAspectFlags aspectFlags = VK_IMAGE_ASPECT_COLOR_BIT;
    bool dedicatedAllocation = false;
    std::string_view debugName = "VulkanImage";
};

class Image final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    explicit Image(PrivateToken) noexcept;
    ~Image() { Destroy(); }

    Image(const Image&) = delete;
    Image& operator=(const Image&) = delete;
    Image(Image&& other) noexcept;
    Image& operator=(Image&& other) noexcept;

    [[nodiscard]] static std::expected<std::unique_ptr<Image>, ImageError>
    Create(const ImageCreateInfo& info) noexcept;

    void Destroy() noexcept;

    [[nodiscard]] VkImage GetHandle() const noexcept { return m_image; }
    [[nodiscard]] VkImageView GetView() const noexcept { return m_view; }
    [[nodiscard]] VkFormat GetFormat() const noexcept { return m_format; }
    [[nodiscard]] uint32_t GetWidth() const noexcept { return m_width; }
    [[nodiscard]] uint32_t GetHeight() const noexcept { return m_height; }
    [[nodiscard]] uint32_t GetMipLevels() const noexcept { return m_mipLevels; }
    [[nodiscard]] uint32_t GetArrayLayers() const noexcept { return m_arrayLayers; }

private:
    [[nodiscard]] std::expected<void, ImageError> InitInternal(const ImageCreateInfo& info) noexcept;

    const Context* m_context = nullptr;
    VkImage m_image = VK_NULL_HANDLE;
    VkImageView m_view = VK_NULL_HANDLE;
    VmaAllocation m_allocation = VK_NULL_HANDLE;
    VkFormat m_format = VK_FORMAT_UNDEFINED;
    uint32_t m_width = 0;
    uint32_t m_height = 0;
    uint32_t m_mipLevels = 1;
    uint32_t m_arrayLayers = 1;
};

} // namespace vpx::rhi
