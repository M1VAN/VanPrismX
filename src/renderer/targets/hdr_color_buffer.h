#pragma once

#include "rhi/vulkan/context.h"

#include <volk.h>
#include <vk_mem_alloc.h>

#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <string_view>

namespace vpx::renderer {

enum class HdrColorBufferError : uint8_t {
    InvalidDimensions,
    ImageCreationFailed,
    ImageViewCreationFailed
};

[[nodiscard]] std::string_view HdrColorBufferErrorToString(HdrColorBufferError error) noexcept;

struct HdrColorBufferCreateInfo {
    uint32_t width = 0;
    uint32_t height = 0;
    std::string_view debugName = "HdrSceneColor";
};

class HdrColorBuffer final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    static constexpr VkFormat Format = VK_FORMAT_R16G16B16A16_SFLOAT;

    explicit HdrColorBuffer(PrivateToken) noexcept;
    ~HdrColorBuffer() { Destroy(); }

    // Move-only RAII
    HdrColorBuffer(const HdrColorBuffer&) = delete;
    HdrColorBuffer& operator=(const HdrColorBuffer&) = delete;

    HdrColorBuffer(HdrColorBuffer&& other) noexcept;
    HdrColorBuffer& operator=(HdrColorBuffer&& other) noexcept;

    [[nodiscard]] static std::expected<std::unique_ptr<HdrColorBuffer>, HdrColorBufferError>
    Create(const rhi::Context& context, const HdrColorBufferCreateInfo& info) noexcept;

    [[nodiscard]] std::expected<void, HdrColorBufferError>
    Resize(uint32_t width, uint32_t height) noexcept;

    void TransitionLayout(VkCommandBuffer cmd, VkImageLayout newLayout) noexcept;

    void Destroy() noexcept;

    // Getters
    [[nodiscard]] VkImage GetImage() const noexcept { return m_image; }
    [[nodiscard]] VkImageView GetImageView() const noexcept { return m_imageView; }
    [[nodiscard]] static constexpr VkFormat GetFormat() noexcept { return Format; }
    [[nodiscard]] VkExtent2D GetExtent() const noexcept { return m_extent; }
    [[nodiscard]] uint32_t GetWidth() const noexcept { return m_extent.width; }
    [[nodiscard]] uint32_t GetHeight() const noexcept { return m_extent.height; }
    [[nodiscard]] VkImageLayout GetCurrentLayout() const noexcept { return m_currentLayout; }

private:
    [[nodiscard]] std::expected<void, HdrColorBufferError> CreateInternal() noexcept;

    const rhi::Context* m_context = nullptr;
    VkImage m_image = VK_NULL_HANDLE;
    VmaAllocation m_allocation = VK_NULL_HANDLE;
    VkImageView m_imageView = VK_NULL_HANDLE;
    VkExtent2D m_extent{ 0, 0 };
    VkImageLayout m_currentLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    std::string m_debugName;
};

} // End of namespace vpx::renderer
