#pragma once

#include "rhi/resources/image.h"
#include "rhi/vulkan/context.h"

#include <volk.h>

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
    static constexpr VkFormat k_Format = VK_FORMAT_R16G16B16A16_SFLOAT;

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

    void Destroy() noexcept;

    // Getters
    [[nodiscard]] VkImage GetImage() const noexcept { return m_image ? m_image->GetHandle() : VK_NULL_HANDLE; }
    [[nodiscard]] VkImageView GetImageView() const noexcept { return m_image ? m_image->GetView() : VK_NULL_HANDLE; }
    [[nodiscard]] static constexpr VkFormat GetFormat() noexcept { return k_Format; }
    [[nodiscard]] VkExtent2D GetExtent() const noexcept { return m_extent; }
    [[nodiscard]] uint32_t GetWidth() const noexcept { return m_extent.width; }
    [[nodiscard]] uint32_t GetHeight() const noexcept { return m_extent.height; }

private:
    [[nodiscard]] std::expected<void, HdrColorBufferError> CreateInternal() noexcept;

    const rhi::Context* m_context = nullptr;
    std::unique_ptr<rhi::Image> m_image;
    VkExtent2D m_extent{ 0, 0 };
    std::string m_debugName;
};

} // End of namespace vpx::renderer
