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

enum class VisibilityBufferError : uint8_t {
    InvalidDimensions,
    ImageCreationFailed,
    ImageViewCreationFailed
};

[[nodiscard]] std::string_view VisibilityBufferErrorToString(VisibilityBufferError error) noexcept;

struct VisibilityBufferCreateInfo {
    uint32_t width = 0;
    uint32_t height = 0;
    std::string_view debugName = "VisibilityBuffer";
};

class VisibilityBuffer final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    // Hardcoded 64-bit integer format
    static constexpr VkFormat k_Format = VK_FORMAT_R32G32_UINT;

    explicit VisibilityBuffer(PrivateToken) noexcept;
    ~VisibilityBuffer() { Destroy(); }

    // Move-only RAII
    VisibilityBuffer(const VisibilityBuffer&) = delete;
    VisibilityBuffer& operator=(const VisibilityBuffer&) = delete;

    VisibilityBuffer(VisibilityBuffer&& other) noexcept;
    VisibilityBuffer& operator=(VisibilityBuffer&& other) noexcept;

    // Pass Context by reference to eliminate null checks
    [[nodiscard]] static std::expected<std::unique_ptr<VisibilityBuffer>, VisibilityBufferError>
    Create(const rhi::Context& context, const VisibilityBufferCreateInfo& info) noexcept;

    // Dynamic resize on window resolution changes
    [[nodiscard]] std::expected<void, VisibilityBufferError>
    Resize(uint32_t width, uint32_t height) noexcept;

    // Pre-baked Dynamic Rendering attachment info with ~0u clear value
    [[nodiscard]] VkRenderingAttachmentInfo GetColorAttachmentInfo(
        VkAttachmentLoadOp loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        VkAttachmentStoreOp storeOp = VK_ATTACHMENT_STORE_OP_STORE
    ) const noexcept;

    void Destroy() noexcept;

    // Getters
    [[nodiscard]] VkImage GetImage() const noexcept { return m_image ? m_image->GetHandle() : VK_NULL_HANDLE; }
    [[nodiscard]] VkImageView GetImageView() const noexcept { return m_image ? m_image->GetView() : VK_NULL_HANDLE; }
    [[nodiscard]] static constexpr VkFormat GetFormat() noexcept { return k_Format; }
    [[nodiscard]] VkExtent2D GetExtent() const noexcept { return m_extent; }
    [[nodiscard]] uint32_t GetWidth() const noexcept { return m_extent.width; }
    [[nodiscard]] uint32_t GetHeight() const noexcept { return m_extent.height; }

private:
    [[nodiscard]] std::expected<void, VisibilityBufferError> CreateInternal() noexcept;

    const rhi::Context* m_context = nullptr;
    std::unique_ptr<rhi::Image> m_image;
    VkExtent2D m_extent{ 0, 0 };
    std::string m_debugName;
};

} // End of namespace vpx::renderer
