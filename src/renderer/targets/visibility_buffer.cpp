#include "renderer/targets/visibility_buffer.h"

#include "core/logging.h"
#include "core/profiler.h"

#include <utility>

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
    : m_context(std::exchange(other.m_context, nullptr))
    , m_image(std::move(other.m_image))
    , m_extent(std::exchange(other.m_extent, VkExtent2D{ 0, 0 }))
    , m_debugName(std::move(other.m_debugName)) {}

VisibilityBuffer& VisibilityBuffer::operator=(VisibilityBuffer&& other) noexcept {
    if (this != &other) {
        Destroy();
        m_context = std::exchange(other.m_context, nullptr);
        m_image = std::move(other.m_image);
        m_extent = std::exchange(other.m_extent, VkExtent2D{ 0, 0 });
        m_debugName = std::move(other.m_debugName);
    }
    return *this;
}

std::expected<std::unique_ptr<VisibilityBuffer>, VisibilityBufferError>
VisibilityBuffer::Create(const rhi::Context& context, const VisibilityBufferCreateInfo& info) noexcept {
    VPX_PROFILE_ZONE_COLOR("VisibilityBuffer::Create", ::vpx::profile_color::k_Renderer);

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
    auto imgRes = rhi::Image::Create(rhi::ImageCreateInfo{
        .context = m_context,
        .width = m_extent.width,
        .height = m_extent.height,
        .format = k_Format,
        .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                 VK_IMAGE_USAGE_SAMPLED_BIT |
                 VK_IMAGE_USAGE_STORAGE_BIT |
                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        .dedicatedAllocation = true,
        .debugName = m_debugName
    });
    if (!imgRes.has_value()) {
        const auto err = (imgRes.error() == rhi::ImageError::ViewCreationFailed)
            ? VisibilityBufferError::ImageViewCreationFailed
            : VisibilityBufferError::ImageCreationFailed;
        return std::unexpected(err);
    }
    m_image = std::move(imgRes.value());
    return {};
}

std::expected<void, VisibilityBufferError> VisibilityBuffer::Resize(uint32_t width, uint32_t height) noexcept {
    if (width == 0 || height == 0) {
        return std::unexpected(VisibilityBufferError::InvalidDimensions);
    }
    if (m_image && m_extent.width == width && m_extent.height == height) {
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

VkRenderingAttachmentInfo VisibilityBuffer::GetColorAttachmentInfo(
    VkAttachmentLoadOp loadOp,
    VkAttachmentStoreOp storeOp
) const noexcept {
    return VkRenderingAttachmentInfo{
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = GetImageView(),
        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .loadOp = loadOp,
        .storeOp = storeOp,
        .clearValue = {
            .color = { .uint32 = { 0xFFFFFFFFu, 0xFFFFFFFFu, 0u, 0u } }
        }
    };
}

void VisibilityBuffer::Destroy() noexcept {
    m_image.reset();
}

} // End of namespace vpx::renderer
