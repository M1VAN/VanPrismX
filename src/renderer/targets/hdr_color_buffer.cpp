#include "renderer/targets/hdr_color_buffer.h"

#include "core/logging.h"
#include "core/profiler.h"

#include <utility>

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
    : m_context(std::exchange(other.m_context, nullptr))
    , m_image(std::move(other.m_image))
    , m_extent(std::exchange(other.m_extent, VkExtent2D{ 0, 0 }))
    , m_debugName(std::move(other.m_debugName)) {}

HdrColorBuffer& HdrColorBuffer::operator=(HdrColorBuffer&& other) noexcept {
    if (this != &other) {
        Destroy();
        m_context = std::exchange(other.m_context, nullptr);
        m_image = std::move(other.m_image);
        m_extent = std::exchange(other.m_extent, VkExtent2D{ 0, 0 });
        m_debugName = std::move(other.m_debugName);
    }
    return *this;
}

std::expected<std::unique_ptr<HdrColorBuffer>, HdrColorBufferError>
HdrColorBuffer::Create(const rhi::Context& context, const HdrColorBufferCreateInfo& info) noexcept {
    VPX_PROFILE_ZONE_COLOR("HdrColorBuffer::Create", ::vpx::profile_color::k_Renderer);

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
    auto imgRes = rhi::Image::Create(rhi::ImageCreateInfo{
        .context = m_context,
        .width = m_extent.width,
        .height = m_extent.height,
        .format = k_Format,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT |
                 VK_IMAGE_USAGE_SAMPLED_BIT |
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        .dedicatedAllocation = true,
        .debugName = m_debugName
    });
    if (!imgRes.has_value()) {
        const auto err = (imgRes.error() == rhi::ImageError::ViewCreationFailed)
            ? HdrColorBufferError::ImageViewCreationFailed
            : HdrColorBufferError::ImageCreationFailed;
        return std::unexpected(err);
    }
    m_image = std::move(imgRes.value());
    return {};
}

std::expected<void, HdrColorBufferError> HdrColorBuffer::Resize(uint32_t width, uint32_t height) noexcept {
    if (width == 0 || height == 0) {
        return std::unexpected(HdrColorBufferError::InvalidDimensions);
    }
    if (m_image && m_extent.width == width && m_extent.height == height) {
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
    m_image.reset();
}

} // End of namespace vpx::renderer
