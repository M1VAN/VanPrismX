#include "renderer/targets/shadow_mask_buffer.h"

#include "core/logging.h"
#include "core/profiler.h"

#include <utility>

namespace vpx::renderer {

std::string_view ShadowMaskErrorToString(ShadowMaskError error) noexcept {
    switch (error) {
        case ShadowMaskError::InvalidDimensions:          return "ShadowMaskBuffer dimensions must be > 0";
        case ShadowMaskError::ImageAllocationFailed:      return "Failed to allocate ShadowMaskBuffer image";
        case ShadowMaskError::BindlessRegistrationFailed: return "Failed to register ShadowMaskBuffer in BindlessHeap";
    }
    return "Unknown ShadowMaskBuffer Error";
}

ShadowMaskBuffer::ShadowMaskBuffer(PrivateToken) noexcept {}

ShadowMaskBuffer::ShadowMaskBuffer(ShadowMaskBuffer&& other) noexcept
    : m_context(std::exchange(other.m_context, nullptr))
    , m_bindlessHeap(std::exchange(other.m_bindlessHeap, nullptr))
    , m_image(std::move(other.m_image))
    , m_bindlessHandle(std::exchange(other.m_bindlessHandle, {}))
    , m_width(std::exchange(other.m_width, 0u))
    , m_height(std::exchange(other.m_height, 0u))
    , m_debugName(std::move(other.m_debugName)) {}

ShadowMaskBuffer& ShadowMaskBuffer::operator=(ShadowMaskBuffer&& other) noexcept {
    if (this != &other) {
        Destroy();
        m_context = std::exchange(other.m_context, nullptr);
        m_bindlessHeap = std::exchange(other.m_bindlessHeap, nullptr);
        m_image = std::move(other.m_image);
        m_bindlessHandle = std::exchange(other.m_bindlessHandle, {});
        m_width = std::exchange(other.m_width, 0u);
        m_height = std::exchange(other.m_height, 0u);
        m_debugName = std::move(other.m_debugName);
    }
    return *this;
}

std::expected<std::unique_ptr<ShadowMaskBuffer>, ShadowMaskError>
ShadowMaskBuffer::Create(
    const rhi::Context& context,
    rhi::BindlessHeap& bindlessHeap,
    const ShadowMaskBufferCreateInfo& info
) noexcept {
    VPX_PROFILE_ZONE_COLOR("ShadowMaskBuffer::Create", ::vpx::profile_color::k_Renderer);

    if (info.width == 0 || info.height == 0) {
        return std::unexpected(ShadowMaskError::InvalidDimensions);
    }

    auto mask = std::make_unique<ShadowMaskBuffer>(PrivateToken{});
    mask->m_context = &context;
    mask->m_bindlessHeap = &bindlessHeap;
    mask->m_debugName = info.debugName;

    if (auto res = mask->AllocateTarget(info.width, info.height); !res.has_value()) {
        return std::unexpected(res.error());
    }
    return mask;
}

std::expected<void, ShadowMaskError>
ShadowMaskBuffer::AllocateTarget(uint32_t width, uint32_t height) noexcept {
    auto imgRes = rhi::Image::Create(rhi::ImageCreateInfo{
        .context = m_context,
        .width = width,
        .height = height,
        .mipLevels = 1u,
        .format = k_Format,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT |
                 VK_IMAGE_USAGE_SAMPLED_BIT |
                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        .dedicatedAllocation = true,
        .debugName = m_debugName
    });
    if (!imgRes.has_value()) {
        VPX_LOG_ERROR(Render, "ShadowMaskBuffer '{}' failed to create image: {}",
                      m_debugName, rhi::ImageErrorToString(imgRes.error()));
        return std::unexpected(ShadowMaskError::ImageAllocationFailed);
    }
    m_image = std::move(imgRes.value());

    if (m_bindlessHeap != nullptr) {
        auto handleRes = m_bindlessHeap->RegisterTexture(m_image->GetView());
        if (!handleRes.has_value()) {
            VPX_LOG_ERROR(Render, "ShadowMaskBuffer '{}' failed to register bindless slot", m_debugName);
            m_image.reset();
            return std::unexpected(ShadowMaskError::BindlessRegistrationFailed);
        }
        m_bindlessHandle = handleRes.value();
    }

    m_width = width;
    m_height = height;
    VPX_LOG_INFO(Render, "Created ShadowMaskBuffer ({}x{}, R8_UNORM, bindless slot {}) [{}]",
                 m_width, m_height, GetBindlessIndex(), m_debugName);
    return {};
}

void ShadowMaskBuffer::ReleaseTarget() noexcept {
    if (m_bindlessHeap != nullptr && m_bindlessHandle.IsValid()) {
        m_bindlessHeap->UnregisterImmediate(m_bindlessHandle);
        m_bindlessHandle = {};
    }
    m_image.reset();
    m_width = 0;
    m_height = 0;
}

std::expected<void, ShadowMaskError> ShadowMaskBuffer::Resize(uint32_t width, uint32_t height) noexcept {
    VPX_PROFILE_ZONE_COLOR("ShadowMaskBuffer::Resize", ::vpx::profile_color::k_Renderer);
    if (width == 0 || height == 0) {
        return std::unexpected(ShadowMaskError::InvalidDimensions);
    }
    if (width == m_width && height == m_height && m_image != nullptr) {
        return {};
    }
    ReleaseTarget();
    return AllocateTarget(width, height);
}

void ShadowMaskBuffer::Destroy() noexcept {
    ReleaseTarget();
    m_bindlessHeap = nullptr;
    m_context = nullptr;
}

} // namespace vpx::renderer
