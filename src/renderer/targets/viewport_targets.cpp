#include "renderer/targets/viewport_targets.h"

#include "core/logging.h"
#include "core/profiler.h"
#include "rhi/pipeline/bindless_heap.h"
#include "rhi/vulkan/context.h"

namespace vpx::renderer {

std::string_view ViewportTargetsErrorToString(ViewportTargetsError error) noexcept {
    switch (error) {
        case ViewportTargetsError::VisibilityBufferFailed: return "VisibilityBuffer creation/resize failed";
        case ViewportTargetsError::HdrColorBufferFailed:   return "HdrColorBuffer creation/resize failed";
        case ViewportTargetsError::HiZPyramidFailed:       return "HiZPyramid creation/resize failed";
        case ViewportTargetsError::ShadowMaskFailed:       return "ShadowMaskBuffer creation/resize failed";
    }
    return "Unknown ViewportTargets Error";
}

ViewportTargets::ViewportTargets(PrivateToken) noexcept {}

std::expected<std::unique_ptr<ViewportTargets>, ViewportTargetsError>
ViewportTargets::Create(
    const rhi::Context& context,
    rhi::BindlessHeap& bindlessHeap,
    uint32_t width,
    uint32_t height
) noexcept {
    VPX_PROFILE_ZONE_COLOR("ViewportTargets::Create", ::vpx::profile_color::k_Renderer);

    auto targets = std::make_unique<ViewportTargets>(PrivateToken{});

    auto visRes = VisibilityBuffer::Create(context, {
        .width = width,
        .height = height,
        .debugName = "MainVisibilityBuffer"
    });
    if (!visRes.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create Visibility Buffer: {}", VisibilityBufferErrorToString(visRes.error()));
        return std::unexpected(ViewportTargetsError::VisibilityBufferFailed);
    }
    targets->m_visibilityBuffer = std::move(visRes.value());

    auto hdrRes = HdrColorBuffer::Create(context, {
        .width = width,
        .height = height,
        .debugName = "HdrSceneColor"
    });
    if (!hdrRes.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create HDR Scene Color Buffer: {}", HdrColorBufferErrorToString(hdrRes.error()));
        return std::unexpected(ViewportTargetsError::HdrColorBufferFailed);
    }
    targets->m_hdrSceneColor = std::move(hdrRes.value());

    auto hizRes = HiZPyramid::Create(context, bindlessHeap, {
        .screenWidth = width,
        .screenHeight = height,
        .debugName = "MainHiZPyramid"
    });
    if (!hizRes.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create HiZPyramid: {}", HiZPyramidErrorToString(hizRes.error()));
        return std::unexpected(ViewportTargetsError::HiZPyramidFailed);
    }
    targets->m_hizPyramid = std::move(hizRes.value());

    if (context.GetGpuInfo().rayTracing.rayQuerySupported) {
        auto shadowRes = ShadowMaskBuffer::Create(context, bindlessHeap, {
            .width = width,
            .height = height,
            .debugName = "MainShadowMask"
        });
        if (!shadowRes.has_value()) {
            VPX_LOG_FATAL(Render, "Failed to create ShadowMaskBuffer: {}", ShadowMaskErrorToString(shadowRes.error()));
            return std::unexpected(ViewportTargetsError::ShadowMaskFailed);
        }
        targets->m_shadowMask = std::move(shadowRes.value());
    }

    return targets;
}

std::expected<void, ViewportTargetsError>
ViewportTargets::Resize(uint32_t width, uint32_t height) noexcept {
    if (m_visibilityBuffer) {
        if (auto res = m_visibilityBuffer->Resize(width, height); !res) {
            VPX_LOG_ERROR(Render, "VisibilityBuffer resize failed: {}", VisibilityBufferErrorToString(res.error()));
            return std::unexpected(ViewportTargetsError::VisibilityBufferFailed);
        }
    }
    if (m_hdrSceneColor) {
        if (auto res = m_hdrSceneColor->Resize(width, height); !res) {
            VPX_LOG_ERROR(Render, "HdrColorBuffer resize failed: {}", HdrColorBufferErrorToString(res.error()));
            return std::unexpected(ViewportTargetsError::HdrColorBufferFailed);
        }
    }
    if (m_hizPyramid) {
        if (auto res = m_hizPyramid->Resize(width, height); !res) {
            VPX_LOG_ERROR(Render, "HiZPyramid resize failed: {}", HiZPyramidErrorToString(res.error()));
            return std::unexpected(ViewportTargetsError::HiZPyramidFailed);
        }
    }
    if (m_shadowMask) {
        if (auto res = m_shadowMask->Resize(width, height); !res) {
            VPX_LOG_ERROR(Render, "ShadowMaskBuffer resize failed: {}", ShadowMaskErrorToString(res.error()));
            return std::unexpected(ViewportTargetsError::ShadowMaskFailed);
        }
    }
    return {};
}

void ViewportTargets::Destroy() noexcept {
    m_shadowMask.reset();
    m_hizPyramid.reset();
    m_hdrSceneColor.reset();
    m_visibilityBuffer.reset();
}

} // namespace vpx::renderer
