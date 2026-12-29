#pragma once

#include "renderer/targets/hdr_color_buffer.h"
#include "renderer/targets/hiz_pyramid.h"
#include "renderer/targets/shadow_mask_buffer.h"
#include "renderer/targets/visibility_buffer.h"

#include <cstdint>
#include <expected>
#include <memory>
#include <string_view>

namespace vpx::rhi {
class BindlessHeap;
class Context;
} // namespace vpx::rhi

namespace vpx::renderer {

enum class ViewportTargetsError : uint8_t {
    VisibilityBufferFailed,
    HdrColorBufferFailed,
    HiZPyramidFailed,
    ShadowMaskFailed
};

[[nodiscard]] std::string_view ViewportTargetsErrorToString(ViewportTargetsError error) noexcept;

// Owns per-viewport render targets (VisibilityBuffer, HdrColorBuffer, HiZPyramid, optional ShadowMaskBuffer) and resizes them together.
class ViewportTargets final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    explicit ViewportTargets(PrivateToken) noexcept;
    ~ViewportTargets() { Destroy(); }

    ViewportTargets(const ViewportTargets&) = delete;
    ViewportTargets& operator=(const ViewportTargets&) = delete;
    ViewportTargets(ViewportTargets&&) noexcept = default;
    ViewportTargets& operator=(ViewportTargets&&) noexcept = default;

    [[nodiscard]] static std::expected<std::unique_ptr<ViewportTargets>, ViewportTargetsError>
    Create(
        const rhi::Context& context,
        rhi::BindlessHeap& bindlessHeap,
        uint32_t width,
        uint32_t height
    ) noexcept;

    [[nodiscard]] std::expected<void, ViewportTargetsError>
    Resize(uint32_t width, uint32_t height) noexcept;

    void Destroy() noexcept;

    [[nodiscard]] VisibilityBuffer& GetVisibilityBuffer() noexcept { return *m_visibilityBuffer; }
    [[nodiscard]] const VisibilityBuffer& GetVisibilityBuffer() const noexcept { return *m_visibilityBuffer; }

    [[nodiscard]] HdrColorBuffer& GetHdrColorBuffer() noexcept { return *m_hdrSceneColor; }
    [[nodiscard]] const HdrColorBuffer& GetHdrColorBuffer() const noexcept { return *m_hdrSceneColor; }

    [[nodiscard]] HiZPyramid* GetHiZPyramid() noexcept { return m_hizPyramid.get(); }
    [[nodiscard]] const HiZPyramid* GetHiZPyramid() const noexcept { return m_hizPyramid.get(); }

    [[nodiscard]] ShadowMaskBuffer* GetShadowMask() noexcept { return m_shadowMask.get(); }
    [[nodiscard]] const ShadowMaskBuffer* GetShadowMask() const noexcept { return m_shadowMask.get(); }
    [[nodiscard]] uint32_t GetShadowMaskTexIdx() const noexcept {
        return m_shadowMask ? m_shadowMask->GetBindlessIndex() : 0u;
    }

    [[nodiscard]] bool IsHiZBindlessValid() const noexcept {
        return m_hizPyramid != nullptr && m_hizPyramid->GetBindlessHandle().IsValid();
    }

private:
    std::unique_ptr<VisibilityBuffer> m_visibilityBuffer;
    std::unique_ptr<HdrColorBuffer> m_hdrSceneColor;
    std::unique_ptr<HiZPyramid> m_hizPyramid;
    std::unique_ptr<ShadowMaskBuffer> m_shadowMask;
};

} // namespace vpx::renderer
