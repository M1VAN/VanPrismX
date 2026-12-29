#pragma once

#include "rhi/pipeline/bindless_heap.h"
#include "rhi/resources/image.h"
#include "rhi/vulkan/context.h"

#include <volk.h>

#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <string_view>

namespace vpx::renderer {

enum class ShadowMaskError : uint8_t {
    InvalidDimensions,
    ImageAllocationFailed,
    BindlessRegistrationFailed
};

[[nodiscard]] std::string_view ShadowMaskErrorToString(ShadowMaskError error) noexcept;

struct ShadowMaskBufferCreateInfo {
    uint32_t width = 0;
    uint32_t height = 0;
    std::string_view debugName = "MainShadowMask";
};

// Dedicated R8_UNORM screen-space sun shadow mask written by ShadowRayPass and sampled by ResolvePass.
class ShadowMaskBuffer final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    static constexpr VkFormat k_Format = VK_FORMAT_R8_UNORM;

    explicit ShadowMaskBuffer(PrivateToken) noexcept;
    ~ShadowMaskBuffer() { Destroy(); }

    ShadowMaskBuffer(const ShadowMaskBuffer&) = delete;
    ShadowMaskBuffer& operator=(const ShadowMaskBuffer&) = delete;
    ShadowMaskBuffer(ShadowMaskBuffer&& other) noexcept;
    ShadowMaskBuffer& operator=(ShadowMaskBuffer&& other) noexcept;

    [[nodiscard]] static std::expected<std::unique_ptr<ShadowMaskBuffer>, ShadowMaskError>
    Create(
        const rhi::Context& context,
        rhi::BindlessHeap& bindlessHeap,
        const ShadowMaskBufferCreateInfo& info = {}
    ) noexcept;

    [[nodiscard]] std::expected<void, ShadowMaskError> Resize(uint32_t width, uint32_t height) noexcept;

    void Destroy() noexcept;

    [[nodiscard]] VkImage GetImage() const noexcept { return m_image ? m_image->GetHandle() : VK_NULL_HANDLE; }
    [[nodiscard]] VkImageView GetImageView() const noexcept { return m_image ? m_image->GetView() : VK_NULL_HANDLE; }
    [[nodiscard]] rhi::TextureHandle GetBindlessHandle() const noexcept { return m_bindlessHandle; }
    [[nodiscard]] uint32_t GetBindlessIndex() const noexcept {
        return m_bindlessHandle.IsValid() ? m_bindlessHandle.GetIndex() : 0u;
    }
    [[nodiscard]] uint32_t GetWidth() const noexcept { return m_width; }
    [[nodiscard]] uint32_t GetHeight() const noexcept { return m_height; }

private:
    [[nodiscard]] std::expected<void, ShadowMaskError> AllocateTarget(uint32_t width, uint32_t height) noexcept;
    void ReleaseTarget() noexcept;

    const rhi::Context* m_context = nullptr;
    rhi::BindlessHeap* m_bindlessHeap = nullptr;
    std::unique_ptr<rhi::Image> m_image;
    rhi::TextureHandle m_bindlessHandle{};
    uint32_t m_width = 0;
    uint32_t m_height = 0;
    std::string m_debugName;
};

} // namespace vpx::renderer
