#pragma once

#include "rhi/pipeline/bindless_heap.h"
#include "rhi/vulkan/context.h"

#include <volk.h>

#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace vpx::renderer {

enum class HiZPyramidError : uint8_t {
    InvalidDimensions,
    ImageCreationFailed,
    ImageViewCreationFailed,
    BindlessRegistrationFailed
};

[[nodiscard]] std::string_view HiZPyramidErrorToString(HiZPyramidError error) noexcept;

struct HiZPyramidCreateInfo {
    uint32_t screenWidth = 0;
    uint32_t screenHeight = 0;
    std::string_view debugName = "HiZPyramid";
};

// Floor-POT Reverse-Z Hierarchical-Z pyramid (R32_SFLOAT).
// Stateless: callers manage image layout transitions via rhi::CmdImageBarrier*.
class HiZPyramid final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    static constexpr VkFormat k_Format = VK_FORMAT_R32_SFLOAT;

    explicit HiZPyramid(PrivateToken) noexcept;
    ~HiZPyramid() { Destroy(); }

    // Move-only RAII
    HiZPyramid(const HiZPyramid&) = delete;
    HiZPyramid& operator=(const HiZPyramid&) = delete;
    HiZPyramid(HiZPyramid&& other) noexcept;
    HiZPyramid& operator=(HiZPyramid&& other) noexcept;

    // context and bindlessHeap must outlive the returned HiZPyramid.
    [[nodiscard]] static std::expected<std::unique_ptr<HiZPyramid>, HiZPyramidError>
    Create(
        const rhi::Context& context,
        rhi::BindlessHeap& bindlessHeap,
        const HiZPyramidCreateInfo& info
    ) noexcept;

    // Resizes the pyramid to match new screen dimensions (caller ensures GPU is idle).
    [[nodiscard]] std::expected<void, HiZPyramidError>
    Resize(uint32_t screenWidth, uint32_t screenHeight) noexcept;

    void Destroy() noexcept;

    [[nodiscard]] VkImage GetImage() const noexcept { return m_image; }
    [[nodiscard]] VkImageView GetFullView() const noexcept { return m_fullView; }
    [[nodiscard]] VkImageView GetMipView(uint32_t mip) const noexcept;
    [[nodiscard]] static constexpr VkFormat GetFormat() noexcept { return k_Format; }
    [[nodiscard]] VkExtent2D GetExtent() const noexcept { return m_extent; }
    [[nodiscard]] VkExtent2D GetMipExtent(uint32_t mip) const noexcept;
    [[nodiscard]] uint32_t GetWidth() const noexcept { return m_extent.width; }
    [[nodiscard]] uint32_t GetHeight() const noexcept { return m_extent.height; }
    [[nodiscard]] uint32_t GetMipCount() const noexcept { return m_mipCount; }
    [[nodiscard]] rhi::TextureHandle GetBindlessHandle() const noexcept { return m_bindlessHandle; }
    [[nodiscard]] uint32_t GetBindlessIndex() const noexcept {
        return m_bindlessHandle.IsValid() ? m_bindlessHandle.GetIndex() : 0u;
    }

private:
    [[nodiscard]] std::expected<void, HiZPyramidError> CreateInternal() noexcept;
    void DestroyResources() noexcept;

    const rhi::Context* m_context = nullptr;
    rhi::BindlessHeap* m_bindlessHeap = nullptr;

    VkImage m_image = VK_NULL_HANDLE;
    VmaAllocation m_allocation = VK_NULL_HANDLE;
    VkImageView m_fullView = VK_NULL_HANDLE;
    std::vector<VkImageView> m_mipViews;
    rhi::TextureHandle m_bindlessHandle{};

    VkExtent2D m_extent{ 0, 0 };
    uint32_t m_mipCount = 0;
    std::string m_debugName;
};

} // namespace vpx::renderer
