#pragma once

#include "rhi/pipeline/bindless_slot_allocator.h"
#include "rhi/resources/image.h"
#include "rhi/resources/sampler.h"
#include "rhi/vulkan/context.h"

#include <volk.h>

#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <mutex>
#include <string_view>

namespace vpx::rhi {

enum class BindlessError : uint8_t {
    InvalidContext,
    PoolCreationFailed,
    LayoutCreationFailed,
    SetAllocationFailed,
    FallbackUploadFailed,
    CapacityExceeded
};

[[nodiscard]] std::string_view BindlessErrorToString(BindlessError error) noexcept;

enum class SamplerPreset : uint8_t {
    LinearRepeatAniso16 = 0,
    LinearClampAniso16  = 1,
    LinearMirrorAniso16 = 2,
    NearestRepeat       = 3,
    LinearClampNoMips   = 4,
    MinReductionClamp   = 5,
    Count               = 6
};

enum class FallbackTextureSlot : uint32_t {
    DefaultWhiteSrgb   = 0,
    DefaultNormalUnorm = 1,
    DefaultOrmUnorm    = 2,
    DefaultBlackSrgb   = 3,
    ErrorCheckerboard  = 4,
    Count              = 5
};

class BindlessHeap final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    explicit BindlessHeap(PrivateToken) noexcept;
    ~BindlessHeap();

    BindlessHeap(const BindlessHeap&) = delete;
    BindlessHeap& operator=(const BindlessHeap&) = delete;
    BindlessHeap(BindlessHeap&& other) noexcept;
    BindlessHeap& operator=(BindlessHeap&& other) noexcept;

    [[nodiscard]] static std::expected<std::unique_ptr<BindlessHeap>, BindlessError>
    Create(const Context& context) noexcept;

    void Destroy() noexcept;

    // Registers a 2D image view (must already be in SHADER_READ_ONLY_OPTIMAL) and returns its handle.
    [[nodiscard]] std::expected<TextureHandle, BindlessError>
    RegisterTexture(VkImageView imageView) noexcept;

    // Registers a cubemap image view in binding 2 and returns its handle.
    [[nodiscard]] std::expected<TextureHandle, BindlessError>
    RegisterCubemap(VkImageView cubemapView) noexcept;

    // Defers slot recycling and Image destruction until GPU timeline >= retirementTimeline.
    void ScheduleDestroy(
        TextureHandle handle,
        std::unique_ptr<Image> ownedImage,
        uint64_t retirementTimeline
    ) noexcept;

    // Immediately invalidates and recycles a descriptor slot (caller must ensure GPU is idle).
    void UnregisterImmediate(TextureHandle handle) noexcept;

    void CollectGarbage(uint64_t completedTimeline) noexcept;

    [[nodiscard]] VkDescriptorSetLayout GetLayout() const noexcept { return m_layout; }
    [[nodiscard]] VkDescriptorSet GetDescriptorSet() const noexcept { return m_set; }
    [[nodiscard]] uint32_t GetMaxTextures() const noexcept { return m_maxTextures; }
    [[nodiscard]] uint32_t GetMaxCubemaps() const noexcept { return m_maxCubemaps; }

private:
    [[nodiscard]] std::expected<void, BindlessError> InitInternal(const Context& context) noexcept;
    [[nodiscard]] std::expected<void, BindlessError> CreateSamplers() noexcept;
    [[nodiscard]] std::expected<void, BindlessError> CreateAndUploadFallbacks() noexcept;
    [[nodiscard]] std::expected<TextureHandle, BindlessError> RegisterView(VkImageView view, bool isCubemap) noexcept;

    const Context* m_context = nullptr;
    VkDescriptorPool m_pool = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_layout = VK_NULL_HANDLE;
    VkDescriptorSet m_set = VK_NULL_HANDLE;

    uint32_t m_maxTextures = 0;
    uint32_t m_maxSamplers = 0;
    uint32_t m_maxCubemaps = 64;

    std::array<std::unique_ptr<Sampler>, static_cast<size_t>(SamplerPreset::Count)> m_samplers;
    std::array<std::unique_ptr<Image>, static_cast<size_t>(FallbackTextureSlot::Count)> m_fallbackImages;
    std::unique_ptr<BindlessSlotAllocator> m_alloc;
    std::unique_ptr<std::mutex> m_descriptorUpdateMutex;
};

} // namespace vpx::rhi
