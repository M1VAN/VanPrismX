#pragma once

#include <cstdint>
#include <deque>
#include <expected>
#include <memory>
#include <mutex>
#include <vector>

namespace vpx::rhi {

class Image;

// Generational handle packed into 32 bits: [generation:11 | isCubemap:1 | index:20]
// - index (bits 0..19): descriptor slot in g_textures[] / g_cubemaps[]
// - isCubemap (bit 20): 0 = 2D texture (binding 0), 1 = cubemap (binding 2)
// - generation (bits 21..31): version counter incremented on destroy to reject stale handles after slot reuse
struct TextureHandle {
    static constexpr uint32_t k_Invalid = ~0u;
    static constexpr uint32_t k_IndexMask = 0x000FFFFFu;
    static constexpr uint32_t k_GenerationMask = 0x7FFu; // 11 bits (0..2047)

    uint32_t value = k_Invalid;

    [[nodiscard]] bool IsValid() const noexcept { return value != k_Invalid; }
    [[nodiscard]] uint32_t GetIndex() const noexcept { return value & k_IndexMask; }
    [[nodiscard]] bool IsCubemap() const noexcept { return ((value >> 20u) & 1u) != 0u; }
    [[nodiscard]] uint32_t GetGeneration() const noexcept { return value >> 21u; }

    [[nodiscard]] static constexpr TextureHandle Pack(
        uint32_t index,
        uint32_t generation,
        bool isCubemap = false
    ) noexcept {
        return TextureHandle{
            ((generation & k_GenerationMask) << 21u) | ((isCubemap ? 1u : 0u) << 20u) | (index & k_IndexMask)
        };
    }
};

enum class SlotAllocatorError : uint8_t {
    CapacityExceeded
};

// Thread-safe generational descriptor slot pool with FIFO timeline-deferred retirement.
class BindlessSlotAllocator final {
public:
    BindlessSlotAllocator() noexcept = default;
    ~BindlessSlotAllocator();

    BindlessSlotAllocator(const BindlessSlotAllocator&) = delete;
    BindlessSlotAllocator& operator=(const BindlessSlotAllocator&) = delete;

    void Reset(uint32_t maxTextures, uint32_t reservedTextureSlots, uint32_t maxCubemaps) noexcept;
    void Clear() noexcept;

    [[nodiscard]] std::expected<TextureHandle, SlotAllocatorError> Allocate(bool isCubemap) noexcept;

    // Validates generation, invalidates handle immediately, and defers slot + Image release until timeline completes.
    bool ScheduleDestroy(
        TextureHandle handle,
        std::unique_ptr<Image> ownedImage,
        uint64_t retirementTimeline
    ) noexcept;

    // Validates generation, invalidates handle, and returns slot immediately (caller guarantees GPU idle).
    bool UnregisterImmediate(TextureHandle handle) noexcept;

    void CollectGarbage(uint64_t completedTimeline) noexcept;

    [[nodiscard]] size_t GetPendingDeleteCount() const noexcept;

private:
    struct PendingDelete {
        uint32_t index = 0;
        bool isCubemap = false;
        std::unique_ptr<Image> image;
        uint64_t retirementTimeline = 0;
    };

    [[nodiscard]] bool ValidateAndInvalidateLocked(TextureHandle handle) noexcept;

    mutable std::mutex m_mutex;
    uint32_t m_maxTextures = 0;
    uint32_t m_reservedTextureSlots = 0;
    uint32_t m_maxCubemaps = 0;
    uint32_t m_nextTextureIndex = 0;
    uint32_t m_nextCubemapIndex = 0;
    std::vector<uint32_t> m_freeTextureIndices;
    std::vector<uint32_t> m_freeCubemapIndices;
    std::vector<uint16_t> m_textureGenerations;
    std::vector<uint16_t> m_cubemapGenerations;
    std::deque<PendingDelete> m_pendingDeletes;
};

} // namespace vpx::rhi
