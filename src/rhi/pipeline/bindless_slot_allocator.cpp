#include "rhi/pipeline/bindless_slot_allocator.h"

#include "rhi/resources/image.h"

#include <utility>

namespace vpx::rhi {

BindlessSlotAllocator::~BindlessSlotAllocator() {
    Clear();
}

void BindlessSlotAllocator::Reset(
    uint32_t maxTextures,
    uint32_t reservedTextureSlots,
    uint32_t maxCubemaps
) noexcept {
    std::lock_guard<std::mutex> lock(m_mutex);
    m_pendingDeletes.clear();
    m_freeTextureIndices.clear();
    m_freeCubemapIndices.clear();

    m_maxTextures = maxTextures;
    m_reservedTextureSlots = reservedTextureSlots;
    m_maxCubemaps = maxCubemaps;
    m_nextTextureIndex = reservedTextureSlots;
    m_nextCubemapIndex = 0u;

    m_textureGenerations.assign(maxTextures, 1u);
    m_cubemapGenerations.assign(maxCubemaps, 1u);
}

void BindlessSlotAllocator::Clear() noexcept {
    std::lock_guard<std::mutex> lock(m_mutex);
    m_pendingDeletes.clear();
    m_freeTextureIndices.clear();
    m_freeCubemapIndices.clear();
    m_textureGenerations.clear();
    m_cubemapGenerations.clear();
    m_maxTextures = 0u;
    m_reservedTextureSlots = 0u;
    m_maxCubemaps = 0u;
    m_nextTextureIndex = 0u;
    m_nextCubemapIndex = 0u;
}

std::expected<TextureHandle, SlotAllocatorError> BindlessSlotAllocator::Allocate(bool isCubemap) noexcept {
    std::lock_guard<std::mutex> lock(m_mutex);
    auto& freeList = isCubemap ? m_freeCubemapIndices : m_freeTextureIndices;
    auto& nextIndex = isCubemap ? m_nextCubemapIndex : m_nextTextureIndex;
    const uint32_t maxSlots = isCubemap ? m_maxCubemaps : m_maxTextures;
    const auto& generations = isCubemap ? m_cubemapGenerations : m_textureGenerations;

    uint32_t slotIndex = 0u;
    if (!freeList.empty()) {
        slotIndex = freeList.back();
        freeList.pop_back();
    } else {
        if (nextIndex >= maxSlots) {
            return std::unexpected(SlotAllocatorError::CapacityExceeded);
        }
        slotIndex = nextIndex++;
    }

    return TextureHandle::Pack(slotIndex, generations[slotIndex], isCubemap);
}

bool BindlessSlotAllocator::ValidateAndInvalidateLocked(TextureHandle handle) noexcept {
    if (!handle.IsValid()) {
        return false;
    }

    const uint32_t idx = handle.GetIndex();
    const uint32_t gen = handle.GetGeneration();
    const bool isCubemap = handle.IsCubemap();

    if (!isCubemap && idx < m_reservedTextureSlots) {
        return false; // Permanent fallback slots are never freed
    }

    auto& generations = isCubemap ? m_cubemapGenerations : m_textureGenerations;
    // Compare only the 11 generation bits stored in TextureHandle so wraparound stays consistent
    if (idx >= generations.size() || (generations[idx] & TextureHandle::k_GenerationMask) != gen) {
        return false; // Stale or already-freed handle
    }

    ++generations[idx]; // Invalidate immediately to prevent double-free / double-scheduling
    return true;
}

bool BindlessSlotAllocator::ScheduleDestroy(
    TextureHandle handle,
    std::unique_ptr<Image> ownedImage,
    uint64_t retirementTimeline
) noexcept {
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!ValidateAndInvalidateLocked(handle)) {
        return false;
    }

    m_pendingDeletes.push_back(PendingDelete{
        .index = handle.GetIndex(),
        .isCubemap = handle.IsCubemap(),
        .image = std::move(ownedImage),
        .retirementTimeline = retirementTimeline
    });
    return true;
}

bool BindlessSlotAllocator::UnregisterImmediate(TextureHandle handle) noexcept {
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!ValidateAndInvalidateLocked(handle)) {
        return false;
    }

    auto& freeList = handle.IsCubemap() ? m_freeCubemapIndices : m_freeTextureIndices;
    freeList.push_back(handle.GetIndex());
    return true;
}

void BindlessSlotAllocator::CollectGarbage(uint64_t completedTimeline) noexcept {
    // Destroy retired GPU Images outside m_mutex to avoid holding the slot lock across VMA/Vulkan teardown.
    std::vector<std::unique_ptr<Image>> retiredImages;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        while (!m_pendingDeletes.empty() &&
               m_pendingDeletes.front().retirementTimeline <= completedTimeline) {
            auto item = std::move(m_pendingDeletes.front());
            m_pendingDeletes.pop_front();

            auto& freeList = item.isCubemap ? m_freeCubemapIndices : m_freeTextureIndices;
            const auto& generations = item.isCubemap ? m_cubemapGenerations : m_textureGenerations;
            if (item.index < generations.size()) {
                freeList.push_back(item.index);
            }
            if (item.image) {
                retiredImages.push_back(std::move(item.image));
            }
        }
    }
}

size_t BindlessSlotAllocator::GetPendingDeleteCount() const noexcept {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_pendingDeletes.size();
}

} // namespace vpx::rhi
