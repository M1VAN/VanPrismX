#pragma once

#include "rhi/vulkan/context.h"

#include <volk.h>

#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <string_view>

namespace vpx::rhi {

constexpr uint32_t k_MaxFramesInFlight = 2;

enum class FrameError : uint8_t {
    InvalidContext,
    CommandPoolCreationFailed,
    CommandBufferAllocationFailed,
    SemaphoreCreationFailed,
    WaitTimelineFailed
};

[[nodiscard]] std::string_view FrameErrorToString(FrameError error) noexcept;

struct FrameData {
    VkCommandPool commandPool = VK_NULL_HANDLE;
    VkCommandBuffer mainCommandBuffer = VK_NULL_HANDLE;

    // Binary Semaphore for Swapchain Acquire / Present (WSI requirement)
    VkSemaphore imageAvailableSemaphore = VK_NULL_HANDLE;

    // 64-bit Timeline Counter value for this frame slot
    uint64_t timelineTargetValue = 0;
};

class FrameManager final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    explicit FrameManager(PrivateToken) noexcept;
    ~FrameManager() { Destroy(); }

    // Move-only RAII
    FrameManager(const FrameManager&) = delete;
    FrameManager& operator=(const FrameManager&) = delete;

    FrameManager(FrameManager&& other) noexcept;
    FrameManager& operator=(FrameManager&& other) noexcept;

    // Factory Method
    [[nodiscard]] static std::expected<std::unique_ptr<FrameManager>, FrameError>
    Create(const Context* context) noexcept;

    void Destroy() noexcept;

    // Frame Lifecycle
    [[nodiscard]] std::expected<void, FrameError> BeginFrame() noexcept;
    [[nodiscard]] VkResult SubmitFrame(VkQueue graphicsQueue, VkSemaphore renderFinishedSemaphore) noexcept;

    // Getters
    [[nodiscard]] FrameData& GetCurrentFrame() noexcept { return m_frames[m_currentFrameIndex]; }
    [[nodiscard]] const FrameData& GetCurrentFrame() const noexcept { return m_frames[m_currentFrameIndex]; }
    [[nodiscard]] uint32_t GetCurrentFrameIndex() const noexcept { return m_currentFrameIndex; }
    [[nodiscard]] VkSemaphore GetTimelineSemaphore() const noexcept { return m_timelineSemaphore; }
    [[nodiscard]] uint64_t GetCurrentTimelineValue() const noexcept { return m_timelineCounter; }

private:
    [[nodiscard]] std::expected<void, FrameError> InitInternal(const Context* context) noexcept;

    const Context* m_context = nullptr;
    std::array<FrameData, k_MaxFramesInFlight> m_frames;

    VkSemaphore m_timelineSemaphore = VK_NULL_HANDLE;
    uint64_t m_timelineCounter = 0;
    uint32_t m_currentFrameIndex = 0;
};

} // End of namespace vpx::rhi
