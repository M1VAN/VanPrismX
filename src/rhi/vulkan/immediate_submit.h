#pragma once

#include "rhi/vulkan/context.h"

#include <volk.h>

#include <concepts>
#include <cstdint>
#include <expected>
#include <string_view>
#include <type_traits>

namespace vpx::rhi {

enum class ImmediateSubmitError : uint8_t {
    InvalidContext,
    CommandPoolCreationFailed,
    CommandBufferAllocationFailed,
    SemaphoreCreationFailed,
    RecordingFailed,
    SubmitFailed,
    WaitFailed
};

[[nodiscard]] std::string_view ImmediateSubmitErrorToString(ImmediateSubmitError error) noexcept;

namespace detail {

[[nodiscard]] std::expected<void, ImmediateSubmitError> ImmediateSubmitImpl(
    const Context& context,
    VkQueue queue,
    uint32_t queueFamilyIndex,
    std::string_view debugName,
    void (*recordFn)(VkCommandBuffer, void*) noexcept,
    void* userData
) noexcept;

} // namespace detail

// Executes a one-shot command buffer on the given queue and waits via a 64-bit Timeline Semaphore.
// Thread-safe on shared-queue GPUs (acquires Context::GetSharedQueueSubmitMutex() when non-null).
template <std::invocable<VkCommandBuffer> Fn>
[[nodiscard]] inline std::expected<void, ImmediateSubmitError> ImmediateSubmit(
    const Context& context,
    VkQueue queue,
    uint32_t queueFamilyIndex,
    std::string_view debugName,
    Fn&& recordFn
) noexcept {
    auto thunk = [](VkCommandBuffer cmd, void* ptr) noexcept {
        (*static_cast<std::remove_reference_t<Fn>*>(ptr))(cmd);
    };
    return detail::ImmediateSubmitImpl(
        context,
        queue,
        queueFamilyIndex,
        debugName,
        thunk,
        const_cast<void*>(static_cast<const void*>(&recordFn))
    );
}

} // namespace vpx::rhi
