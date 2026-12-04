#pragma once

#include <algorithm>
#include <concepts>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <type_traits>

namespace vpx::core {

enum class JobSystemError : uint8_t {
    InvalidConfig,
    InitFailed
};

struct JobSystemCreateInfo {
    // 0 => auto: max(1, hardware_concurrency - 1) worker threads (+ main thread = hardware_concurrency total).
    // Non-zero => exact number of worker threads spawned in addition to the main thread.
    uint32_t workerCount = 0;

    // Spawn 1 dedicated external thread registered with enkiTS for blocking disk/DMA I/O.
    bool reservePinnedIoThread = true;
};

class JobSystem final {
public:
    [[nodiscard]] static std::expected<std::unique_ptr<JobSystem>, JobSystemError>
    Create(const JobSystemCreateInfo& info = {}) noexcept;

    ~JobSystem();
    JobSystem(const JobSystem&) = delete;
    JobSystem& operator=(const JobSystem&) = delete;
    JobSystem(JobSystem&&) noexcept;
    JobSystem& operator=(JobSystem&&) noexcept;

    // Zero-heap-allocation synchronous parallel_for.
    // Callable signature: void(uint32_t start, uint32_t end, uint32_t threadIndex)
    // Safe to call from the main thread, any worker thread (nested), or the registered external I/O thread.
    template <typename Fn>
        requires std::invocable<Fn&, uint32_t, uint32_t, uint32_t>
    void ParallelFor(uint32_t count, uint32_t grainSize, Fn&& fn) noexcept {
        if (count == 0) {
            return;
        }
        const uint32_t clampedGrain = std::max(1u, grainSize);
        auto trampoline = +[](uint32_t start, uint32_t end, uint32_t threadIndex, void* userData) noexcept {
            auto* func = static_cast<std::remove_reference_t<Fn>*>(userData);
            (*func)(start, end, threadIndex);
        };
        ParallelForRaw(count, clampedGrain, trampoline, &fn);
    }

    // Enqueues blocking disk/DMA work onto the dedicated external I/O thread.
    // If reservePinnedIoThread was false, executes inline on the calling thread.
    void SubmitIoTask(std::move_only_function<void()> task) noexcept;

    // Returns total registered enkiTS thread slots: 1 (main) + workerCount + (HasIoThread() ? 1 : 0).
    // All registered threads satisfy 0 <= GetCurrentThreadIndex() < GetTaskThreadCount().
    [[nodiscard]] uint32_t GetTaskThreadCount() const noexcept;

    // Returns current enkiTS thread index (0 = main; when HasIoThread() is true: 1 = external I/O, 2..N-1 = workers;
    // when HasIoThread() is false: 1..N-1 = workers).
    [[nodiscard]] uint32_t GetCurrentThreadIndex() const noexcept;

    [[nodiscard]] bool HasIoThread() const noexcept;

private:
    using ParallelForCallback = void (*)(uint32_t start, uint32_t end, uint32_t threadIndex, void* userData) noexcept;

    struct Impl;
    struct PrivateTag {};

public:
    JobSystem(PrivateTag, std::unique_ptr<Impl> impl) noexcept;

private:
    void ParallelForRaw(
        uint32_t count,
        uint32_t grainSize,
        ParallelForCallback callback,
        void* userData
    ) noexcept;

    std::unique_ptr<Impl> m_impl;
};

} // namespace vpx::core
