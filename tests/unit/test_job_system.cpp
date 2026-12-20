#include "core/threading/job_system.h"

#include <gtest/gtest.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <vector>

namespace {

// Portable mutex+CV latch avoiding GCC 16 libstdc++ std::latch TSan false positives.
class SyncSignal final {
public:
    void Notify() noexcept {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_signaled = true;
        // Notify while holding m_mutex so waiter cannot destroy SyncSignal before notify_one() returns
        m_cv.notify_one();
    }

    void Wait() noexcept {
        std::unique_lock<std::mutex> lock(m_mutex);
        m_cv.wait(lock, [this] { return m_signaled; });
    }

private:
    std::mutex m_mutex;
    std::condition_variable m_cv;
    bool m_signaled = false;
};

TEST(JobSystemTest, RejectsExcessiveWorkerCount) {
    const auto jsRes = vpx::core::JobSystem::Create({ .workerCount = 257u, .reservePinnedIoThread = false });
    ASSERT_FALSE(jsRes.has_value());
    EXPECT_EQ(jsRes.error(), vpx::core::JobSystemError::InvalidConfig);
}

TEST(JobSystemTest, ParallelForZeroCountIsNoOp) {
    auto jsRes = vpx::core::JobSystem::Create({ .workerCount = 2, .reservePinnedIoThread = false });
    ASSERT_TRUE(jsRes.has_value());
    auto& js = *jsRes.value();

    std::atomic<uint32_t> calls{0};
    js.ParallelFor(0u, 1u, [&calls](uint32_t, uint32_t, uint32_t) {
        calls.fetch_add(1u, std::memory_order_relaxed);
    });
    EXPECT_EQ(calls.load(std::memory_order_relaxed), 0u);
}

TEST(JobSystemTest, ParallelForVisitsEveryIndexExactlyOnce) {
    auto jsRes = vpx::core::JobSystem::Create({ .workerCount = 3, .reservePinnedIoThread = false });
    ASSERT_TRUE(jsRes.has_value());
    auto& js = *jsRes.value();

    constexpr uint32_t k_Count = 4096u;
    const uint32_t threadCount = js.GetTaskThreadCount();
    // Non-atomic vector intentionally lets TSan flag any overlapping range partitioning
    std::vector<uint32_t> hits(k_Count, 0u);
    std::atomic<bool> validThreadIndex{true};

    js.ParallelFor(k_Count, 17u, [&hits, &validThreadIndex, threadCount](uint32_t start, uint32_t end, uint32_t tid) {
        if (tid >= threadCount) {
            validThreadIndex.store(false, std::memory_order_relaxed);
        }
        for (uint32_t i = start; i < end; ++i) {
            ++hits[i];
        }
    });

    EXPECT_TRUE(validThreadIndex.load(std::memory_order_relaxed));
    EXPECT_LT(js.GetCurrentThreadIndex(), threadCount);
    for (uint32_t i = 0; i < k_Count; ++i) {
        ASSERT_EQ(hits[i], 1u) << "Index " << i << " was not visited exactly once";
    }
}

TEST(JobSystemTest, NestedParallelForCompletesWithoutDeadlock) {
    auto jsRes = vpx::core::JobSystem::Create({ .workerCount = 3, .reservePinnedIoThread = false });
    ASSERT_TRUE(jsRes.has_value());
    auto& js = *jsRes.value();

    constexpr uint32_t k_Outer = 32u;
    constexpr uint32_t k_Inner = 64u;
    std::atomic<uint32_t> total{0u};

    js.ParallelFor(k_Outer, 1u, [&js, &total](uint32_t start, uint32_t end, uint32_t) {
        for (uint32_t outer = start; outer < end; ++outer) {
            js.ParallelFor(k_Inner, 8u, [&total](uint32_t innerStart, uint32_t innerEnd, uint32_t) {
                total.fetch_add(innerEnd - innerStart, std::memory_order_relaxed);
            });
        }
    });

    EXPECT_EQ(total.load(std::memory_order_relaxed), k_Outer * k_Inner);
}

TEST(JobSystemTest, SubmitIoTaskWorksWithAndWithoutPinnedIoThread) {
    {
        auto jsRes = vpx::core::JobSystem::Create({ .workerCount = 2, .reservePinnedIoThread = true });
        ASSERT_TRUE(jsRes.has_value());
        auto& js = *jsRes.value();
        EXPECT_TRUE(js.HasIoThread());

        SyncSignal done;
        bool ranOnValidThread = false;
        js.SubmitIoTask([&js, &done, &ranOnValidThread]() {
            ranOnValidThread = (js.GetCurrentThreadIndex() < js.GetTaskThreadCount());
            done.Notify();
        });
        done.Wait();
        EXPECT_TRUE(ranOnValidThread);
    }

    {
        auto jsRes = vpx::core::JobSystem::Create({ .workerCount = 2, .reservePinnedIoThread = false });
        ASSERT_TRUE(jsRes.has_value());
        auto& js = *jsRes.value();
        EXPECT_FALSE(js.HasIoThread());

        bool executedInline = false;
        js.SubmitIoTask([&executedInline]() {
            executedInline = true;
        });
        EXPECT_TRUE(executedInline);
    }
}

TEST(JobSystemTest, IoTaskCanEnqueueFollowUpIoTaskAndRunParallelFor) {
    auto jsRes = vpx::core::JobSystem::Create({ .workerCount = 2, .reservePinnedIoThread = true });
    ASSERT_TRUE(jsRes.has_value());
    auto& js = *jsRes.value();

    constexpr uint32_t k_Items = 256u;
    std::atomic<uint32_t> parallelSum{0u};
    bool followUpRan = false;
    SyncSignal done;

    // Verifies ioMutex is released before executing task() (no deadlock on nested SubmitIoTask)
    // and that the external I/O thread is registered to dispatch and wait on ParallelFor.
    js.SubmitIoTask([&js, &parallelSum, &followUpRan, &done]() {
        js.ParallelFor(k_Items, 16u, [&parallelSum](uint32_t start, uint32_t end, uint32_t) {
            parallelSum.fetch_add(end - start, std::memory_order_relaxed);
        });
        js.SubmitIoTask([&followUpRan, &done]() {
            followUpRan = true;
            done.Notify();
        });
    });

    done.Wait();
    EXPECT_EQ(parallelSum.load(std::memory_order_relaxed), k_Items);
    EXPECT_TRUE(followUpRan);
}

TEST(JobSystemTest, DestructorDrainsQueuedIoTasksBeforeSchedulerShutdown) {
    constexpr uint32_t k_Items = 128u;
    std::atomic<uint32_t> processed{0u};

    {
        auto jsRes = vpx::core::JobSystem::Create({ .workerCount = 2, .reservePinnedIoThread = true });
        ASSERT_TRUE(jsRes.has_value());
        auto& js = *jsRes.value();

        // Queue I/O work that calls ParallelFor right before scope exit; ~Impl() must drain
        // and join ioThread before calling scheduler.WaitforAllAndShutdown().
        js.SubmitIoTask([&js, &processed]() {
            js.ParallelFor(k_Items, 8u, [&processed](uint32_t start, uint32_t end, uint32_t) {
                processed.fetch_add(end - start, std::memory_order_relaxed);
            });
        });
    }

    EXPECT_EQ(processed.load(std::memory_order_relaxed), k_Items);
}

TEST(JobSystemTest, RepeatedCreateAndDestroyHasNoStartupRace) {
    // Regression test for dangling stack ioRegistered read after ioReady.count_down()
    for (uint32_t iter = 0; iter < 8u; ++iter) {
        auto jsRes = vpx::core::JobSystem::Create({ .workerCount = 2, .reservePinnedIoThread = true });
        ASSERT_TRUE(jsRes.has_value()) << "Iteration " << iter;
        EXPECT_TRUE(jsRes.value()->HasIoThread());
    }
}

} // namespace
