#include "core/threading/job_system.h"

#include "core/assert.h"
#include "core/logging.h"
#include "core/profiler.h"

#include <TaskScheduler.h>

#include <algorithm>
#include <condition_variable>
#include <deque>
#include <format>
#include <mutex>
#include <thread>
#include <utility>

namespace vpx::core {

struct JobSystem::Impl {
    enki::TaskScheduler scheduler;
    std::thread ioThread;
    std::mutex ioMutex;
    std::condition_variable ioCv;
    std::deque<std::move_only_function<void()>> ioQueue;
    bool ioStop = false;
    bool hasIoThread = false;

    ~Impl() {
        if (ioThread.joinable()) {
            {
                std::lock_guard<std::mutex> lock(ioMutex);
                ioStop = true;
            }
            ioCv.notify_one();
            ioThread.join();
        }
        scheduler.WaitforAllAndShutdown();
    }

    void RunIoThreadLoop() noexcept {
        for (;;) {
            std::move_only_function<void()> task;
            {
                std::unique_lock<std::mutex> lock(ioMutex);
                ioCv.wait(lock, [this] {
                    return ioStop || !ioQueue.empty();
                });
                if (ioQueue.empty()) {
                    if (ioStop) {
                        break;
                    }
                    continue;
                }
                task = std::move(ioQueue.front());
                ioQueue.pop_front();
            }
            // Execute outside ioMutex so I/O tasks can enqueue follow-up I/O tasks or call ParallelFor without deadlock.
            if (task) {
                task();
            }
        }
    }
    [[nodiscard]] bool StartPinnedIoThread() noexcept {
        hasIoThread = true;
        // Mutex + CV instead of std::latch: GCC 16 libstdc++ atomic_wait can skip
        // the instrumented acquire load on wake, causing a TSan false positive.
        std::mutex ioReadyMutex;
        std::condition_variable ioReadyCv;
        bool ioReady = false;
        bool ioRegistered = false;

        ioThread = std::thread([this, &ioReadyMutex, &ioReadyCv, &ioReady, &ioRegistered]() {
            const bool registered = scheduler.RegisterExternalTaskThread();
            VPX_PROFILE_THREAD_NAME("VPX_Worker_IO");
            {
                std::lock_guard<std::mutex> lock(ioReadyMutex);
                ioRegistered = registered;
                ioReady = true;
                // Notify while holding ioReadyMutex so main thread cannot destroy stack ioReadyCv
                // before notify_one() returns.
                ioReadyCv.notify_one();
            }

            // Check local copy: main thread destroys stack `ioRegistered` after ioReadyCv.wait() returns
            if (!registered) {
                return;
            }

            RunIoThreadLoop();
            scheduler.DeRegisterExternalTaskThread();
        });

        {
            std::unique_lock<std::mutex> lock(ioReadyMutex);
            ioReadyCv.wait(lock, [&ioReady] { return ioReady; });
        }
        return ioRegistered;
    }
};

namespace {

constexpr uint32_t k_MaxWorkerThreads = 256;

struct RawTaskSet final : enki::ITaskSet {
    void (*callback)(uint32_t, uint32_t, uint32_t, void*) noexcept;
    void* userData;

    RawTaskSet(
        uint32_t count,
        uint32_t grainSize,
        void (*cb)(uint32_t, uint32_t, uint32_t, void*) noexcept,
        void* ud
    ) noexcept
        : enki::ITaskSet(count, grainSize)
        , callback(cb)
        , userData(ud) {}

    void ExecuteRange(enki::TaskSetPartition range, uint32_t threadNum) override {
        VPX_PROFILE_ZONE_COLOR("JobSystem::TaskRange", ::vpx::profile_color::k_Compute);
        callback(range.start, range.end, threadNum, userData);
    }
};

} // namespace

JobSystem::JobSystem(PrivateTag, std::unique_ptr<Impl> impl) noexcept
    : m_impl(std::move(impl)) {}

JobSystem::~JobSystem() = default;
JobSystem::JobSystem(JobSystem&&) noexcept = default;
JobSystem& JobSystem::operator=(JobSystem&&) noexcept = default;

std::expected<std::unique_ptr<JobSystem>, JobSystemError>
JobSystem::Create(const JobSystemCreateInfo& info) noexcept {
    VPX_PROFILE_ZONE_COLOR("JobSystem::Create", ::vpx::profile_color::k_Compute);
    if (info.workerCount > k_MaxWorkerThreads) {
        return std::unexpected(JobSystemError::InvalidConfig);
    }

    const uint32_t hwThreads = std::max(1u, std::thread::hardware_concurrency());
    const uint32_t workerCount = (info.workerCount == 0)
        ? ((hwThreads > 1) ? (hwThreads - 1) : 1u)
        : info.workerCount;

    auto impl = std::make_unique<Impl>();

    enki::TaskSchedulerConfig config;
    config.numTaskThreadsToCreate = workerCount;
    config.numExternalTaskThreads = info.reservePinnedIoThread ? 1u : 0u;
    config.profilerCallbacks.threadStart = [](uint32_t threadNum) noexcept {
        char name[32];
        auto res = std::format_to_n(name, sizeof(name) - 1, "VPX_Worker_{}", threadNum);
        *res.out = '\0';
        VPX_PROFILE_THREAD_NAME(name);
    };

    impl->scheduler.Initialize(config);

    if (info.reservePinnedIoThread && !impl->StartPinnedIoThread()) {
        return std::unexpected(JobSystemError::InitFailed);
    }

    VPX_LOG_INFO(Core, "JobSystem initialized: {} thread slots ({} workers + main{})",
                 impl->scheduler.GetNumTaskThreads(),
                 workerCount,
                 info.reservePinnedIoThread ? " + 1 external I/O" : "");

    return std::make_unique<JobSystem>(PrivateTag{}, std::move(impl));
}

void JobSystem::ParallelForRaw(
    uint32_t count,
    uint32_t grainSize,
    ParallelForCallback callback,
    void* userData
) noexcept {
    VPX_PROFILE_ZONE_COLOR("JobSystem::ParallelFor", ::vpx::profile_color::k_Compute);
    VPX_ASSERT(m_impl != nullptr, "JobSystem::ParallelFor called on moved-from instance");
    VPX_ASSERT(
        m_impl->scheduler.GetThreadNum() != enki::NO_THREAD_NUM,
        "JobSystem::ParallelFor called from an unregistered thread"
    );

    RawTaskSet taskSet(count, grainSize, callback, userData);
    m_impl->scheduler.AddTaskSetToPipe(&taskSet);
    m_impl->scheduler.WaitforTask(&taskSet);
}

void JobSystem::SubmitIoTask(std::move_only_function<void()> task) noexcept {
    if (!task || !m_impl) {
        return;
    }
    if (!m_impl->hasIoThread) {
        task();
        return;
    }
    {
        std::lock_guard<std::mutex> lock(m_impl->ioMutex);
        m_impl->ioQueue.push_back(std::move(task));
    }
    m_impl->ioCv.notify_one();
}

uint32_t JobSystem::GetTaskThreadCount() const noexcept {
    return m_impl ? m_impl->scheduler.GetNumTaskThreads() : 0u;
}

uint32_t JobSystem::GetCurrentThreadIndex() const noexcept {
    return m_impl ? m_impl->scheduler.GetThreadNum() : 0u;
}

bool JobSystem::HasIoThread() const noexcept {
    return m_impl && m_impl->hasIoThread;
}

} // namespace vpx::core
