#include "logging.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>

namespace vpx::core {

namespace {

// Monotonic Engine Launch Time
static std::chrono::steady_clock::time_point g_engineStartTime;

// Ring Buffer Data (Lock-free Push)
alignas(64) static LogSlot g_ringBuffer[k_LogRingBufferCapacity];
alignas(64) static std::atomic<uint64_t> g_writeIndex{0};
alignas(64) static std::atomic<uint64_t> g_readIndex{0};
alignas(64) static std::atomic<uint64_t> g_slotCommitted[k_LogRingBufferCapacity]{};

// Sinks & Synchronization
static std::vector<std::unique_ptr<ILogSink>> g_sinks;
static std::mutex g_sinkMutex;
static std::mutex g_flushMutex;

// Worker Thread Synchronization
static std::thread g_workerThread;
static std::condition_variable g_workerCv;
static std::mutex g_workerMutex;
static std::atomic<bool> g_isRunning{false};

// HELPERS

std::string_view ExtractShortFileName(const char* path) {
    if (!path) return "";
    const char* lastSlash = path;
    for (const char* p = path; *p != '\0'; ++p) {
        if (*p == '/' || *p == '\\') {
            lastSlash = p + 1;
        }
    }
    return std::string_view(lastSlash);
}

std::string_view LevelToString(LogLevel level) {
    switch (level) {
        case LogLevel::Trace: return "TRACE";
        case LogLevel::Debug: return "DEBUG";
        case LogLevel::Info: return "INFO";
        case LogLevel::Warn: return "WARN";
        case LogLevel::Error: return "ERROR";
        case LogLevel::Fatal: return "FATAL";
    }
    return "UNKNOWN";
}

std::string_view CategoryToString(LogCategory category) {
    switch (category) {
        case LogCategory::Core: return "Core";
        case LogCategory::RHI: return "RHI";
        case LogCategory::Render: return "Render";
        case LogCategory::Asset: return "Asset";
        case LogCategory::Shader: return "Shader";
        case LogCategory::App: return "App";
        case LogCategory::UI: return "UI";
    }
    return "Unknown";
}

// BUILT-IN SINKS

class ConsoleSink final : public ILogSink {
public:
    void OnLog(const LogEvent& event) override {
        const char* color = GetAnsiColor(event.level);
        double seconds = static_cast<double>(event.timestampNs) / 1e9;

        std::cout << std::format("{}[{:08.3f}s] [{}] [{}] {} ({}:{})\033[0m\n",
                                color,
                                seconds,
                                LevelToString(event.level),
                                CategoryToString(event.category),
                                event.message,
                                event.shortFileName,
                                event.line);
    }

    void Flush() override {
        std::cout.flush();
    }

private:
    static const char* GetAnsiColor(LogLevel level) {
        switch (level) {
            case LogLevel::Trace: return "\033[90m"; // Gray
            case LogLevel::Debug: return "\033[36m"; // Cyan
            case LogLevel::Info: return "\033[32m"; // Green
            case LogLevel::Warn: return "\033[33m"; // Yellow
            case LogLevel::Error: return "\033[31m"; // Red
            case LogLevel::Fatal: return "\033[35m"; // Magenta
        }
        return "\033[0m";
    }
};

class FileSink final : public ILogSink {
public:
    explicit FileSink(std::string_view logFilePath) {
        m_file.open(logFilePath.data(), std::ios::out | std::ios::trunc);
        if (m_file.is_open()) {
            m_file << "=== VanPrismX Engine Log Started===\n";
            m_file.flush();
        }
    }

    ~FileSink() override {
        if (m_file.is_open()) {
            m_file.close();
        }
    }

    void OnLog(const LogEvent& event) override {
        if (!m_file.is_open()) return;

        double seconds = static_cast<double>(event.timestampNs) / 1e9;

        m_file << std::format("[{:08.3f}s] [{}] [{}] {} ({}:{})\n",
            seconds,
            LevelToString(event.level),
            CategoryToString(event.category),
            event.message,
            event.shortFileName,
            event.line);
    }

    void Flush() override {
        if (m_file.is_open()) {
            m_file.flush();
        }
    }

private:
    std::ofstream m_file;
};

// Worker Thread Loop Function
void WorkerThreadLoop() {
    while (g_isRunning.load(std::memory_order_relaxed)) {
        std::unique_lock<std::mutex> lock(g_workerMutex);
        g_workerCv.wait_for(lock, std::chrono::milliseconds(10), [] {
            return g_readIndex.load(std::memory_order_relaxed) != g_writeIndex.load(std::memory_order_relaxed) || !g_isRunning.load(std::memory_order_relaxed);
        });

        FlushLogging();
    }
    // Final drain on exit
    FlushLogging();
}
} // anonymous namespace

// PUBLIC LOGGING API IMPLEMENTATION
void InitLogging(std::string_view logFilePath) {
    g_engineStartTime = std::chrono::steady_clock::now();
    g_writeIndex.store(0, std::memory_order_relaxed);
    g_readIndex.store(0, std::memory_order_relaxed);
    for (auto& committed : g_slotCommitted) {
        committed.store(0, std::memory_order_relaxed);
    }

    {
        std::lock_guard<std::mutex> lock(g_sinkMutex);
        g_sinks.clear();
        g_sinks.push_back(std::make_unique<ConsoleSink>());
        g_sinks.push_back(std::make_unique<FileSink>(logFilePath));
    }

    g_isRunning.store(true, std::memory_order_release);
    g_workerThread = std::thread(WorkerThreadLoop);
}

void RegisterSink(std::unique_ptr<ILogSink> sink) {
    if (!sink) return;
    std::lock_guard<std::mutex> lock(g_sinkMutex);
    g_sinks.push_back(std::move(sink));
}

LogSlot& AcquireLogSlot(LogLevel level, LogCategory category, const char* file, uint32_t line, uint64_t& outWriteIdx) noexcept {
    auto now = std::chrono::steady_clock::now();
    uint64_t elapsedNs = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now - g_engineStartTime).count());
    outWriteIdx = g_writeIndex.fetch_add(1, std::memory_order_relaxed);
    uint64_t slotIdx = outWriteIdx % k_LogRingBufferCapacity;

    LogSlot& slot = g_ringBuffer[slotIdx];
    slot.timestampNs = elapsedNs;
    slot.line = line;
    slot.level = level;
    slot.category = category;

    // Copy raw file path string
    if (file) {
        size_t len = std::min(std::strlen(file), sizeof(slot.fileName) - 1);
        std::memcpy(slot.fileName, file, len);
        slot.fileName[len] = '\0';
    } else {
        slot.fileName[0] = '\0';
    }

    return slot;
}

void CommitLogSlot(uint64_t writeIdx, LogLevel level) noexcept {
    g_slotCommitted[writeIdx % k_LogRingBufferCapacity].store(writeIdx + 1, std::memory_order_release);

    // Synchronous Auto-Flush for WARN, ERROR, FATAL
    if (level >= LogLevel::Warn) {
        FlushLogging();
    } else {
        g_workerCv.notify_one();
    }
}


void FlushLogging() {
    std::lock_guard<std::mutex> flushLock(g_flushMutex);

    uint64_t readIdx = g_readIndex.load(std::memory_order_relaxed);
    uint64_t writeIdx = g_writeIndex.load(std::memory_order_relaxed);

    if (readIdx == writeIdx) return;

    // Overflow protection
    // If writeIdx got more than 1024 slots ahead of readIdx, jump readIdx to oldest valid slot
    if (writeIdx - readIdx > k_LogRingBufferCapacity) {
        readIdx = writeIdx - k_LogRingBufferCapacity;
    }

    std::lock_guard<std::mutex> sinkLock(g_sinkMutex);

    while (readIdx < writeIdx) {
        uint64_t slotIdx = readIdx % k_LogRingBufferCapacity;
        if (g_slotCommitted[slotIdx].load(std::memory_order_acquire) != readIdx + 1) {
            break; // Producer is still formatting this slot in-place
        }

        const LogSlot& slot = g_ringBuffer[slotIdx];

        LogEvent event{
            .message = std::string_view(slot.message),
            .shortFileName = ExtractShortFileName(slot.fileName),
            .timestampNs = slot.timestampNs,
            .line = slot.line,
            .level = slot.level,
            .category = slot.category
        };

        for (auto& sink : g_sinks) {
            sink->OnLog(event);
        }

        readIdx++;
    }

    for (auto& sink : g_sinks) {
        sink->Flush();
    }

    g_readIndex.store(readIdx, std::memory_order_release);
}

void ShutdownLogging() {
    if (!g_isRunning.load(std::memory_order_acquire)) return;

    g_isRunning.store(false, std::memory_order_release);
    g_workerCv.notify_all();

    if (g_workerThread.joinable()) {
        g_workerThread.join();
    }

    FlushLogging();

    std::lock_guard<std::mutex> lock(g_sinkMutex);
    g_sinks.clear();
}

} // End of namespace vpx::core
