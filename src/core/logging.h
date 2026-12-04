#pragma once

#include <atomic>
#include <cstdint>
#include <cstddef>
#include <algorithm>
#include <memory>
#include <string_view>
#include <format>

namespace vpx::core {

static constexpr size_t k_MaxLogMessageSize = 496;
static constexpr size_t k_MaxLogFileNameSize = 58;
static constexpr size_t k_LogRingBufferCapacity = 1024;

enum class LogLevel : uint8_t {
    Trace, // Detailed diagnostic info (per-frame barriers, input events etc)
    Debug, // Develop details (GPU buffer sizes, descriptor indices)
    Info,  // Engine milestones (creation of device, window opened)
    Warn,  // Recoverable issue (fallback texture used, missing optional extension)
    Error, // Operation failed (failed asset load, pass skipped)
    Fatal  // Unrecoverable failure -> triggers assertion / panic
};

enum class LogCategory : uint8_t {
    Core,   // Windowing, OS Events, Memory, Platform
    RHI,    // Vulkan API, GPU device, VMA, queues, sync
    Render, // Passes, scene graph, culling, indirect draws
    Asset,  // glTF loader, texture streaming (KTX2)
    Shader, // Slang compilation, SPIR-V reflect
    App,    // Application loop, lifecycle
    UI      // ImGui layer, HUD overlays, diagnostics
};

struct alignas(64) LogSlot {
    std::atomic<uint64_t> committed{0};       // Offset 0  (8 B)
    uint64_t timestampNs{0};                  // Offset 8  (8 B)
    uint32_t line{0};                         // Offset 16 (4 B)
    LogLevel level{LogLevel::Info};           // Offset 20 (1 B)
    LogCategory category{LogCategory::Core};  // Offset 21 (1 B)
    char fileName[k_MaxLogFileNameSize]{};    // Offset 22 (58 B)
    char message[k_MaxLogMessageSize]{};      // Offset 80 (496 B)
};

static_assert(sizeof(LogSlot) == 576, "LogSlot size must remain 576 bytes (9 cache lines)");
static_assert(sizeof(LogSlot) % 64 == 0, "LogSlot must be cache-line aligned");
static_assert(offsetof(LogSlot, committed) == 0, "LogSlot::committed must be at offset 0");
static_assert(offsetof(LogSlot, message) == 80, "LogSlot::message must start at offset 80");

struct LogEvent {
    std::string_view message;
    std::string_view shortFileName;
    uint64_t timestampNs;
    uint32_t line;
    LogLevel level;
    LogCategory category;
};

class ILogSink {
public:
    virtual ~ILogSink() = default;
    virtual void OnLog(const LogEvent& event) = 0;
    virtual void Flush() = 0;
};

// Free-function Logging API
void InitLogging(std::string_view logFilePath = "vanprismx.log");
void FlushLogging();
void ShutdownLogging();
void RegisterSink(std::unique_ptr<ILogSink> sink);

[[nodiscard]] LogSlot& AcquireLogSlot(LogLevel level, LogCategory category, const char* file, uint32_t line, uint64_t& outWriteIdx) noexcept;
void CommitLogSlot(uint64_t writeIdx, LogLevel level) noexcept;

// Helper wrapper for macro expansion
template <typename... Args>
inline void LogHelper(LogLevel level, LogCategory category,
                const char* file, uint32_t line,
                std::format_string<Args...> fmt, Args&&... args) {
    uint64_t writeIdx = 0;
    LogSlot& slot = AcquireLogSlot(level, category, file, line, writeIdx);
    auto result = std::format_to_n(slot.message, k_MaxLogMessageSize - 1, fmt, std::forward<Args>(args)...);

    // Prevents result.size exceeding buffer size (k_MaxLogMessageSize bytes)
    size_t lengthWritten = std::min(static_cast<size_t>(result.size), k_MaxLogMessageSize - 1);
    slot.message[lengthWritten] = '\0';
    CommitLogSlot(writeIdx, level);
}

} // End of namespace vpx::core

// Logging Macros with do {...} while(0) for safety against if else break & Debug/Release Guard

#ifdef NDEBUG
    // In Release mode, TRACE and DEBUG compile out to nothing
    #define VPX_LOG_TRACE(category, fmtStr, ...) do { (void)sizeof(fmtStr); } while (0)
    #define VPX_LOG_DEBUG(category, fmtStr, ...) do { (void)sizeof(fmtStr); } while (0)
#else
    // In Debug mode, TRACE and DEBUG perform active logging
    #define VPX_LOG_TRACE(category, fmtStr, ...) \
        do { \
            ::vpx::core::LogHelper(::vpx::core::LogLevel::Trace, ::vpx::core::LogCategory::category, \
                        __FILE__, __LINE__, fmtStr __VA_OPT__(,) __VA_ARGS__); \
        } while (0)
    #define VPX_LOG_DEBUG(category, fmtStr, ...) \
        do { \
            ::vpx::core::LogHelper(::vpx::core::LogLevel::Debug, ::vpx::core::LogCategory::category, \
                        __FILE__, __LINE__, fmtStr __VA_OPT__(,) __VA_ARGS__); \
        } while (0)
#endif

// INFO, WARN, ERROR, FATAL are always active in both Debug & Release
#define VPX_LOG_INFO(category, fmtStr, ...) \
    do { \
        ::vpx::core::LogHelper(::vpx::core::LogLevel::Info, ::vpx::core::LogCategory::category, \
                    __FILE__, __LINE__, fmtStr __VA_OPT__(,) __VA_ARGS__); \
    } while (0)

#define VPX_LOG_WARN(category, fmtStr, ...) \
    do { \
        ::vpx::core::LogHelper(::vpx::core::LogLevel::Warn, ::vpx::core::LogCategory::category, \
                    __FILE__, __LINE__, fmtStr __VA_OPT__(,) __VA_ARGS__); \
    } while (0)

#define VPX_LOG_ERROR(category, fmtStr, ...) \
    do { \
        ::vpx::core::LogHelper(::vpx::core::LogLevel::Error, ::vpx::core::LogCategory::category, \
                    __FILE__, __LINE__, fmtStr __VA_OPT__(,) __VA_ARGS__); \
    } while (0)

#define VPX_LOG_FATAL(category, fmtStr, ...) \
    do { \
        ::vpx::core::LogHelper(::vpx::core::LogLevel::Fatal, ::vpx::core::LogCategory::category, \
                    __FILE__, __LINE__, fmtStr __VA_OPT__(,) __VA_ARGS__); \
    } while (0)
