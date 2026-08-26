#pragma once

//#include <type_traits>
#include <cstdint>
#include <cstddef>
#include <algorithm>
#include <memory>
#include <string_view>
#include <format>

namespace vpx::core {

static constexpr size_t k_MaxLogMessageSize = 504;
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
    uint64_t timestampNs; // Relative to engine start time
    uint32_t line;
    LogLevel level;
    LogCategory category;
    char fileName[k_MaxLogFileNameSize];
    char message[k_MaxLogMessageSize];
};

static_assert(sizeof(LogSlot) == 576, "LogSlot size is wrong!");
static_assert(sizeof(LogSlot) % 64 == 0, "LogSlot must be cache-line aligned");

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

void PushLogRaw(LogLevel level, LogCategory category, const char* file, uint32_t line, std::string_view formattedMsg);
} // End of namespace vpx::core

// 1. Overload for simple strings without format arguments (Fast path, no std::format_to_n)
//inline void LogHelper(::vpx::core::LogLevel level, ::vpx::core::LogCategory category,
//                const char* file, uint32_t line,
//                std::string_view message) {
//    ::vpx::core::PushLogRaw(level, category, file, line, message);
//}

// Helper wrapper for macro expansion
template <typename... Args>
inline void LogHelper(::vpx::core::LogLevel level, ::vpx::core::LogCategory category,
                const char* file, uint32_t line,
                std::format_string<Args...> fmt, Args&&... args) { //or std::format_string<std::remove_cvref_t<Args>...> fmt, Args&&... args) {
    char buffer[::vpx::core::k_MaxLogMessageSize];
    auto result = std::format_to_n(buffer, sizeof(buffer) - 1, fmt, std::forward<Args>(args)...);

    // Prevents result.size exeed buffer size(504 bytes)
    size_t lengthWritten = std::min(static_cast<size_t>(result.size), sizeof(buffer) - 1);
    buffer[lengthWritten] = '\0';
    ::vpx::core::PushLogRaw(level, category, file, line, std::string_view(buffer, lengthWritten));
}

// Logging Macros with do {...} while(0) for safety against if else break & Debug/Release Guard

#ifdef NDEBUG
    // In Release mode, TRACE and DEBUG compile out to nothing
    #define VPX_LOG_TRACE(category, fmtStr, ...) do { (void)sizeof(fmtStr); } while (0)
    #define VPX_LOG_DEBUG(category, fmtStr, ...) do { (void)sizeof(fmtStr); } while (0)
#else
    // In Debug mode, TRACE and DEBUG perform active logging
    #define VPX_LOG_TRACE(category, fmtStr, ...) \
        do { \
            ::LogHelper(::vpx::core::LogLevel::Trace, ::vpx::core::LogCategory::category, \
                        __FILE__, __LINE__, fmtStr __VA_OPT__(,) __VA_ARGS__); \
        } while (0)
    #define VPX_LOG_DEBUG(category, fmtStr, ...) \
        do { \
            ::LogHelper(::vpx::core::LogLevel::Debug, ::vpx::core::LogCategory::category, \
                        __FILE__, __LINE__, fmtStr __VA_OPT__(,) __VA_ARGS__); \
        } while (0)
#endif

// INFO, WARN, ERROR, FATAL are always active in both Debug & Release
#define VPX_LOG_INFO(category, fmtStr, ...) \
    do { \
        ::LogHelper(::vpx::core::LogLevel::Info, ::vpx::core::LogCategory::category, \
                    __FILE__, __LINE__, fmtStr __VA_OPT__(,) __VA_ARGS__); \
    } while (0)

#define VPX_LOG_WARN(category, fmtStr, ...) \
    do { \
        ::LogHelper(::vpx::core::LogLevel::Warn, ::vpx::core::LogCategory::category, \
                    __FILE__, __LINE__, fmtStr __VA_OPT__(,) __VA_ARGS__); \
    } while (0)

#define VPX_LOG_ERROR(category, fmtStr, ...) \
    do { \
        ::LogHelper(::vpx::core::LogLevel::Error, ::vpx::core::LogCategory::category, \
                    __FILE__, __LINE__, fmtStr __VA_OPT__(,) __VA_ARGS__); \
    } while (0)

#define VPX_LOG_FATAL(category, fmtStr, ...) \
    do { \
        ::LogHelper(::vpx::core::LogLevel::Fatal, ::vpx::core::LogCategory::category, \
                    __FILE__, __LINE__, fmtStr __VA_OPT__(,) __VA_ARGS__); \
    } while (0)
