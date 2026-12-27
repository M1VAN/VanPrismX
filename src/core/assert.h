#pragma once

#include "core/logging.h"

// Platform debug breakpoint
#if defined(_MSC_VER)
    #define VPX_DEBUG_BREAK() __debugbreak()
#else
    #define VPX_DEBUG_BREAK() __builtin_trap()
#endif

// Fatal Assertion Macro
#define VPX_ASSERT(condition, fmtStr, ...) \
    do { \
        if (!(condition)) { \
            VPX_LOG_FATAL(Core, "ASSERTION FAILED: [{}] " fmtStr, #condition __VA_OPT__(,) __VA_ARGS__); \
            ::vpx::core::FlushLogging(); \
            VPX_DEBUG_BREAK(); \
        } \
    } while (0)
