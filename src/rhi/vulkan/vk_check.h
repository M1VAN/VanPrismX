#pragma once

#include "core/logging.h"

#include <volk.h>

#define VPX_VK_CHECK(result, msg) \
    do { \
        VkResult vpxVkResultVal = (result); \
        if (vpxVkResultVal != VK_SUCCESS) { \
            VPX_LOG_ERROR(RHI, "Vulkan Call Failed [{}]: {} (Result code: {})", msg, #result, static_cast<int>(vpxVkResultVal)); \
        } \
    } while (0)
