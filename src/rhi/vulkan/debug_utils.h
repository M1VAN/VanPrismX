#pragma once

#include "rhi/vulkan/vk_check.h"

#include <volk.h>

#include <bit>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>

namespace vpx::rhi {

// Names any 64-bit Vulkan handle via VK_EXT_debug_utils in debug builds.
// No-op in release builds (NDEBUG) or when the debug utils extension is inactive.
template <typename HandleT>
inline void SetDebugObjectName(
    VkDevice device,
    VkObjectType objectType,
    HandleT handle,
    std::string_view name
) noexcept {
    static_assert(sizeof(HandleT) == sizeof(uint64_t), "Vulkan handles must be 64-bit");
#ifndef NDEBUG
    if (device == VK_NULL_HANDLE || handle == VK_NULL_HANDLE || name.empty() ||
        vkSetDebugUtilsObjectNameEXT == nullptr) {
        return;
    }

    char stackBuf[128];
    std::string heapBuf;
    const char* cName = nullptr;
    if (name.size() < sizeof(stackBuf)) {
        std::memcpy(stackBuf, name.data(), name.size());
        stackBuf[name.size()] = '\0';
        cName = stackBuf;
    } else {
        heapBuf.assign(name);
        cName = heapBuf.c_str();
    }

    const VkDebugUtilsObjectNameInfoEXT nameInfo{
        .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT,
        .pNext = nullptr,
        .objectType = objectType,
        .objectHandle = std::bit_cast<uint64_t>(handle),
        .pObjectName = cName
    };
    VPX_VK_CHECK(vkSetDebugUtilsObjectNameEXT(device, &nameInfo), "vkSetDebugUtilsObjectNameEXT");
#else
    (void)device;
    (void)objectType;
    (void)handle;
    (void)name;
#endif
}

} // namespace vpx::rhi
