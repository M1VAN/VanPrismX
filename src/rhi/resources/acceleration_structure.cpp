#include "rhi/resources/acceleration_structure.h"

#include "core/logging.h"
#include "core/profiler.h"
#include "rhi/vulkan/debug_utils.h"
#include "rhi/vulkan/vk_check.h"

#include <string>

namespace vpx::rhi {

std::string_view AccelerationStructureErrorToString(AccelerationStructureError error) noexcept {
    switch (error) {
        case AccelerationStructureError::InvalidContext:           return "Invalid Context Provided";
        case AccelerationStructureError::UnsupportedHardware:      return "Hardware Does Not Support Ray Query / AS";
        case AccelerationStructureError::InvalidSize:              return "Acceleration Structure Size Must Be > 0";
        case AccelerationStructureError::BufferAllocationFailed:   return "AS Backing Buffer Allocation Failed";
        case AccelerationStructureError::CreationFailed:           return "vkCreateAccelerationStructureKHR Failed";
        case AccelerationStructureError::DeviceAddressQueryFailed: return "AS Device Address Query Failed";
    }
    return "Unknown Acceleration Structure Error";
}

AccelerationStructure::AccelerationStructure(PrivateToken) noexcept {}

AccelerationStructure::AccelerationStructure(AccelerationStructure&& other) noexcept
    : m_context(other.m_context)
    , m_buffer(std::move(other.m_buffer))
    , m_handle(other.m_handle)
    , m_deviceAddress(other.m_deviceAddress)
    , m_size(other.m_size) {
    other.m_context = nullptr;
    other.m_handle = VK_NULL_HANDLE;
    other.m_deviceAddress = 0;
    other.m_size = 0;
}

AccelerationStructure& AccelerationStructure::operator=(AccelerationStructure&& other) noexcept {
    if (this != &other) {
        Destroy();

        m_context = other.m_context;
        m_buffer = std::move(other.m_buffer);
        m_handle = other.m_handle;
        m_deviceAddress = other.m_deviceAddress;
        m_size = other.m_size;

        other.m_context = nullptr;
        other.m_handle = VK_NULL_HANDLE;
        other.m_deviceAddress = 0;
        other.m_size = 0;
    }
    return *this;
}

void AccelerationStructure::Destroy() noexcept {
    // WHY: Destroy VkAccelerationStructureKHR BEFORE freeing its backing VkBuffer.
    if (m_handle != VK_NULL_HANDLE && m_context != nullptr && m_context->GetDevice() != VK_NULL_HANDLE) {
        vkDestroyAccelerationStructureKHR(m_context->GetDevice(), m_handle, nullptr);
        m_handle = VK_NULL_HANDLE;
    }
    m_buffer.reset();
    m_deviceAddress = 0;
    m_size = 0;
    m_context = nullptr;
}

std::expected<std::unique_ptr<AccelerationStructure>, AccelerationStructureError>
AccelerationStructure::Create(const AccelerationStructureCreateInfo& info) noexcept {
    VPX_PROFILE_ZONE_COLOR("AccelerationStructure::Create", ::vpx::profile_color::k_Pipeline);

    if (info.context == nullptr || info.context->GetDevice() == VK_NULL_HANDLE) {
        return std::unexpected(AccelerationStructureError::InvalidContext);
    }
    if (!info.context->GetGpuInfo().rayTracing.rayQuerySupported) {
        return std::unexpected(AccelerationStructureError::UnsupportedHardware);
    }
    if (info.size == 0) {
        return std::unexpected(AccelerationStructureError::InvalidSize);
    }

    auto as = std::make_unique<AccelerationStructure>(PrivateToken{});
    auto res = as->InitInternal(info);
    if (!res.has_value()) {
        return std::unexpected(res.error());
    }
    return as;
}

std::expected<void, AccelerationStructureError>
AccelerationStructure::InitInternal(const AccelerationStructureCreateInfo& info) noexcept {
    m_context = info.context;
    m_size = info.size;

#ifndef NDEBUG
    const std::string storageName = std::string(info.debugName) + "_Storage";
    const std::string_view storageNameView = storageName;
#else
    const std::string_view storageNameView{};
#endif

    // VUID-VkAccelerationStructureCreateInfoKHR-offset-03734 requires 256 B alignment for AS backing storage.
    auto bufferRes = Buffer::Create(BufferCreateInfo{
        .context = m_context,
        .size = static_cast<size_t>(info.size),
        .usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .memoryType = BufferMemoryType::DeviceLocal,
        .debugName = storageNameView,
        .minAlignment = 256u
    });
    if (!bufferRes.has_value()) {
        VPX_LOG_ERROR(RHI, "AccelerationStructure '{}' failed to allocate backing buffer ({})",
                      info.debugName, BufferErrorToString(bufferRes.error()));
        m_context = nullptr;
        m_size = 0;
        return std::unexpected(AccelerationStructureError::BufferAllocationFailed);
    }
    m_buffer = std::move(bufferRes.value());

    const VkAccelerationStructureCreateInfoKHR createInfo{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
        .pNext = nullptr,
        .createFlags = 0,
        .buffer = m_buffer->GetHandle(),
        .offset = 0u,
        .size = info.size,
        .type = info.type,
        .deviceAddress = 0
    };

    VkResult res = vkCreateAccelerationStructureKHR(m_context->GetDevice(), &createInfo, nullptr, &m_handle);
    VPX_VK_CHECK(res, "vkCreateAccelerationStructureKHR");
    if (res != VK_SUCCESS) {
        Destroy();
        return std::unexpected(AccelerationStructureError::CreationFailed);
    }

    const VkAccelerationStructureDeviceAddressInfoKHR addrInfo{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
        .pNext = nullptr,
        .accelerationStructure = m_handle
    };
    m_deviceAddress = vkGetAccelerationStructureDeviceAddressKHR(m_context->GetDevice(), &addrInfo);
    if (m_deviceAddress == 0) {
        VPX_LOG_ERROR(RHI, "Failed to query device address for AccelerationStructure '{}'", info.debugName);
        Destroy();
        return std::unexpected(AccelerationStructureError::DeviceAddressQueryFailed);
    }

#ifndef NDEBUG
    SetDebugObjectName(m_context->GetDevice(), VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR, m_handle, info.debugName);
#endif
    return {};
}

} // namespace vpx::rhi
