#include "rhi/resources/buffer.h"

#include "core/assert.h"
#include "core/logging.h"
#include "core/profiler.h"
#include "rhi/vulkan/debug_utils.h"
#include "rhi/vulkan/vk_check.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <string>

namespace vpx::rhi {

std::string_view BufferErrorToString(BufferError error) noexcept {
    switch (error) {
        case BufferError::InvalidContext:           return "Invalid Context Provided";
        case BufferError::InvalidSize:              return "Buffer Size Must Be Greater Than 0";
        case BufferError::AllocationFailed:         return "VMA Buffer Allocation Failed";
        case BufferError::DeviceAddressQueryFailed: return "Buffer Device Address Query Failed";
        case BufferError::MapFailed:                return "Buffer Memory Mapping Failed";
    }
    return "Unknown Buffer Error";
}

Buffer::Buffer(PrivateToken) noexcept {}

Buffer::Buffer(Buffer&& other) noexcept
    : m_context(other.m_context)
    , m_buffer(other.m_buffer)
    , m_allocation(other.m_allocation)
    , m_allocationInfo(other.m_allocationInfo)
    , m_deviceAddress(other.m_deviceAddress)
    , m_mappedData(other.m_mappedData)
    , m_size(other.m_size)
    , m_usage(other.m_usage) {

    other.m_context = nullptr;
    other.m_buffer = VK_NULL_HANDLE;
    other.m_allocation = VK_NULL_HANDLE;
    other.m_allocationInfo = {};
    other.m_deviceAddress = 0;
    other.m_mappedData = nullptr;
    other.m_size = 0;
    other.m_usage = 0;
}

Buffer& Buffer::operator=(Buffer&& other) noexcept {
    if (this != &other) {
        Destroy();

        m_context = other.m_context;
        m_buffer = other.m_buffer;
        m_allocation = other.m_allocation;
        m_allocationInfo = other.m_allocationInfo;
        m_deviceAddress = other.m_deviceAddress;
        m_mappedData = other.m_mappedData;
        m_size = other.m_size;
        m_usage = other.m_usage;

        other.m_context = nullptr;
        other.m_buffer = VK_NULL_HANDLE;
        other.m_allocation = VK_NULL_HANDLE;
        other.m_allocationInfo = {};
        other.m_deviceAddress = 0;
        other.m_mappedData = nullptr;
        other.m_size = 0;
        other.m_usage = 0;
    }
    return *this;
}

void Buffer::Destroy() noexcept {
    if (m_buffer != VK_NULL_HANDLE && m_allocation != VK_NULL_HANDLE && m_context != nullptr) {
        vmaDestroyBuffer(m_context->GetAllocator(), m_buffer, m_allocation);
        m_buffer = VK_NULL_HANDLE;
        m_allocation = VK_NULL_HANDLE;
        m_allocationInfo = {};
        m_deviceAddress = 0;
        m_mappedData = nullptr;
        m_size = 0;
        m_usage = 0;
    }
    m_context = nullptr;
}

std::expected<std::unique_ptr<Buffer>, BufferError>
Buffer::Create(const BufferCreateInfo& info) noexcept {
    VPX_PROFILE_ZONE_COLOR("Buffer::Create", ::vpx::profile_color::k_Pipeline);

    if (!info.context) {
        VPX_LOG_ERROR(RHI, "Buffer::Create failed: Null context provided");
        return std::unexpected(BufferError::InvalidContext);
    }
    if (info.size == 0) {
        VPX_LOG_ERROR(RHI, "Buffer::Create failed: Buffer size cannot be 0");
        return std::unexpected(BufferError::InvalidSize);
    }

    auto buffer = std::make_unique<Buffer>(PrivateToken{});
    auto result = buffer->InitInternal(info);
    if (!result.has_value()) {
        return std::unexpected(result.error());
    }

    return buffer;
}

std::expected<void, BufferError> Buffer::InitInternal(const BufferCreateInfo& info) noexcept {
    m_context = info.context;
    m_size = info.size;
    m_usage = info.usage;

    // 1. Foolproof Transfer Flags
    if (info.memoryType == BufferMemoryType::DeviceLocal) {
        m_usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT; // Receives data copied from staging buffers
    } else if (info.memoryType == BufferMemoryType::Upload) {
        m_usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT; // Sends data to GPU device-local buffers
    }

    // 2. Configure VkBufferCreateInfo
    VkBufferCreateInfo bufferInfo{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = m_size,
        .usage = m_usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE
    };

    // 3. Configure VmaAllocationCreateInfo based on memoryType
    VmaAllocationCreateInfo allocInfo{
        .flags = (info.memoryType == BufferMemoryType::Upload)
            ? static_cast<VmaAllocationCreateFlags>(VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT)
            : (info.memoryType == BufferMemoryType::Readback)
                ? static_cast<VmaAllocationCreateFlags>(VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT)
                : 0u,
        .usage = (info.memoryType == BufferMemoryType::DeviceLocal)
            ? VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE
            : VMA_MEMORY_USAGE_AUTO
    };

    // 4. Allocate Buffer via VMA
    VPX_ASSERT(info.minAlignment == 0u || std::has_single_bit(info.minAlignment),
               "Buffer '{}' minAlignment ({}) must be 0 or a power of 2", info.debugName, info.minAlignment);
    const char* allocFuncName = (info.minAlignment > 0u) ? "vmaCreateBufferWithAlignment" : "vmaCreateBuffer";
    VkResult res = (info.minAlignment > 0u)
        ? vmaCreateBufferWithAlignment(
              m_context->GetAllocator(),
              &bufferInfo,
              &allocInfo,
              info.minAlignment,
              &m_buffer,
              &m_allocation,
              &m_allocationInfo
          )
        : vmaCreateBuffer(
              m_context->GetAllocator(),
              &bufferInfo,
              &allocInfo,
              &m_buffer,
              &m_allocation,
              &m_allocationInfo
          );
    VPX_VK_CHECK(res, allocFuncName);
    if (res != VK_SUCCESS) {
        VPX_LOG_ERROR(RHI, "{} failed for '{}' (Size: {} bytes)", allocFuncName, info.debugName, m_size);
        return std::unexpected(BufferError::AllocationFailed);
    }

    // Capture mapped pointer for persistently mapped host buffers
    m_mappedData = m_allocationInfo.pMappedData;

    // 5. Query 64-bit Buffer Device Address (BDA)
    if (m_usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) {
        VkBufferDeviceAddressInfo addressInfo{
            .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            .buffer = m_buffer
        };
        m_deviceAddress = vkGetBufferDeviceAddress(m_context->GetDevice(), &addressInfo);
        if (m_deviceAddress == 0) {
            VPX_LOG_ERROR(RHI, "Failed to query Buffer Address for '{}'", info.debugName);
            Destroy();
            return std::unexpected(BufferError::DeviceAddressQueryFailed);
        }
    }

    // 6. Debug Object Naming
    if (!info.debugName.empty()) {
        std::string nameStr(info.debugName); // Guarantee null-termination
        vmaSetAllocationName(m_context->GetAllocator(), m_allocation, nameStr.c_str());
        SetDebugObjectName(m_context->GetDevice(), VK_OBJECT_TYPE_BUFFER, m_buffer, info.debugName);
    }
    if (m_size < 1024) {
        VPX_LOG_INFO(RHI, "Create Buffer '{}' [Size: {} B, BDA: 0x{:016X}]", info.debugName, m_size, m_deviceAddress);
    } else {
        VPX_LOG_INFO(RHI, "Create Buffer '{}' [Size: {} KB, BDA: 0x{:016X}]", info.debugName, m_size / 1024, m_deviceAddress);
    }
    return {};
}

void Buffer::Upload(std::span<const std::byte> data, size_t offset) noexcept {
    if (data.empty() || !m_mappedData) {
        VPX_LOG_WARN(RHI, "Buffer::Upload called on unmapped or invalid buffer");
        return;
    }
    if (offset >= m_size) { // Prevents unsigned underflow
        VPX_LOG_ERROR(RHI, "Buffer::Upload: Offset ({}) exceeds buffer size ({})", offset, m_size);
        return;
    }

    const size_t copySize = std::min(data.size(), m_size - offset);
    std::memcpy(static_cast<std::byte*>(m_mappedData) + offset, data.data(), copySize);

    // Flush allocation to make CPU writes visible to the GPU (if memory type is not host-coherent)
    VPX_VK_CHECK(vmaFlushAllocation(m_context->GetAllocator(), m_allocation, offset, copySize), "vmaFlushAllocation");
}

void Buffer::Invalidate(size_t size, size_t offset) const noexcept {
    if (!m_mappedData || size == 0 || m_context == nullptr) {
        return;
    }
    if (offset >= m_size) {
        VPX_LOG_ERROR(RHI, "Buffer::Invalidate: Offset ({}) exceeds buffer size ({})", offset, m_size);
        return;
    }

    size_t invSize = std::min(size, m_size - offset);
    // No-op HOST_COHERENT heaps; guarantees CPU cache coherency on non-coherent HOST_CACHED heaps
    VPX_VK_CHECK(vmaInvalidateAllocation(m_context->GetAllocator(), m_allocation, offset, invSize), "vmaInvalidateAllocation");
}

} // End of namespace vpx::rhi
