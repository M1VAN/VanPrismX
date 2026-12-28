#pragma once

#include "rhi/vulkan/context.h"

#include <volk.h>
#include <vk_mem_alloc.h>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <ranges>
#include <span>
#include <string_view>
#include <type_traits>

namespace vpx::rhi {

enum class BufferError : uint8_t {
    InvalidContext,
    InvalidSize,
    AllocationFailed,
    DeviceAddressQueryFailed,
    MapFailed
};

[[nodiscard]] std::string_view BufferErrorToString(BufferError error) noexcept;

enum class BufferMemoryType : uint8_t {
    DeviceLocal, // GPU VRAM only (high bandwidth, not CPU accessible)
    Upload,      // CPU-to-GPU (host-visible, persistently mapped, write-combined)
    Readback,    // GPU-to-CPU (host-visible, cached for CPU read)
};

struct BufferCreateInfo {
    const Context* context = nullptr;
    size_t size = 0;
    VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    BufferMemoryType memoryType = BufferMemoryType::DeviceLocal;
    std::string_view debugName = "VulkanBuffer";
    VkDeviceSize minAlignment = 0; // > 0 uses vmaCreateBufferWithAlignment (e.g. 128/256 B RT scratch/AS backing)
};

class Buffer final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    explicit Buffer(PrivateToken) noexcept;
    ~Buffer() { Destroy(); }

    // Move-only RAII semantics
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    Buffer(Buffer&& other) noexcept;
    Buffer& operator=(Buffer&& other) noexcept;

    // Factory Method
    [[nodiscard]] static std::expected<std::unique_ptr<Buffer>, BufferError>
    Create(const BufferCreateInfo& info) noexcept;

    void Destroy() noexcept;

    // CPU Upload / Readback Cache Sync (for Host-Visible Buffers)
    void Upload(std::span<const std::byte> data, size_t offset = 0) noexcept;
    void Invalidate(size_t size, size_t offset = 0) const noexcept;

    template <typename T>
        requires (!std::same_as<std::remove_cv_t<T>, std::byte> && std::is_trivially_copyable_v<T>)
    void Upload(std::span<const T> data, size_t offset = 0) noexcept {
        Upload(std::as_bytes(data), offset);
    }

    template <typename T>
        requires (!std::is_pointer_v<T> && std::is_trivially_copyable_v<T> && !std::ranges::borrowed_range<T>)
    void UploadValue(const T& value, size_t offset = 0) noexcept {
        Upload(std::as_bytes(std::span<const T, 1>{ &value, 1u }), offset);
    }

    // Getters
    [[nodiscard]] VkBuffer GetHandle() const noexcept { return m_buffer; }
    [[nodiscard]] VkDeviceAddress GetDeviceAddress() const noexcept { return m_deviceAddress; }
    [[nodiscard]] size_t GetSize() const noexcept { return m_size; }
    [[nodiscard]] void* GetMappedData() noexcept { return m_mappedData; }
    [[nodiscard]] const void* GetMappedData() const noexcept { return m_mappedData; }
    [[nodiscard]] bool IsHostVisible() const noexcept { return m_mappedData != nullptr; }

private:
    [[nodiscard]] std::expected<void, BufferError> InitInternal(const BufferCreateInfo& info) noexcept;

    const Context* m_context = nullptr;
    VkBuffer m_buffer = VK_NULL_HANDLE;
    VmaAllocation m_allocation = VK_NULL_HANDLE;
    VmaAllocationInfo m_allocationInfo{};
    VkDeviceAddress m_deviceAddress = 0;
    void* m_mappedData = nullptr;
    size_t m_size = 0;
    VkBufferUsageFlags m_usage = 0;
};

} // End of namespace vpx::rhi
