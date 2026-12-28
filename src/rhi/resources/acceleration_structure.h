#pragma once

#include "rhi/resources/buffer.h"
#include "rhi/vulkan/context.h"

#include <volk.h>
#include <glm/mat4x4.hpp>

#include <cstdint>
#include <expected>
#include <memory>
#include <string_view>

namespace vpx::rhi {

enum class AccelerationStructureError : uint8_t {
    InvalidContext,
    UnsupportedHardware,
    InvalidSize,
    BufferAllocationFailed,
    CreationFailed,
    DeviceAddressQueryFailed
};

[[nodiscard]] std::string_view AccelerationStructureErrorToString(AccelerationStructureError error) noexcept;

struct AccelerationStructureCreateInfo {
    const Context* context = nullptr;
    VkDeviceSize size = 0;
    std::string_view debugName = "AccelerationStructure";
    VkAccelerationStructureTypeKHR type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
};

// Pure row-major 3x4 transpose of column-major GLM mat4 (matches VkTransformMatrixKHR layout).
[[nodiscard]] constexpr VkTransformMatrixKHR ToVkTransformMatrix(const glm::mat4& m) noexcept {
    VkTransformMatrixKHR out{};
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 4; ++col) {
            out.matrix[row][col] = m[col][row];
        }
    }
    return out;
}

class AccelerationStructure final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    explicit AccelerationStructure(PrivateToken) noexcept;
    ~AccelerationStructure() { Destroy(); }

    // Move-only RAII semantics
    AccelerationStructure(const AccelerationStructure&) = delete;
    AccelerationStructure& operator=(const AccelerationStructure&) = delete;

    AccelerationStructure(AccelerationStructure&& other) noexcept;
    AccelerationStructure& operator=(AccelerationStructure&& other) noexcept;

    [[nodiscard]] static std::expected<std::unique_ptr<AccelerationStructure>, AccelerationStructureError>
    Create(const AccelerationStructureCreateInfo& info) noexcept;

    void Destroy() noexcept;

    [[nodiscard]] VkAccelerationStructureKHR GetHandle() const noexcept { return m_handle; }
    [[nodiscard]] VkDeviceAddress GetDeviceAddress() const noexcept { return m_deviceAddress; }
    [[nodiscard]] VkDeviceSize GetSize() const noexcept { return m_size; }
    [[nodiscard]] VkBuffer GetBufferHandle() const noexcept {
        return m_buffer ? m_buffer->GetHandle() : VK_NULL_HANDLE;
    }

private:
    [[nodiscard]] std::expected<void, AccelerationStructureError>
    InitInternal(const AccelerationStructureCreateInfo& info) noexcept;

    const Context* m_context = nullptr;
    std::unique_ptr<Buffer> m_buffer;
    VkAccelerationStructureKHR m_handle = VK_NULL_HANDLE;
    VkDeviceAddress m_deviceAddress = 0;
    VkDeviceSize m_size = 0;
};

} // namespace vpx::rhi
