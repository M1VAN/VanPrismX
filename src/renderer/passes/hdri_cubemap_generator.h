#pragma once

#include "assets/textures/hdri_loader.h"
#include "rhi/pipeline/bindless_heap.h"
#include "rhi/resources/buffer.h"
#include "rhi/resources/image.h"
#include "rhi/vulkan/context.h"

#include <expected>
#include <filesystem>
#include <memory>
#include <string_view>
#include <utility>

namespace vpx::renderer {

enum class HdriGenError : uint8_t {
    InvalidInput,
    ImageCreationFailed,
    StorageViewCreationFailed,
    BufferAllocationFailed,
    PipelineCreationFailed,
    DispatchFailed,
    BindlessRegistrationFailed
};

[[nodiscard]] std::string_view HdriGenErrorToString(HdriGenError error) noexcept;

struct HdriEnvironmentAsset {
    std::unique_ptr<rhi::Image> cubemap;
    rhi::TextureHandle cubemapHandle{};
    std::unique_ptr<rhi::Buffer> satRectsBuffer;   // 64 KiB DeviceLocal BDA (float4[4096])
    std::unique_ptr<rhi::Buffer> splitTreeBuffer;  // 32 KiB DeviceLocal BDA (HdriSplitNode[4096])

    HdriEnvironmentAsset() = default;
    ~HdriEnvironmentAsset() = default;
    HdriEnvironmentAsset(const HdriEnvironmentAsset&) = delete;
    HdriEnvironmentAsset& operator=(const HdriEnvironmentAsset&) = delete;

    HdriEnvironmentAsset(HdriEnvironmentAsset&& other) noexcept
        : cubemap(std::move(other.cubemap))
        , cubemapHandle(std::exchange(other.cubemapHandle, {}))
        , satRectsBuffer(std::move(other.satRectsBuffer))
        , splitTreeBuffer(std::move(other.splitTreeBuffer)) {}

    HdriEnvironmentAsset& operator=(HdriEnvironmentAsset&& other) noexcept {
        if (this != &other) {
            cubemap = std::move(other.cubemap);
            cubemapHandle = std::exchange(other.cubemapHandle, {});
            satRectsBuffer = std::move(other.satRectsBuffer);
            splitTreeBuffer = std::move(other.splitTreeBuffer);
        }
        return *this;
    }

    // Encoded as (cubemapIndex + 1) so 0u cleanly denotes "no HDRI loaded / procedural sky fallback".
    [[nodiscard]] uint32_t GetEncodedCubemapIndex() const noexcept {
        return cubemapHandle.IsValid() ? (cubemapHandle.GetIndex() + 1u) : 0u;
    }
};

// Converts an equirectangular HdriData into a bindless TextureCube (using a temporary 2D_ARRAY storage view)
// and uploads the 64 KiB Non-Uniform Z++ SAT + 32 KiB split tree to DeviceLocal BDA buffers.
[[nodiscard]] std::expected<HdriEnvironmentAsset, HdriGenError> GenerateHdriEnvironment(
    const rhi::Context& context,
    rhi::BindlessHeap& bindlessHeap,
    const assets::HdriData& hdriData,
    const std::filesystem::path& shaderPath,
    uint32_t faceResolution = 512u
) noexcept;

} // namespace vpx::renderer
