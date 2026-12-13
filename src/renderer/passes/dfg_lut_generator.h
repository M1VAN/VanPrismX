#pragma once

#include "rhi/pipeline/bindless_heap.h"
#include "rhi/resources/image.h"
#include "rhi/vulkan/context.h"

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <string_view>

namespace vpx::renderer {

enum class DfgLutError : uint8_t {
    ImageCreationFailed,
    PipelineCreationFailed,
    DispatchFailed,
    BindlessRegistrationFailed
};

[[nodiscard]] std::string_view DfgLutErrorToString(DfgLutError error) noexcept;

struct DfgLutAsset {
    std::unique_ptr<rhi::Image> image;
    rhi::TextureHandle handle{};
};

// One-shot startup generator for the 128x128 R16G16_SFLOAT GGX Split-Sum BRDF DFG LUT
[[nodiscard]] std::expected<DfgLutAsset, DfgLutError> GenerateDfgLut(
    const rhi::Context& context,
    rhi::BindlessHeap& bindlessHeap,
    const std::filesystem::path& shaderPath,
    uint32_t resolution = 128u
) noexcept;

} // namespace vpx::renderer
