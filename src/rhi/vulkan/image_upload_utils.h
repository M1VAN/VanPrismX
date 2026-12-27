#pragma once

#include <volk.h>

#include <cstdint>

namespace vpx::rhi {

struct FormatBlockInfo {
    uint32_t blockWidth = 1;
    uint32_t blockHeight = 1;
    uint32_t blockBytes = 4;
};

[[nodiscard]] FormatBlockInfo GetFormatBlockInfo(VkFormat format) noexcept;

// Generates mip levels 1..mipLevels-1 via linear vkCmdBlitImage2 starting from mip 0 in
// TRANSFER_DST_OPTIMAL, leaving all mip levels 0..mipLevels-1 in SHADER_READ_ONLY_OPTIMAL.
void GenerateImageMipsBlit(
    VkCommandBuffer cmd,
    VkImage image,
    uint32_t width,
    uint32_t height,
    uint32_t mipLevels
) noexcept;

} // namespace vpx::rhi
