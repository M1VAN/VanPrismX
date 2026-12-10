#pragma once

#include <vulkan/vulkan_core.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vpx::core {
class JobSystem;
} // namespace vpx::core

namespace vpx::assets {

enum class TextureLoadError : uint8_t {
    InvalidInput,
    DecodeFailed,
    TranscodeFailed
};

[[nodiscard]] std::string_view TextureLoadErrorToString(TextureLoadError error) noexcept;

enum class TextureSemantic : uint8_t {
    ColorSrgb,  // Albedo / Emissive
    LinearData, // ORM / Roughness / Metallic / Occlusion
    NormalMap   // Tangent-space normal map (BC5 RG or RGBA8_UNORM)
};

struct DecodedMip {
    uint32_t width = 0;
    uint32_t height = 0;
    size_t byteOffset = 0;
    size_t byteSize = 0;
};

struct DecodedTexture {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mipLevels = 1;
    VkFormat format = VK_FORMAT_R8G8B8A8_SRGB;
    bool needsGpuMipgen = false;
    bool isMissingFallback = false;
    std::vector<uint8_t> pixelBytes;
    std::vector<DecodedMip> mips;
};

struct TextureSourceDesc {
    std::string debugName;
    std::filesystem::path filePath;
    std::span<const uint8_t> encodedBytes;
    TextureSemantic semantic = TextureSemantic::ColorSrgb;
};

class TextureLoader final {
public:
    [[nodiscard]] static std::expected<DecodedTexture, TextureLoadError>
    LoadFromSource(const TextureSourceDesc& source, bool allowBlockCompression) noexcept;

    [[nodiscard]] static std::vector<std::expected<DecodedTexture, TextureLoadError>>
    LoadBatchParallel(
        std::span<const TextureSourceDesc> sources,
        bool allowBlockCompression,
        core::JobSystem* jobSystem = nullptr
    ) noexcept;
};

} // namespace vpx::assets
