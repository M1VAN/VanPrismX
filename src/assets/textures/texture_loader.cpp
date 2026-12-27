#include "assets/textures/texture_loader.h"

#include "core/logging.h"
#include "core/profiler.h"
#include "core/threading/job_system.h"

#include <ktx.h>
#include <stb_image.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>

namespace vpx::assets {

namespace {

constexpr std::array<uint8_t, 12> k_Ktx2Magic = {
    0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A
};

bool IsKtx2Stream(std::span<const uint8_t> bytes) noexcept {
    if (bytes.size() < k_Ktx2Magic.size()) {
        return false;
    }
    return std::memcmp(bytes.data(), k_Ktx2Magic.data(), k_Ktx2Magic.size()) == 0;
}

struct KtxTextureDeleter {
    void operator()(ktxTexture2* tex) const noexcept {
        if (tex != nullptr) {
            ktxTexture_Destroy(ktxTexture(tex));
        }
    }
};
using UniqueKtxTexture2 = std::unique_ptr<ktxTexture2, KtxTextureDeleter>;

[[nodiscard]] std::expected<DecodedTexture, TextureLoadError> DecodeKtx2(
    std::span<const uint8_t> bytes,
    TextureSemantic semantic,
    bool allowBlockCompression,
    std::string_view debugName
) noexcept {
    ktxTexture2* rawTex = nullptr;
    KTX_error_code err = ktxTexture2_CreateFromMemory(
        bytes.data(),
        bytes.size(),
        KTX_TEXTURE_CREATE_LOAD_IMAGE_DATA_BIT,
        &rawTex
    );
    if (err != KTX_SUCCESS || rawTex == nullptr) {
        VPX_LOG_ERROR(Asset, "ktxTexture2_CreateFromMemory failed for '{}': {}",
                      debugName, ktxErrorString(err));
        return std::unexpected(TextureLoadError::DecodeFailed);
    }
    UniqueKtxTexture2 kTex(rawTex);

    if (ktxTexture2_NeedsTranscoding(kTex.get())) {
        ktx_transcode_fmt_e targetFmt = KTX_TTF_RGBA32;
        if (allowBlockCompression) {
            targetFmt = (semantic == TextureSemantic::NormalMap) ? KTX_TTF_BC5_RG : KTX_TTF_BC7_RGBA;
        }
        err = ktxTexture2_TranscodeBasis(kTex.get(), targetFmt, 0);
        if (err != KTX_SUCCESS) {
            VPX_LOG_ERROR(Asset, "ktxTexture2_TranscodeBasis failed for '{}': {}",
                          debugName, ktxErrorString(err));
            return std::unexpected(TextureLoadError::TranscodeFailed);
        }
    }

    DecodedTexture out;
    out.width = std::max(1u, kTex->baseWidth);
    out.height = std::max(1u, kTex->baseHeight);
    out.mipLevels = std::max(1u, kTex->numLevels);
    out.format = static_cast<VkFormat>(kTex->vkFormat);
    if (out.format == VK_FORMAT_UNDEFINED) {
        out.format = (semantic == TextureSemantic::ColorSrgb)
            ? VK_FORMAT_R8G8B8A8_SRGB
            : VK_FORMAT_R8G8B8A8_UNORM;
    } else if (semantic == TextureSemantic::ColorSrgb) {
        if (out.format == VK_FORMAT_R8G8B8A8_UNORM) {
            out.format = VK_FORMAT_R8G8B8A8_SRGB;
        } else if (out.format == VK_FORMAT_BC7_UNORM_BLOCK) {
            out.format = VK_FORMAT_BC7_SRGB_BLOCK;
        }
    }
    out.needsGpuMipgen = false;

    size_t totalBytes = 0;
    out.mips.reserve(out.mipLevels);
    for (uint32_t mip = 0; mip < out.mipLevels; ++mip) {
        const size_t mipSize = ktxTexture_GetImageSize(ktxTexture(kTex.get()), mip);
        out.mips.push_back(DecodedMip{
            .width = std::max(1u, out.width >> mip),
            .height = std::max(1u, out.height >> mip),
            .byteOffset = totalBytes,
            .byteSize = mipSize
        });
        totalBytes += mipSize;
    }

    out.pixelBytes.resize(totalBytes);
    const ktx_uint8_t* srcData = ktxTexture_GetData(ktxTexture(kTex.get()));
    for (uint32_t mip = 0; mip < out.mipLevels; ++mip) {
        ktx_size_t srcOffset = 0;
        KTX_error_code offsetErr = ktxTexture_GetImageOffset(ktxTexture(kTex.get()), mip, 0, 0, &srcOffset);
        if (offsetErr != KTX_SUCCESS) {
            VPX_LOG_ERROR(Asset, "ktxTexture_GetImageOffset failed for '{}' mip {}: {}",
                          debugName, mip, ktxErrorString(offsetErr));
            return std::unexpected(TextureLoadError::DecodeFailed);
        }
        std::memcpy(out.pixelBytes.data() + out.mips[mip].byteOffset, srcData + srcOffset, out.mips[mip].byteSize);
    }

    return out;
}

[[nodiscard]] std::expected<DecodedTexture, TextureLoadError> DecodeStbImage(
    std::span<const uint8_t> bytes,
    TextureSemantic semantic,
    std::string_view debugName
) noexcept {
    if (bytes.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
        return std::unexpected(TextureLoadError::InvalidInput);
    }

    int w = 0;
    int h = 0;
    int comp = 0;
    // Never call stbi_set_flip_vertically_on_load: glTF UVs already match Vulkan top-left origin
    stbi_uc* pixels = stbi_load_from_memory(
        bytes.data(),
        static_cast<int>(bytes.size()),
        &w,
        &h,
        &comp,
        STBI_rgb_alpha
    );
    if (pixels == nullptr || w <= 0 || h <= 0) {
        VPX_LOG_ERROR(Asset, "stbi_load_from_memory failed for '{}': {}",
                      debugName, stbi_failure_reason() ? stbi_failure_reason() : "unknown");
        if (pixels != nullptr) {
            stbi_image_free(pixels);
        }
        return std::unexpected(TextureLoadError::DecodeFailed);
    }

    const uint32_t width = static_cast<uint32_t>(w);
    const uint32_t height = static_cast<uint32_t>(h);
    const size_t byteSize = static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;

    DecodedTexture out;
    out.width = width;
    out.height = height;
    out.mipLevels = static_cast<uint32_t>(std::bit_width(std::max(width, height)));
    out.format = (semantic == TextureSemantic::ColorSrgb)
        ? VK_FORMAT_R8G8B8A8_SRGB
        : VK_FORMAT_R8G8B8A8_UNORM;
    out.needsGpuMipgen = (out.mipLevels > 1u);
    out.pixelBytes.resize(byteSize);
    std::memcpy(out.pixelBytes.data(), pixels, byteSize);
    out.mips.push_back(DecodedMip{
        .width = width,
        .height = height,
        .byteOffset = 0,
        .byteSize = byteSize
    });

    stbi_image_free(pixels);
    return out;
}

} // namespace

std::string_view TextureLoadErrorToString(TextureLoadError error) noexcept {
    switch (error) {
        case TextureLoadError::InvalidInput:    return "Invalid texture input";
        case TextureLoadError::DecodeFailed:    return "Failed to decode texture image";
        case TextureLoadError::TranscodeFailed: return "Failed to transcode KTX2 BasisU texture";
    }
    return "Unknown TextureLoad Error";
}

std::expected<DecodedTexture, TextureLoadError>
TextureLoader::LoadFromSource(const TextureSourceDesc& source, bool allowBlockCompression) noexcept {
    VPX_PROFILE_ZONE_COLOR("TextureLoader::LoadFromSource", ::vpx::profile_color::k_Compute);

    std::vector<uint8_t> fileBuffer;
    std::span<const uint8_t> bytes = source.encodedBytes;

    if (bytes.empty()) {
        if (source.filePath.empty()) {
            return std::unexpected(TextureLoadError::InvalidInput);
        }

        std::error_code ec;
        if (!std::filesystem::exists(source.filePath, ec)) {
            VPX_LOG_WARN(Asset, "Missing texture URI '{}', using BindlessHeap fallback slot",
                         source.filePath.string());
            DecodedTexture fallback;
            fallback.isMissingFallback = true;
            return fallback;
        }

        std::ifstream file(source.filePath, std::ios::binary | std::ios::ate);
        if (!file.is_open()) {
            VPX_LOG_WARN(Asset, "Failed to open texture '{}', using BindlessHeap fallback slot",
                         source.filePath.string());
            DecodedTexture fallback;
            fallback.isMissingFallback = true;
            return fallback;
        }

        const std::streamsize fileSize = file.tellg();
        if (fileSize <= 0) {
            return std::unexpected(TextureLoadError::DecodeFailed);
        }
        file.seekg(0, std::ios::beg);
        fileBuffer.resize(static_cast<size_t>(fileSize));
        if (!file.read(reinterpret_cast<char*>(fileBuffer.data()), fileSize)) {
            return std::unexpected(TextureLoadError::DecodeFailed);
        }
        bytes = fileBuffer;
    }

    const std::string_view name = source.debugName.empty()
        ? std::string_view("Texture")
        : std::string_view(source.debugName);

    if (IsKtx2Stream(bytes)) {
        return DecodeKtx2(bytes, source.semantic, allowBlockCompression, name);
    }
    return DecodeStbImage(bytes, source.semantic, name);
}

std::vector<std::expected<DecodedTexture, TextureLoadError>>
TextureLoader::LoadBatchParallel(
    std::span<const TextureSourceDesc> sources,
    bool allowBlockCompression,
    core::JobSystem* jobSystem
) noexcept {
    VPX_PROFILE_ZONE_COLOR("TextureLoader::LoadBatchParallel", ::vpx::profile_color::k_Compute);

    std::vector<std::expected<DecodedTexture, TextureLoadError>> results(sources.size());
    if (sources.empty()) {
        return results;
    }

    if (jobSystem != nullptr && sources.size() > 1) {
        jobSystem->ParallelFor(
            static_cast<uint32_t>(sources.size()),
            1u,
            [&](uint32_t start, uint32_t end, uint32_t) noexcept {
                for (uint32_t i = start; i < end; ++i) {
                    results[i] = LoadFromSource(sources[i], allowBlockCompression);
                }
            }
        );
    } else {
        for (size_t i = 0; i < sources.size(); ++i) {
            results[i] = LoadFromSource(sources[i], allowBlockCompression);
        }
    }

    return results;
}

} // namespace vpx::assets
