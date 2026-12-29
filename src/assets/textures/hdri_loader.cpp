#include "assets/textures/hdri_loader.h"

#include "core/logging.h"
#include "core/profiler.h"

#include <glm/gtc/packing.hpp>
#include <stb_image.h>
#include <tinyexr.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <numbers>
#include <string>

namespace vpx::assets {

namespace {

// Continuous 2D summed-area table query over normalized UV box [0, u] x [0, v].
[[nodiscard]] double QuerySatPrefix(
    std::span<const double> sat,
    uint32_t w,
    uint32_t h,
    double u,
    double v
) noexcept {
    const double fx = std::clamp(u, 0.0, 1.0) * static_cast<double>(w);
    const double fy = std::clamp(v, 0.0, 1.0) * static_cast<double>(h);
    const uint32_t x0 = std::min(static_cast<uint32_t>(std::floor(fx)), w);
    const uint32_t y0 = std::min(static_cast<uint32_t>(std::floor(fy)), h);
    const uint32_t x1 = std::min(x0 + 1u, w);
    const uint32_t y1 = std::min(y0 + 1u, h);
    const double tx = fx - static_cast<double>(x0);
    const double ty = fy - static_cast<double>(y0);

    const size_t stride = static_cast<size_t>(w) + 1u;
    const double s00 = sat[static_cast<size_t>(y0) * stride + x0];
    const double s10 = sat[static_cast<size_t>(y0) * stride + x1];
    const double s01 = sat[static_cast<size_t>(y1) * stride + x0];
    const double s11 = sat[static_cast<size_t>(y1) * stride + x1];

    const double top = s00 + (s10 - s00) * tx;
    const double bot = s01 + (s11 - s01) * tx;
    return top + (bot - top) * ty;
}

[[nodiscard]] double QuerySatBox(
    std::span<const double> sat,
    uint32_t w,
    uint32_t h,
    double x0,
    double y0,
    double x1,
    double y1
) noexcept {
    const double m =
        QuerySatPrefix(sat, w, h, x1, y1) -
        QuerySatPrefix(sat, w, h, x0, y1) -
        QuerySatPrefix(sat, w, h, x1, y0) +
        QuerySatPrefix(sat, w, h, x0, y0);
    return std::max(0.0, m);
}

// Binary search for split coordinate in [lo, hi] holding 50% of the box mass.
[[nodiscard]] double FindEqualMassSplit(
    std::span<const double> sat,
    uint32_t w,
    uint32_t h,
    double x0,
    double y0,
    double x1,
    double y1,
    uint32_t axis
) noexcept {
    const double totalMass = QuerySatBox(sat, w, h, x0, y0, x1, y1);
    double lo = (axis == 0u) ? x0 : y0;
    double hi = (axis == 0u) ? x1 : y1;
    if (totalMass <= 0.0) {
        return 0.5 * (lo + hi);
    }
    const double target = 0.5 * totalMass;

    // Precompute the loop-invariant base corner difference to halve SAT queries per bisection step.
    const double basePrefix = (axis == 0u)
        ? (QuerySatPrefix(sat, w, h, x0, y0) - QuerySatPrefix(sat, w, h, x0, y1))
        : (QuerySatPrefix(sat, w, h, x0, y0) - QuerySatPrefix(sat, w, h, x1, y0));

    for (int iter = 0; iter < 32; ++iter) {
        const double mid = 0.5 * (lo + hi);
        const double leftMass = (axis == 0u)
            ? (QuerySatPrefix(sat, w, h, mid, y1) - QuerySatPrefix(sat, w, h, mid, y0) + basePrefix)
            : (QuerySatPrefix(sat, w, h, x1, mid) - QuerySatPrefix(sat, w, h, x0, mid) + basePrefix);
        if (leftMass < target) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return 0.5 * (lo + hi);
}

void BisectRecursive(
    std::span<const double> sat,
    uint32_t w,
    uint32_t h,
    uint32_t nodeIdx,
    uint32_t depth,
    double x0,
    double y0,
    double x1,
    double y1,
    HdriSatTables& outTables
) noexcept {
    if (depth == k_HdriSatDepth) {
        const uint32_t leafIdx = nodeIdx - k_HdriSatLeafCount;
        outTables.satRects[leafIdx] = glm::vec4(
            static_cast<float>(x0),
            static_cast<float>(y0),
            static_cast<float>(x1),
            static_cast<float>(y1)
        );
        return;
    }

    // Ahmed, Pharr & Huang (SIGGRAPH Asia 2026) Algorithm 1:
    // Always split along the longer side (crucial for 2:1 equirectangular HDRIs).
    const double boxW = (x1 - x0) * static_cast<double>(w);
    const double boxH = (y1 - y0) * static_cast<double>(h);
    const uint32_t axis = (boxW > boxH) ? 0u : 1u;
    const double split = FindEqualMassSplit(sat, w, h, x0, y0, x1, y1, axis);

    outTables.splitTree[nodeIdx] = HdriSplitNode{
        .splitCoord = static_cast<float>(split),
        .axis = axis
    };

    if (axis == 0u) {
        BisectRecursive(sat, w, h, nodeIdx * 2u,      depth + 1u, x0,    y0, split, y1, outTables);
        BisectRecursive(sat, w, h, nodeIdx * 2u + 1u, depth + 1u, split, y0, x1,    y1, outTables);
    } else {
        BisectRecursive(sat, w, h, nodeIdx * 2u,      depth + 1u, x0, y0,    x1, split, outTables);
        BisectRecursive(sat, w, h, nodeIdx * 2u + 1u, depth + 1u, x0, split, x1, y1,    outTables);
    }
}

[[nodiscard]] float SanitizeRadiance(float v) noexcept {
    if (std::isnan(v) || v <= 0.0f) {
        return 0.0f;
    }
    return std::min(v, k_MaxHdriFp16Radiance);
}

[[nodiscard]] bool HasExrExtension(const std::filesystem::path& path) noexcept {
    std::string ext = path.extension().string();
    std::ranges::transform(ext, ext.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return ext == ".exr";
}

} // namespace

std::string_view HdriLoadErrorToString(HdriLoadError error) noexcept {
    switch (error) {
        case HdriLoadError::FileNotFound:      return "HDRI file not found";
        case HdriLoadError::DecodeFailed:      return "Failed to decode HDRI (.hdr / .exr)";
        case HdriLoadError::InvalidDimensions: return "Invalid HDRI dimensions or pixel buffer";
    }
    return "Unknown HdriLoadError";
}

std::expected<HdriSatTables, HdriLoadError>
BuildNonUniformZppSat(std::span<const float> rgba32f, uint32_t width, uint32_t height) noexcept {
    VPX_PROFILE_ZONE_COLOR("BuildNonUniformZppSat", ::vpx::profile_color::k_Compute);

    if (width == 0u || height == 0u || (rgba32f.size() / 4u / width) < height) {
        return std::unexpected(HdriLoadError::InvalidDimensions);
    }

    // Build 64-bit summed-area table of solid-angle-weighted Rec.709 luminance:
    // I(x, y) = max(lum(x, y), 1e-5) * sin(pi * (y + 0.5) / H).
    const size_t stride = static_cast<size_t>(width) + 1u;
    std::vector<double> sat((static_cast<size_t>(height) + 1u) * stride, 0.0);

    for (uint32_t y = 0; y < height; ++y) {
        const double sinTheta = std::sin(std::numbers::pi * (static_cast<double>(y) + 0.5) / static_cast<double>(height));
        double rowSum = 0.0;
        for (uint32_t x = 0; x < width; ++x) {
            const size_t px = (static_cast<size_t>(y) * width + x) * 4u;
            const double r = static_cast<double>(SanitizeRadiance(rgba32f[px + 0u]));
            const double g = static_cast<double>(SanitizeRadiance(rgba32f[px + 1u]));
            const double b = static_cast<double>(SanitizeRadiance(rgba32f[px + 2u]));
            const double lum = std::max(0.2126 * r + 0.7152 * g + 0.0722 * b, 1e-5);
            rowSum += lum * sinTheta;
            sat[static_cast<size_t>(y + 1u) * stride + (x + 1u)] =
                sat[static_cast<size_t>(y) * stride + (x + 1u)] + rowSum;
        }
    }

    HdriSatTables tables{};
    tables.satRects.resize(k_HdriSatLeafCount);
    tables.splitTree.resize(k_HdriSatLeafCount);
    BisectRecursive(sat, width, height, 1u, 0u, 0.0, 0.0, 1.0, 1.0, tables);
    return tables;
}

std::expected<HdriData, HdriLoadError>
LoadHdriFromFile(const std::filesystem::path& hdrPath) noexcept {
    VPX_PROFILE_ZONE_COLOR("LoadHdriFromFile", ::vpx::profile_color::k_Compute);

    std::error_code ec;
    if (!std::filesystem::exists(hdrPath, ec)) {
        VPX_LOG_ERROR(Asset, "HDRI file not found: '{}'", hdrPath.string());
        return std::unexpected(HdriLoadError::FileNotFound);
    }

    int w = 0;
    int h = 0;
    float* pixels = nullptr;
    const bool isExr = HasExrExtension(hdrPath);
    const std::string pathStr = hdrPath.string();

    if (isExr) {
        // tinyexr converts filename via UTF8ToWchar() on Windows, so pass UTF-8 bytes directly.
        const auto utf8Path = hdrPath.u8string();
        const std::string utf8Str(utf8Path.begin(), utf8Path.end());
        const char* err = nullptr;
        const int ret = LoadEXR(&pixels, &w, &h, utf8Str.c_str(), &err);
        if (ret != TINYEXR_SUCCESS || pixels == nullptr || w <= 0 || h <= 0) {
            VPX_LOG_ERROR(Asset, "tinyexr LoadEXR failed for '{}': {}", pathStr, err ? err : "unknown error");
            if (err != nullptr) {
                FreeEXRErrorMessage(err);
            }
            if (pixels != nullptr) {
                std::free(pixels);
            }
            return std::unexpected(HdriLoadError::DecodeFailed);
        }
    } else {
        int channels = 0;
        pixels = stbi_loadf(pathStr.c_str(), &w, &h, &channels, 4);
        if (pixels == nullptr || w <= 0 || h <= 0) {
            VPX_LOG_ERROR(Asset, "stbi_loadf failed for '{}'", pathStr);
            if (pixels != nullptr) {
                stbi_image_free(pixels);
            }
            return std::unexpected(HdriLoadError::DecodeFailed);
        }
    }

    auto freePixels = [&]() noexcept {
        if (isExr) {
            std::free(pixels);
        } else {
            stbi_image_free(pixels);
        }
    };

    const uint32_t width = static_cast<uint32_t>(w);
    const uint32_t height = static_cast<uint32_t>(h);
    const size_t floatCount = static_cast<size_t>(width) * height * 4u;

    // Sanitize NaN/Inf/negatives and clamp to finite FP16 range BEFORE building the SAT
    // so Non-Uniform Z++ PDF matches the GPU RGBA16F cubemap energy without bias.
    for (size_t i = 0; i < floatCount; ++i) {
        pixels[i] = SanitizeRadiance(pixels[i]);
    }

    auto satRes = BuildNonUniformZppSat(std::span<const float>(pixels, floatCount), width, height);
    if (!satRes.has_value()) {
        freePixels();
        return std::unexpected(satRes.error());
    }

    HdriData out{};
    out.width = width;
    out.height = height;
    out.sat = std::move(satRes.value());
    out.rgba16fPixels.resize(floatCount);
    for (size_t i = 0; i < floatCount; ++i) {
        out.rgba16fPixels[i] = glm::packHalf1x16(pixels[i]);
    }

    freePixels();
    VPX_LOG_INFO(Asset, "Loaded {} HDRI '{}' ({}x{}, Non-Uniform Z++ SAT: {} rects)",
                 isExr ? "EXR" : "HDR", hdrPath.filename().string(), width, height, k_HdriSatLeafCount);
    return out;
}

} // namespace vpx::assets
