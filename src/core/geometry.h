#pragma once

#include <glm/glm.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace vpx {

// Stream 0: Position-only vertex (12 bytes) for ultra-dense Mesh Shader vertex fetch
struct VertexPosition {
    float position[3]; // x, y, z (12 bytes)
};
static_assert(sizeof(VertexPosition) == 12, "VertexPosition must be 12 bytes");

// Stream 1: Shading attributes (16 bytes, 16-byte aligned) fetched in Resolve / Mask passes
struct alignas(16) VertexAttribute {
    float uv[2];                // u, v (8 bytes)
    uint32_t octNormal;         // Octahedral-encoded unit normal (snorm16x2)
    uint32_t octTangentAndSign; // Octahedral-encoded unit tangent (snorm16x2), LSB of y stores bitangent sign (1 = -1.0, 0 = +1.0)
};
static_assert(sizeof(VertexAttribute) == 16, "VertexAttribute must be 16 bytes");

// Octahedral unit-vector projection into [-1, 1]^2 (Cigolle et al. 2014)
[[nodiscard]] inline glm::vec2 OctEncodeUnitVector(glm::vec3 v) noexcept {
    const float l1 = std::abs(v.x) + std::abs(v.y) + std::abs(v.z);
    if (l1 <= 1e-8f) {
        return glm::vec2(0.0f, 0.0f);
    }
    glm::vec2 p(v.x / l1, v.y / l1);
    if (v.z < 0.0f) {
        const float px = (1.0f - std::abs(p.y)) * (p.x >= 0.0f ? 1.0f : -1.0f);
        const float py = (1.0f - std::abs(p.x)) * (p.y >= 0.0f ? 1.0f : -1.0f);
        p = glm::vec2(px, py);
    }
    return p;
}

// Encodes a unit normal into snorm16x2 packed as [y:16 | x:16]
[[nodiscard]] inline uint32_t EncodeOctNormal(glm::vec3 n) noexcept {
    const glm::vec2 p = OctEncodeUnitVector(n);
    const int16_t ix = static_cast<int16_t>(std::clamp(std::lround(p.x * 32767.0f), -32767L, 32767L));
    const int16_t iy = static_cast<int16_t>(std::clamp(std::lround(p.y * 32767.0f), -32767L, 32767L));
    return static_cast<uint32_t>(static_cast<uint16_t>(ix)) |
           (static_cast<uint32_t>(static_cast<uint16_t>(iy)) << 16u);
}

// Encodes a unit tangent + handedness sign into snorm16x2; y is clamped to even [-32766, 32766] with sign in LSB
[[nodiscard]] inline uint32_t EncodeOctTangent(glm::vec3 t, float bitangentSign) noexcept {
    const glm::vec2 p = OctEncodeUnitVector(t);
    const int16_t ix = static_cast<int16_t>(std::clamp(std::lround(p.x * 32767.0f), -32767L, 32767L));
    long qy = std::clamp(std::lround(p.y * 32766.0f), -32766L, 32766L);
    // Clear LSB in two's complement so bit 0 strictly carries handedness sign
    uint16_t uy = static_cast<uint16_t>(static_cast<int16_t>(qy)) & static_cast<uint16_t>(~1u);
    if (bitangentSign < 0.0f) {
        uy |= 1u;
    }
    return static_cast<uint32_t>(static_cast<uint16_t>(ix)) | (static_cast<uint32_t>(uy) << 16u);
}

// Branchless orthonormal basis tangent for a unit normal (Duff et al. 2017)
[[nodiscard]] inline glm::vec3 BranchlessONBTangent(glm::vec3 n) noexcept {
    const float s = (n.z >= 0.0f) ? 1.0f : -1.0f;
    const float a = -1.0f / (s + n.z);
    const float b = n.x * n.y * a;
    return glm::normalize(glm::vec3(1.0f + s * n.x * n.x * a, s * b, -s * n.x));
}

} // namespace vpx
