#pragma once

#include "core/geometry.h"

#include <cstdint>
#include <span>
#include <vector>

namespace vpx::core {
class JobSystem;
} // namespace vpx::core

namespace vpx::renderer {

// Constants adhering to NVIDIA hardware warp alignment
constexpr size_t k_MaxMeshletVertices = 64;
constexpr size_t k_MaxMeshletTriangles = 126;

namespace meshlet_flags {
    constexpr uint32_t k_AlphaMask   = 1u << 0;
    constexpr uint32_t k_DoubleSided = 1u << 1;
} // namespace meshlet_flags

// 1. Packed GPU Meshlet Descriptor (16 bytes, 16-byte aligned)
// packedCountsAndMaterial layout: [materialIndex:16 | triangleCount:8 | vertexCount:8]
struct alignas(16) Meshlet {
    uint32_t vertexOffset = 0;            // Offset into global meshletVertices array
    uint32_t triangleOffset = 0;          // Offset into global meshletTriangles array
    uint32_t packedCountsAndMaterial = 0; // [vertexCount:8 | triangleCount:8 | materialIndex:16]
    uint32_t flags = 0;                   // MeshletFlags bitmask

    [[nodiscard]] constexpr uint32_t GetVertexCount() const noexcept {
        return packedCountsAndMaterial & 0xFFu;
    }
    [[nodiscard]] constexpr uint32_t GetTriangleCount() const noexcept {
        return (packedCountsAndMaterial >> 8u) & 0xFFu;
    }
    [[nodiscard]] constexpr uint32_t GetMaterialIndex() const noexcept {
        return (packedCountsAndMaterial >> 16u) & 0xFFFFu;
    }
    [[nodiscard]] static constexpr uint32_t PackCountsAndMaterial(
        uint32_t vertexCount,
        uint32_t triangleCount,
        uint32_t materialIndex
    ) noexcept {
        return (vertexCount & 0xFFu) |
               ((triangleCount & 0xFFu) << 8u) |
               ((materialIndex & 0xFFFFu) << 16u);
    }
};
static_assert(sizeof(Meshlet) == 16, "Meshlet descriptor must be 16 bytes");

// 2. Meshlet Bounding Sphere & Normal Cone (32 bytes, 16-byte aligned)
struct alignas(16) MeshletBounds {
    float center[3];   // Bounding sphere center (x, y, z)
    float radius;      // Bounding sphere radius (r)
    float coneAxis[3]; // Normal cone direction (x, y, z)
    float coneCutoff;  // cos(angle/2) for backface cone culling
};
static_assert(sizeof(MeshletBounds) == 32, "MeshletBounds must be 32 bytes");

// 3. Data-Oriented Dual-Stream Meshlet Container
struct MeshletData {
    std::vector<VertexPosition> positions;   // Stream 0 (12 B/vert)
    std::vector<VertexAttribute> attributes; // Stream 1 (16 B/vert)
    std::vector<uint32_t> meshletVertices;
    std::vector<uint8_t> meshletTriangles;   // 8-bit local micro-indices (3 per triangle, 4-byte padded)
    std::vector<Meshlet> meshlets;
    std::vector<MeshletBounds> bounds;
};

// 4. Meshlet Builder Engine Utility
class MeshletBuilder final {
public:
    [[nodiscard]] static MeshletData BuildMeshlets(
        std::vector<VertexPosition>&& positions,
        std::vector<VertexAttribute>&& attributes,
        std::span<const uint32_t> indices,
        uint32_t materialIndex = 0,
        uint32_t meshletFlags = 0,
        size_t maxVertices = k_MaxMeshletVertices,
        size_t maxTriangles = k_MaxMeshletTriangles,
        float coneWeight = 0.5f,
        core::JobSystem* jobSystem = nullptr,
        bool logSummary = true
    ) noexcept;

    // Procedural 3D Generators for Instant Testing
    [[nodiscard]] static MeshletData CreateCubeMesh(float size = 1.0f) noexcept;
    [[nodiscard]] static MeshletData CreateSphereMesh(float radius = 1.0f, uint32_t segments = 32, uint32_t rings = 16) noexcept;
};

} // End of namespace vpx::renderer
