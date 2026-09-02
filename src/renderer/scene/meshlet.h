#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace vpx::renderer {

// Constants adhering to NVIDIA hardware warp alignment
constexpr size_t k_MaxMeshletVertices = 64;
constexpr size_t k_MaxMeshletTriangles = 126;

// 1. Packed 3D Vertex (32 bytes, 16-byte aligned)
struct alignas(16) MeshVertex {
    float position[3]; // (x, y, z)
    float uv[2];       // (u, v)
    float normal[3];   // (nx, ny, nz)
};
static_assert(sizeof(MeshVertex) == 32, "MeshVertex must be 32 bytes");

// 2. GPU Meshlet Descriptor (16 bytes, 16-byte aligned)
struct alignas(16) Meshlet {
    uint32_t vertexOffset;   // Offset into global meshletVertices array
    uint32_t triangleOffset; // Offset into global meshletTriangles array
    uint32_t vertexCount;    // Number of vertices (<= 64)
    uint32_t triangleCount;  // Number of triangles (<= 126)
};
static_assert(sizeof(Meshlet) == 16, "Meshlet descriptor must be 16 bytes");

// 3. Meshlet Bounding Sphere & Normal Cone (48 bytes, 16-byte aligned)
struct alignas(16) MeshletBounds {
    float center[3];   // Bounding sphere center (x, y, z)
    float radius;      // Bounding sphere radius (r)
    float coneApex[3]; // Normal cone apex (x, y, z)
    float coneCutoff;  // cos(angle/2) for backface cone culling
    float coneAxis[3]; // Normal cone direction (x, y, z)
    float padding;     // Padding to 48 bytes (multiple of 16)
};
static_assert(sizeof(MeshletBounds) == 48, "MeshletBounds must be 48 bytes");

// 4. Data-Oriented Meshlet Container
struct MeshletData {
    std::vector<MeshVertex> vertices;
    std::vector<uint32_t> meshletVertices;
    std::vector<uint8_t> meshletTriangles; // 8-bit local micro-indices (3 per triangle)
    std::vector<Meshlet> meshlets;
    std::vector<MeshletBounds> bounds;
};

// 5. Meshlet Builder Engine Utility
class MeshletBuilder final {
public:
    [[nodiscard]] static MeshletData BuildMeshlets(
    std::span<const MeshVertex> vertices,
    std::span<const uint32_t> indices,
    size_t maxVertices = k_MaxMeshletVertices,
    size_t maxTriangles = k_MaxMeshletTriangles,
    float coneWeight = 0.5f
    ) noexcept;

    // Procedural 3D Generators for Instant Testing
    [[nodiscard]] static MeshletData CreateCubeMesh(float size = 1.0f) noexcept;
    [[nodiscard]] static MeshletData CreateSphereMesh(float radius = 1.0f, uint32_t segments = 32, uint32_t rings = 16) noexcept;
};
} // End of namespace vpx::renderer
