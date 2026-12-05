#include "renderer/scene/meshlet.h"
#include "core/logging.h"
#include "core/profiler.h"
#include "core/threading/job_system.h"

#include <meshoptimizer.h>
#include <cmath>
#include <numbers>

namespace vpx::renderer {

MeshletData MeshletBuilder::BuildMeshlets(
    std::vector<MeshVertex>&& vertices,
    std::span<const uint32_t> indices,
    size_t maxVertices,
    size_t maxTriangles,
    float coneWeight,
    core::JobSystem* jobSystem,
    bool logSummary
) noexcept {
    VPX_PROFILE_ZONE_COLOR("MeshletBuilder::BuildMeshlets", ::vpx::profile_color::Pipeline);

    if (vertices.empty() || indices.empty()) {
        VPX_LOG_WARN(Render, "MeshletBuilder::BuildMeshlets called with empty vertex or index buffer");
        return {};
    }

    // 1. Calculate Upper Bound for Meshlet Allocation
    size_t maxMeshlets = meshopt_buildMeshletsBound(indices.size(), maxVertices, maxTriangles);

    std::vector<meshopt_Meshlet> localMeshlets(maxMeshlets);
    std::vector<unsigned int> localMeshletVertices(maxMeshlets * maxVertices);
    std::vector<unsigned char> localMeshletTriangles(maxMeshlets * maxTriangles * 3); // 1 byte per triangle

    // 2. Build Meshlets via meshoptimizer
    size_t meshletCount = meshopt_buildMeshlets(
        localMeshlets.data(),
        localMeshletVertices.data(),
        localMeshletTriangles.data(),
        indices.data(),
        indices.size(),
        reinterpret_cast<const float*>(vertices.data()),
        vertices.size(),
        sizeof(MeshVertex),
        maxVertices,
        maxTriangles,
        coneWeight
    );

    if (meshletCount == 0) {
        VPX_LOG_ERROR(Render, "meshopt_buildMeshlets produced 0 meshlets");
        return {};
    }

    // 3. Compact Meshlet Data Arrays (zero-pad tail to preserve 4-byte alignment without over-reading)
    const meshopt_Meshlet& lastMeshlet = localMeshlets[meshletCount - 1];
    const size_t totalMeshletVertices = lastMeshlet.vertex_offset + lastMeshlet.vertex_count;
    const size_t rawTriangleBytes = lastMeshlet.triangle_offset + lastMeshlet.triangle_count * 3;
    const size_t totalMeshletTriangles = (rawTriangleBytes + 3u) & ~3u;

    MeshletData outData;
    outData.vertices = std::move(vertices);
    outData.meshletVertices.assign(localMeshletVertices.begin(), localMeshletVertices.begin() + totalMeshletVertices);
    outData.meshletTriangles.assign(localMeshletTriangles.begin(), localMeshletTriangles.begin() + rawTriangleBytes);
    outData.meshletTriangles.resize(totalMeshletTriangles, 0);
    outData.meshlets.resize(meshletCount);
    outData.bounds.resize(meshletCount);

    // 4. Optimize intra-meshlet locality in-place & compute bounding spheres / normal cones
    static_assert(sizeof(uint32_t) == sizeof(unsigned int), "uint32_t must match unsigned int for meshoptimizer");
    static_assert(sizeof(uint8_t) == sizeof(unsigned char), "uint8_t must match unsigned char for meshoptimizer");

    auto processMeshlet = [&](size_t i) noexcept {
        const auto& src = localMeshlets[i];

        meshopt_optimizeMeshlet(
            &outData.meshletVertices[src.vertex_offset],
            &outData.meshletTriangles[src.triangle_offset],
            src.triangle_count,
            src.vertex_count
        );

        outData.meshlets[i] = Meshlet{
            .vertexOffset = src.vertex_offset,
            .triangleOffset = src.triangle_offset,
            .vertexCount = src.vertex_count,
            .triangleCount = src.triangle_count
        };

        meshopt_Bounds b = meshopt_computeMeshletBounds(
            &outData.meshletVertices[src.vertex_offset],
            &outData.meshletTriangles[src.triangle_offset],
            src.triangle_count,
            reinterpret_cast<const float*>(outData.vertices.data()),
            outData.vertices.size(),
            sizeof(MeshVertex)
        );

        outData.bounds[i] = MeshletBounds{
            .center = { b.center[0], b.center[1], b.center[2] },
            .radius = b.radius,
            .coneAxis = { b.cone_axis[0], b.cone_axis[1], b.cone_axis[2] },
            .coneCutoff = b.cone_cutoff,
        };
    };

    if (jobSystem != nullptr && meshletCount >= 256) {
        jobSystem->ParallelFor(
            static_cast<uint32_t>(meshletCount),
            64u,
            [&](uint32_t start, uint32_t end, uint32_t) noexcept {
                for (uint32_t i = start; i < end; ++i) {
                    processMeshlet(i);
                }
            }
        );
    } else {
        for (size_t i = 0; i < meshletCount; ++i) {
            processMeshlet(i);
        }
    }

    if (logSummary) {
        VPX_LOG_INFO(Render, "Built {} meshlets from {} vertices ({} triangles)",
                     meshletCount, outData.vertices.size(), indices.size() / 3);
    }
    return outData;
}

MeshletData MeshletBuilder::CreateCubeMesh(float size) noexcept {
    float h = size * 0.5f;

    // 24 vertices with separate face normals & UVs
    std::vector<MeshVertex> vertices = {
        // Front Face (Z+)
        { .position = {-h, -h,  h}, .uv = {0.0f, 1.0f}, .normal = { 0.0f,  0.0f,  1.0f} },
        { .position = { h, -h,  h}, .uv = {1.0f, 1.0f}, .normal = { 0.0f,  0.0f,  1.0f} },
        { .position = { h,  h,  h}, .uv = {1.0f, 0.0f}, .normal = { 0.0f,  0.0f,  1.0f} },
        { .position = {-h,  h,  h}, .uv = {0.0f, 0.0f}, .normal = { 0.0f,  0.0f,  1.0f} },
        // Back Face (Z-)
        { .position = { h, -h, -h}, .uv = {0.0f, 1.0f}, .normal = { 0.0f,  0.0f, -1.0f} },
        { .position = {-h, -h, -h}, .uv = {1.0f, 1.0f}, .normal = { 0.0f,  0.0f, -1.0f} },
        { .position = {-h,  h, -h}, .uv = {1.0f, 0.0f}, .normal = { 0.0f,  0.0f, -1.0f} },
        { .position = { h,  h, -h}, .uv = {0.0f, 0.0f}, .normal = { 0.0f,  0.0f, -1.0f} },
        // Top Face (Y+)
        { .position = {-h,  h,  h}, .uv = {0.0f, 1.0f}, .normal = { 0.0f,  1.0f,  0.0f} },
        { .position = { h,  h,  h}, .uv = {1.0f, 1.0f}, .normal = { 0.0f,  1.0f,  0.0f} },
        { .position = { h,  h, -h}, .uv = {1.0f, 0.0f}, .normal = { 0.0f,  1.0f,  0.0f} },
        { .position = {-h,  h, -h}, .uv = {0.0f, 0.0f}, .normal = { 0.0f,  1.0f,  0.0f} },
        // Bottom Face (Y-)
        { .position = {-h, -h, -h}, .uv = {0.0f, 1.0f}, .normal = { 0.0f, -1.0f,  0.0f} },
        { .position = { h, -h, -h}, .uv = {1.0f, 1.0f}, .normal = { 0.0f, -1.0f,  0.0f} },
        { .position = { h, -h,  h}, .uv = {1.0f, 0.0f}, .normal = { 0.0f, -1.0f,  0.0f} },
        { .position = {-h, -h,  h}, .uv = {0.0f, 0.0f}, .normal = { 0.0f, -1.0f,  0.0f} },
        // Right Face (X+)
        { .position = { h, -h,  h}, .uv = {0.0f, 1.0f}, .normal = { 1.0f,  0.0f,  0.0f} },
        { .position = { h, -h, -h}, .uv = {1.0f, 1.0f}, .normal = { 1.0f,  0.0f,  0.0f} },
        { .position = { h,  h, -h}, .uv = {1.0f, 0.0f}, .normal = { 1.0f,  0.0f,  0.0f} },
        { .position = { h,  h,  h}, .uv = {0.0f, 0.0f}, .normal = { 1.0f,  0.0f,  0.0f} },
        // Left Face (X-)
        { .position = {-h, -h, -h}, .uv = {0.0f, 1.0f}, .normal = {-1.0f,  0.0f,  0.0f} },
        { .position = {-h, -h,  h}, .uv = {1.0f, 1.0f}, .normal = {-1.0f,  0.0f,  0.0f} },
        { .position = {-h,  h,  h}, .uv = {1.0f, 0.0f}, .normal = {-1.0f,  0.0f,  0.0f} },
        { .position = {-h,  h, -h}, .uv = {0.0f, 0.0f}, .normal = {-1.0f,  0.0f,  0.0f} }
    };

    std::vector<uint32_t> indices = {
        0,  1,  2,   2,  3,  0,  // Front
        4,  5,  6,   6,  7,  4,  // Back
        8,  9, 10,  10, 11,  8,  // Top
        12, 13, 14,  14, 15, 12, // Bottom
        16, 17, 18,  18, 19, 16, // Right
        20, 21, 22,  22, 23, 20  // Left
    };

    return BuildMeshlets(std::move(vertices), indices);
}

MeshletData MeshletBuilder::CreateSphereMesh(float radius, uint32_t segments, uint32_t rings) noexcept {
    std::vector<MeshVertex> vertices;
    std::vector<uint32_t> indices;

    for (uint32_t ring = 0; ring <= rings; ++ring) {
        float v = static_cast<float>(ring) / static_cast<float>(rings);
        float phi = v * std::numbers::pi_v<float>;

        for (uint32_t seg = 0; seg <= segments; ++seg) {
            float u = static_cast<float>(seg) / static_cast<float>(segments);
            float theta = u * 2.0f * std::numbers::pi_v<float>;

            float x = std::sin(phi) * std::cos(theta);
            float y = std::cos(phi);
            float z = std::sin(phi) * std::sin(theta);

            vertices.push_back(MeshVertex{
                .position = { x * radius, y * radius, z * radius },
                .uv = { u, v },
                .normal = { x, y, z }
            });
        }
    }

    for (uint32_t ring = 0; ring < rings; ++ring) {
        for (uint32_t seg = 0; seg < segments; ++seg) {
            uint32_t cur = ring * (segments + 1) + seg;
            uint32_t next = cur + segments + 1;

            indices.push_back(cur);
            indices.push_back(next);
            indices.push_back(cur + 1);

            indices.push_back(cur + 1);
            indices.push_back(next);
            indices.push_back(next + 1);
        }
    }

    return BuildMeshlets(std::move(vertices), indices);
}

} // End of namespace vpx::renderer
