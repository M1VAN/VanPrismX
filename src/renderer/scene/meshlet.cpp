#include "renderer/scene/meshlet.h"
#include "core/logging.h"
#include "core/profiler.h"
#include "core/threading/job_system.h"

#include <meshoptimizer.h>
#include <cmath>
#include <numbers>

namespace vpx::renderer {

MeshletData MeshletBuilder::BuildMeshlets(
    std::vector<VertexPosition>&& positions,
    std::vector<VertexAttribute>&& attributes,
    std::span<const uint32_t> indices,
    uint32_t materialIndex,
    uint32_t meshletFlags,
    size_t maxVertices,
    size_t maxTriangles,
    float coneWeight,
    core::JobSystem* jobSystem,
    bool logSummary
) noexcept {
    VPX_PROFILE_ZONE_COLOR("MeshletBuilder::BuildMeshlets", ::vpx::profile_color::Pipeline);

    if (positions.empty() || attributes.size() != positions.size() || indices.empty()) {
        VPX_LOG_WARN(Render, "MeshletBuilder::BuildMeshlets called with empty or mismatched vertex/index buffers");
        return {};
    }

    // 1. Calculate Upper Bound for Meshlet Allocation
    const size_t maxMeshlets = meshopt_buildMeshletsBound(indices.size(), maxVertices, maxTriangles);

    std::vector<meshopt_Meshlet> localMeshlets(maxMeshlets);
    std::vector<unsigned int> localMeshletVertices(maxMeshlets * maxVertices);
    std::vector<unsigned char> localMeshletTriangles(maxMeshlets * maxTriangles * 3);

    // 2. Build Meshlets via meshoptimizer (position-only stream = 12 B stride)
    const size_t meshletCount = meshopt_buildMeshlets(
        localMeshlets.data(),
        localMeshletVertices.data(),
        localMeshletTriangles.data(),
        indices.data(),
        indices.size(),
        reinterpret_cast<const float*>(positions.data()),
        positions.size(),
        sizeof(VertexPosition),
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
    outData.positions = std::move(positions);
    outData.attributes = std::move(attributes);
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
            .packedCountsAndMaterial = Meshlet::PackCountsAndMaterial(
                src.vertex_count, src.triangle_count, materialIndex
            ),
            .flags = meshletFlags
        };

        meshopt_Bounds b = meshopt_computeMeshletBounds(
            &outData.meshletVertices[src.vertex_offset],
            &outData.meshletTriangles[src.triangle_offset],
            src.triangle_count,
            reinterpret_cast<const float*>(outData.positions.data()),
            outData.positions.size(),
            sizeof(VertexPosition)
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
                     meshletCount, outData.positions.size(), indices.size() / 3);
    }
    return outData;
}

MeshletData MeshletBuilder::CreateCubeMesh(float size) noexcept {
    const float h = size * 0.5f;

    struct RawVert {
        glm::vec3 pos;
        glm::vec2 uv;
        glm::vec3 norm;
    };

    const std::vector<RawVert> raw = {
        // Front Face (Z+)
        { {-h, -h,  h}, {0.0f, 1.0f}, { 0.0f,  0.0f,  1.0f} },
        { { h, -h,  h}, {1.0f, 1.0f}, { 0.0f,  0.0f,  1.0f} },
        { { h,  h,  h}, {1.0f, 0.0f}, { 0.0f,  0.0f,  1.0f} },
        { {-h,  h,  h}, {0.0f, 0.0f}, { 0.0f,  0.0f,  1.0f} },
        // Back Face (Z-)
        { { h, -h, -h}, {0.0f, 1.0f}, { 0.0f,  0.0f, -1.0f} },
        { {-h, -h, -h}, {1.0f, 1.0f}, { 0.0f,  0.0f, -1.0f} },
        { {-h,  h, -h}, {1.0f, 0.0f}, { 0.0f,  0.0f, -1.0f} },
        { { h,  h, -h}, {0.0f, 0.0f}, { 0.0f,  0.0f, -1.0f} },
        // Top Face (Y+)
        { {-h,  h,  h}, {0.0f, 1.0f}, { 0.0f,  1.0f,  0.0f} },
        { { h,  h,  h}, {1.0f, 1.0f}, { 0.0f,  1.0f,  0.0f} },
        { { h,  h, -h}, {1.0f, 0.0f}, { 0.0f,  1.0f,  0.0f} },
        { {-h,  h, -h}, {0.0f, 0.0f}, { 0.0f,  1.0f,  0.0f} },
        // Bottom Face (Y-)
        { {-h, -h, -h}, {0.0f, 1.0f}, { 0.0f, -1.0f,  0.0f} },
        { { h, -h, -h}, {1.0f, 1.0f}, { 0.0f, -1.0f,  0.0f} },
        { { h, -h,  h}, {1.0f, 0.0f}, { 0.0f, -1.0f,  0.0f} },
        { {-h, -h,  h}, {0.0f, 0.0f}, { 0.0f, -1.0f,  0.0f} },
        // Right Face (X+)
        { { h, -h,  h}, {0.0f, 1.0f}, { 1.0f,  0.0f,  0.0f} },
        { { h, -h, -h}, {1.0f, 1.0f}, { 1.0f,  0.0f,  0.0f} },
        { { h,  h, -h}, {1.0f, 0.0f}, { 1.0f,  0.0f,  0.0f} },
        { { h,  h,  h}, {0.0f, 0.0f}, { 1.0f,  0.0f,  0.0f} },
        // Left Face (X-)
        { {-h, -h, -h}, {0.0f, 1.0f}, {-1.0f,  0.0f,  0.0f} },
        { {-h, -h,  h}, {1.0f, 1.0f}, {-1.0f,  0.0f,  0.0f} },
        { {-h,  h,  h}, {1.0f, 0.0f}, {-1.0f,  0.0f,  0.0f} },
        { {-h,  h, -h}, {0.0f, 0.0f}, {-1.0f,  0.0f,  0.0f} }
    };

    std::vector<VertexPosition> positions;
    std::vector<VertexAttribute> attributes;
    positions.reserve(raw.size());
    attributes.reserve(raw.size());

    for (const auto& r : raw) {
        positions.push_back(VertexPosition{ { r.pos.x, r.pos.y, r.pos.z } });
        const glm::vec3 t = BranchlessONBTangent(r.norm);
        attributes.push_back(VertexAttribute{
            .uv = { r.uv.x, r.uv.y },
            .octNormal = EncodeOctNormal(r.norm),
            .octTangentAndSign = EncodeOctTangent(t, 1.0f)
        });
    }

    const std::vector<uint32_t> indices = {
        0,  1,  2,   2,  3,  0,
        4,  5,  6,   6,  7,  4,
        8,  9, 10,  10, 11,  8,
        12, 13, 14,  14, 15, 12,
        16, 17, 18,  18, 19, 16,
        20, 21, 22,  22, 23, 20
    };

    return BuildMeshlets(std::move(positions), std::move(attributes), indices);
}

MeshletData MeshletBuilder::CreateSphereMesh(float radius, uint32_t segments, uint32_t rings) noexcept {
    std::vector<VertexPosition> positions;
    std::vector<VertexAttribute> attributes;
    std::vector<uint32_t> indices;

    for (uint32_t ring = 0; ring <= rings; ++ring) {
        const float v = static_cast<float>(ring) / static_cast<float>(rings);
        const float phi = v * std::numbers::pi_v<float>;

        for (uint32_t seg = 0; seg <= segments; ++seg) {
            const float u = static_cast<float>(seg) / static_cast<float>(segments);
            const float theta = u * 2.0f * std::numbers::pi_v<float>;

            const float x = std::sin(phi) * std::cos(theta);
            const float y = std::cos(phi);
            const float z = std::sin(phi) * std::sin(theta);
            const glm::vec3 n = glm::normalize(glm::vec3(x, y, z));
            const glm::vec3 t = BranchlessONBTangent(n);

            positions.push_back(VertexPosition{ { x * radius, y * radius, z * radius } });
            attributes.push_back(VertexAttribute{
                .uv = { u, v },
                .octNormal = EncodeOctNormal(n),
                .octTangentAndSign = EncodeOctTangent(t, 1.0f)
            });
        }
    }

    for (uint32_t ring = 0; ring < rings; ++ring) {
        for (uint32_t seg = 0; seg < segments; ++seg) {
            const uint32_t cur = ring * (segments + 1) + seg;
            const uint32_t next = cur + segments + 1;

            indices.push_back(cur);
            indices.push_back(next);
            indices.push_back(cur + 1);

            indices.push_back(cur + 1);
            indices.push_back(next);
            indices.push_back(next + 1);
        }
    }

    return BuildMeshlets(std::move(positions), std::move(attributes), indices);
}

} // End of namespace vpx::renderer
