#include "renderer/scene/meshlet_model.h"

#include "assets/loaders/gltf_loader.h"
#include "core/assert.h"
#include "core/logging.h"
#include "core/profiler.h"
#include "core/threading/job_system.h"

#include <meshoptimizer.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <ranges>
#include <utility>
#include <vector>

namespace vpx::renderer {

namespace {

struct PrimitiveJob {
    const assets::GltfPrimitive* prim = nullptr;
    glm::mat4 worldTransform{ 1.0f };
    glm::mat3 normalMat{ 1.0f };
    uint32_t materialIndex = 0;
    uint32_t meshletFlags = 0;
    bool isAlphaMask = false;
    bool materialHasNormalTex = false;
};

struct PrimitiveBakeResult {
    MeshletData data;
    bool isAlphaMask = false;
    glm::vec3 minBound{ std::numeric_limits<float>::max() };
    glm::vec3 maxBound{ std::numeric_limits<float>::lowest() };
};

struct PrimOffsets {
    uint32_t vertexBase = 0;
    uint32_t meshletBase = 0;
    uint32_t meshletVertexBase = 0;
    uint32_t meshletTriangleBase = 0;
};

// Zero-padding 28-byte POD so meshopt_generateVertexRemap memcmp/hashing is 100% deterministic
struct CornerVertex {
    float pos[3];
    float uv[2];
    uint32_t octNormal;
    uint32_t octTangentAndSign;
};
static_assert(sizeof(CornerVertex) == 28, "CornerVertex must have zero padding bytes for vertex welding");

glm::vec3 SafeNormalize(glm::vec3 v, glm::vec3 fallback) noexcept {
    const float lenSq = glm::dot(v, v);
    return (lenSq > 1e-8f) ? (v * glm::inversesqrt(lenSq)) : fallback;
}

PrimitiveBakeResult BakeSinglePrimitive(
    const PrimitiveJob& job,
    core::JobSystem* singlePrimJobSystem
) noexcept {
    PrimitiveBakeResult out;
    out.isAlphaMask = job.isAlphaMask;

    const auto& srcVerts = job.prim->vertices;
    const auto& srcIndices = job.prim->indices;
    if (srcVerts.empty() || srcIndices.empty()) {
        return out;
    }

    const glm::mat3 upper3x3(job.worldTransform);
    const float handednessFlip = (glm::determinant(upper3x3) < 0.0f) ? -1.0f : 1.0f;

    std::vector<VertexPosition> positions;
    std::vector<VertexAttribute> attributes;
    std::vector<uint32_t> remappedIndices;
    std::span<const uint32_t> finalIndices = srcIndices;

    if (!job.prim->hasTangents && job.materialHasNormalTex) {
        // Generate per-corner tangents via meshoptimizer, expand corners, then re-weld identical vertices
        std::vector<float> cornerTangents(srcIndices.size() * 4u, 0.0f);
        meshopt_generateTangents(
            cornerTangents.data(),
            srcIndices.data(),
            srcIndices.size(),
            &srcVerts[0].position[0],
            srcVerts.size(),
            sizeof(assets::GltfVertex),
            &srcVerts[0].normal[0],
            sizeof(assets::GltfVertex),
            &srcVerts[0].uv[0],
            sizeof(assets::GltfVertex),
            0u
        );

        std::vector<CornerVertex> corners(srcIndices.size());
        for (size_t c = 0; c < srcIndices.size(); ++c) {
            const auto& v = srcVerts[srcIndices[c]];
            const glm::vec3 pos3(job.worldTransform * glm::vec4(v.position[0], v.position[1], v.position[2], 1.0f));
            out.minBound = glm::min(out.minBound, pos3);
            out.maxBound = glm::max(out.maxBound, pos3);

            const glm::vec3 worldNorm = SafeNormalize(
                job.normalMat * glm::vec3(v.normal[0], v.normal[1], v.normal[2]),
                glm::vec3(0.0f, 1.0f, 0.0f)
            );
            const glm::vec3 rawTan(
                cornerTangents[c * 4u + 0u],
                cornerTangents[c * 4u + 1u],
                cornerTangents[c * 4u + 2u]
            );
            const float rawSign = (cornerTangents[c * 4u + 3u] < 0.0f) ? -1.0f : 1.0f;
            const glm::vec3 worldTan = SafeNormalize(upper3x3 * rawTan, BranchlessONBTangent(worldNorm));

            corners[c] = CornerVertex{
                .pos = { pos3.x, pos3.y, pos3.z },
                .uv = { v.uv[0], v.uv[1] },
                .octNormal = EncodeOctNormal(worldNorm),
                .octTangentAndSign = EncodeOctTangent(worldTan, rawSign * handednessFlip)
            };
        }

        std::vector<unsigned int> remap(corners.size());
        const size_t uniqueCount = meshopt_generateVertexRemap(
            remap.data(),
            nullptr,
            corners.size(),
            corners.data(),
            corners.size(),
            sizeof(CornerVertex)
        );

        std::vector<CornerVertex> welded(uniqueCount);
        meshopt_remapVertexBuffer(welded.data(), corners.data(), corners.size(), sizeof(CornerVertex), remap.data());

        remappedIndices.resize(corners.size());
        meshopt_remapIndexBuffer(remappedIndices.data(), nullptr, corners.size(), remap.data());

        positions.resize(uniqueCount);
        attributes.resize(uniqueCount);
        for (size_t i = 0; i < uniqueCount; ++i) {
            positions[i] = VertexPosition{ { welded[i].pos[0], welded[i].pos[1], welded[i].pos[2] } };
            attributes[i] = VertexAttribute{
                .uv = { welded[i].uv[0], welded[i].uv[1] },
                .octNormal = welded[i].octNormal,
                .octTangentAndSign = welded[i].octTangentAndSign
            };
        }
        finalIndices = remappedIndices;
    } else {
        positions.resize(srcVerts.size());
        attributes.resize(srcVerts.size());

        for (size_t i = 0; i < srcVerts.size(); ++i) {
            const auto& v = srcVerts[i];
            const glm::vec3 pos3(job.worldTransform * glm::vec4(v.position[0], v.position[1], v.position[2], 1.0f));
            out.minBound = glm::min(out.minBound, pos3);
            out.maxBound = glm::max(out.maxBound, pos3);

            const glm::vec3 worldNorm = SafeNormalize(
                job.normalMat * glm::vec3(v.normal[0], v.normal[1], v.normal[2]),
                glm::vec3(0.0f, 1.0f, 0.0f)
            );
            glm::vec3 worldTan;
            float tanSign = 1.0f;
            if (job.prim->hasTangents) {
                worldTan = SafeNormalize(
                    upper3x3 * glm::vec3(v.tangent[0], v.tangent[1], v.tangent[2]),
                    BranchlessONBTangent(worldNorm)
                );
                tanSign = (v.tangent[3] < 0.0f ? -1.0f : 1.0f) * handednessFlip;
            } else {
                worldTan = BranchlessONBTangent(worldNorm);
                tanSign = handednessFlip;
            }

            positions[i] = VertexPosition{ { pos3.x, pos3.y, pos3.z } };
            attributes[i] = VertexAttribute{
                .uv = { v.uv[0], v.uv[1] },
                .octNormal = EncodeOctNormal(worldNorm),
                .octTangentAndSign = EncodeOctTangent(worldTan, tanSign)
            };
        }
    }

    out.data = MeshletBuilder::BuildMeshlets(
        std::move(positions),
        std::move(attributes),
        finalIndices,
        job.materialIndex,
        job.meshletFlags,
        k_MaxMeshletVertices,
        k_MaxMeshletTriangles,
        0.5f,
        singlePrimJobSystem,
        false
    );
    return out;
}

[[nodiscard]] std::expected<std::unique_ptr<rhi::Buffer>, MeshletModelError>
CreateDeviceStorageBuffer(
    const rhi::Context& context,
    size_t bytes,
    std::string_view name
) noexcept {
    if (bytes == 0) {
        return std::unexpected(MeshletModelError::EmptyGeometry);
    }

    auto res = rhi::Buffer::Create({
        .context = &context,
        .size = bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .memoryType = rhi::BufferMemoryType::DeviceLocal,
        .debugName = name
    });
    if (!res.has_value()) {
        VPX_LOG_ERROR(Render, "Failed to create DeviceLocal GPU buffer '{}': {}",
                      name, rhi::BufferErrorToString(res.error()));
        return std::unexpected(MeshletModelError::BufferAllocationFailed);
    }
    return std::move(res.value());
}

} // namespace

std::string_view MeshletModelErrorToString(MeshletModelError error) noexcept {
    switch (error) {
        case MeshletModelError::GltfLoadingFailed:      return "Failed to load glTF file";
        case MeshletModelError::EmptyGeometry:          return "Model contains no valid vertices or indices";
        case MeshletModelError::BufferAllocationFailed: return "Failed to allocate GPU meshlet buffers";
        case MeshletModelError::TransferFailed:         return "Failed to upload meshlet buffers via TransferManager";
    }
    return "Unknown MeshletModel Error";
}

MeshletModel::MeshletModel(PrivateToken) noexcept {}

MeshletModel::MeshletModel(MeshletModel&& other) noexcept
    : m_context(other.m_context)
    , m_vertexPositionBuffer(std::move(other.m_vertexPositionBuffer))
    , m_vertexAttributeBuffer(std::move(other.m_vertexAttributeBuffer))
    , m_meshletBuffer(std::move(other.m_meshletBuffer))
    , m_meshletVerticesBuffer(std::move(other.m_meshletVerticesBuffer))
    , m_meshletTrianglesBuffer(std::move(other.m_meshletTrianglesBuffer))
    , m_meshletBoundsBuffer(std::move(other.m_meshletBoundsBuffer))
    , m_materialBuffer(std::move(other.m_materialBuffer))
    , m_textures(std::move(other.m_textures))
    , m_totalMeshlets(other.m_totalMeshlets)
    , m_opaqueMeshletCount(other.m_opaqueMeshletCount)
    , m_maskMeshletCount(other.m_maskMeshletCount)
    , m_totalVertices(other.m_totalVertices)
    , m_totalTriangles(other.m_totalTriangles)
    , m_materialCount(other.m_materialCount)
    , m_boundingCenter(other.m_boundingCenter)
    , m_boundingRadius(other.m_boundingRadius)
    , m_debugName(std::move(other.m_debugName)) {

    other.m_context = nullptr;
    other.m_totalMeshlets = 0;
    other.m_opaqueMeshletCount = 0;
    other.m_maskMeshletCount = 0;
    other.m_totalVertices = 0;
    other.m_totalTriangles = 0;
    other.m_materialCount = 0;
    other.m_boundingCenter = glm::vec3(0.0f);
    other.m_boundingRadius = 0.0f;
}

MeshletModel& MeshletModel::operator=(MeshletModel&& other) noexcept {
    if (this != &other) {
        Destroy();
        m_context = other.m_context;
        m_vertexPositionBuffer = std::move(other.m_vertexPositionBuffer);
        m_vertexAttributeBuffer = std::move(other.m_vertexAttributeBuffer);
        m_meshletBuffer = std::move(other.m_meshletBuffer);
        m_meshletVerticesBuffer = std::move(other.m_meshletVerticesBuffer);
        m_meshletTrianglesBuffer = std::move(other.m_meshletTrianglesBuffer);
        m_meshletBoundsBuffer = std::move(other.m_meshletBoundsBuffer);
        m_materialBuffer = std::move(other.m_materialBuffer);
        m_textures = std::move(other.m_textures);
        m_totalMeshlets = other.m_totalMeshlets;
        m_opaqueMeshletCount = other.m_opaqueMeshletCount;
        m_maskMeshletCount = other.m_maskMeshletCount;
        m_totalVertices = other.m_totalVertices;
        m_totalTriangles = other.m_totalTriangles;
        m_materialCount = other.m_materialCount;
        m_boundingCenter = other.m_boundingCenter;
        m_boundingRadius = other.m_boundingRadius;
        m_debugName = std::move(other.m_debugName);

        other.m_context = nullptr;
        other.m_totalMeshlets = 0;
        other.m_opaqueMeshletCount = 0;
        other.m_maskMeshletCount = 0;
        other.m_totalVertices = 0;
        other.m_totalTriangles = 0;
        other.m_materialCount = 0;
        other.m_boundingCenter = glm::vec3(0.0f);
        other.m_boundingRadius = 0.0f;
    }
    return *this;
}

void MeshletModel::Destroy() noexcept {
    m_textures.clear();
    m_materialBuffer.reset();
    m_vertexPositionBuffer.reset();
    m_vertexAttributeBuffer.reset();
    m_meshletBuffer.reset();
    m_meshletVerticesBuffer.reset();
    m_meshletTrianglesBuffer.reset();
    m_meshletBoundsBuffer.reset();
    m_totalMeshlets = 0;
    m_opaqueMeshletCount = 0;
    m_maskMeshletCount = 0;
    m_totalVertices = 0;
    m_totalTriangles = 0;
    m_materialCount = 0;
    m_boundingCenter = glm::vec3(0.0f);
    m_boundingRadius = 0.0f;
    m_context = nullptr;
}

std::expected<BakedMeshletScene, MeshletModelError>
MeshletModel::BakeFromFile(
    const std::filesystem::path& gltfPath,
    core::JobSystem* jobSystem,
    bool allowBlockCompression
) noexcept {
    VPX_PROFILE_ZONE_COLOR("MeshletModel::BakeFromFile", ::vpx::profile_color::GpuMesh);

    auto gltfRes = assets::GltfLoader::LoadFromFile(gltfPath);
    if (!gltfRes.has_value()) {
        VPX_LOG_ERROR(Render, "Failed to load glTF file '{}': {}",
                      gltfPath.string(), assets::GltfErrorToString(gltfRes.error()));
        return std::unexpected(MeshletModelError::GltfLoadingFailed);
    }

    const auto& gltfModel = gltfRes.value();

    BakedMeshletScene scene;
    scene.debugName = gltfPath.stem().string();

    // 1 & 2. Build GpuMaterial[] and decode deduplicated textures in parallel
    BakeMaterialsAndTextures(gltfModel, jobSystem, allowBlockCompression, scene);

    // 3. Collect Primitive Jobs with Material Index & Alpha Partition Flags
    std::vector<PrimitiveJob> primJobs;
    for (const auto& node : gltfModel.nodes) {
        if (node.meshIndex < 0 || static_cast<size_t>(node.meshIndex) >= gltfModel.meshes.size()) {
            continue;
        }
        const glm::mat3 upper3x3(node.worldTransform);
        const glm::mat3 normalMat = (std::abs(glm::determinant(upper3x3)) > 1e-8f)
            ? glm::transpose(glm::inverse(upper3x3))
            : glm::mat3(1.0f);
        for (const auto& prim : gltfModel.meshes[node.meshIndex].primitives) {
            if (prim.vertices.empty() || prim.indices.empty()) {
                continue;
            }
            const uint32_t matIdx = (prim.materialIndex >= 0 &&
                                     static_cast<size_t>(prim.materialIndex) < gltfModel.materials.size())
                ? static_cast<uint32_t>(prim.materialIndex + 1)
                : 0u;

            uint32_t flags = 0;
            bool isMask = false;
            bool hasNormalTex = false;
            if (matIdx > 0) {
                const auto& mat = gltfModel.materials[matIdx - 1u];
                if (mat.alphaMode == assets::GltfAlphaMode::Mask) {
                    flags |= MeshletFlags::k_AlphaMask;
                    isMask = true;
                }
                if (mat.doubleSided) {
                    flags |= MeshletFlags::k_DoubleSided;
                }
                hasNormalTex = (mat.normalTexture >= 0);
            }

            primJobs.push_back(PrimitiveJob{
                .prim = &prim,
                .worldTransform = node.worldTransform,
                .normalMat = normalMat,
                .materialIndex = matIdx,
                .meshletFlags = flags,
                .isAlphaMask = isMask,
                .materialHasNormalTex = hasNormalTex
            });
        }
    }

    if (primJobs.empty()) {
        VPX_LOG_WARN(Render, "glTF file '{}' had no valid primitives, falling back to procedural sphere",
                     gltfPath.string());
        scene.meshletData = MeshletBuilder::CreateSphereMesh(1.0f, 48, 24);
        scene.opaqueMeshletCount = static_cast<uint32_t>(scene.meshletData.meshlets.size());
        scene.maskMeshletCount = 0;
        scene.boundingCenter = glm::vec3(0.0f);
        scene.boundingRadius = 1.0f;
        return scene;
    }

    // Partition OPAQUE before MASK, and LPT-sort descending within each bucket
    std::ranges::sort(primJobs, [](const PrimitiveJob& a, const PrimitiveJob& b) {
        if (a.isAlphaMask != b.isAlphaMask) {
            return !a.isAlphaMask; // OPAQUE first, MASK second
        }
        return a.prim->indices.size() > b.prim->indices.size();
    });

    const size_t primCount = primJobs.size();
    std::vector<PrimitiveBakeResult> results(primCount);

    if (jobSystem != nullptr && primCount > 1) {
        jobSystem->ParallelFor(
            static_cast<uint32_t>(primCount),
            1u,
            [&](uint32_t start, uint32_t end, uint32_t) noexcept {
                for (uint32_t i = start; i < end; ++i) {
                    results[i] = BakeSinglePrimitive(primJobs[i], nullptr);
                }
            }
        );
    } else {
        core::JobSystem* singlePrimJs = (primCount == 1) ? jobSystem : nullptr;
        for (size_t i = 0; i < primCount; ++i) {
            results[i] = BakeSinglePrimitive(primJobs[i], singlePrimJs);
        }
    }

    // 4. Single-threaded prefix-sum for exact final offsets (preserving OPAQUE | MASK contiguous buckets)
    std::vector<PrimOffsets> offsets(primCount);
    uint32_t totalVertices = 0;
    uint32_t totalMeshlets = 0;
    uint32_t opaqueMeshlets = 0;
    uint32_t maskMeshlets = 0;
    uint32_t totalMeshletVertices = 0;
    uint32_t totalMeshletTriangles = 0;

    glm::vec3 globalMin(std::numeric_limits<float>::max());
    glm::vec3 globalMax(std::numeric_limits<float>::lowest());

    for (size_t i = 0; i < primCount; ++i) {
        const auto& r = results[i];
        offsets[i] = PrimOffsets{
            .vertexBase = totalVertices,
            .meshletBase = totalMeshlets,
            .meshletVertexBase = totalMeshletVertices,
            .meshletTriangleBase = totalMeshletTriangles
        };

        if (r.data.meshlets.empty()) {
            continue;
        }

        VPX_ASSERT((r.data.meshletTriangles.size() % 4u) == 0u,
                   "Primitive meshletTriangles byte size must be 4-byte aligned");

        const uint32_t mCount = static_cast<uint32_t>(r.data.meshlets.size());
        totalVertices += static_cast<uint32_t>(r.data.positions.size());
        totalMeshlets += mCount;
        if (r.isAlphaMask) {
            maskMeshlets += mCount;
        } else {
            opaqueMeshlets += mCount;
        }
        totalMeshletVertices += static_cast<uint32_t>(r.data.meshletVertices.size());
        totalMeshletTriangles += static_cast<uint32_t>(r.data.meshletTriangles.size());

        globalMin = glm::min(globalMin, r.minBound);
        globalMax = glm::max(globalMax, r.maxBound);
    }

    if (totalMeshlets == 0) {
        VPX_LOG_ERROR(Render, "BakeFromFile produced 0 meshlets for '{}'", gltfPath.string());
        return std::unexpected(MeshletModelError::EmptyGeometry);
    }

    scene.opaqueMeshletCount = opaqueMeshlets;
    scene.maskMeshletCount = maskMeshlets;
    scene.meshletData.positions.resize(totalVertices);
    scene.meshletData.attributes.resize(totalVertices);
    scene.meshletData.meshlets.resize(totalMeshlets);
    scene.meshletData.bounds.resize(totalMeshlets);
    scene.meshletData.meshletVertices.resize(totalMeshletVertices);
    scene.meshletData.meshletTriangles.resize(totalMeshletTriangles);

    auto stitchPrimitive = [&](size_t i) noexcept {
        const auto& r = results[i];
        if (r.data.meshlets.empty()) {
            return;
        }
        const PrimOffsets& off = offsets[i];

        std::memcpy(
            scene.meshletData.positions.data() + off.vertexBase,
            r.data.positions.data(),
            r.data.positions.size() * sizeof(VertexPosition)
        );
        std::memcpy(
            scene.meshletData.attributes.data() + off.vertexBase,
            r.data.attributes.data(),
            r.data.attributes.size() * sizeof(VertexAttribute)
        );
        std::memcpy(
            scene.meshletData.bounds.data() + off.meshletBase,
            r.data.bounds.data(),
            r.data.bounds.size() * sizeof(MeshletBounds)
        );
        std::memcpy(
            scene.meshletData.meshletTriangles.data() + off.meshletTriangleBase,
            r.data.meshletTriangles.data(),
            r.data.meshletTriangles.size() * sizeof(uint8_t)
        );

        for (size_t j = 0; j < r.data.meshletVertices.size(); ++j) {
            scene.meshletData.meshletVertices[off.meshletVertexBase + j] =
                off.vertexBase + r.data.meshletVertices[j];
        }

        for (size_t m = 0; m < r.data.meshlets.size(); ++m) {
            const Meshlet& src = r.data.meshlets[m];
            scene.meshletData.meshlets[off.meshletBase + m] = Meshlet{
                .vertexOffset = off.meshletVertexBase + src.vertexOffset,
                .triangleOffset = off.meshletTriangleBase + src.triangleOffset,
                .packedCountsAndMaterial = src.packedCountsAndMaterial,
                .flags = src.flags
            };
        }
    };

    if (jobSystem != nullptr && primCount >= 32) {
        jobSystem->ParallelFor(
            static_cast<uint32_t>(primCount),
            16u,
            [&](uint32_t start, uint32_t end, uint32_t) noexcept {
                for (uint32_t i = start; i < end; ++i) {
                    stitchPrimitive(i);
                }
            }
        );
    } else {
        for (size_t i = 0; i < primCount; ++i) {
            stitchPrimitive(i);
        }
    }

    scene.boundingCenter = (globalMin + globalMax) * 0.5f;
    scene.boundingRadius = std::max(glm::length(globalMax - scene.boundingCenter), 0.5f);

    VPX_LOG_INFO(Render, "Baked '{}': {} primitives -> {} meshlets ({} opaque, {} mask), {} vertices, {} materials, {} textures",
                 scene.debugName, primCount, totalMeshlets, opaqueMeshlets, maskMeshlets,
                 totalVertices, scene.materials.size(), scene.textures.size());
    return scene;
}

std::expected<ModelUploadResult, MeshletModelError>
MeshletModel::CreateFromBakedScene(
    const rhi::Context& context,
    rhi::TransferManager& transferManager,
    rhi::BindlessHeap* bindlessHeap,
    const BakedMeshletScene& baked
) noexcept {
    VPX_PROFILE_ZONE_COLOR("MeshletModel::CreateFromBakedScene", ::vpx::profile_color::GpuMesh);

    if (baked.meshletData.positions.empty() || baked.meshletData.meshlets.empty()) {
        VPX_LOG_ERROR(Render, "CreateFromBakedScene failed: Empty meshlet data");
        return std::unexpected(MeshletModelError::EmptyGeometry);
    }

    auto model = std::make_unique<MeshletModel>(PrivateToken{});
    model->m_context = &context;
    model->m_debugName = baked.debugName;
    model->m_boundingCenter = baked.boundingCenter;
    model->m_boundingRadius = baked.boundingRadius;
    model->m_opaqueMeshletCount = baked.opaqueMeshletCount;
    model->m_maskMeshletCount = baked.maskMeshletCount;

    std::vector<GpuMaterial> resolvedMaterials = baked.materials;
    if (resolvedMaterials.empty()) {
        resolvedMaterials.push_back(GpuMaterial{});
    }

    auto imgReceiptRes = model->UploadAndRegisterTextures(
        context, transferManager, bindlessHeap, baked, resolvedMaterials
    );
    if (!imgReceiptRes.has_value()) {
        return std::unexpected(imgReceiptRes.error());
    }
    rhi::ImageTransferReceipt imgReceipt = std::move(imgReceiptRes.value());

    auto receiptRes = model->UploadGpuBuffers(context, transferManager, baked.meshletData, resolvedMaterials);
    if (!receiptRes.has_value()) {
        if (imgReceipt.timelineValue > 0) {
            transferManager.WaitUntilComplete(imgReceipt.timelineValue);
        }
        if (bindlessHeap != nullptr) {
            model->RetireTextures(*bindlessHeap, 0);
        }
        return std::unexpected(receiptRes.error());
    }

    VPX_LOG_INFO(Render, "Uploaded model '{}': {} meshlets ({} opaque, {} mask), {} vertices, {} materials, {} GPU textures",
                 model->m_debugName,
                 model->m_totalMeshlets,
                 model->m_opaqueMeshletCount,
                 model->m_maskMeshletCount,
                 model->m_totalVertices,
                 model->m_materialCount,
                 model->m_textures.size());

    return ModelUploadResult{
        .model = std::move(model),
        .receipt = std::move(receiptRes.value()),
        .imageReceipt = std::move(imgReceipt)
    };
}

std::expected<ModelUploadResult, MeshletModelError>
MeshletModel::CreateFromData(
    const rhi::Context& context,
    rhi::TransferManager& transferManager,
    const MeshletData& data,
    std::string_view debugName
) noexcept {
    VPX_PROFILE_ZONE_COLOR("MeshletModel::CreateFromData", ::vpx::profile_color::GpuMesh);

    if (data.positions.empty() || data.meshlets.empty()) {
        VPX_LOG_ERROR(Render, "CreateFromData failed: Empty meshlet data provided");
        return std::unexpected(MeshletModelError::EmptyGeometry);
    }

    auto model = std::make_unique<MeshletModel>(PrivateToken{});
    model->m_context = &context;
    model->m_debugName = debugName;
    model->m_opaqueMeshletCount = static_cast<uint32_t>(data.meshlets.size());
    model->m_maskMeshletCount = 0;

    const std::array<GpuMaterial, 1> defaultMat = { GpuMaterial{} };
    auto receiptRes = model->UploadGpuBuffers(context, transferManager, data, defaultMat);
    if (!receiptRes.has_value()) {
        return std::unexpected(receiptRes.error());
    }

    return ModelUploadResult{
        .model = std::move(model),
        .receipt = std::move(receiptRes.value()),
        .imageReceipt = {}
    };
}

std::expected<ModelUploadResult, MeshletModelError>
MeshletModel::LoadFromFile(
    const rhi::Context& context,
    rhi::TransferManager& transferManager,
    rhi::BindlessHeap* bindlessHeap,
    const std::filesystem::path& gltfPath,
    core::JobSystem* jobSystem
) noexcept {
    VPX_PROFILE_ZONE_COLOR("MeshletModel::LoadFromFile", ::vpx::profile_color::GpuMesh);

    auto bakedRes = BakeFromFile(gltfPath, jobSystem, context.GetGpuInfo().textureCompressionBC);
    if (!bakedRes.has_value()) {
        return std::unexpected(bakedRes.error());
    }

    auto uploadRes = CreateFromBakedScene(context, transferManager, bindlessHeap, bakedRes.value());
    if (!uploadRes.has_value()) {
        return std::unexpected(uploadRes.error());
    }

    const uint64_t waitTimeline = std::max(
        uploadRes->receipt.timelineValue,
        uploadRes->imageReceipt.timelineValue
    );
    if (waitTimeline > 0) {
        transferManager.WaitUntilComplete(waitTimeline);
    }
    return uploadRes;
}

std::expected<rhi::TransferReceipt, MeshletModelError>
MeshletModel::UploadGpuBuffers(
    const rhi::Context& context,
    rhi::TransferManager& transferManager,
    const MeshletData& data,
    std::span<const GpuMaterial> materials
) noexcept {
    VPX_PROFILE_ZONE_COLOR("MeshletModel::UploadGpuBuffers", ::vpx::profile_color::GpuMesh);

    m_totalMeshlets = static_cast<uint32_t>(data.meshlets.size());
    m_totalVertices = static_cast<uint32_t>(data.positions.size());
    m_materialCount = static_cast<uint32_t>(materials.size());
    uint32_t totalTriangles = 0;
    for (const auto& meshlet : data.meshlets) {
        totalTriangles += meshlet.GetTriangleCount();
    }
    m_totalTriangles = totalTriangles;

    if (m_boundingRadius <= 0.0f) {
        glm::vec3 minBound(std::numeric_limits<float>::max());
        glm::vec3 maxBound(std::numeric_limits<float>::lowest());
        for (const auto& v : data.positions) {
            glm::vec3 p(v.position[0], v.position[1], v.position[2]);
            minBound = glm::min(minBound, p);
            maxBound = glm::max(maxBound, p);
        }
        m_boundingCenter = (minBound + maxBound) * 0.5f;
        m_boundingRadius = std::max(glm::length(maxBound - m_boundingCenter), 0.5f);
    }

    const size_t posBytes = data.positions.size() * sizeof(VertexPosition);
    const size_t attrBytes = data.attributes.size() * sizeof(VertexAttribute);
    const size_t meshletBytes = data.meshlets.size() * sizeof(Meshlet);
    const size_t meshletVertexBytes = data.meshletVertices.size() * sizeof(uint32_t);
    const size_t meshletTriangleBytes = data.meshletTriangles.size() * sizeof(uint8_t);
    const size_t boundsBytes = data.bounds.size() * sizeof(MeshletBounds);
    const size_t materialBytes = materials.size() * sizeof(GpuMaterial);

    if (auto res = CreateDeviceStorageBuffer(context, posBytes, "Meshlet_VertexPositionBuffer"); res) {
        m_vertexPositionBuffer = std::move(*res);
    } else return std::unexpected(res.error());

    if (auto res = CreateDeviceStorageBuffer(context, attrBytes, "Meshlet_VertexAttributeBuffer"); res) {
        m_vertexAttributeBuffer = std::move(*res);
    } else return std::unexpected(res.error());

    if (auto res = CreateDeviceStorageBuffer(context, meshletBytes, "Meshlet_DescriptorBuffer"); res) {
        m_meshletBuffer = std::move(*res);
    } else return std::unexpected(res.error());

    if (auto res = CreateDeviceStorageBuffer(context, meshletVertexBytes, "Meshlet_VerticesIndexBuffer"); res) {
        m_meshletVerticesBuffer = std::move(*res);
    } else return std::unexpected(res.error());

    if (auto res = CreateDeviceStorageBuffer(context, meshletTriangleBytes, "Meshlet_TrianglesMicroIndexBuffer"); res) {
        m_meshletTrianglesBuffer = std::move(*res);
    } else return std::unexpected(res.error());

    if (auto res = CreateDeviceStorageBuffer(context, boundsBytes, "Meshlet_BoundsBuffer"); res) {
        m_meshletBoundsBuffer = std::move(*res);
    } else return std::unexpected(res.error());

    if (auto res = CreateDeviceStorageBuffer(context, materialBytes, "Meshlet_MaterialBuffer"); res) {
        m_materialBuffer = std::move(*res);
    } else return std::unexpected(res.error());

    const std::array<rhi::BufferUploadDesc, 7> uploads = {{
        { m_vertexPositionBuffer->GetHandle(),   data.positions.data(),        posBytes,             0 },
        { m_vertexAttributeBuffer->GetHandle(),  data.attributes.data(),       attrBytes,            0 },
        { m_meshletBuffer->GetHandle(),          data.meshlets.data(),         meshletBytes,         0 },
        { m_meshletVerticesBuffer->GetHandle(),  data.meshletVertices.data(),  meshletVertexBytes,   0 },
        { m_meshletTrianglesBuffer->GetHandle(), data.meshletTriangles.data(), meshletTriangleBytes, 0 },
        { m_meshletBoundsBuffer->GetHandle(),    data.bounds.data(),           boundsBytes,          0 },
        { m_materialBuffer->GetHandle(),         materials.data(),             materialBytes,        0 }
    }};

    auto transferRes = transferManager.UploadBuffers(uploads);
    if (!transferRes.has_value()) {
        VPX_LOG_ERROR(Render, "TransferManager::UploadBuffers failed for '{}': {}",
                      m_debugName, rhi::TransferErrorToString(transferRes.error()));
        return std::unexpected(MeshletModelError::TransferFailed);
    }

    return std::move(transferRes.value());
}

} // End of namespace vpx::renderer
