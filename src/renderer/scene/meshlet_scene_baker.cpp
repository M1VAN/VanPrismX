#include "renderer/scene/meshlet_scene_baker.h"

#include "assets/loaders/gltf_loader.h"
#include "core/assert.h"
#include "core/logging.h"
#include "core/profiler.h"
#include "core/threading/job_system.h"
#include "rhi/pipeline/bindless_heap.h"

#include <meshoptimizer.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <ranges>
#include <unordered_map>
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

struct TextureCacheKey {
    int32_t imageIndex = -1;
    assets::TextureSemantic semantic = assets::TextureSemantic::ColorSrgb;

    bool operator==(const TextureCacheKey&) const noexcept = default;
};

struct TextureCacheKeyHash {
    size_t operator()(const TextureCacheKey& k) const noexcept {
        return (static_cast<size_t>(k.imageIndex) << 2u) ^ static_cast<size_t>(k.semantic);
    }
};

[[nodiscard]] glm::vec3 SafeNormalize(glm::vec3 v, glm::vec3 fallback) noexcept {
    const float lenSq = glm::dot(v, v);
    return (lenSq > 1e-8f) ? (v * glm::inversesqrt(lenSq)) : fallback;
}

[[nodiscard]] uint32_t MapGltfSamplerPreset(const assets::GltfModel& model, int32_t textureIdx) noexcept {
    if (textureIdx < 0 || static_cast<size_t>(textureIdx) >= model.textures.size()) {
        return static_cast<uint32_t>(rhi::SamplerPreset::LinearRepeatAniso16);
    }
    const int32_t samplerIdx = model.textures[textureIdx].samplerIndex;
    if (samplerIdx < 0 || static_cast<size_t>(samplerIdx) >= model.samplers.size()) {
        return static_cast<uint32_t>(rhi::SamplerPreset::LinearRepeatAniso16);
    }
    const auto& s = model.samplers[samplerIdx];
    if (s.nearestFilter) {
        return static_cast<uint32_t>(rhi::SamplerPreset::NearestRepeat);
    }
    if (s.wrapS == assets::GltfWrapMode::ClampToEdge && s.wrapT == assets::GltfWrapMode::ClampToEdge) {
        return static_cast<uint32_t>(rhi::SamplerPreset::LinearClampAniso16);
    }
    if (s.wrapS == assets::GltfWrapMode::MirroredRepeat || s.wrapT == assets::GltfWrapMode::MirroredRepeat) {
        return static_cast<uint32_t>(rhi::SamplerPreset::LinearMirrorAniso16);
    }
    return static_cast<uint32_t>(rhi::SamplerPreset::LinearRepeatAniso16);
}

[[nodiscard]] PrimitiveBakeResult BakeSinglePrimitive(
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
            remap.data(), nullptr, corners.size(), corners.data(), corners.size(), sizeof(CornerVertex)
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

} // namespace

std::string_view MeshletBakeErrorToString(MeshletBakeError error) noexcept {
    switch (error) {
        case MeshletBakeError::GltfLoadingFailed: return "Failed to load glTF file";
        case MeshletBakeError::EmptyGeometry:     return "Model contains no valid vertices or indices";
    }
    return "Unknown MeshletBake Error";
}

void MeshletSceneBaker::BakeMaterialsAndTextures(
    const assets::GltfModel& gltfModel,
    core::JobSystem* jobSystem,
    bool allowBlockCompression,
    BakedMeshletScene& outScene
) noexcept {
    VPX_PROFILE_ZONE_COLOR("MeshletSceneBaker::BakeMaterialsAndTextures", ::vpx::profile_color::k_Compute);

    // Index 0 = permanent default PBR material
    outScene.materials.reserve(gltfModel.materials.size() + 1u);
    outScene.materials.push_back(GpuMaterial{});

    std::unordered_map<TextureCacheKey, uint32_t, TextureCacheKeyHash> texCache;
    std::vector<assets::TextureSourceDesc> decodeSources;

    auto registerTex = [&](uint32_t matIdx, MaterialTextureChannel ch, int32_t gltfTexIdx, assets::TextureSemantic sem) {
        if (gltfTexIdx < 0 || static_cast<size_t>(gltfTexIdx) >= gltfModel.textures.size()) {
            return;
        }
        const int32_t imgIdx = gltfModel.textures[gltfTexIdx].imageIndex;
        if (imgIdx < 0 || static_cast<size_t>(imgIdx) >= gltfModel.images.size()) {
            return;
        }
        const TextureCacheKey key{ imgIdx, sem };
        auto it = texCache.find(key);
        uint32_t bakedIdx = 0;
        if (it != texCache.end()) {
            bakedIdx = it->second;
        } else {
            bakedIdx = static_cast<uint32_t>(decodeSources.size());
            texCache.emplace(key, bakedIdx);
            const auto& imgSrc = gltfModel.images[imgIdx];
            decodeSources.push_back(assets::TextureSourceDesc{
                .debugName = imgSrc.debugName,
                .filePath = imgSrc.filePath,
                .encodedBytes = imgSrc.encodedBytes,
                .semantic = sem
            });
        }
        outScene.textureRefs.push_back(MaterialTextureRef{
            .materialIndex = matIdx,
            .channel = ch,
            .bakedTextureIndex = bakedIdx
        });
    };

    for (size_t m = 0; m < gltfModel.materials.size(); ++m) {
        const auto& srcMat = gltfModel.materials[m];
        const uint32_t dstMatIdx = static_cast<uint32_t>(m + 1u);

        GpuMaterial dstMat{};
        dstMat.baseColorFactor = srcMat.baseColorFactor;
        dstMat.emissiveFactor = srcMat.emissiveFactor;
        dstMat.metallicFactor = srcMat.metallicFactor;
        dstMat.roughnessFactor = srcMat.roughnessFactor;
        dstMat.normalScale = srcMat.normalScale;
        dstMat.occlusionStrength = srcMat.occlusionStrength;
        dstMat.alphaCutoff = srcMat.alphaCutoff;
        dstMat.uvOffset = srcMat.uvOffset;
        dstMat.uvScale = srcMat.uvScale;
        dstMat.uvRotation = srcMat.uvRotation;
        dstMat.ior = srcMat.ior;
        dstMat.samplerIdx = MapGltfSamplerPreset(
            gltfModel,
            srcMat.baseColorTexture >= 0 ? srcMat.baseColorTexture : srcMat.normalTexture
        );
        if (srcMat.alphaMode == assets::GltfAlphaMode::Mask) dstMat.flags |= material_flags::k_AlphaMask;
        if (srcMat.doubleSided) dstMat.flags |= material_flags::k_DoubleSided;
        if (srcMat.unlit) dstMat.flags |= material_flags::k_Unlit;

        registerTex(dstMatIdx, MaterialTextureChannel::BaseColor, srcMat.baseColorTexture, assets::TextureSemantic::ColorSrgb);
        registerTex(dstMatIdx, MaterialTextureChannel::Normal, srcMat.normalTexture, assets::TextureSemantic::NormalMap);
        registerTex(
            dstMatIdx,
            MaterialTextureChannel::Orm,
            srcMat.metallicRoughnessTexture >= 0 ? srcMat.metallicRoughnessTexture : srcMat.occlusionTexture,
            assets::TextureSemantic::LinearData
        );
        registerTex(dstMatIdx, MaterialTextureChannel::Emissive, srcMat.emissiveTexture, assets::TextureSemantic::ColorSrgb);

        outScene.materials.push_back(dstMat);
    }

    if (decodeSources.empty()) {
        return;
    }

    auto decodedResults = assets::TextureLoader::LoadBatchParallel(decodeSources, allowBlockCompression, jobSystem);
    outScene.textures.resize(decodeSources.size());
    for (size_t i = 0; i < decodedResults.size(); ++i) {
        outScene.textures[i].debugName = decodeSources[i].debugName;
        if (decodedResults[i].has_value()) {
            outScene.textures[i].decoded = std::move(decodedResults[i].value());
        } else {
            VPX_LOG_WARN(Asset, "Texture '{}' failed to decode ({}), falling back to default slot",
                         decodeSources[i].debugName,
                         assets::TextureLoadErrorToString(decodedResults[i].error()));
            outScene.textures[i].decoded.isMissingFallback = true;
        }
    }
}

std::expected<BakedMeshletScene, MeshletBakeError>
MeshletSceneBaker::BakeFromFile(
    const std::filesystem::path& gltfPath,
    core::JobSystem* jobSystem,
    bool allowBlockCompression
) noexcept {
    VPX_PROFILE_ZONE_COLOR("MeshletSceneBaker::BakeFromFile", ::vpx::profile_color::k_GpuMesh);

    auto gltfRes = assets::GltfLoader::LoadFromFile(gltfPath);
    if (!gltfRes.has_value()) {
        VPX_LOG_ERROR(Render, "Failed to load glTF file '{}': {}",
                      gltfPath.string(), assets::GltfErrorToString(gltfRes.error()));
        return std::unexpected(MeshletBakeError::GltfLoadingFailed);
    }

    const auto& gltfModel = gltfRes.value();

    BakedMeshletScene scene;
    scene.debugName = gltfPath.stem().string();
    BakeMaterialsAndTextures(gltfModel, jobSystem, allowBlockCompression, scene);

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
                    flags |= meshlet_flags::k_AlphaMask;
                    isMask = true;
                }
                if (mat.doubleSided) {
                    flags |= meshlet_flags::k_DoubleSided;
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
        BuildRtGeometryIndices(
            scene.meshletData,
            scene.opaqueMeshletCount,
            scene.rtIndices,
            scene.rtTriMaterials,
            scene.opaqueTriangleCount,
            scene.maskTriangleCount
        );
        scene.boundingCenter = glm::vec3(0.0f);
        scene.boundingRadius = 1.0f;
        return scene;
    }

    // Partition OPAQUE before MASK, and LPT-sort descending within each bucket
    std::ranges::sort(primJobs, [](const PrimitiveJob& a, const PrimitiveJob& b) {
        if (a.isAlphaMask != b.isAlphaMask) {
            return !a.isAlphaMask;
        }
        return a.prim->indices.size() > b.prim->indices.size();
    });

    const size_t primCount = primJobs.size();
    std::vector<PrimitiveBakeResult> results(primCount);

    if (jobSystem != nullptr && primCount > 1) {
        // Fan out per-meshlet optimization/bounds inside each primitive when primCount cannot saturate workers.
        core::JobSystem* innerJs = (primCount < jobSystem->GetTaskThreadCount()) ? jobSystem : nullptr;
        jobSystem->ParallelFor(
            static_cast<uint32_t>(primCount),
            1u,
            [&](uint32_t start, uint32_t end, uint32_t) noexcept {
                for (uint32_t i = start; i < end; ++i) {
                    results[i] = BakeSinglePrimitive(primJobs[i], innerJs);
                }
            }
        );
    } else {
        core::JobSystem* singlePrimJs = (primCount == 1) ? jobSystem : nullptr;
        for (size_t i = 0; i < primCount; ++i) {
            results[i] = BakeSinglePrimitive(primJobs[i], singlePrimJs);
        }
    }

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
        return std::unexpected(MeshletBakeError::EmptyGeometry);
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

        std::memcpy(scene.meshletData.positions.data() + off.vertexBase, r.data.positions.data(), r.data.positions.size() * sizeof(VertexPosition));
        std::memcpy(scene.meshletData.attributes.data() + off.vertexBase, r.data.attributes.data(), r.data.attributes.size() * sizeof(VertexAttribute));
        std::memcpy(scene.meshletData.bounds.data() + off.meshletBase, r.data.bounds.data(), r.data.bounds.size() * sizeof(MeshletBounds));
        std::memcpy(scene.meshletData.meshletTriangles.data() + off.meshletTriangleBase, r.data.meshletTriangles.data(), r.data.meshletTriangles.size() * sizeof(uint8_t));

        for (size_t j = 0; j < r.data.meshletVertices.size(); ++j) {
            scene.meshletData.meshletVertices[off.meshletVertexBase + j] = off.vertexBase + r.data.meshletVertices[j];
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

    BuildRtGeometryIndices(
        scene.meshletData,
        scene.opaqueMeshletCount,
        scene.rtIndices,
        scene.rtTriMaterials,
        scene.opaqueTriangleCount,
        scene.maskTriangleCount
    );

    BuildEmissiveTriangles(
        scene.meshletData,
        scene.materials,
        scene.emissiveTriangles,
        scene.emissiveCdf,
        scene.totalEmissiveFlux
    );

    scene.boundingCenter = (globalMin + globalMax) * 0.5f;
    scene.boundingRadius = std::max(glm::length(globalMax - scene.boundingCenter), 0.5f);

    VPX_LOG_INFO(Render, "Baked '{}': {} primitives -> {} meshlets ({} opaque, {} mask), {} vertices, {} materials, {} textures, {} emissive tris",
                 scene.debugName, primCount, totalMeshlets, opaqueMeshlets, maskMeshlets,
                 totalVertices, scene.materials.size(), scene.textures.size(), scene.emissiveTriangles.size());
    return scene;
}

void BuildRtGeometryIndices(
    const MeshletData& meshletData,
    uint32_t opaqueMeshletCount,
    std::vector<uint32_t>& outRtIndices,
    std::vector<uint32_t>& outRtTriMaterials,
    uint32_t& outOpaqueTris,
    uint32_t& outMaskTris
) noexcept {
    outOpaqueTris = 0;
    outMaskTris = 0;
    const uint32_t totalMeshlets = static_cast<uint32_t>(meshletData.meshlets.size());
    const uint32_t clampedOpaque = std::min(opaqueMeshletCount, totalMeshlets);

    for (uint32_t i = 0; i < clampedOpaque; ++i) {
        outOpaqueTris += meshletData.meshlets[i].GetTriangleCount();
    }
    for (uint32_t i = clampedOpaque; i < totalMeshlets; ++i) {
        outMaskTris += meshletData.meshlets[i].GetTriangleCount();
    }

    const uint32_t totalTris = outOpaqueTris + outMaskTris;
    outRtIndices.resize(static_cast<size_t>(totalTris) * 3u);
    outRtTriMaterials.assign((static_cast<size_t>(totalTris) + 1u) / 2u, 0u);

    uint32_t triCursor = 0;
    for (uint32_t i = 0; i < totalMeshlets; ++i) {
        const Meshlet& m = meshletData.meshlets[i];
        const uint32_t triCount = m.GetTriangleCount();
        const uint32_t matIdx = m.GetMaterialIndex() & 0xFFFFu;
        for (uint32_t t = 0; t < triCount; ++t) {
            const uint32_t microBase = m.triangleOffset + t * 3u;
            const uint32_t g0 = meshletData.meshletVertices[m.vertexOffset + meshletData.meshletTriangles[microBase + 0u]];
            const uint32_t g1 = meshletData.meshletVertices[m.vertexOffset + meshletData.meshletTriangles[microBase + 1u]];
            const uint32_t g2 = meshletData.meshletVertices[m.vertexOffset + meshletData.meshletTriangles[microBase + 2u]];

            const size_t dst = static_cast<size_t>(triCursor) * 3u;
            outRtIndices[dst + 0u] = g0;
            outRtIndices[dst + 1u] = g1;
            outRtIndices[dst + 2u] = g2;

            const size_t wordIdx = static_cast<size_t>(triCursor) >> 1u;
            const uint32_t shift = (triCursor & 1u) * 16u;
            outRtTriMaterials[wordIdx] |= (matIdx << shift);
            ++triCursor;
        }
    }
}

void BuildEmissiveTriangles(
    const MeshletData& meshletData,
    std::span<const GpuMaterial> materials,
    std::vector<GpuEmissiveTriangle>& outTriangles,
    std::vector<float>& outCdf,
    float& outTotalFlux
) noexcept {
    outTriangles.clear();
    outCdf.clear();
    outTotalFlux = 0.0f;
    if (materials.empty()) {
        return;
    }

    constexpr double k_Pi = 3.14159265358979323846;
    double cumulativeFlux = 0.0;
    std::vector<double> rawCdf;

    for (const Meshlet& m : meshletData.meshlets) {
        const uint32_t matIdx = m.GetMaterialIndex();
        if (matIdx >= materials.size()) {
            continue;
        }
        const glm::vec3 emissive = materials[matIdx].emissiveFactor;
        const double lum = 0.2126 * static_cast<double>(emissive.r) +
                           0.7152 * static_cast<double>(emissive.g) +
                           0.0722 * static_cast<double>(emissive.b);
        if (lum <= 1e-6) {
            continue;
        }

        const uint32_t triCount = m.GetTriangleCount();
        for (uint32_t t = 0; t < triCount; ++t) {
            const uint32_t microBase = m.triangleOffset + t * 3u;
            const uint32_t g0 = meshletData.meshletVertices[m.vertexOffset + meshletData.meshletTriangles[microBase + 0u]];
            const uint32_t g1 = meshletData.meshletVertices[m.vertexOffset + meshletData.meshletTriangles[microBase + 1u]];
            const uint32_t g2 = meshletData.meshletVertices[m.vertexOffset + meshletData.meshletTriangles[microBase + 2u]];

            const auto& v0 = meshletData.positions[g0].position;
            const auto& v1 = meshletData.positions[g1].position;
            const auto& v2 = meshletData.positions[g2].position;
            const glm::vec3 p0(v0[0], v0[1], v0[2]);
            const glm::vec3 p1(v1[0], v1[1], v1[2]);
            const glm::vec3 p2(v2[0], v2[1], v2[2]);

            const float area = 0.5f * glm::length(glm::cross(p1 - p0, p2 - p0));
            if (area <= 1e-8f) {
                continue;
            }

            const double flux = static_cast<double>(area) * k_Pi * lum;
            cumulativeFlux += flux;

            outTriangles.push_back(GpuEmissiveTriangle{
                .p0 = p0,
                .area = area,
                .p1 = p1,
                .materialIdx = matIdx,
                .p2 = p2,
                .flux = static_cast<float>(flux),
                .radiance = emissive,
                ._pad = 0u
            });
            rawCdf.push_back(cumulativeFlux);
        }
    }

    if (outTriangles.empty() || cumulativeFlux <= 0.0) {
        outTriangles.clear();
        return;
    }

    outTotalFlux = static_cast<float>(cumulativeFlux);
    outCdf.resize(rawCdf.size());
    const double invTotal = 1.0 / cumulativeFlux;
    for (size_t i = 0; i < rawCdf.size(); ++i) {
        outCdf[i] = static_cast<float>(rawCdf[i] * invTotal);
    }
    outCdf.back() = 1.0f;
}

} // namespace vpx::renderer
