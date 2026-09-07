#include "gltf_loader.h"
#include "core/logging.h"
#include "core/profiler.h"

#include <fastgltf/core.hpp>
#include <fastgltf/types.hpp>
#include <fastgltf/tools.hpp>

#define GLM_ENABLE_EXPERIMENTAL
#include <glm/gtc/type_ptr.hpp>
#include <glm/gtx/quaternion.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

namespace vpx::assets {

std::string_view GltfErrorToString(GltfError error) noexcept {
    switch (error) {
        case GltfError::FileNotFound:             return "glTF file not found on disk";
        case GltfError::InvalidPath:              return "Invalid glTF file path";
        case GltfError::ParseFailed:              return "fastgltf failed to parse glTF/GLB JSON/binary data";
        case GltfError::NoMeshesFound:            return "glTF file contains no meshes";
        case GltfError::MissingPositionAttribute: return "Primitive is missing mandatory POSITION attribute";
    }
    return "Unknown glTF error";
}

std::expected<GltfModel, GltfError> GltfLoader::LoadFromFile(const std::filesystem::path& path) noexcept {
    VPX_PROFILE_ZONE_NAMED("GltfLoader::LoadFromFile");

    if (!std::filesystem::exists(path)) {
        VPX_LOG_ERROR(Render, "glTF file does not exist: {}", path.string());
        return std::unexpected(GltfError::FileNotFound);
    }

    // 1. Open Memory-Mapped Buffer (zero-copy mmap)
    auto dataBuffer = fastgltf::MappedGltfFile::FromPath(path);
    if (!dataBuffer) {
        VPX_LOG_ERROR(Render, "fastgltf failed to open buffer for: {}", path.string());
        return std::unexpected(GltfError::InvalidPath);
    }

    // 2. SIMD JSON Parser
    fastgltf::Parser parser(fastgltf::Extensions::None);
    // LoadGLBBuffers was deprecated, it will make twice slower, cause binary data was already inside the .glb file that you just memory-mapped. Copying it a second time into a new vector was redundant.
    constexpr auto options = fastgltf::Options::LoadExternalBuffers | // For .gltf files
                             fastgltf::Options::GenerateMeshIndices;

    auto assetResult = parser.loadGltf(dataBuffer.get(), path.parent_path(), options);
    if (!assetResult) {
        VPX_LOG_ERROR(Render, "fastgltf parsing error in '{}': error code {}", path.string(), fastgltf::to_underlying(assetResult.error()));
        return std::unexpected(GltfError::ParseFailed);
    }

    auto& asset = assetResult.get();
    if (asset.meshes.empty()) {
        VPX_LOG_WARN(Render, "glTF file has 0 meshes: {}", path.string());
        return std::unexpected(GltfError::NoMeshesFound);
    }

    GltfModel outModel;
    outModel.name = path.stem().string();

    // 3. Extract Meshes & Primitives into Packed MeshVertex (32 bytes)
    outModel.meshes.reserve(asset.meshes.size());
    for (const auto& srcMesh : asset.meshes) {
        GltfMesh dstMesh;
        dstMesh.name = srcMesh.name;

        for (const auto& srcPrim : srcMesh.primitives) {
            GltfPrimitive dstPrim;
            dstPrim.materialIndex = srcPrim.materialIndex.has_value()
                                  ? static_cast<int32_t>(*srcPrim.materialIndex)
                                  : -1;

            // POSITION is mandatory in glTF 2.0
            auto posIt = srcPrim.findAttribute("POSITION");
            if (posIt == srcPrim.attributes.end()) {
                VPX_LOG_WARN(Render, "Primitive in mesh '{}' missing POSITION attribute, skipping", srcMesh.name);
                continue;
            }

            const auto& posAccessor = asset.accessors[posIt->accessorIndex];
            dstPrim.vertices.resize(posAccessor.count);

            // Extract Positions
            fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec3>(asset, posAccessor, [&](const auto& pos, size_t idx){
                dstPrim.vertices[idx].position[0] = pos.x();
                dstPrim.vertices[idx].position[1] = pos.y();
                dstPrim.vertices[idx].position[2] = pos.z();
            });

            // Extract Normals (or default to +Y)
            auto normIt = srcPrim.findAttribute("NORMAL");
            if (normIt != srcPrim.attributes.end()) {
                const auto& normAccessor = asset.accessors[normIt->accessorIndex];
                fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec3>(asset, normAccessor, [&](const auto& norm, size_t idx){
                    dstPrim.vertices[idx].normal[0] = norm.x();
                    dstPrim.vertices[idx].normal[1] = norm.y();
                    dstPrim.vertices[idx].normal[2] = norm.z();
                });
            } else {
                for (auto& v : dstPrim.vertices) {
                    v.normal[0] = 0.0f; v.normal[1] = 1.0f; v.normal[2] = 0.0f;
                }
            }

            // Extract UVs (or default to (0,0))
            auto uvIt = srcPrim.findAttribute("TEXCOORD_0");
            if (uvIt != srcPrim.attributes.end()) {
                const auto& uvAccessor = asset.accessors[uvIt->accessorIndex];
                fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec2>(asset, uvAccessor, [&](const auto& uv, size_t idx) {
                    dstPrim.vertices[idx].uv[0] = uv.x();
                    dstPrim.vertices[idx].uv[1] = uv.y();
                });
            } else {
                for (auto& v : dstPrim.vertices) {
                    v.uv[0] = 0.0f; v.uv[1] = 0.0f;
                }
            }

            // Extract Indices (Fast SIMD copy with auto-upconversion to uin32_t)
            if (srcPrim.indicesAccessor.has_value()) {
                const auto& idxAccessor = asset.accessors[*srcPrim.indicesAccessor];
                dstPrim.indices.resize(idxAccessor.count);
                fastgltf::copyFromAccessor<uint32_t>(asset, idxAccessor, dstPrim.indices.data());
            }

            dstMesh.primitives.push_back(std::move(dstPrim));
        }

        outModel.meshes.push_back(std::move(dstMesh));
    }

    // 4. Extract Hierarchical Scene Graph & Accumulate worldTransform
    outModel.nodes.resize(asset.nodes.size());
    for (size_t i = 0; i < asset.nodes.size(); ++i) {
        const auto& srcNode = asset.nodes[i];
        auto& dstNode = outModel.nodes[i];
        dstNode.name = srcNode.name;
        dstNode.meshIndex = srcNode.meshIndex.has_value() ? static_cast<uint32_t>(*srcNode.meshIndex) : -1;

        // Extract Local TRS or Matrix
        glm::mat4 localMat{ 1.0f };
        if (auto* trs = std::get_if<fastgltf::TRS>(&srcNode.transform)) {
            glm::vec3 t(trs->translation[0], trs->translation[1], trs->translation[2]);
            glm::quat r(trs->rotation[3], trs->rotation[0], trs->rotation[1], trs->rotation[2]); // w, x, y, z

            glm::vec3 s(trs->scale[0], trs->scale[1], trs->scale[2]);
            localMat = glm::translate(glm::mat4(1.0f), t) * glm::mat4_cast(r) * glm::scale(glm::mat4(1.0f), s);
        } else if (auto* mat = std::get_if<fastgltf::math::fmat4x4>(&srcNode.transform)) {
            localMat = glm::make_mat4(mat->data());
        }
        dstNode.localTransform = localMat;

        for (size_t childIdx : srcNode.children) {
            dstNode.children.push_back(static_cast<int32_t>(childIdx));
        }
    }

    // Recursive World Transform Propagation
    auto computeWorld = [&](auto self, int32_t nodeIdx, const glm::mat4& parentWorld) -> void {
        auto& node = outModel.nodes[nodeIdx];
        node.worldTransform = parentWorld * node.localTransform;
        for (int32_t childIdx : node.children) {
            self(self, childIdx, node.worldTransform);
        }
    };

    // Find Root Nodes Safely (Handles edge-cases where asset.scenes is empty)
    if (!asset.scenes.empty()) {
        size_t sceneIdx = asset.defaultScene.value_or(0);
        if (sceneIdx < asset.scenes.size()) {
            for (size_t rootIdx : asset.scenes[sceneIdx].nodeIndices) {
                outModel.rootNodes.push_back(static_cast<int32_t>(rootIdx));
            }
        }
    } else {
        // Fallback: nodes with no parents are roots
        std::vector<bool> hasParent(asset.nodes.size(), false);
        for (const auto& n : asset.nodes) {
            for (auto c : n.children) hasParent[c] = true;
        }
        for (size_t i = 0; i < hasParent.size(); ++i) {
            if (!hasParent[i]) outModel.rootNodes.push_back(static_cast<int32_t>(i));
        }
    }

    for (int32_t rootIdx : outModel.rootNodes) {
        computeWorld(computeWorld, rootIdx, glm::mat4(1.0f));
    }

    // 5. Calculate Model Bounding Sphere in World Space
    glm::vec3 minAABB(std::numeric_limits<float>::max());
    glm::vec3 maxAABB(std::numeric_limits<float>::lowest());
    bool hasVertices = false;

    for (const auto& node : outModel.nodes) {
        if (node.meshIndex < 0 || static_cast<size_t>(node.meshIndex) >= outModel.meshes.size()) {
            continue;
        }

        const auto& mesh = outModel.meshes[node.meshIndex];
        for (const auto& prim : mesh.primitives) {
            for (const auto& v : prim.vertices) {
                glm::vec4 worldPos = node.worldTransform * glm::vec4(v.position[0], v.position[1], v.position[2], 1.0f);
                glm::vec3 p(worldPos);

                minAABB = glm::min(minAABB, p);
                maxAABB = glm::max(maxAABB, p);
                hasVertices = true;
            }
        }
    }

    if (hasVertices) {
        glm::vec3 center = (minAABB + maxAABB) * 0.5f;
        float maxRadiusSq = 0.0f;

        for (const auto& node : outModel.nodes) {
            if (node.meshIndex < 0 || static_cast<size_t>(node.meshIndex) >= outModel.meshes.size()) continue;

            const auto& mesh = outModel.meshes[node.meshIndex];
            for (const auto& prim : mesh.primitives) {
                for (const auto& v : prim.vertices) {
                    glm::vec4 worldPos = node.worldTransform * glm::vec4(v.position[0], v.position[1], v.position[2], 1.0f);
                    glm::vec3 p(worldPos);
                    maxRadiusSq = std::max(maxRadiusSq, glm::dot(p - center, p - center));
                }
            }
        }

        outModel.boundingSphereCenter[0] = center.x;
        outModel.boundingSphereCenter[1] = center.y;
        outModel.boundingSphereCenter[2] = center.z;
        outModel.boundingSphereRadius = std::sqrt(maxRadiusSq);
    }

    VPX_LOG_INFO(Render, "Loaded glTF Model '{}' (Meshes: {}, Nodes: {}, Bounds Radius: {:.2f})", outModel.name, outModel.meshes.size(), outModel.nodes.size(), outModel.boundingSphereRadius);
    return outModel;
}

} // End of namespace vpx::assets
