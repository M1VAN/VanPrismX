#include "gltf_loader.h"
#include "core/logging.h"
#include "core/profiler.h"

#include <fastgltf/core.hpp>
#include <fastgltf/types.hpp>
#include <fastgltf/tools.hpp>

#define GLM_ENABLE_EXPERIMENTAL
#include <glm/gtc/type_ptr.hpp>
#include <glm/gtx/quaternion.hpp>

#include <cstring>
#include <variant>

namespace vpx::assets {

namespace {

GltfWrapMode ToWrapMode(fastgltf::Wrap wrap) noexcept {
    switch (wrap) {
        case fastgltf::Wrap::ClampToEdge:    return GltfWrapMode::ClampToEdge;
        case fastgltf::Wrap::MirroredRepeat: return GltfWrapMode::MirroredRepeat;
        case fastgltf::Wrap::Repeat:
        default:                             return GltfWrapMode::Repeat;
    }
}

void CopyTextureTransform(const fastgltf::TextureInfo& texInfo, GltfMaterial& dstMat) noexcept {
    if (!texInfo.transform) {
        return;
    }
    dstMat.uvOffset = glm::vec2(texInfo.transform->uvOffset[0], texInfo.transform->uvOffset[1]);
    dstMat.uvScale = glm::vec2(texInfo.transform->uvScale[0], texInfo.transform->uvScale[1]);
    dstMat.uvRotation = texInfo.transform->rotation;
}

void ExtractImageSource(
    const fastgltf::Asset& asset,
    const fastgltf::Image& srcImg,
    const std::filesystem::path& baseDir,
    size_t imgIndex,
    GltfImageSource& dst
) noexcept {
    dst.debugName = srcImg.name.empty() ? ("Image_" + std::to_string(imgIndex)) : std::string(srcImg.name);

    std::visit(fastgltf::visitor{
        [](const auto&) {},
        [&](const fastgltf::sources::URI& uri) {
            if (uri.uri.isLocalPath()) {
                dst.filePath = baseDir / uri.uri.fspath();
                if (srcImg.name.empty()) {
                    dst.debugName = uri.uri.fspath().filename().string();
                }
            }
        },
        [&](const fastgltf::sources::Array& arr) {
            dst.encodedBytes.resize(arr.bytes.size());
            if (!arr.bytes.empty()) {
                std::memcpy(dst.encodedBytes.data(), arr.bytes.data(), arr.bytes.size());
            }
        },
        [&](const fastgltf::sources::Vector& vec) {
            dst.encodedBytes.resize(vec.bytes.size());
            if (!vec.bytes.empty()) {
                std::memcpy(dst.encodedBytes.data(), vec.bytes.data(), vec.bytes.size());
            }
        },
        [&](const fastgltf::sources::ByteView& bv) {
            dst.encodedBytes.resize(bv.bytes.size());
            if (!bv.bytes.empty()) {
                std::memcpy(dst.encodedBytes.data(), bv.bytes.data(), bv.bytes.size());
            }
        },
        [&](const fastgltf::sources::BufferView& bvSource) {
            if (bvSource.bufferViewIndex >= asset.bufferViews.size()) {
                return;
            }
            const auto& view = asset.bufferViews[bvSource.bufferViewIndex];
            if (view.bufferIndex >= asset.buffers.size()) {
                return;
            }
            const auto& buf = asset.buffers[view.bufferIndex];
            auto copySlice = [&](const auto& bytes) {
                if (view.byteOffset <= bytes.size() && view.byteLength <= bytes.size() - view.byteOffset) {
                    dst.encodedBytes.resize(view.byteLength);
                    if (view.byteLength > 0) {
                        std::memcpy(dst.encodedBytes.data(), bytes.data() + view.byteOffset, view.byteLength);
                    }
                }
            };
            std::visit(fastgltf::visitor{
                [](const auto&) {},
                [&](const fastgltf::sources::Array& arr) { copySlice(arr.bytes); },
                [&](const fastgltf::sources::Vector& vec) { copySlice(vec.bytes); },
                [&](const fastgltf::sources::ByteView& bv) { copySlice(bv.bytes); }
            }, buf.data);
        }
    }, srcImg.data);
}

void ExtractSamplersAndTextures(const fastgltf::Asset& asset, GltfModel& outModel) noexcept {
    outModel.samplers.reserve(asset.samplers.size());
    for (const auto& s : asset.samplers) {
        GltfSampler dst;
        dst.wrapS = ToWrapMode(s.wrapS);
        dst.wrapT = ToWrapMode(s.wrapT);
        dst.nearestFilter = (s.magFilter.has_value() && *s.magFilter == fastgltf::Filter::Nearest) ||
                            (s.minFilter.has_value() && *s.minFilter == fastgltf::Filter::Nearest);
        outModel.samplers.push_back(dst);
    }

    outModel.images.resize(asset.images.size());
    for (size_t i = 0; i < asset.images.size(); ++i) {
        ExtractImageSource(asset, asset.images[i], outModel.baseDirectory, i, outModel.images[i]);
    }

    outModel.textures.reserve(asset.textures.size());
    for (const auto& t : asset.textures) {
        GltfTexture dst;
        if (t.basisuImageIndex.has_value()) {
            dst.imageIndex = static_cast<int32_t>(*t.basisuImageIndex);
        } else if (t.imageIndex.has_value()) {
            dst.imageIndex = static_cast<int32_t>(*t.imageIndex);
        }
        if (t.samplerIndex.has_value()) {
            dst.samplerIndex = static_cast<int32_t>(*t.samplerIndex);
        }
        outModel.textures.push_back(dst);
    }
}

void ExtractMaterials(const fastgltf::Asset& asset, GltfModel& outModel) noexcept {
    outModel.materials.reserve(asset.materials.size());
    for (const auto& srcMat : asset.materials) {
        GltfMaterial dst;
        dst.name = srcMat.name;
        dst.baseColorFactor = glm::vec4(
            srcMat.pbrData.baseColorFactor[0],
            srcMat.pbrData.baseColorFactor[1],
            srcMat.pbrData.baseColorFactor[2],
            srcMat.pbrData.baseColorFactor[3]
        );
        dst.metallicFactor = srcMat.pbrData.metallicFactor;
        dst.roughnessFactor = srcMat.pbrData.roughnessFactor;
        dst.emissiveFactor = glm::vec3(
            srcMat.emissiveFactor[0],
            srcMat.emissiveFactor[1],
            srcMat.emissiveFactor[2]
        ) * srcMat.emissiveStrength;
        dst.alphaCutoff = srcMat.alphaCutoff;
        dst.ior = srcMat.ior;
        dst.doubleSided = srcMat.doubleSided;
        dst.unlit = srcMat.unlit;

        switch (srcMat.alphaMode) {
            case fastgltf::AlphaMode::Mask:  dst.alphaMode = GltfAlphaMode::Mask; break;
            case fastgltf::AlphaMode::Blend: dst.alphaMode = GltfAlphaMode::Blend; break;
            case fastgltf::AlphaMode::Opaque:
            default:                         dst.alphaMode = GltfAlphaMode::Opaque; break;
        }

        if (srcMat.pbrData.baseColorTexture.has_value()) {
            dst.baseColorTexture = static_cast<int32_t>(srcMat.pbrData.baseColorTexture->textureIndex);
            CopyTextureTransform(*srcMat.pbrData.baseColorTexture, dst);
        }
        if (srcMat.pbrData.metallicRoughnessTexture.has_value()) {
            dst.metallicRoughnessTexture = static_cast<int32_t>(srcMat.pbrData.metallicRoughnessTexture->textureIndex);
            if (!srcMat.pbrData.baseColorTexture.has_value()) {
                CopyTextureTransform(*srcMat.pbrData.metallicRoughnessTexture, dst);
            }
        }
        if (srcMat.normalTexture.has_value()) {
            dst.normalTexture = static_cast<int32_t>(srcMat.normalTexture->textureIndex);
            dst.normalScale = srcMat.normalTexture->scale;
        }
        if (srcMat.occlusionTexture.has_value()) {
            dst.occlusionTexture = static_cast<int32_t>(srcMat.occlusionTexture->textureIndex);
            dst.occlusionStrength = srcMat.occlusionTexture->strength;
        }
        if (srcMat.emissiveTexture.has_value()) {
            dst.emissiveTexture = static_cast<int32_t>(srcMat.emissiveTexture->textureIndex);
        }

        outModel.materials.push_back(std::move(dst));
    }
}

void ExtractMeshes(const fastgltf::Asset& asset, GltfModel& outModel) noexcept {
    outModel.meshes.reserve(asset.meshes.size());
    for (const auto& srcMesh : asset.meshes) {
        GltfMesh dstMesh;
        dstMesh.name = srcMesh.name;

        for (const auto& srcPrim : srcMesh.primitives) {
            GltfPrimitive dstPrim;
            dstPrim.materialIndex = srcPrim.materialIndex.has_value()
                ? static_cast<int32_t>(*srcPrim.materialIndex)
                : -1;

            auto posIt = srcPrim.findAttribute("POSITION");
            if (posIt == srcPrim.attributes.end()) {
                VPX_LOG_WARN(Asset, "Primitive in mesh '{}' missing POSITION attribute, skipping", srcMesh.name);
                continue;
            }

            const auto& posAccessor = asset.accessors[posIt->accessorIndex];
            dstPrim.vertices.resize(posAccessor.count);

            fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec3>(asset, posAccessor, [&](const auto& pos, size_t idx) {
                dstPrim.vertices[idx].position[0] = pos.x();
                dstPrim.vertices[idx].position[1] = pos.y();
                dstPrim.vertices[idx].position[2] = pos.z();
            });

            if (auto normIt = srcPrim.findAttribute("NORMAL"); normIt != srcPrim.attributes.end()) {
                const auto& normAccessor = asset.accessors[normIt->accessorIndex];
                fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec3>(asset, normAccessor, [&](const auto& norm, size_t idx) {
                    dstPrim.vertices[idx].normal[0] = norm.x();
                    dstPrim.vertices[idx].normal[1] = norm.y();
                    dstPrim.vertices[idx].normal[2] = norm.z();
                });
            }

            if (auto uvIt = srcPrim.findAttribute("TEXCOORD_0"); uvIt != srcPrim.attributes.end()) {
                const auto& uvAccessor = asset.accessors[uvIt->accessorIndex];
                fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec2>(asset, uvAccessor, [&](const auto& uv, size_t idx) {
                    dstPrim.vertices[idx].uv[0] = uv.x();
                    dstPrim.vertices[idx].uv[1] = uv.y();
                });
            }

            if (auto tanIt = srcPrim.findAttribute("TANGENT"); tanIt != srcPrim.attributes.end()) {
                const auto& tanAccessor = asset.accessors[tanIt->accessorIndex];
                dstPrim.hasTangents = true;
                fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec4>(asset, tanAccessor, [&](const auto& tan, size_t idx) {
                    dstPrim.vertices[idx].tangent[0] = tan.x();
                    dstPrim.vertices[idx].tangent[1] = tan.y();
                    dstPrim.vertices[idx].tangent[2] = tan.z();
                    dstPrim.vertices[idx].tangent[3] = (tan.w() < 0.0f) ? -1.0f : 1.0f;
                });
            }

            if (srcPrim.indicesAccessor.has_value()) {
                const auto& idxAccessor = asset.accessors[*srcPrim.indicesAccessor];
                dstPrim.indices.resize(idxAccessor.count);
                fastgltf::copyFromAccessor<uint32_t>(asset, idxAccessor, dstPrim.indices.data());
            }

            dstMesh.primitives.push_back(std::move(dstPrim));
        }

        outModel.meshes.push_back(std::move(dstMesh));
    }
}

void ExtractSceneGraph(const fastgltf::Asset& asset, GltfModel& outModel) noexcept {
    outModel.nodes.resize(asset.nodes.size());
    for (size_t i = 0; i < asset.nodes.size(); ++i) {
        const auto& srcNode = asset.nodes[i];
        auto& dstNode = outModel.nodes[i];
        dstNode.name = srcNode.name;
        dstNode.meshIndex = srcNode.meshIndex.has_value() ? static_cast<int32_t>(*srcNode.meshIndex) : -1;

        glm::mat4 localMat{ 1.0f };
        if (auto* trs = std::get_if<fastgltf::TRS>(&srcNode.transform)) {
            glm::vec3 t(trs->translation[0], trs->translation[1], trs->translation[2]);
            glm::quat r(trs->rotation[3], trs->rotation[0], trs->rotation[1], trs->rotation[2]);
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

    auto computeWorld = [&](auto self, int32_t nodeIdx, const glm::mat4& parentWorld) -> void {
        auto& node = outModel.nodes[nodeIdx];
        node.worldTransform = parentWorld * node.localTransform;
        for (int32_t childIdx : node.children) {
            self(self, childIdx, node.worldTransform);
        }
    };

    if (!asset.scenes.empty()) {
        const size_t sceneIdx = asset.defaultScene.value_or(0);
        if (sceneIdx < asset.scenes.size()) {
            for (size_t rootIdx : asset.scenes[sceneIdx].nodeIndices) {
                outModel.rootNodes.push_back(static_cast<int32_t>(rootIdx));
            }
        }
    } else {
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
}

} // namespace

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
        VPX_LOG_ERROR(Asset, "glTF file does not exist: {}", path.string());
        return std::unexpected(GltfError::FileNotFound);
    }

    // 1. Open Memory-Mapped Buffer (zero-copy mmap)
    auto dataBuffer = fastgltf::MappedGltfFile::FromPath(path);
    if (!dataBuffer) {
        VPX_LOG_ERROR(Asset, "fastgltf failed to open buffer for: {}", path.string());
        return std::unexpected(GltfError::InvalidPath);
    }

    // 2. SIMD JSON Parser with PBR/BasisU/Transform extensions (keep image decode deferred for parallel TextureLoader)
    constexpr auto k_Extensions =
        fastgltf::Extensions::KHR_texture_basisu |
        fastgltf::Extensions::KHR_texture_transform |
        fastgltf::Extensions::KHR_materials_emissive_strength |
        fastgltf::Extensions::KHR_materials_ior |
        fastgltf::Extensions::KHR_materials_specular |
        fastgltf::Extensions::KHR_materials_unlit;

    fastgltf::Parser parser(k_Extensions);
    constexpr auto k_Options = fastgltf::Options::LoadExternalBuffers |
                               fastgltf::Options::GenerateMeshIndices;

    auto assetResult = parser.loadGltf(dataBuffer.get(), path.parent_path(), k_Options);
    if (!assetResult) {
        VPX_LOG_ERROR(Asset, "fastgltf parsing error in '{}': error code {}", path.string(), fastgltf::to_underlying(assetResult.error()));
        return std::unexpected(GltfError::ParseFailed);
    }

    auto& asset = assetResult.get();
    if (asset.meshes.empty()) {
        VPX_LOG_WARN(Asset, "glTF file has 0 meshes: {}", path.string());
        return std::unexpected(GltfError::NoMeshesFound);
    }

    GltfModel outModel;
    outModel.name = path.stem().string();
    outModel.baseDirectory = path.parent_path();

    ExtractSamplersAndTextures(asset, outModel);
    ExtractMaterials(asset, outModel);
    ExtractMeshes(asset, outModel);
    ExtractSceneGraph(asset, outModel);

    VPX_LOG_INFO(Asset, "Loaded glTF Model '{}' (Meshes: {}, Nodes: {}, Materials: {}, Textures: {}, Images: {})",
                 outModel.name, outModel.meshes.size(), outModel.nodes.size(),
                 outModel.materials.size(), outModel.textures.size(), outModel.images.size());
    return outModel;
}

} // End of namespace vpx::assets
