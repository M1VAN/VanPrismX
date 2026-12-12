#include "renderer/scene/meshlet_model.h"

#include "assets/loaders/gltf_loader.h"
#include "core/logging.h"
#include "core/profiler.h"

#include <unordered_map>
#include <utility>
#include <vector>

namespace vpx::renderer {

namespace {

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

uint32_t MapGltfSamplerPreset(const assets::GltfModel& model, int32_t textureIdx) noexcept {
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

} // namespace

void MeshletModel::RetireTextures(rhi::BindlessHeap& bindlessHeap, uint64_t retirementTimeline) noexcept {
    for (auto& tex : m_textures) {
        if (tex.handle.IsValid()) {
            bindlessHeap.ScheduleDestroy(tex.handle, std::move(tex.image), retirementTimeline);
            tex.handle = {};
        }
    }
    m_textures.clear();
}

void MeshletModel::BakeMaterialsAndTextures(
    const assets::GltfModel& gltfModel,
    core::JobSystem* jobSystem,
    bool allowBlockCompression,
    BakedMeshletScene& outScene
) noexcept {
    VPX_PROFILE_ZONE_COLOR("MeshletModel::BakeMaterialsAndTextures", ::vpx::profile_color::Compute);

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
        if (srcMat.alphaMode == assets::GltfAlphaMode::Mask) {
            dstMat.flags |= MaterialFlags::k_AlphaMask;
        }
        if (srcMat.doubleSided) {
            dstMat.flags |= MaterialFlags::k_DoubleSided;
        }
        if (srcMat.unlit) {
            dstMat.flags |= MaterialFlags::k_Unlit;
        }

        registerTex(dstMatIdx, MaterialTextureChannel::BaseColor, srcMat.baseColorTexture, assets::TextureSemantic::ColorSrgb);
        registerTex(dstMatIdx, MaterialTextureChannel::Normal, srcMat.normalTexture, assets::TextureSemantic::NormalMap);
        // Phase 2.2 assumes glTF ORM-packed metallicRoughnessTexture; falls back to standalone occlusionTexture if absent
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

    auto decodedResults = assets::TextureLoader::LoadBatchParallel(
        decodeSources, allowBlockCompression, jobSystem
    );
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

std::expected<rhi::ImageTransferReceipt, MeshletModelError>
MeshletModel::UploadAndRegisterTextures(
    const rhi::Context& context,
    rhi::TransferManager& transferManager,
    rhi::BindlessHeap* bindlessHeap,
    const BakedMeshletScene& baked,
    std::vector<GpuMaterial>& resolvedMaterials
) noexcept {
    VPX_PROFILE_ZONE_COLOR("MeshletModel::UploadAndRegisterTextures", ::vpx::profile_color::GpuMesh);

    rhi::ImageTransferReceipt imgReceipt{};
    if (bindlessHeap == nullptr || baked.textures.empty()) {
        return imgReceipt;
    }

    std::vector<uint32_t> bakedToBindlessSlot(baked.textures.size(), ~0u);
    std::vector<bool> bakedIsBC5(baked.textures.size(), false);
    std::vector<rhi::ImageUploadDesc> imageUploads;
    std::vector<std::vector<rhi::ImageMipRegion>> uploadMipStorage;
    imageUploads.reserve(baked.textures.size());
    uploadMipStorage.reserve(baked.textures.size());

    for (size_t i = 0; i < baked.textures.size(); ++i) {
        const auto& bt = baked.textures[i];
        if (bt.decoded.isMissingFallback || bt.decoded.pixelBytes.empty() || bt.decoded.mips.empty()) {
            continue;
        }

        VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        if (bt.decoded.needsGpuMipgen) {
            usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        }

        auto imgRes = rhi::Image::Create({
            .context = &context,
            .width = bt.decoded.width,
            .height = bt.decoded.height,
            .mipLevels = bt.decoded.mipLevels,
            .format = bt.decoded.format,
            .usage = usage,
            .debugName = bt.debugName
        });
        if (!imgRes.has_value()) {
            VPX_LOG_WARN(Asset, "Failed to allocate GPU image for '{}', using fallback slot", bt.debugName);
            continue;
        }

        // Registering into UPDATE_AFTER_BIND Set 0 prior to DMA is safe: no shader indexes these slots until after RecordImageAcquireAndMipgen + model swap
        auto regRes = bindlessHeap->RegisterTexture(imgRes.value()->GetView());
        if (!regRes.has_value()) {
            VPX_LOG_WARN(Asset, "BindlessHeap registration failed for '{}', using fallback slot", bt.debugName);
            continue;
        }

        bakedToBindlessSlot[i] = regRes.value().GetIndex();
        bakedIsBC5[i] = (bt.decoded.format == VK_FORMAT_BC5_UNORM_BLOCK ||
                         bt.decoded.format == VK_FORMAT_BC5_SNORM_BLOCK);

        std::vector<rhi::ImageMipRegion> mips;
        mips.reserve(bt.decoded.mips.size());
        for (const auto& m : bt.decoded.mips) {
            mips.push_back(rhi::ImageMipRegion{
                .width = m.width,
                .height = m.height,
                .byteOffset = m.byteOffset,
                .byteSize = m.byteSize
            });
        }
        uploadMipStorage.push_back(std::move(mips));

        imageUploads.push_back(rhi::ImageUploadDesc{
            .dstImage = imgRes.value()->GetHandle(),
            .format = bt.decoded.format,
            .width = bt.decoded.width,
            .height = bt.decoded.height,
            .mipLevels = bt.decoded.mipLevels,
            .needsGpuMipgen = bt.decoded.needsGpuMipgen,
            .pixelBytes = bt.decoded.pixelBytes,
            .mips = uploadMipStorage.back()
        });

        m_textures.push_back(OwnedTexture{
            .image = std::move(imgRes.value()),
            .handle = regRes.value()
        });
    }

    for (const auto& ref : baked.textureRefs) {
        if (ref.materialIndex >= resolvedMaterials.size() ||
            ref.bakedTextureIndex >= bakedToBindlessSlot.size()) {
            continue;
        }
        const uint32_t slot = bakedToBindlessSlot[ref.bakedTextureIndex];
        if (slot == ~0u) {
            continue; // Keep default fallback slot
        }
        auto& mat = resolvedMaterials[ref.materialIndex];
        switch (ref.channel) {
            case MaterialTextureChannel::BaseColor: mat.baseColorTexIdx = slot; break;
            case MaterialTextureChannel::Normal:
                mat.normalTexIdx = slot;
                if (bakedIsBC5[ref.bakedTextureIndex]) {
                    mat.flags |= MaterialFlags::k_NormalMapIsBC5;
                }
                break;
            case MaterialTextureChannel::Orm:       mat.ormTexIdx = slot; break;
            case MaterialTextureChannel::Emissive:  mat.emissiveTexIdx = slot; break;
        }
    }

    if (!imageUploads.empty()) {
        auto imgUploadRes = transferManager.UploadImages(imageUploads);
        if (!imgUploadRes.has_value()) {
            VPX_LOG_ERROR(Render, "TransferManager::UploadImages failed for '{}': {}",
                          m_debugName, rhi::TransferErrorToString(imgUploadRes.error()));
            RetireTextures(*bindlessHeap, 0);
            return std::unexpected(MeshletModelError::TransferFailed);
        }
        imgReceipt = std::move(imgUploadRes.value());
    }

    return imgReceipt;
}

} // End of namespace vpx::renderer
