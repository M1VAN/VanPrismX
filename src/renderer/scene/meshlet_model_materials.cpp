#include "renderer/scene/meshlet_model.h"

#include "core/logging.h"
#include "core/profiler.h"

#include <utility>
#include <vector>

namespace vpx::renderer {

void MeshletModel::RetireTextures(rhi::BindlessHeap& bindlessHeap, uint64_t retirementTimeline) noexcept {
    for (auto& tex : m_textures) {
        if (tex.handle.IsValid()) {
            bindlessHeap.ScheduleDestroy(tex.handle, std::move(tex.image), retirementTimeline);
            tex.handle = {};
        }
    }
    m_textures.clear();
}

std::expected<rhi::ImageTransferReceipt, MeshletModelError>
MeshletModel::UploadAndRegisterTextures(
    const rhi::Context& context,
    rhi::TransferManager& transferManager,
    rhi::BindlessHeap* bindlessHeap,
    const BakedMeshletScene& baked,
    std::vector<GpuMaterial>& resolvedMaterials
) noexcept {
    VPX_PROFILE_ZONE_COLOR("MeshletModel::UploadAndRegisterTextures", ::vpx::profile_color::k_GpuMesh);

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
            continue;
        }
        auto& mat = resolvedMaterials[ref.materialIndex];
        switch (ref.channel) {
            case MaterialTextureChannel::BaseColor: mat.baseColorTexIdx = slot; break;
            case MaterialTextureChannel::Normal:
                mat.normalTexIdx = slot;
                if (bakedIsBC5[ref.bakedTextureIndex]) {
                    mat.flags |= material_flags::k_NormalMapIsBC5;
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
