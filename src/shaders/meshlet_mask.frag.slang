// VanPrismX - Alpha-Mask Visibility Pass Fragment Shader (Hardware-Derivative Cutout Discard)
import common.gpu_types;
import common.bindless;

struct MeshletPushConstants {
    uint64_t frameUniformsAddr;
    uint meshletOffset;
    uint meshletCount;
    uint cullingFlags;
    uint _pad;
};

[[vk::push_constant]]
MeshletPushConstants pushConstants;

struct MaskFragmentInput {
    float2 uv : TEXCOORD0;
    nointerpolation uint meshletID     : TEXCOORD1;
    nointerpolation uint materialIndex : TEXCOORD2;
    uint primitiveID : SV_PrimitiveID;
};

struct FragmentOutput {
    uint2 visibility : SV_Target0;
};

// Intentionally no [earlydepthstencil]: alpha-cutout discard must precede depth write
[shader("fragment")]
FragmentOutput main(MaskFragmentInput input) {
    GpuFrameUniforms* frame = (GpuFrameUniforms*)pushConstants.frameUniformsAddr;
    GpuMaterial* materials = (GpuMaterial*)frame->materialsAddr;
    GpuMaterial mat = materials[input.materialIndex];

    // Apply KHR_texture_transform: R(rot) * S(scale) * uv + offset
    float c = cos(mat.uvRotation);
    float s = sin(mat.uvRotation);
    float2 scaledUv = input.uv * mat.uvScale;
    float2 uv = float2(c * scaledUv.x + s * scaledUv.y, -s * scaledUv.x + c * scaledUv.y) + mat.uvOffset;

    float alpha = SampleBindless2D(mat.baseColorTexIdx, mat.samplerIdx, uv).a * mat.baseColorFactor.a;
    if (alpha < mat.alphaCutoff) {
        discard;
    }

    FragmentOutput output;
    output.visibility = uint2(input.meshletID, input.primitiveID);
    return output;
}
