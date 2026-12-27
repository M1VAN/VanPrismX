// VanPrismX - Alpha-Mask Visibility Pass Fragment Shader (Hardware-Derivative Cutout Discard)
import common.gpu_types;
import common.bindless;
import common.barycentrics;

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

    float2 uv = TransformUV(input.uv, mat.uvOffset, mat.uvScale, mat.uvRotation);

    float alpha = SampleBindless2D(mat.baseColorTexIdx, mat.samplerIdx, uv).a * mat.baseColorFactor.a;
    if (alpha < mat.alphaCutoff) {
        discard;
    }

    FragmentOutput output;
    output.visibility = uint2(input.meshletID, input.primitiveID);
    return output;
}
