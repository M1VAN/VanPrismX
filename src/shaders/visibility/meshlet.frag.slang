struct FragmentInput {
    nointerpolation uint meshletID : TEXCOORD0;
    uint primitiveID : SV_PrimitiveID;
};

struct FragmentOutput {
    uint2 visibility : SV_Target0;
};

[earlydepthstencil]
[shader("fragment")]
FragmentOutput main(FragmentInput input) {
    FragmentOutput output;
    output.visibility = uint2(input.meshletID, input.primitiveID);
    return output;
}
