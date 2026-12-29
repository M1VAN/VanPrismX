// VanPrismX - Inline Ray-Traced Shadow Helpers (Wachter & Binder OffsetRay, Hanika Terminator Fix, MASK Proceed)
module rt_shadow;

import common.gpu_types;
import common.bindless;
import common.barycentrics;

// Ref: Carsten Wachter and Nikolaus Binder, "A Fast and Robust Method for Avoiding Self-Intersection",
// in Ray Tracing Gems (eds. Eric Haines & Tomas Akenine-Moller, Apress, 2019), Chapter 6, Listing 6-1.
// Scale-invariant integer-ULP ray origin offset along the flat geometric face normal.
public float3 OffsetRayOrigin(float3 p, float3 n) {
    const float k_Origin     = 1.0 / 32.0;
    const float k_FloatScale = 1.0 / 65536.0;
    const float k_IntScale   = 256.0;

    int3 of_i = int3(int(k_IntScale * n.x), int(k_IntScale * n.y), int(k_IntScale * n.z));
    float3 p_i = float3(
        asfloat(asint(p.x) + ((p.x < 0.0) ? -of_i.x : of_i.x)),
        asfloat(asint(p.y) + ((p.y < 0.0) ? -of_i.y : of_i.y)),
        asfloat(asint(p.z) + ((p.z < 0.0) ? -of_i.z : of_i.z))
    );

    return float3(
        abs(p.x) < k_Origin ? p.x + k_FloatScale * n.x : p_i.x,
        abs(p.y) < k_Origin ? p.y + k_FloatScale * n.y : p_i.y,
        abs(p.z) < k_Origin ? p.z + k_FloatScale * n.z : p_i.z
    );
}

// Ref: Johannes Hanika, "Hacking the Shadow Terminator",
// in Ray Tracing Gems II (eds. Adam Marrs, Peter Shirley & Ingo Wald, Apress, 2021), Chapter 4, Listing 4-1.
// Projects P orthogonally onto each vertex tangent plane (outward-only via min(0, dot)) and averages via barycentrics.
public float3 ApplyShadowTerminatorFix(
    float3 P,
    float3 p0, float3 p1, float3 p2,
    float3 n0, float3 n1, float3 n2,
    float3 bary,
    float strength
) {
    float3 d0 = P - p0; d0 -= min(0.0, dot(d0, n0)) * n0;
    float3 d1 = P - p1; d1 -= min(0.0, dot(d1, n1)) * n1;
    float3 d2 = P - p2; d2 -= min(0.0, dot(d2, n2)) * n2;
    return P + strength * (bary.x * d0 + bary.y * d1 + bary.z * d2);
}

// Inline sun shadow visibility with packed 2x16-bit material lookup and MASK alpha-cutout early-out.
// Returns 1.0 if unoccluded (lit), 0.0 if in shadow.
public float TraceSunShadowRay(
    RaytracingAccelerationStructure tlas,
    GpuFrameUniforms* frame,
    float3 origin,
    float3 dir,
    float tMax,
    out uint proceedIters
) {
    proceedIters = 0u;

    RayDesc ray;
    ray.Origin    = origin;
    ray.Direction = dir;
    ray.TMin      = 0.0;
    ray.TMax      = tMax;

    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_CLOSEST_HIT_SHADER> q;
    q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, ray);

    uint* rtIndices        = (uint*)frame->rtIndicesAddr;
    uint* rtTriMatPacked   = (uint*)frame->rtTriMaterialAddr;
    VertexAttribute* attrs = (VertexAttribute*)frame->vertexAttributesAddr;
    GpuMaterial* materials = (GpuMaterial*)frame->materialsAddr;

    while (q.Proceed() && proceedIters < 256u) {
        ++proceedIters;
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            uint globalTri = q.CandidatePrimitiveIndex() + frame->opaqueTriangleCount;
            uint i0 = rtIndices[globalTri * 3u + 0u];
            uint i1 = rtIndices[globalTri * 3u + 1u];
            uint i2 = rtIndices[globalTri * 3u + 2u];

            uint matWord = rtTriMatPacked[globalTri >> 1u];
            uint matIdx = (matWord >> ((globalTri & 1u) * 16u)) & 0xFFFFu;
            GpuMaterial mat = materials[matIdx];

            float2 b = q.CandidateTriangleBarycentrics();
            float b0 = 1.0 - b.x - b.y;
            float2 uv = attrs[i0].uv * b0 + attrs[i1].uv * b.x + attrs[i2].uv * b.y;
            uv = TransformUV(uv, mat.uvOffset, mat.uvScale, mat.uvRotation);

            float alpha = SampleBindless2DLevel(mat.baseColorTexIdx, mat.samplerIdx, uv, 0.0).a * mat.baseColorFactor.a;
            if (alpha >= mat.alphaCutoff) {
                q.CommitNonOpaqueTriangleHit();
                q.Abort();
            }
        }
    }

    return (q.CommittedStatus() == COMMITTED_NOTHING) ? 1.0 : 0.0;
}
