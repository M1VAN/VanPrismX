// Tier 1 GPU test shader for VK_KHR_ray_query (Sub-Phase 2.5b).
// Mode 0: Analytic hit distance / status (1 ray per invocation)
// Mode 1: Zero self-intersection across 256 hemisphere rays with Wachter & Binder OffsetRayOrigin
// Mode 2: Alpha-mask cutout traversal (OPAQUE wall at z=-10, MASK checkerboard at z=-5)

struct RayTestInput {
    float4 originAndTMin; // xyz = origin, w = tMin
    float4 dirAndTMax;    // xyz = dir,    w = tMax
};

struct RayTestOutput {
    uint status;          // 0 = miss, 1 = triangle hit
    uint geometryIndex;
    uint primitiveIndex;
    float hitT;
};

struct PushConstants {
    uint64_t inputsAddr;
    uint64_t outputsAddr;
    uint rayCount;
    uint mode;            // 0 = direct ray, 1 = offset-origin hemisphere, 2 = alpha-mask checkerboard
};

[[vk::binding(0, 0)]]
RaytracingAccelerationStructure g_tlas;

[[vk::push_constant]]
PushConstants pc;

// Ref: Carsten Wachter and Nikolaus Binder, "A Fast and Robust Method for Avoiding Self-Intersection",
// in Ray Tracing Gems (Apress, 2019), Chapter 6, Listing 6-1.
float3 OffsetRayOrigin(float3 p, float3 n) {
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

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID) {
    uint idx = dispatchThreadId.x;
    if (idx >= pc.rayCount) {
        return;
    }

    RayTestInput* inputs = (RayTestInput*)pc.inputsAddr;
    RayTestOutput* outputs = (RayTestOutput*)pc.outputsAddr;

    RayDesc ray;
    ray.Origin = inputs[idx].originAndTMin.xyz;
    ray.TMin = inputs[idx].originAndTMin.w;
    ray.Direction = inputs[idx].dirAndTMax.xyz;
    ray.TMax = inputs[idx].dirAndTMax.w;

    if (pc.mode == 1u) {
        ray.Origin = OffsetRayOrigin(ray.Origin, float3(0.0, 1.0, 0.0));
    }

    RayQuery<RAY_FLAG_SKIP_CLOSEST_HIT_SHADER> q;
    q.TraceRayInline(g_tlas, RAY_FLAG_NONE, 0xFFu, ray);

    uint guard = 0u;
    while (q.Proceed() && guard < 64u) {
        ++guard;
        if (pc.mode == 2u && q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            // Analytic checkerboard on the z = -5 quad covering x in [-2, 2], y in [-2, 2].
            float3 hitPos = ray.Origin + ray.Direction * q.CandidateTriangleRayT();
            int cx = int(floor(hitPos.x + 2.0));
            int cy = int(floor(hitPos.y + 2.0));
            if (((cx + cy) & 1) == 0) {
                q.CommitNonOpaqueTriangleHit();
            }
        }
    }

    RayTestOutput outVal;
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        outVal.status = 1u;
        outVal.geometryIndex = q.CommittedGeometryIndex();
        outVal.primitiveIndex = q.CommittedPrimitiveIndex();
        outVal.hitT = q.CommittedRayT();
    } else {
        outVal.status = 0u;
        outVal.geometryIndex = 0u;
        outVal.primitiveIndex = 0u;
        outVal.hitT = -1.0;
    }
    outputs[idx] = outVal;
}
