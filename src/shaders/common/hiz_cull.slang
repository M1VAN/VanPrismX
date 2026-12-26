// VanPrismX - Hi-Z Analytical Sphere Projection (Mara & McGuire 2013) & Nanite 4x4 Load() Test
module hiz_cull;

// Projects a view-space bounding sphere (RH view space, -Z forward, C.z < 0 in front of camera)
// to a tight screen-space UV AABB [u0, v0, u1, v1] in Vulkan Y-down coordinates [0, 1].
// Returns false if the sphere intersects/crosses the near plane (caller treats as conservatively visible)
// or projects completely outside [0, 1]^2.
public bool ProjectSphereViewToUV(
    float3 C,
    float r,
    float zNear,
    float P00,
    float P11,
    out float4 aabbUV
) {
    aabbUV = float4(0.0, 0.0, 1.0, 1.0);

    // Near-plane guard: guarantees c.z > r + zNear > r, so denominators below are strictly > 0.
    if (-C.z - r <= zNear) {
        return false;
    }

    float3 c = float3(C.x, C.y, -C.z);

    // Horizontal tangent slopes (x, z)
    float2 cx = float2(c.x, c.z);
    float vx = sqrt(max(dot(cx, cx) - r * r, 0.0));
    float minx = (vx * cx.x - r * cx.y) / (vx * cx.y + r * cx.x);
    float maxx = (vx * cx.x + r * cx.y) / (vx * cx.y - r * cx.x);

    // Vertical tangent slopes (y, z)
    float2 cy = float2(c.y, c.z);
    float vy = sqrt(max(dot(cy, cy) - r * r, 0.0));
    float miny = (vy * cy.x - r * cy.y) / (vy * cy.y + r * cy.x);
    float maxy = (vy * cy.x + r * cy.y) / (vy * cy.y - r * cy.x);

    // Map to Vulkan Y-down UV [0, 1] using P00 = proj[0][0] and P11 = abs(proj[1][1])
    float u0 = minx * P00 * 0.5 + 0.5;
    float u1 = maxx * P00 * 0.5 + 0.5;
    float v0 = 0.5 - maxy * P11 * 0.5;
    float v1 = 0.5 - miny * P11 * 0.5;

    aabbUV = saturate(float4(min(u0, u1), min(v0, v1), max(u0, u1), max(v0, v1)));
    return (aabbUV.z > aabbUV.x) && (aabbUV.w > aabbUV.y);
}

// Exact finite Reverse-Z depth of the closest point on a view-space sphere.
// Matches glm::perspectiveRH_ZO(fov, aspect, farPlane, nearPlane) (1.0 at zNear, 0.0 at zFar).
// Clamped at 0.0 so sky (0.0) never falsely occludes even if frustum culling is disabled.
public float ComputeSphereClosestDepthReverseZ(float3 C, float r, float zNear, float zFar) {
    float closestDist = max(-C.z - r, zNear);
    float denom = max(zFar - zNear, 1e-6);
    return max((zNear * zFar) / (denom * closestDist) - (zNear / denom), 0.0);
}

// Portable Nanite 4x4 Load() Hi-Z occlusion test (zero samplerFilterMinmax dependency).
// Reverse-Z convention: sphereDepth < minDepth means strictly farther than the farthest occluder -> occluded.
public bool IsOccludedHiZ_Nanite4x4(
    Texture2D<float4> hizTex,
    uint2 hizDim,
    uint mipCount,
    float4 aabbUV,
    float sphereDepth
) {
    if (hizDim.x == 0u || hizDim.y == 0u || mipCount == 0u) {
        return false;
    }

    float2 minPx = aabbUV.xy * float2(hizDim);
    float2 maxPx = aabbUV.zw * float2(hizDim);
    float2 sizePx = max(maxPx - minPx, float2(1.0, 1.0));

    uint mip = uint(clamp(ceil(log2(max(sizePx.x, sizePx.y))) - 2.0, 0.0, float(mipCount - 1u)));
    uint2 mipDim = max(hizDim >> mip, uint2(1u, 1u));
    float invScale = 1.0 / float(1u << mip);

    int2 p0 = clamp(int2(floor(minPx * invScale)), int2(0, 0), int2(mipDim) - int2(1, 1));
    int2 p1 = clamp(int2(floor(maxPx * invScale)), int2(0, 0), int2(mipDim) - int2(1, 1));

    // Guarantee footprint span <= 4x4 texels (bump mip if rounding straddled 5 texels)
    if (max(p1.x - p0.x, p1.y - p0.y) >= 4 && (mip + 1u) < mipCount) {
        mip += 1u;
        mipDim = max(hizDim >> mip, uint2(1u, 1u));
        invScale = 1.0 / float(1u << mip);
        p0 = clamp(int2(floor(minPx * invScale)), int2(0, 0), int2(mipDim) - int2(1, 1));
        p1 = clamp(int2(floor(maxPx * invScale)), int2(0, 0), int2(mipDim) - int2(1, 1));
    }

    float minDepth = 1.0;
    for (int y = p0.y; y <= p1.y; ++y) {
        for (int x = p0.x; x <= p1.x; ++x) {
            minDepth = min(minDepth, hizTex.Load(int3(x, y, int(mip))).r);
        }
    }

    return sphereDepth < minDepth;
}
