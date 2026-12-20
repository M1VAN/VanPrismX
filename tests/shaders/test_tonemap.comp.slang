import common.tonemap;
import test_harness;

[[vk::push_constant]]
TestPushConstants pushConstants;

[shader("compute")]
[numthreads(1, 1, 1)]
void main() {
    GpuTestResult* res = pushConstants.result;

    // 1. Black maps to ~0 and bright HDR stays within [0, 1]
    float3 neutralZero = ToneMapPBRNeutral(float3(0.0));
    float3 agxZero     = ToneMapAgX(float3(0.0));
    float3 acesZero    = ToneMapACES(float3(0.0));
    ExpectNear(res, 1u, neutralZero.x, 0.0, 1e-3);
    ExpectNear(res, 2u, agxZero.x, 0.0, 5e-3);
    ExpectNear(res, 3u, acesZero.x, 0.0, 1e-3);

    float3 samples[5] = {
        float3(0.0),
        float3(0.1),
        float3(1.0),
        float3(10.0),
        float3(100.0)
    };

    float prevN = -1.0;
    float prevA = -1.0;
    float prevC = -1.0;
    for (uint i = 0u; i < 5u; ++i) {
        float3 n = ToneMapPBRNeutral(samples[i]);
        float3 a = ToneMapAgX(samples[i]);
        float3 c = ToneMapACES(samples[i]);

        ExpectTrue(res, 10u + i, !any(isnan(n)) && all(n >= 0.0) && all(n <= 1.0));
        ExpectTrue(res, 20u + i, !any(isnan(a)) && all(a >= 0.0) && all(a <= 1.0));
        ExpectTrue(res, 30u + i, !any(isnan(c)) && all(c >= 0.0) && all(c <= 1.0));

        // Monotonic non-decreasing along gray ramp
        ExpectTrue(res, 40u + i, n.x >= prevN - 1e-5);
        ExpectTrue(res, 50u + i, a.x >= prevA - 1e-5);
        ExpectTrue(res, 60u + i, c.x >= prevC - 1e-5);
        prevN = n.x;
        prevA = a.x;
        prevC = c.x;
    }

    // Extreme HDR input remains bounded
    float3 nHi = ToneMapPBRNeutral(float3(10000.0));
    float3 aHi = ToneMapAgX(float3(10000.0));
    float3 cHi = ToneMapACES(float3(10000.0));
    ExpectTrue(res, 70u, !any(isnan(nHi)) && all(nHi >= 0.0) && all(nHi <= 1.0));
    ExpectTrue(res, 71u, !any(isnan(aHi)) && all(aHi >= 0.0) && all(aHi <= 1.0));
    ExpectTrue(res, 72u, !any(isnan(cHi)) && all(cHi >= 0.0) && all(cHi <= 1.0));

    // 2. LinearToSrgb reference points
    float3 srgb0 = LinearToSrgb(float3(0.0));
    float3 srgb1 = LinearToSrgb(float3(1.0));
    float3 srgbMid = LinearToSrgb(float3(0.5));
    ExpectNear(res, 80u, srgb0.x, 0.0, 1e-5);
    ExpectNear(res, 81u, srgb1.x, 1.0, 1e-5);
    ExpectNear(res, 82u, srgbMid.x, 0.73536, 1e-3);
}
