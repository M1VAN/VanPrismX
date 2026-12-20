module test_harness;

public static const uint k_MaxTestFailures = 64u;

public struct GpuTestFailure {
    public uint testId;
    public float expected;
    public float actual;
    public float tolerance;
};

public struct GpuTestResult {
    public uint passCount;
    public uint failCount;
    public GpuTestFailure failures[k_MaxTestFailures];
};

public struct TestPushConstants {
    public GpuTestResult* result;
};

public void RecordPass(GpuTestResult* result) {
    InterlockedAdd(result->passCount, 1u);
}

public void RecordFail(GpuTestResult* result, uint testId, float expected, float actual, float tolerance) {
    uint idx = 0u;
    InterlockedAdd(result->failCount, 1u, idx);
    if (idx < k_MaxTestFailures) {
        result->failures[idx].testId = testId;
        result->failures[idx].expected = expected;
        result->failures[idx].actual = actual;
        result->failures[idx].tolerance = tolerance;
    }
}

public void ExpectTrue(GpuTestResult* result, uint testId, bool cond) {
    if (cond) {
        RecordPass(result);
    } else {
        RecordFail(result, testId, 1.0, 0.0, 0.0);
    }
}

public void ExpectFinite(GpuTestResult* result, uint testId, float v) {
    if (!isnan(v) && !isinf(v)) {
        RecordPass(result);
    } else {
        RecordFail(result, testId, 0.0, v, 0.0);
    }
}

public void ExpectFinite3(GpuTestResult* result, uint testId, float3 v) {
    if (!any(isnan(v)) && !any(isinf(v))) {
        RecordPass(result);
    } else {
        float bad = (isnan(v.x) || isinf(v.x)) ? v.x : ((isnan(v.y) || isinf(v.y)) ? v.y : v.z);
        RecordFail(result, testId, 0.0, bad, 0.0);
    }
}

public void ExpectNear(GpuTestResult* result, uint testId, float actual, float expected, float tol) {
    if (!isnan(actual) && !isinf(actual) && abs(actual - expected) <= tol) {
        RecordPass(result);
    } else {
        RecordFail(result, testId, expected, actual, tol);
    }
}
