#include "gpu_test_env.h"

#include <gtest/gtest.h>

#include <string_view>

int main(int argc, char** argv) {
    bool enableGpuAv = false;
    int filteredArgc = 1;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--gpu-av") {
            enableGpuAv = true;
        } else {
            argv[filteredArgc++] = argv[i];
        }
    }
    argc = filteredArgc;

    ::testing::InitGoogleTest(&argc, argv);
    ::testing::AddGlobalTestEnvironment(new vpx::test::GpuTestEnvironment(enableGpuAv));
    return RUN_ALL_TESTS();
}
