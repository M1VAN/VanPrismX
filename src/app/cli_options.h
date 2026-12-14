#pragma once

#include <cstdint>
#include <optional>

namespace vpx::app {

struct CliOptions {
    uint32_t smokeFrames = 0;
    bool requireValidation = false;
    bool syncVal = false;
    bool gpuAv = false;
    bool shaderPrintf = false;
};

[[nodiscard]] std::optional<CliOptions> ParseCliArgs(int argc, char** argv) noexcept;

} // End of namespace vpx::app
