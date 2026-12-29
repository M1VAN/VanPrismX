#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>

namespace vpx::app {

enum class CliParseError : uint8_t {
    MissingValue,
    InvalidValue
};

struct CliOptions {
    uint32_t smokeFrames = 0;
    bool requireValidation = false;
    bool syncVal = false;
    bool gpuAv = false;
    bool shaderPrintf = false;
    bool disableRt = false;
    std::filesystem::path hdriPath;
};

[[nodiscard]] std::expected<CliOptions, CliParseError> ParseCliArgs(int argc, const char* const* argv) noexcept;

} // End of namespace vpx::app
