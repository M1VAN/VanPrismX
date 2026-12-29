#include "app/cli_options.h"
#include "core/logging.h"

#include <charconv>
#include <string_view>

namespace vpx::app {

std::expected<CliOptions, CliParseError> ParseCliArgs(int argc, const char* const* argv) noexcept {
    CliOptions opts{};
    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg == "--require-validation") {
            opts.requireValidation = true;
        } else if (arg == "--sync-val") {
            opts.syncVal = true;
        } else if (arg == "--gpu-av") {
            opts.gpuAv = true;
        } else if (arg == "--shader-printf") {
            opts.shaderPrintf = true;
        } else if (arg == "--disable-rt") {
            opts.disableRt = true;
        } else if (arg == "--hdri") {
            if (i + 1 >= argc) {
                VPX_LOG_ERROR(App, "--hdri requires a path to a .hdr or .exr file");
                return std::unexpected(CliParseError::MissingValue);
            }
            std::string_view val(argv[++i]);
            if (val.empty()) {
                VPX_LOG_ERROR(App, "--hdri path cannot be empty");
                return std::unexpected(CliParseError::InvalidValue);
            }
            opts.hdriPath = std::filesystem::path(val);
        } else if (arg == "--smoke-frames") {
            if (i + 1 >= argc) {
                VPX_LOG_ERROR(App, "--smoke-frames requires a positive integer argument");
                return std::unexpected(CliParseError::MissingValue);
            }
            std::string_view val(argv[++i]);
            uint32_t count = 0;
            auto [ptr, ec] = std::from_chars(val.data(), val.data() + val.size(), count);
            if (ec != std::errc{} || ptr != val.data() + val.size() || count == 0) {
                VPX_LOG_ERROR(App, "Invalid --smoke-frames value '{}'", val);
                return std::unexpected(CliParseError::InvalidValue);
            }
            opts.smokeFrames = count;
        } else {
            VPX_LOG_WARN(App, "Unknown CLI argument '{}'", arg);
        }
    }
    return opts;
}

} // End of namespace vpx::app
