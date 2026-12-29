#include "app/cli_options.h"

#include <gtest/gtest.h>

#include <expected>
#include <initializer_list>
#include <vector>

namespace {

[[nodiscard]] std::expected<vpx::app::CliOptions, vpx::app::CliParseError>
Parse(std::initializer_list<const char*> args) {
    std::vector<const char*> argv(args);
    return vpx::app::ParseCliArgs(static_cast<int>(argv.size()), argv.data());
}

TEST(CliOptionsTest, DefaultArgsReturnZeroedOptions) {
    const auto opts = Parse({ "VanPrismX" });
    ASSERT_TRUE(opts.has_value());
    EXPECT_EQ(opts->smokeFrames, 0u);
    EXPECT_FALSE(opts->requireValidation);
    EXPECT_FALSE(opts->syncVal);
    EXPECT_FALSE(opts->gpuAv);
    EXPECT_FALSE(opts->shaderPrintf);
    EXPECT_FALSE(opts->disableRt);
    EXPECT_TRUE(opts->hdriPath.empty());
}

TEST(CliOptionsTest, ParsesAllValidFlags) {
    const auto opts = Parse({
        "VanPrismX",
        "--smoke-frames", "5",
        "--require-validation",
        "--sync-val",
        "--gpu-av",
        "--shader-printf",
        "--disable-rt",
        "--hdri", "assets/hdri/studio.exr"
    });
    ASSERT_TRUE(opts.has_value());
    EXPECT_EQ(opts->smokeFrames, 5u);
    EXPECT_TRUE(opts->requireValidation);
    EXPECT_TRUE(opts->syncVal);
    EXPECT_TRUE(opts->gpuAv);
    EXPECT_TRUE(opts->shaderPrintf);
    EXPECT_TRUE(opts->disableRt);
    EXPECT_EQ(opts->hdriPath, std::filesystem::path("assets/hdri/studio.exr"));
}

TEST(CliOptionsTest, RejectsMissingOrEmptyHdriPath) {
    const auto missing = Parse({ "VanPrismX", "--hdri" });
    ASSERT_FALSE(missing.has_value());
    EXPECT_EQ(missing.error(), vpx::app::CliParseError::MissingValue);

    const auto empty = Parse({ "VanPrismX", "--hdri", "" });
    ASSERT_FALSE(empty.has_value());
    EXPECT_EQ(empty.error(), vpx::app::CliParseError::InvalidValue);
}

TEST(CliOptionsTest, RejectsInvalidSmokeFramesValues) {
    const auto missing = Parse({ "VanPrismX", "--smoke-frames" });
    ASSERT_FALSE(missing.has_value());
    EXPECT_EQ(missing.error(), vpx::app::CliParseError::MissingValue);

    const char* const invalidValues[] = { "0", "-3", "12abc", "4294967296", "", " 5" };
    for (const char* bad : invalidValues) {
        const auto res = Parse({ "VanPrismX", "--smoke-frames", bad });
        ASSERT_FALSE(res.has_value()) << "Expected rejection for '" << bad << "'";
        EXPECT_EQ(res.error(), vpx::app::CliParseError::InvalidValue);
    }
}

TEST(CliOptionsTest, UnknownFlagsWarnAndContinue) {
    const auto opts = Parse({ "VanPrismX", "--unknown-flag", "--gpu-av" });
    ASSERT_TRUE(opts.has_value());
    EXPECT_TRUE(opts->gpuAv);
}

} // namespace
