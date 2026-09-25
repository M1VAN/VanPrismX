#pragma once

#include <filesystem>
#include <system_error>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif


namespace vpx::core::platform {

[[nodiscard]] inline std::filesystem::path GetExecutablePath() noexcept {
    std::error_code ec;
#if defined(__linux__)
    auto path = std::filesystem::canonical("/proc/self/exe", ec);
    if (!ec) {
        return path;
    }
    return std::filesystem::read_symlink("/proc/self/exe", ec);
#elif defined(_WIN32)
    wchar_t buffer[1024];
    DWORD len = GetModuleFileNameW(nullptr, buffer, static_cast<DWORD>(std::size(buffer)));
    if (len > 0 && len < std::size(buffer)) {
        return std::filesystem::path(buffer);
    }
#endif
    return std::filesystem::current_path(ec);
}

[[nodiscard]] inline std::filesystem::path FindProjectRoot() noexcept {
    std::error_code ec;
    auto dir = GetExecutablePath().parent_path();

    // Walk upwards until we locate CMakeLists.txt and src/assets
    while (!dir.empty() && dir != dir.root_path()) {
        if (std::filesystem::exists(dir / "CMakeLists.txt", ec) &&
            std::filesystem::exists(dir / "src/assets", ec)) {
            return dir;
        }
        dir = dir.parent_path();
    }
    return std::filesystem::current_path(ec); // Fallback to current working directory
}
} // End of namespace vpx::core::platform
