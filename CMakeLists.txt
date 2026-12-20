cmake_minimum_required(VERSION 3.25)
project(VanPrismX VERSION 0.1.0 LANGUAGES CXX C)

# ============================================================
# C++23 Standard & Global Build Settings
# ============================================================
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO ON)

option(VPX_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
option(VPX_BUILD_TESTS "Build VanPrismX GoogleTest suites" ON)

# Configure sanitizer options BEFORE Dependencies.cmake (forces Tracy=OFF and IPO=OFF)
include(cmake/Sanitizers.cmake)
# Fetch dependencies BEFORE project compiler options so 3rd-party targets stay isolated
include(cmake/Dependencies.cmake)
vpx_apply_sanitizers_to_deps()
include(cmake/CompilerOptions.cmake)
include(cmake/SlangShaders.cmake)

add_subdirectory(src)

if(VPX_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# Optional External Asset Fetcher Target
find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
    add_custom_target(fetch_assets
        COMMAND ${Python3_EXECUTABLE} "${PROJECT_SOURCE_DIR}/tools/fetch_assets.py"
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
        COMMENT "Fetching external VanPrismX test scenes (manifest.json)..."
        USES_TERMINAL
    )
endif()
