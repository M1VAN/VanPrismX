# ============================================================
# Vulkan SDK & External Dependencies (FetchContent)
# Included BEFORE project warning flags so 3rd-party targets aren't polluted
# ============================================================

find_package(Vulkan REQUIRED)
include(FetchContent)

# 1. Vulkan Memory Allocator (VMA)
FetchContent_Declare(
    VulkanMemoryAllocator
    GIT_REPOSITORY https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator.git
    GIT_TAG        v3.4.0
    SYSTEM
)
FetchContent_MakeAvailable(VulkanMemoryAllocator)

# 2. GLFW (Windowing)
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG        3.4
)
FetchContent_MakeAvailable(glfw)

# 3. KTX2 (Texture Loading)
set(KTX_FEATURE_TESTS OFF CACHE BOOL "" FORCE)
set(KTX_FEATURE_DOCS OFF CACHE BOOL "" FORCE)
set(KTX_FEATURE_TOOLS OFF CACHE BOOL "" FORCE)
set(KTX_FEATURE_STATIC_LIBRARY ON CACHE BOOL "" FORCE)

FetchContent_Declare(
    ktx
    GIT_REPOSITORY https://github.com/KhronosGroup/KTX-Software.git
    GIT_TAG        v4.4.2
)
FetchContent_MakeAvailable(ktx)

# 4. Volk (Vulkan Meta-Loader)
FetchContent_Declare(
    volk
    GIT_REPOSITORY https://github.com/zeux/volk.git
    GIT_TAG        vulkan-sdk-1.4.350.0
)
FetchContent_MakeAvailable(volk)

# 5. meshoptimizer (Meshlet generation, cluster bounds & LODs)
FetchContent_Declare(
    meshoptimizer
    GIT_REPOSITORY https://github.com/zeux/meshoptimizer.git
    GIT_TAG        v1.3
)
FetchContent_MakeAvailable(meshoptimizer)
target_compile_options(meshoptimizer PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-mavx2 -mfma -fno-math-errno -fno-trapping-math>
    $<$<CXX_COMPILER_ID:MSVC>:/arch:AVX2 /fp:except->
)

# 6. Tracy Profiler
option(VPX_ENABLE_PROFILING "Enable Tracy Profiler" ON)

if(VPX_ENABLE_PROFILING)
    FetchContent_Declare(
        tracy
        GIT_REPOSITORY https://github.com/wolfpld/tracy.git
        GIT_TAG        v0.14.0
        SYSTEM
    )
    set(TRACY_ENABLE ON CACHE BOOL "" FORCE)
    set(TRACY_ON_DEMAND ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(tracy)
endif()

# 7. Dear ImGui (Docking Branch)
FetchContent_Declare(
    imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG        v1.92.9b-docking
)
FetchContent_MakeAvailable(imgui)

# 8. fastgltf (SIMD-accelerated C++20 glTF 2.0 Loader)
set(FASTGLTF_ENABLE_DEPRECATED_WARNINGS OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    fastgltf
    GIT_REPOSITORY https://github.com/spnda/fastgltf.git
    GIT_TAG        v0.9.0
    SYSTEM
)
FetchContent_MakeAvailable(fastgltf)
target_compile_options(fastgltf PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-mavx2 -mfma -fno-math-errno -fno-trapping-math>
    $<$<CXX_COMPILER_ID:MSVC>:/arch:AVX2 /fp:except->
)

# 9. GLM (Header-Only Math Library)
set(GLM_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLM_BUILD_LIBRARY OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    glm
    GIT_REPOSITORY https://github.com/g-truc/glm.git
    GIT_TAG        1.0.3
    SYSTEM
)
FetchContent_MakeAvailable(glm)

# 10. enkiTS (Lightweight C++ Work-Stealing Task Scheduler)
set(ENKITS_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(ENKITS_BUILD_C_INTERFACE OFF CACHE BOOL "" FORCE)
set(ENKITS_INSTALL OFF CACHE BOOL "" FORCE)
set(ENKITS_BUILD_SHARED OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    enkiTS
    GIT_REPOSITORY https://github.com/dougbinks/enkiTS.git
    GIT_TAG        v1.12
    SYSTEM
)
FetchContent_MakeAvailable(enkiTS)
target_compile_options(enkiTS PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-fno-exceptions -fno-rtti>
    $<$<CXX_COMPILER_ID:MSVC>:/EHs-c- /GR->
)

# 11. GoogleTest (Tier 0 CPU & Tier 1 GPU Test Runner)
if(VPX_BUILD_TESTS)
    set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)

    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG        v1.17.0
        SYSTEM
    )
    FetchContent_MakeAvailable(googletest)

    foreach(_gtest_tgt IN ITEMS gtest gtest_main)
        if(TARGET ${_gtest_tgt})
            if(MSVC)
                # GoogleTest sets -EHsc -D_HAS_EXCEPTIONS=1 in COMPILE_FLAGS, which CMake emits
                # after COMPILE_DEFINITIONS and overrides _HAS_EXCEPTIONS=0 (C4530 under -WX /EHs-c-).
                get_target_property(_gtest_flags ${_gtest_tgt} COMPILE_FLAGS)
                if(_gtest_flags)
                    string(REPLACE "-EHsc" "-EHs-c-" _gtest_flags "${_gtest_flags}")
                    string(REPLACE "-D_HAS_EXCEPTIONS=1" "-D_HAS_EXCEPTIONS=0" _gtest_flags "${_gtest_flags}")
                    set_target_properties(${_gtest_tgt} PROPERTIES COMPILE_FLAGS "${_gtest_flags}")
                endif()
            endif()
            target_compile_options(${_gtest_tgt} PRIVATE
                $<$<CXX_COMPILER_ID:GNU,Clang>:-fno-exceptions -fno-rtti>
                $<$<AND:$<CXX_COMPILER_ID:Clang>,$<VERSION_GREATER_EQUAL:$<CXX_COMPILER_VERSION>,20>>:-Wno-character-conversion>
                $<$<CXX_COMPILER_ID:MSVC>:/EHs-c- /GR->
            )
            target_compile_definitions(${_gtest_tgt} PUBLIC
                GTEST_HAS_EXCEPTIONS=0
                GTEST_HAS_RTTI=0
                $<$<CXX_COMPILER_ID:MSVC>:_HAS_EXCEPTIONS=0>
            )
        endif()
    endforeach()
endif()

# 12. tinyexr (OpenEXR Loader, BSD-3-Clause; SOURCE_SUBDIR skips upstream sample/test CMakeLists)
FetchContent_Declare(
    tinyexr
    GIT_REPOSITORY https://github.com/syoyo/tinyexr.git
    GIT_TAG        v1.0.9
    SOURCE_SUBDIR  deps/miniz
)
FetchContent_MakeAvailable(tinyexr)
