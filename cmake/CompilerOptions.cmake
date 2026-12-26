# ============================================================
# VanPrismX Compiler Flags & Preprocessor Definitions
# ============================================================

add_library(vpx_compiler_options INTERFACE)

target_compile_options(vpx_compiler_options INTERFACE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU,Clang>>:
        -fno-exceptions
        -fno-rtti
        -fno-math-errno
        -fno-trapping-math
        -mavx2
        -mfma
        -Wall
        -Wextra
        -Wpedantic
        -Wshadow
        -Wno-unused-parameter
        -Wno-missing-field-initializers
        $<$<BOOL:${VPX_WARNINGS_AS_ERRORS}>:-Werror>
    >
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:
        /EHs-c-
        /GR-
        /Zc:preprocessor
        /utf-8
        /arch:AVX2
        /W4
        /wd4324 # Intentional alignas() padding on GPU structs / classes holding them
        $<$<BOOL:${VPX_WARNINGS_AS_ERRORS}>:/WX>
    >
)

target_compile_definitions(vpx_compiler_options INTERFACE
    GLFW_INCLUDE_NONE
    $<$<PLATFORM_ID:Windows>:WIN32_LEAN_AND_MEAN NOMINMAX>
    $<$<CXX_COMPILER_ID:MSVC>:_HAS_EXCEPTIONS=0>
)
