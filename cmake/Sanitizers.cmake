# ============================================================
# Sanitizer & Runtime Verification Configuration
# Included BEFORE Dependencies.cmake so VPX_ENABLE_PROFILING and IPO
# are overridden prior to FetchContent_MakeAvailable(tracy).
# ============================================================

set(VPX_SANITIZER "OFF" CACHE STRING "Sanitizer mode: OFF, ASAN_UBSAN, ASAN, UBSAN, TSAN")
set_property(CACHE VPX_SANITIZER PROPERTY STRINGS "OFF" "ASAN_UBSAN" "ASAN" "UBSAN" "TSAN")

set(_vpx_valid_sanitizers "OFF" "ASAN_UBSAN" "ASAN" "UBSAN" "TSAN")
if(NOT VPX_SANITIZER IN_LIST _vpx_valid_sanitizers)
    message(FATAL_ERROR
        "Invalid VPX_SANITIZER='${VPX_SANITIZER}'. Allowed values: OFF, ASAN_UBSAN, ASAN, UBSAN, TSAN"
    )
endif()

add_library(vpx_sanitizers INTERFACE)

set(VPX_SAN_COMPILE_FLAGS "")
set(VPX_SAN_LINK_FLAGS "")

if(NOT VPX_SANITIZER STREQUAL "OFF")
    # Hard Invariant 1: Tracy hooks global allocations & worker threads that conflict with sanitizers
    set(VPX_ENABLE_PROFILING OFF CACHE BOOL "Disabled automatically when sanitizers are active" FORCE)

    # Hard Invariant 2: LTO/IPO degrades sanitizer stack traces and can clash with sanitizer passes.
    # Set both normal and cache variables because CMakeLists.txt sets normal variables (CMP0126=NEW).
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE OFF)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO OFF)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE OFF CACHE BOOL "" FORCE)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO OFF CACHE BOOL "" FORCE)

    if(MSVC AND NOT VPX_SANITIZER STREQUAL "ASAN")
        message(FATAL_ERROR
            "MSVC cl.exe only supports VPX_SANITIZER=ASAN (use Linux Clang/GCC for UBSAN/TSAN)."
        )
    endif()

    if(MSVC)
        # /RTC1 is incompatible with /fsanitize=address (D8016)
        string(REGEX REPLACE "/RTC[1csu]+" "" CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG}")
        string(REGEX REPLACE "/RTC[1csu]+" "" CMAKE_C_FLAGS_DEBUG "${CMAKE_C_FLAGS_DEBUG}")

        set(VPX_SAN_COMPILE_FLAGS /fsanitize=address)
        set(VPX_SAN_LINK_FLAGS /INCREMENTAL:NO)
    else()
        # Guard -fno-sanitize=vptr with COMPILE_LANGUAGE:CXX so pure-C targets (volk.c) avoid unused-arg warnings under Clang -Werror
        if(VPX_SANITIZER STREQUAL "ASAN_UBSAN")
            set(VPX_SAN_COMPILE_FLAGS
                -fsanitize=address,undefined
                $<$<COMPILE_LANGUAGE:CXX>:-fno-sanitize=vptr>
                -fno-sanitize-recover=all
                -fno-omit-frame-pointer
                -fno-optimize-sibling-calls
                -ftrivial-auto-var-init=pattern
                -g
                -O1
            )
            set(VPX_SAN_LINK_FLAGS -fsanitize=address,undefined -fno-sanitize=vptr)
        elseif(VPX_SANITIZER STREQUAL "ASAN")
            set(VPX_SAN_COMPILE_FLAGS
                -fsanitize=address
                -fno-omit-frame-pointer
                -fno-optimize-sibling-calls
                -ftrivial-auto-var-init=pattern
                -g
                -O1
            )
            set(VPX_SAN_LINK_FLAGS -fsanitize=address)
        elseif(VPX_SANITIZER STREQUAL "UBSAN")
            set(VPX_SAN_COMPILE_FLAGS
                -fsanitize=undefined
                $<$<COMPILE_LANGUAGE:CXX>:-fno-sanitize=vptr>
                -fno-sanitize-recover=all
                -fno-omit-frame-pointer
                -g
                -O1
            )
            set(VPX_SAN_LINK_FLAGS -fsanitize=undefined -fno-sanitize=vptr)
        elseif(VPX_SANITIZER STREQUAL "TSAN")
            set(VPX_SAN_COMPILE_FLAGS
                -fsanitize=thread
                -fno-omit-frame-pointer
                -fno-optimize-sibling-calls
                -g
                -O1
            )
            set(VPX_SAN_LINK_FLAGS -fsanitize=thread)
        endif()

        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND VPX_SANITIZER MATCHES "UBSAN")
            list(APPEND VPX_SAN_COMPILE_FLAGS
                "-fsanitize-ignorelist=${PROJECT_SOURCE_DIR}/tools/sanitizers/ubsan_ignorelist.txt"
            )
        endif()
    endif()

    target_compile_options(vpx_sanitizers INTERFACE ${VPX_SAN_COMPILE_FLAGS})
    target_link_options(vpx_sanitizers INTERFACE ${VPX_SAN_LINK_FLAGS})
    target_compile_definitions(vpx_sanitizers INTERFACE VPX_VMA_SANITIZER=1)

    if(VPX_SANITIZER MATCHES "ASAN")
        target_compile_definitions(vpx_sanitizers INTERFACE VPX_ASAN_ACTIVE=1)
    endif()

    message(STATUS "VanPrismX Sanitizer Mode: ${VPX_SANITIZER}")
else()
    # Always-on lightweight STL & stack hardening in Debug (0% overhead in Release/RelWithDebInfo)
    target_compile_options(vpx_sanitizers INTERFACE
        $<$<AND:$<CONFIG:Debug>,$<CXX_COMPILER_ID:GNU,Clang>>:-ftrivial-auto-var-init=pattern>
    )
    target_compile_definitions(vpx_sanitizers INTERFACE
        $<$<AND:$<CONFIG:Debug>,$<CXX_COMPILER_ID:GNU,Clang>>:_GLIBCXX_ASSERTIONS>
    )
endif()

# ============================================================
# Apply sanitizer instrumentation to FetchContent static deps
# ============================================================
function(vpx_apply_sanitizers_to_deps)
    if(VPX_SANITIZER STREQUAL "OFF")
        return()
    endif()

    foreach(_dep IN ITEMS enkiTS fastgltf meshoptimizer volk)
        if(TARGET ${_dep})
            target_compile_options(${_dep} PRIVATE ${VPX_SAN_COMPILE_FLAGS})
        endif()
    endforeach()

    # C-heavy dependencies (ktx, glfw) get ASan/TSan only to avoid third-party UBSan noise
    set(_dep_mem_flags "")
    if(VPX_SANITIZER MATCHES "ASAN")
        if(MSVC)
            set(_dep_mem_flags /fsanitize=address)
        else()
            set(_dep_mem_flags -fsanitize=address -fno-omit-frame-pointer -g -O1)
        endif()
    elseif(VPX_SANITIZER STREQUAL "TSAN")
        set(_dep_mem_flags -fsanitize=thread -fno-omit-frame-pointer -g -O1)
    endif()

    if(_dep_mem_flags)
        foreach(_dep IN ITEMS ktx glfw gtest gtest_main)
            if(TARGET ${_dep})
                target_compile_options(${_dep} PRIVATE ${_dep_mem_flags})
            endif()
        endforeach()
    endif()
endfunction()

# ============================================================
# Copy MSVC ASan runtime DLL next to the target binary
# ============================================================
function(vpx_deploy_msvc_asan_runtime target)
    if(MSVC AND VPX_SANITIZER STREQUAL "ASAN")
        get_filename_component(_vpx_msvc_bin_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
        set(_vpx_asan_rel "${_vpx_msvc_bin_dir}/clang_rt.asan_dynamic-x86_64.dll")
        set(_vpx_asan_dbg "${_vpx_msvc_bin_dir}/clang_rt.asan_dbg_dynamic-x86_64.dll")
        if(EXISTS "${_vpx_asan_rel}" AND EXISTS "${_vpx_asan_dbg}")
            set(_vpx_asan_dll "$<IF:$<CONFIG:Debug>,${_vpx_asan_dbg},${_vpx_asan_rel}>")
        elseif(EXISTS "${_vpx_asan_rel}")
            set(_vpx_asan_dll "${_vpx_asan_rel}")
        elseif(EXISTS "${_vpx_asan_dbg}")
            set(_vpx_asan_dll "${_vpx_asan_dbg}")
        else()
            message(WARNING "MSVC ASan runtime DLL not found next to ${CMAKE_CXX_COMPILER}")
            return()
        endif()
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "${_vpx_asan_dll}"
                "$<TARGET_FILE_DIR:${target}>"
            COMMENT "Copying MSVC ASan runtime DLL"
            VERBATIM
        )
    endif()
endfunction()
