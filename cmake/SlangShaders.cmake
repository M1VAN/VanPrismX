# ============================================================
# Slang Shader Compiler Target & SPIR-V Validation Target
# ============================================================

find_program(SLANG_COMPILER slangc
    HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin"
    REQUIRED
)
find_program(SPIRV_VAL spirv-val
    HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin"
    REQUIRED
)

set(SHADER_SRC_DIR "${PROJECT_SOURCE_DIR}/src/shaders")
set(SHADER_BIN_DIR "${PROJECT_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY "${SHADER_BIN_DIR}")

set(SHADER_COMMON_FILES
    "${SHADER_SRC_DIR}/common/gpu_types.slang"
    "${SHADER_SRC_DIR}/common/bindless.slang"
    "${SHADER_SRC_DIR}/common/hiz_cull.slang"
    "${SHADER_SRC_DIR}/common/barycentrics.slang"
    "${SHADER_SRC_DIR}/common/pbr.slang"
    "${SHADER_SRC_DIR}/common/ibl.slang"
    "${SHADER_SRC_DIR}/common/tonemap.slang"
    "${SHADER_SRC_DIR}/common/meshlet_unpack.slang"
    "${SHADER_SRC_DIR}/common/visbuffer_debug.slang"
    "${SHADER_SRC_DIR}/common/z_sampling.slang"
    "${SHADER_SRC_DIR}/common/rt_shadow.slang"
    "${SHADER_SRC_DIR}/common/hdri_sampling.slang"
    "${SHADER_SRC_DIR}/common/restir_di.slang"
    "${SHADER_SRC_DIR}/common/rt_sampling.slang"
    "${SHADER_SRC_DIR}/common/spatial_hash_grid.slang"
)

if(NOT VPX_SANITIZER STREQUAL "OFF")
    set(VPX_SLANG_DEBUG_FLAGS -g2 -DVPX_SHADER_DEBUG=1)
else()
    set(VPX_SLANG_DEBUG_FLAGS
        "-g$<IF:$<CONFIG:Debug>,2,0>"
        "-DVPX_SHADER_DEBUG=$<IF:$<CONFIG:Debug>,1,0>"
    )
endif()

function(vpx_add_slang_shader SOURCE_FILE STAGE OUTPUT_FILE)
    set(SLANG_CAPABILITY "spvGroupNonUniform+spvGroupNonUniformBallot+spvGroupNonUniformShuffle")
    if(${ARGC} GREATER 3)
        set(SLANG_CAPABILITY "${SLANG_CAPABILITY}+${ARGV3}")
    endif()
    set(SLANG_DEPFILE "${SHADER_BIN_DIR}/${OUTPUT_FILE}.d")
    set(DEPFILE_ARG "")
    if(CMAKE_GENERATOR MATCHES "Ninja|Makefiles")
        set(DEPFILE_ARG DEPFILE "${SLANG_DEPFILE}")
    endif()
    add_custom_command(
        OUTPUT "${SHADER_BIN_DIR}/${OUTPUT_FILE}"
        COMMAND ${SLANG_COMPILER} "${SHADER_SRC_DIR}/${SOURCE_FILE}"
                -I "${SHADER_SRC_DIR}"
                -stage ${STAGE}
                -target spirv
                -profile spirv_1_6
                -capability ${SLANG_CAPABILITY}
                -fvk-use-scalar-layout
                -warnings-as-errors all
                -Wno-41012
                ${VPX_SLANG_DEBUG_FLAGS}
                -depfile "${SLANG_DEPFILE}"
                -entry main
                -o "${SHADER_BIN_DIR}/${OUTPUT_FILE}"
        COMMAND ${SPIRV_VAL}
                --target-env vulkan1.3
                --scalar-block-layout
                "${SHADER_BIN_DIR}/${OUTPUT_FILE}"
        DEPENDS "${SHADER_SRC_DIR}/${SOURCE_FILE}" ${SHADER_COMMON_FILES}
        ${DEPFILE_ARG}
        COMMENT "Compiling & Validating Slang Shader (${STAGE}): ${SOURCE_FILE}"
        VERBATIM
    )
endfunction()

vpx_add_slang_shader("culling/meshlet_cull.comp.slang"           compute  "meshlet_cull.comp.spv")
vpx_add_slang_shader("culling/meshlet_cull_finalize.comp.slang"  compute  "meshlet_cull_finalize.comp.spv")
vpx_add_slang_shader("visibility/meshlet.mesh.slang"             mesh     "meshlet.mesh.spv")
vpx_add_slang_shader("visibility/meshlet.frag.slang"             fragment "meshlet.frag.spv")
vpx_add_slang_shader("visibility/meshlet_mask.mesh.slang"        mesh     "meshlet_mask.mesh.spv")
vpx_add_slang_shader("visibility/meshlet_mask.frag.slang"        fragment "meshlet_mask.frag.spv")
vpx_add_slang_shader("visibility/visbuffer_resolve.comp.slang"   compute  "visbuffer_resolve.comp.spv")
vpx_add_slang_shader("ibl/dfg_lut.comp.slang"                    compute  "dfg_lut.comp.spv")
vpx_add_slang_shader("ibl/equirect_to_cubemap.comp.slang"        compute  "equirect_to_cubemap.comp.spv")
vpx_add_slang_shader("post/fullscreen.mesh.slang"                mesh     "fullscreen.mesh.spv")
vpx_add_slang_shader("post/tonemap.frag.slang"                   fragment "tonemap.frag.spv")
vpx_add_slang_shader("hiz/hiz_mip0.comp.slang"                   compute  "hiz_mip0.comp.spv")
vpx_add_slang_shader("hiz/hiz_downsample.comp.slang"             compute  "hiz_downsample.comp.spv")
vpx_add_slang_shader("rt/shadow_ray.comp.slang"                  compute  "shadow_ray.comp.spv" "spvRayQueryKHR")
vpx_add_slang_shader("rt/restir_di_presample.comp.slang"         compute  "restir_di_presample.comp.spv")
vpx_add_slang_shader("rt/restir_di_initial.comp.slang"           compute  "restir_di_initial.comp.spv" "spvRayQueryKHR")
vpx_add_slang_shader("rt/restir_di_duplication.comp.slang"       compute  "restir_di_duplication.comp.spv")
vpx_add_slang_shader("rt/restir_di_reuse.comp.slang"             compute  "restir_di_reuse.comp.spv" "spvRayQueryKHR")
vpx_add_slang_shader("rt/rtgi_trace.comp.slang"                  compute  "rtgi_trace.comp.spv" "spvRayQueryKHR")
vpx_add_slang_shader("rt/hash_grid_resolve.comp.slang"           compute  "hash_grid_resolve.comp.spv")

add_custom_target(vpx_shaders ALL
    DEPENDS
        "${SHADER_BIN_DIR}/meshlet_cull.comp.spv"
        "${SHADER_BIN_DIR}/meshlet_cull_finalize.comp.spv"
        "${SHADER_BIN_DIR}/meshlet.mesh.spv"
        "${SHADER_BIN_DIR}/meshlet.frag.spv"
        "${SHADER_BIN_DIR}/meshlet_mask.mesh.spv"
        "${SHADER_BIN_DIR}/meshlet_mask.frag.spv"
        "${SHADER_BIN_DIR}/visbuffer_resolve.comp.spv"
        "${SHADER_BIN_DIR}/dfg_lut.comp.spv"
        "${SHADER_BIN_DIR}/equirect_to_cubemap.comp.spv"
        "${SHADER_BIN_DIR}/fullscreen.mesh.spv"
        "${SHADER_BIN_DIR}/tonemap.frag.spv"
        "${SHADER_BIN_DIR}/hiz_mip0.comp.spv"
        "${SHADER_BIN_DIR}/hiz_downsample.comp.spv"
        "${SHADER_BIN_DIR}/shadow_ray.comp.spv"
        "${SHADER_BIN_DIR}/restir_di_presample.comp.spv"
        "${SHADER_BIN_DIR}/restir_di_initial.comp.spv"
        "${SHADER_BIN_DIR}/restir_di_duplication.comp.spv"
        "${SHADER_BIN_DIR}/restir_di_reuse.comp.spv"
        "${SHADER_BIN_DIR}/rtgi_trace.comp.spv"
        "${SHADER_BIN_DIR}/hash_grid_resolve.comp.spv"
)

if(VPX_BUILD_TESTS)
    set(TEST_SHADER_SRC_DIR "${PROJECT_SOURCE_DIR}/tests/shaders")
    set(TEST_SHADER_BIN_DIR "${SHADER_BIN_DIR}/tests")
    file(MAKE_DIRECTORY "${TEST_SHADER_BIN_DIR}")

    set(TEST_SHADER_COMMON_FILES
        "${TEST_SHADER_SRC_DIR}/test_harness.slang"
    )

    function(vpx_add_test_slang_shader SOURCE_FILE STAGE OUTPUT_FILE)
        set(SLANG_CAPABILITY "spvGroupNonUniform+spvGroupNonUniformBallot+spvGroupNonUniformShuffle")
        if(${ARGC} GREATER 3)
            set(SLANG_CAPABILITY "${SLANG_CAPABILITY}+${ARGV3}")
        endif()
        set(SLANG_DEPFILE "${TEST_SHADER_BIN_DIR}/${OUTPUT_FILE}.d")
        set(DEPFILE_ARG "")
        if(CMAKE_GENERATOR MATCHES "Ninja|Makefiles")
            set(DEPFILE_ARG DEPFILE "${SLANG_DEPFILE}")
        endif()
        add_custom_command(
            OUTPUT "${TEST_SHADER_BIN_DIR}/${OUTPUT_FILE}"
            COMMAND ${SLANG_COMPILER} "${TEST_SHADER_SRC_DIR}/${SOURCE_FILE}"
                    -I "${SHADER_SRC_DIR}"
                    -I "${TEST_SHADER_SRC_DIR}"
                    -stage ${STAGE}
                    -target spirv
                    -profile spirv_1_6
                    -capability ${SLANG_CAPABILITY}
                    -fvk-use-scalar-layout
                    -warnings-as-errors all
                    -Wno-41012
                    ${VPX_SLANG_DEBUG_FLAGS}
                    -depfile "${SLANG_DEPFILE}"
                    -entry main
                    -o "${TEST_SHADER_BIN_DIR}/${OUTPUT_FILE}"
            COMMAND ${SPIRV_VAL}
                    --target-env vulkan1.3
                    --scalar-block-layout
                    "${TEST_SHADER_BIN_DIR}/${OUTPUT_FILE}"
            DEPENDS "${TEST_SHADER_SRC_DIR}/${SOURCE_FILE}" ${SHADER_COMMON_FILES} ${TEST_SHADER_COMMON_FILES}
            ${DEPFILE_ARG}
            COMMENT "Compiling & Validating Test Slang Shader (${STAGE}): ${SOURCE_FILE}"
            VERBATIM
        )
    endfunction()

    vpx_add_test_slang_shader("test_barycentrics.comp.slang" compute "test_barycentrics.comp.spv")
    vpx_add_test_slang_shader("test_pbr.comp.slang"          compute "test_pbr.comp.spv")
    vpx_add_test_slang_shader("test_tonemap.comp.slang"      compute "test_tonemap.comp.spv")
    vpx_add_test_slang_shader("test_hiz.comp.slang"          compute "test_hiz.comp.spv")
    vpx_add_test_slang_shader("test_ray_query.comp.slang"    compute "test_ray_query.comp.spv" "spvRayQueryKHR")

    # Emit reflection JSON for ABI parity verification (zero extra runtime cost)
    set(VPX_ABI_REFLECT_JSON "${TEST_SHADER_BIN_DIR}/abi_reflect.reflect.json")
    add_custom_command(
        OUTPUT "${VPX_ABI_REFLECT_JSON}" "${TEST_SHADER_BIN_DIR}/abi_reflect.comp.spv"
        COMMAND ${SLANG_COMPILER} "${TEST_SHADER_SRC_DIR}/abi_reflect.comp.slang"
                -I "${SHADER_SRC_DIR}"
                -stage compute
                -target spirv
                -profile spirv_1_6
                -capability spvGroupNonUniform+spvGroupNonUniformBallot+spvGroupNonUniformShuffle
                -fvk-use-scalar-layout
                -warnings-as-errors all
                -Wno-41012
                ${VPX_SLANG_DEBUG_FLAGS}
                -reflection-json "${VPX_ABI_REFLECT_JSON}"
                -entry main
                -o "${TEST_SHADER_BIN_DIR}/abi_reflect.comp.spv"
        COMMAND ${SPIRV_VAL}
                --target-env vulkan1.3
                --scalar-block-layout
                "${TEST_SHADER_BIN_DIR}/abi_reflect.comp.spv"
        DEPENDS "${TEST_SHADER_SRC_DIR}/abi_reflect.comp.slang" ${SHADER_COMMON_FILES}
        COMMENT "Generating Slang Reflection JSON: abi_reflect.reflect.json"
        VERBATIM
    )

    add_custom_target(vpx_test_shaders
        DEPENDS
            "${TEST_SHADER_BIN_DIR}/test_barycentrics.comp.spv"
            "${TEST_SHADER_BIN_DIR}/test_pbr.comp.spv"
            "${TEST_SHADER_BIN_DIR}/test_tonemap.comp.spv"
            "${TEST_SHADER_BIN_DIR}/test_hiz.comp.spv"
            "${TEST_SHADER_BIN_DIR}/test_ray_query.comp.spv"
            "${VPX_ABI_REFLECT_JSON}"
    )
endif()
