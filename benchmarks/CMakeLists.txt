include("${CMAKE_CURRENT_LIST_DIR}/../cmake/VecopsMultiarchTargets.cmake")


add_executable(VecopsResidentBarrierBench sync/ResidentBarrier.cpp)
target_link_libraries(VecopsResidentBarrierBench PRIVATE vecops::vecops ${CMAKE_DL_LIBS})
if(TARGET vecops::comm AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(VecopsPackedAllToAllBench comm/PackedAllToAll.cpp)
    target_link_libraries(VecopsPackedAllToAllBench PRIVATE vecops::comm vecops::vecops)
    configure_file(comm/Af3TransportReplay.py Af3TransportReplay.py COPYONLY)
endif()

option(VECOPS_ENABLE_MATMUL_ORIENTATION_BENCHMARK
       "Build the focused compile-time matmul orientation benchmark" OFF)
option(VECOPS_ENABLE_MATMUL_OTHERLIBS_BENCHMARKS
       "Build the cross-library BF16 matmul comparison benchmarks" OFF)

# Benchmark wrapper around the common sharding and architecture primitive.
function(vecops_add_benchmark)
    set(options FIXED_SVE FIXED_STREAMING_SVE)
    set(oneValueArgs NAME FOLDER)
    set(multiValueArgs FILES ARCH DEFINITIONS LIBRARIES)
    cmake_parse_arguments(ARG "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})
    if(NOT ARG_NAME)
        message(FATAL_ERROR "vecops_add_benchmark requires NAME")
    endif()
    if(NOT ARG_FILES)
        message(FATAL_ERROR "vecops_add_benchmark(${ARG_NAME}) requires FILES")
    endif()

    if(NOT ARG_ARCH)
        set(ARG_ARCH ${VECOPS_ARCH_LIST_${VECOPS_ARCH_FAMILY}})
    endif()

    set(_FIXED_SVE_ARG "")
    if(ARG_FIXED_SVE)
        set(_FIXED_SVE_ARG FIXED_SVE)
    endif()
    set(_FIXED_STREAMING_SVE_ARG "")
    if(ARG_FIXED_STREAMING_SVE)
        set(_FIXED_STREAMING_SVE_ARG FIXED_STREAMING_SVE)
    endif()
    vecops_add_multiarch_executable(
        ${_FIXED_SVE_ARG}
        ${_FIXED_STREAMING_SVE_ARG}
        NAME ${ARG_NAME}
        FILES ${ARG_FILES}
        FOLDER ${ARG_FOLDER}
        ARCH ${ARG_ARCH}
        ARCH_DEFINITION VECOPS_BENCH_ARCH_CODE
        DEFINITIONS VECOPS_SOURCE_DIR="${VECOPS_SOURCE_DIR}" ${ARG_DEFINITIONS}
        LIBRARIES
            vecops
            vecops_optimize_for_kernels
            benchmark::benchmark
            ${ARG_LIBRARIES}
        INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}")
endfunction()

vecops_add_benchmark(
    NAME LayerNormBench
    FILES ${CMAKE_CURRENT_SOURCE_DIR}/ops/LayerNormBench.cpp
    ARCH Native Scalar
)

vecops_add_benchmark(
    NAME SoftmaxBench
    FILES ${CMAKE_CURRENT_SOURCE_DIR}/ops/SoftmaxBench.cpp
    ARCH Native Scalar
)

vecops_add_benchmark(
    NAME AttentionBench
    FILES ${CMAKE_CURRENT_SOURCE_DIR}/ops/AttentionBench.cpp
    ARCH Native
)

vecops_add_benchmark(
    NAME StatefulMatmulBench
    FILES ${CMAKE_CURRENT_SOURCE_DIR}/ops/StatefulMatmulBench.cpp
    ARCH Native
)

if(VECOPS_ARCH_FAMILY STREQUAL "x86")
    vecops_add_benchmark(
        NAME MatmulPackBench
        FILES ${CMAKE_CURRENT_SOURCE_DIR}/ops/MatmulPackBench.cpp
        ARCH Native
    )
    vecops_add_benchmark(
        NAME MatmulBench
        FILES ${CMAKE_CURRENT_SOURCE_DIR}/ops/MatmulBench.cpp
        ARCH Native
    )
    vecops_add_benchmark(
        NAME MatmulFamilyBench
        FILES ${CMAKE_CURRENT_SOURCE_DIR}/ops/MatmulFamilyBench.cpp
        ARCH Native
    )
    if(VECOPS_ENABLE_MATMUL_ORIENTATION_BENCHMARK)
        vecops_add_benchmark(
            NAME MatmulOrientationBench
            FILES ${CMAKE_CURRENT_SOURCE_DIR}/ops/MatmulOrientationBench.cpp
            ARCH Native
        )
    endif()
    vecops_add_benchmark(
        NAME MatmulScenarioBench
        FILES ${CMAKE_CURRENT_SOURCE_DIR}/ops/MatmulScenarioBench.cpp
        ARCH Native
    )
    vecops_add_benchmark(
        NAME MatmulFusionBench
        FILES ${CMAKE_CURRENT_SOURCE_DIR}/ops/MatmulFusionBench.cpp
        ARCH Native
    )
    vecops_add_benchmark(
        NAME MatmulPackedBench
        FILES ${CMAKE_CURRENT_SOURCE_DIR}/ops/MatmulPackedBench.cpp
        ARCH Native
    )
    set(VECOPS_MATMUL_WEIGHT_REUSE_ARCH Native)
elseif(VECOPS_ARCH_FAMILY STREQUAL "ARM")
    option(VECOPS_ENABLE_SME_MMLA_EXPERIMENT_BENCHMARK
        "Build the isolated PackedAB SVE-MMLA versus SME-MOPA benchmark" OFF)
    set(VECOPS_SME_BENCH_ARCH Native)
    if(VECOPS_NATIVE_FIXED_STREAMING_SVE_BITS)
        list(APPEND VECOPS_SME_BENCH_ARCH NativeFixedStreamingSVE)
    endif()
    vecops_add_benchmark(
        NAME MatmulPackBench
        FILES ${CMAKE_CURRENT_SOURCE_DIR}/ops/MatmulPackBench.cpp
        ARCH ${VECOPS_SME_BENCH_ARCH}
    )
    vecops_add_benchmark(
        NAME MatmulBench
        FILES ${CMAKE_CURRENT_SOURCE_DIR}/ops/MatmulBench.cpp
        ARCH ${VECOPS_SME_BENCH_ARCH}
    )
    vecops_add_benchmark(
        NAME MatmulFamilyBench
        FILES ${CMAKE_CURRENT_SOURCE_DIR}/ops/MatmulFamilyBench.cpp
        ARCH ${VECOPS_SME_BENCH_ARCH}
    )
    if(VECOPS_ENABLE_MATMUL_ORIENTATION_BENCHMARK)
        vecops_add_benchmark(
            NAME MatmulOrientationBench
            FILES ${CMAKE_CURRENT_SOURCE_DIR}/ops/MatmulOrientationBench.cpp
            ARCH ${VECOPS_SME_BENCH_ARCH}
        )
    endif()
    if(VECOPS_ENABLE_SME_MMLA_EXPERIMENT_BENCHMARK)
        vecops_add_benchmark(
            NAME MatmulMMLAExperimentBench
            FILES
                ${CMAKE_CURRENT_SOURCE_DIR}/ops/MatmulMMLAExperimentBench.cpp
            ARCH Native
        )
    endif()
    vecops_add_benchmark(
        NAME MatmulScenarioBench
        FILES ${CMAKE_CURRENT_SOURCE_DIR}/ops/MatmulScenarioBench.cpp
        ARCH ${VECOPS_SME_BENCH_ARCH}
    )
    vecops_add_benchmark(
        NAME MatmulFusionBench
        FILES ${CMAKE_CURRENT_SOURCE_DIR}/ops/MatmulFusionBench.cpp
        ARCH ${VECOPS_SME_BENCH_ARCH}
    )
    vecops_add_benchmark(
        NAME MatmulPackedBench
        FILES ${CMAKE_CURRENT_SOURCE_DIR}/ops/MatmulPackedBench.cpp
        ARCH ${VECOPS_SME_BENCH_ARCH}
    )
    set(VECOPS_MATMUL_WEIGHT_REUSE_ARCH ${VECOPS_SME_BENCH_ARCH})
    if(VECOPS_NATIVE_FIXED_STREAMING_SVE_BITS)
        vecops_add_benchmark(
            NAME MatmulPolicyBench
            FILES ${CMAKE_CURRENT_SOURCE_DIR}/ops/MatmulPolicyBench.cpp
            ARCH NativeFixedStreamingSVE
        )
    endif()
endif()

if(VECOPS_MATMUL_WEIGHT_REUSE_ARCH)
    set(_VECOPS_WEIGHT_REUSE_SOURCE
        ${CMAKE_CURRENT_SOURCE_DIR}/ops/MatmulWeightReuseBench.cpp)
    vecops_add_benchmark(
        NAME MatmulWeightReuseBench
        FILES ${_VECOPS_WEIGHT_REUSE_SOURCE}
        ARCH ${VECOPS_MATMUL_WEIGHT_REUSE_ARCH}
    )
    vecops_add_benchmark(
        NAME MatmulWeightReuseBF16Bench
        FILES ${_VECOPS_WEIGHT_REUSE_SOURCE}
        ARCH ${VECOPS_MATMUL_WEIGHT_REUSE_ARCH}
        DEFINITIONS
            VECOPS_WEIGHT_REUSE_PIPELINE=0
            VECOPS_WEIGHT_REUSE_RESULT_STEM="matmul_weight_reuse_bf16"
    )
    vecops_add_benchmark(
        NAME MatmulWeightReuseConvertBench
        FILES ${_VECOPS_WEIGHT_REUSE_SOURCE}
        ARCH ${VECOPS_MATMUL_WEIGHT_REUSE_ARCH}
        DEFINITIONS
            VECOPS_WEIGHT_REUSE_PIPELINE=1
            VECOPS_WEIGHT_REUSE_RESULT_STEM="matmul_weight_reuse_convert"
    )
    vecops_add_benchmark(
        NAME MatmulWeightReuseQuantBench
        FILES ${_VECOPS_WEIGHT_REUSE_SOURCE}
        ARCH ${VECOPS_MATMUL_WEIGHT_REUSE_ARCH}
        DEFINITIONS
            VECOPS_WEIGHT_REUSE_PIPELINE=2
            VECOPS_WEIGHT_REUSE_RESULT_STEM="matmul_weight_reuse_quant"
    )
endif()

if(VECOPS_ENABLE_MATMUL_OTHERLIBS_BENCHMARKS)
    add_subdirectory(ops/matmul-otherlibs)
endif()

vecops_add_benchmark(
    NAME TransposeBench
    FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/ops/TransposeBench.cpp
    ARCH Native SVE2 Scalar
)

if(VECOPS_ARCH_FAMILY STREQUAL "ARM")
    vecops_add_benchmark(
        NAME TransposeCompareBench
        FIXED_SVE
        FILES
            ${CMAKE_CURRENT_SOURCE_DIR}/ops/TransposeCompareBench.cpp
        ARCH Native SVE2
    )
endif()

option(VECOPS_ENABLE_ONEDNN_BENCHMARKS
       "Build LayerNorm and Softmax benchmarks against oneDNN" OFF)
set(VECOPS_ONEDNN_SOURCE_DIR "" CACHE PATH
    "Existing oneDNN source tree; fetched from GitHub when empty")
set(VECOPS_ONEDNN_GIT_TAG "v3.13" CACHE STRING
    "oneDNN revision used by the benchmark targets")

if(VECOPS_ENABLE_ONEDNN_BENCHMARKS)
    if(VECOPS_ARCH_FAMILY STREQUAL "ARM")
        set(VECOPS_ONEDNN_BENCH_ARCH "oneDNN-SVE")
        set(VECOPS_ONEDNN_IMPL_TOKEN "sve")
    else()
        set(VECOPS_ONEDNN_BENCH_ARCH "oneDNN-Native")
        set(VECOPS_ONEDNN_IMPL_TOKEN "jit")
    endif()

    # Keep the baseline single-threaded and limit the embedded oneDNN build to
    # the primitives required by these benchmarks. ACL is deliberately
    # disabled so the implementation cannot silently fall back to that
    # backend; the benchmark also checks the selected implementation name.
    set(ONEDNN_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(ONEDNN_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(ONEDNN_BUILD_GRAPH OFF CACHE BOOL "" FORCE)
    set(ONEDNN_CPU_RUNTIME "SEQ" CACHE STRING "" FORCE)
    set(ONEDNN_GPU_RUNTIME "NONE" CACHE STRING "" FORCE)
    set(ONEDNN_LIBRARY_TYPE "STATIC" CACHE STRING "" FORCE)
    set(ONEDNN_ENABLE_WORKLOAD "INFERENCE" CACHE STRING "" FORCE)
    set(ONEDNN_ENABLE_PRIMITIVE
        "LAYER_NORMALIZATION;SOFTMAX;REORDER" CACHE STRING "" FORCE)
    set(ONEDNN_AARCH64_USE_ACL OFF CACHE BOOL "" FORCE)

    if(VECOPS_ONEDNN_SOURCE_DIR)
        get_filename_component(ONEDNN_BENCH_SOURCE_DIR
            "${VECOPS_ONEDNN_SOURCE_DIR}" ABSOLUTE)
        if(NOT EXISTS "${ONEDNN_BENCH_SOURCE_DIR}/CMakeLists.txt")
            message(FATAL_ERROR
                "Invalid oneDNN source tree: ${ONEDNN_BENCH_SOURCE_DIR}")
        endif()
        add_subdirectory(
            "${ONEDNN_BENCH_SOURCE_DIR}"
            "${CMAKE_BINARY_DIR}/_deps/vecops_onednn-build"
            EXCLUDE_FROM_ALL)
    else()
        FetchContent_Declare(
            vecops_onednn
            GIT_REPOSITORY
                "${VECOPS_GITHUB_ENDPOINT}/uxlfoundation/oneDNN.git"
            GIT_TAG "${VECOPS_ONEDNN_GIT_TAG}"
            GIT_SHALLOW TRUE
        )
        FetchContent_MakeAvailable(vecops_onednn)
    endif()

    function(add_onednn_benchmark NAME SOURCE)
        set(TARGET_NAME "${NAME}-${VECOPS_ONEDNN_BENCH_ARCH}")
        add_executable(${TARGET_NAME} "${SOURCE}")
        target_include_directories(${TARGET_NAME} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR})
        target_compile_options(${TARGET_NAME} PRIVATE
            -march=${VECOPS_MAP_${VECOPS_ARCH_FAMILY}_Native})
        if(VECOPS_ARCH_FAMILY STREQUAL "ARM" AND
           CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            target_compile_options(${TARGET_NAME} PRIVATE -Wno-psabi)
        endif()
        target_compile_definitions(${TARGET_NAME} PRIVATE
            VECOPS_BENCH_ARCH_CODE="${VECOPS_ONEDNN_BENCH_ARCH}"
            VECOPS_BENCH_USE_ONEDNN=1
            VECOPS_BENCH_ONEDNN_IMPL_TOKEN="${VECOPS_ONEDNN_IMPL_TOKEN}"
            VECOPS_SOURCE_DIR="${VECOPS_SOURCE_DIR}"
        )
        target_link_libraries(${TARGET_NAME} PRIVATE
            vecops vecops_optimize_for_kernels benchmark::benchmark dnnl)
    endfunction()

    add_onednn_benchmark(LayerNormBench
        ${CMAKE_CURRENT_SOURCE_DIR}/ops/LayerNormBench.cpp)
    add_onednn_benchmark(SoftmaxBench
        ${CMAKE_CURRENT_SOURCE_DIR}/ops/SoftmaxBench.cpp)
endif()

vecops_add_benchmark(
    NAME BroadcastBench
    FILES ${CMAKE_CURRENT_SOURCE_DIR}/vec/BroadcastBench.cpp
    ARCH Native
)

vecops_add_benchmark(
    NAME ConversionLoadStoreBench
    FILES ${CMAKE_CURRENT_SOURCE_DIR}/vec/ConversionLoadStoreBench.cpp
    ARCH Native
)

vecops_add_benchmark(
    NAME DataAccessBench
    FILES ${CMAKE_CURRENT_SOURCE_DIR}/tensor/DataAccessBench.cpp
    ARCH Native
)

vecops_add_benchmark(
    NAME ExpBench
    FILES ${CMAKE_CURRENT_SOURCE_DIR}/vec/ExpBench.cpp
    ARCH Native
)

vecops_add_benchmark(
    NAME RsqrtBench
    FILES ${CMAKE_CURRENT_SOURCE_DIR}/vec/RsqrtBench.cpp
    ARCH Native
)

vecops_add_benchmark(
    NAME RcpBench
    FILES ${CMAKE_CURRENT_SOURCE_DIR}/vec/RcpBench.cpp
    ARCH Native
)

vecops_add_benchmark(
    NAME LogBench
    FILES ${CMAKE_CURRENT_SOURCE_DIR}/vec/LogBench.cpp
    ARCH Native
)

vecops_add_benchmark(
    NAME RandomBench
    FILES ${CMAKE_CURRENT_SOURCE_DIR}/vec/RandomBench.cpp
    ARCH ${VECOPS_ARCH_LIST}
)

set(INSTRUCTION_BENCH_FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/inst/InstructionBench.cpp
)
if(VECOPS_ARCH_FAMILY STREQUAL "x86")
    list(APPEND INSTRUCTION_BENCH_FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/inst/InstructionBenchX86.cpp)
elseif(VECOPS_ARCH_FAMILY STREQUAL "ARM")
    list(APPEND INSTRUCTION_BENCH_FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/inst/InstructionBenchSVE.cpp)
endif()

if(VECOPS_ARCH_FAMILY STREQUAL "x86")
    set(INSTRUCTION_BENCH_ARCH AVX2 AVX512 Native)
else()
    set(INSTRUCTION_BENCH_ARCH SVE SVE2 Native)
endif()

vecops_add_benchmark(
    NAME InstructionBench
    FILES ${INSTRUCTION_BENCH_FILES}
    ARCH ${INSTRUCTION_BENCH_ARCH}
)

# Keep the instruction kernels easy to audit and prevent project-wide release
# or LTO settings from changing their intended O2 code shape.
foreach(CODE ${INSTRUCTION_BENCH_ARCH})
    target_compile_options(InstructionBench-${CODE} PRIVATE -O2 -fno-lto)
    set_property(TARGET InstructionBench-${CODE}
        PROPERTY INTERPROCEDURAL_OPTIMIZATION FALSE)
endforeach()
