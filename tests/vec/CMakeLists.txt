# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT

include("${CMAKE_CURRENT_LIST_DIR}/CompileCases.cmake")
add_custom_target(VecTests)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND VECOPS_ARCH_FAMILY STREQUAL "ARM" AND
   NOT CMAKE_CROSSCOMPILING AND
   (VECOPS_NATIVE_FIXED_SVE_BITS OR VECOPS_NATIVE_FIXED_STREAMING_SVE_BITS))
    add_executable(VecArmVectorLengthLauncher EXCLUDE_FROM_ALL
        vec/support/VectorLengthLauncher.c)
    target_compile_options(VecArmVectorLengthLauncher PRIVATE -march=armv8-a)
endif()

function(vec_configure_test_launcher target arch)
    if(NOT TARGET VecArmVectorLengthLauncher)
        return()
    endif()
    set(_sve_bytes 0)
    set(_sme_bytes 0)
    if(arch STREQUAL "NativeFixedSVE")
        math(EXPR _sve_bytes "${VECOPS_NATIVE_FIXED_SVE_BITS} / 8")
    elseif(arch STREQUAL "NativeFixedStreamingSVE")
        math(EXPR _sme_bytes "${VECOPS_NATIVE_FIXED_STREAMING_SVE_BITS} / 8")
    else()
        return()
    endif()
    # The kernel's default length can differ from the configured length.
    # Apply it before exec, including during GoogleTest discovery.
    set(_launch "$<TARGET_FILE:VecArmVectorLengthLauncher>;${_sve_bytes};${_sme_bytes}")
    add_dependencies(${target} VecArmVectorLengthLauncher)
    set_property(TARGET ${target} PROPERTY VECOPS_VEC_TEST_LAUNCH_PREFIX "${_launch}")
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.29)
        set_property(TARGET ${target} PROPERTY TEST_LAUNCHER "${_launch}")
    else()
        # GoogleTest uses this property for test execution on older CMake.
        set_property(TARGET ${target} PROPERTY CROSSCOMPILING_EMULATOR "${_launch}")
    endif()
endfunction()

function(vec_add_test)
    cmake_parse_arguments(PARSE_ARGV 0 _case "" "" "CASES;SCALAR_CASES")
    vecops_add_test(${_case_UNPARSED_ARGUMENTS} OUT_TARGETS _vec_targets)
    foreach(_target IN LISTS _vec_targets)
        if(_case_SCALAR_CASES AND _target MATCHES "-Scalar$")
            target_sources(${_target} PRIVATE ${_case_SCALAR_CASES})
        elseif(_case_CASES)
            target_sources(${_target} PRIVATE ${_case_CASES})
        endif()
    endforeach()
    add_dependencies(VecTests ${_vec_targets})
endfunction()

set(VEC_BASE_ARCH ${VECOPS_ARCH_LIST})
if(VECOPS_ARCH_FAMILY STREQUAL "ARM")
    if(VECOPS_NATIVE_FIXED_SVE_BITS)
        list(APPEND VEC_BASE_ARCH NativeFixedSVE)
    endif()
endif()

vec_add_test(NAME VecByteTransferTest FILES vec/memory/ByteTransferTest.cpp
    FOLDER vec/memory ARCH ${VEC_BASE_ARCH} LABELS vec)

vec_add_test(NAME VecTagRepresentationTest FILES vec/core/TagRepresentationTest.cpp
    FOLDER vec/tag_representation ARCH ${VEC_BASE_ARCH} LABELS vec)
vec_add_test(NAME VecOptionsTest FILES vec/core/OptionsTest.cpp
    FOLDER vec/options ARCH ${VEC_BASE_ARCH} LABELS vec)
vec_add_test(NAME VecBroadcastTest FILES vec/core/BroadcastTest.cpp
    FOLDER vec/options ARCH ${VEC_BASE_ARCH} LABELS vec)
vec_add_test(NAME VecArithmeticTest FILES vec/arithmetic/ArithmeticTest.cpp
    FOLDER vec/arithmetic ARCH ${VEC_BASE_ARCH} LABELS vec CASES ${Arithmetic_cases})
vec_add_test(NAME VecClampTest FILES vec/arithmetic/ClampTest.cpp
    FOLDER vec/arithmetic ARCH ${VEC_BASE_ARCH} LABELS vec CASES ${Clamp_cases})
vec_add_test(NAME VecWideningDotTest FILES vec/arithmetic/WideningDotTest.cpp
    FOLDER vec/arithmetic ARCH ${VEC_BASE_ARCH} LABELS vec CASES ${WideningDot_cases})
vec_add_test(NAME VecUnaryArithmeticTest FILES vec/arithmetic/NegAbsTest.cpp
    FOLDER vec/arithmetic ARCH ${VEC_BASE_ARCH} LABELS vec CASES ${NegAbs_cases})
vec_add_test(NAME VecFloatingUnaryTest FILES vec/arithmetic/SqrtTest.cpp
    FOLDER vec/arithmetic ARCH ${VEC_BASE_ARCH} LABELS vec CASES ${Sqrt_cases})
vec_add_test(NAME VecRoundingTest FILES vec/arithmetic/RoundingTest.cpp
    FOLDER vec/arithmetic ARCH ${VEC_BASE_ARCH} LABELS vec CASES ${Rounding_cases})
vec_add_test(NAME VecExpTest FILES vec/math/ExpTest.cpp
    FOLDER vec/exp ARCH ${VEC_BASE_ARCH} LABELS vec CASES ${Exp_cases})
vec_add_test(NAME VecSpecialMathTest FILES vec/math/SpecialMathTest.cpp
    FOLDER vec/math ARCH ${VEC_BASE_ARCH} LABELS vec CASES ${SpecialMath_cases})
# Exercise hardware-specific AES profiles only on compatible test hosts.
# Keep the ordinary VEC_BASE_ARCH variants for the software paths.
set(_VECOPS_AES_TEST_ARCHES ${VEC_BASE_ARCH})
set(_VECOPS_AES_ASM_ARCHES "")
if(NOT CMAKE_CROSSCOMPILING AND EXISTS "/proc/cpuinfo")
    file(READ "/proc/cpuinfo" _VECOPS_AES_CPUINFO LIMIT 8192)
    string(REGEX MATCH "(flags|Features)[ 	]*:[^
]*" _VECOPS_AES_FLAGS "${_VECOPS_AES_CPUINFO}")
    if(VECOPS_ARCH_FAMILY STREQUAL "x86")
        if(_VECOPS_AES_FLAGS MATCHES " aes( |$)" AND _VECOPS_AES_FLAGS MATCHES " avx( |$)")
            list(APPEND _VECOPS_AES_ASM_ARCHES AVXAES)
            if(_VECOPS_AES_FLAGS MATCHES " avx2( |$)")
                list(APPEND _VECOPS_AES_ASM_ARCHES AVX2AES)
            endif()
        endif()
        if(_VECOPS_AES_FLAGS MATCHES " vaes( |$)" AND
           _VECOPS_AES_FLAGS MATCHES " aes( |$)" AND
           _VECOPS_AES_FLAGS MATCHES " avx512f( |$)" AND
           _VECOPS_AES_FLAGS MATCHES " avx512bw( |$)" AND
           _VECOPS_AES_FLAGS MATCHES " avx512cd( |$)" AND
           _VECOPS_AES_FLAGS MATCHES " avx512dq( |$)" AND
           _VECOPS_AES_FLAGS MATCHES " avx512vl( |$)")
            check_cxx_compiler_flag("-mvaes" VECOPS_HAS_AVX512_VAES_TEST_PROFILE)
            if(VECOPS_HAS_AVX512_VAES_TEST_PROFILE)
                list(APPEND _VECOPS_AES_ASM_ARCHES AVX512VAES)
            endif()
        endif()
        if(_VECOPS_AES_FLAGS MATCHES " vaes( |$)" AND _VECOPS_AES_FLAGS MATCHES " avx2( |$)")
            include(CheckCXXSourceCompiles)
            include(CMakePushCheckState)
            cmake_push_check_state(RESET)
            set(CMAKE_REQUIRED_FLAGS "-march=core-avx2 -mvaes -mno-aes -mno-gfni")
            check_cxx_source_compiles(
                "#if !defined(__VAES__) || defined(__AES__)
#error need independent VAES
#endif
int main() {}"
                VECOPS_HAS_INDEPENDENT_VAES_PROFILE)
            cmake_pop_check_state()
            if(VECOPS_HAS_INDEPENDENT_VAES_PROFILE)
                list(APPEND _VECOPS_AES_ASM_ARCHES AVX2VAES)
            endif()
        endif()
    else()
        if(_VECOPS_AES_FLAGS MATCHES " aes( |$)" AND _VECOPS_AES_FLAGS MATCHES " sve( |$)")
            include(CheckCXXSourceCompiles)
            include(CMakePushCheckState)
            cmake_push_check_state(RESET)
            set(CMAKE_REQUIRED_FLAGS "-march=${VECOPS_MAP_ARM_SVEAES}")
            check_cxx_source_compiles(
                "#include <arm_neon_sve_bridge.h>
#if !defined(__ARM_NEON_SVE_BRIDGE)
#error need bridge
#endif
int main() {}"
                VECOPS_HAS_SVE_AES_BRIDGE_PROFILE)
            cmake_pop_check_state()
            if(VECOPS_HAS_SVE_AES_BRIDGE_PROFILE)
                list(APPEND _VECOPS_AES_ASM_ARCHES SVEAES)
            endif()
        endif()
        if(_VECOPS_AES_FLAGS MATCHES " (sveaes|sveaes2)( |$)")
            check_cxx_compiler_flag("-march=${VECOPS_MAP_ARM_SVE2AES}"
                VECOPS_HAS_SVE2_AES_TEST_PROFILE)
            if(VECOPS_HAS_SVE2_AES_TEST_PROFILE)
                list(APPEND _VECOPS_AES_ASM_ARCHES SVE2AES)
            endif()
        endif()
        if(_VECOPS_AES_FLAGS MATCHES " sveaes2( |$)")
            check_cxx_compiler_flag("-march=${VECOPS_MAP_ARM_SVEAES2}"
                VECOPS_HAS_SVE_AES2_TEST_PROFILE)
            if(VECOPS_HAS_SVE_AES2_TEST_PROFILE)
                list(APPEND _VECOPS_AES_ASM_ARCHES SVEAES2)
            endif()
        endif()
    endif()
endif()
list(APPEND _VECOPS_AES_TEST_ARCHES ${_VECOPS_AES_ASM_ARCHES})
vec_add_test(NAME VecAESTest FILES vec/crypto/AESTest.cpp
    FOLDER vec/aes ARCH ${_VECOPS_AES_TEST_ARCHES} LABELS vec)
if(VECOPS_ARCH_FAMILY STREQUAL "ARM" AND VECOPS_MAP_ARM_Native MATCHES "sve2-aes")
    list(APPEND _VECOPS_AES_ASM_ARCHES Native)
endif()
separate_arguments(_vec_codegen_flags NATIVE_COMMAND "${CMAKE_CXX_FLAGS}")
foreach(_profile IN LISTS _VECOPS_AES_ASM_ARCHES)
    set(_extra "")
    if(_profile MATCHES "^AVX2?AES$")
        set(_extra -maes -mno-vaes)
    elseif(_profile STREQUAL "AVX2VAES")
        set(_extra -mvaes -mno-aes -mno-gfni)
    elseif(_profile STREQUAL "AVX512VAES")
        set(_extra -maes -mvaes)
    endif()
    add_test(NAME VecAESInstructions-${_profile}
        COMMAND "${CMAKE_COMMAND}"
            "-Dcompiler=${CMAKE_CXX_COMPILER}" "-Droot=${VECOPS_SOURCE_DIR}"
            "-Dcompiler_flags=${_vec_codegen_flags}" "-Dlauncher=${CMAKE_CXX_COMPILER_LAUNCHER}"
            "-Dmarch=${VECOPS_MAP_${VECOPS_ARCH_FAMILY}_${_profile}}"
            "-Dextra=${_extra}" "-Dprofile=${_profile}"
            "-Doutput=${CMAKE_CURRENT_BINARY_DIR}/AESInstructions-${_profile}.s"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/vec/codegen/aes/CheckAESInstructions.cmake")
    set_tests_properties(VecAESInstructions-${_profile} PROPERTIES LABELS "vec;vec_codegen;vec_arch_${_profile}")
endforeach()
vec_add_test(NAME VecMultiplyHighTest FILES vec/arithmetic/MultiplyHighTest.cpp
    FOLDER vec/arithmetic ARCH ${VEC_BASE_ARCH} LABELS vec)
vec_add_test(NAME RandomCounterTest FILES vec/random/CounterTest.cpp
    FOLDER vec/random ARCH ${VEC_BASE_ARCH} LABELS "vec;random")
vec_add_test(NAME VecRandomTransformTest FILES vec/random/RandomTransformTest.cpp
    FOLDER vec/random ARCH ${VEC_BASE_ARCH} LABELS "vec;random")
vec_add_test(NAME VecMathSubnormalTest FILES vec/math/MathSubnormalTest.cpp
    FOLDER vec/math ARCH ${VEC_BASE_ARCH} LABELS vec CASES ${MathSubnormal_cases})
vec_add_test(NAME VecReciprocalTest FILES vec/math/ReciprocalTest.cpp
    FOLDER vec/math ARCH ${VEC_BASE_ARCH} LABELS vec CASES ${Reciprocal_cases})
vec_add_test(NAME VecLogTest FILES vec/math/LogTest.cpp
    FOLDER vec/math ARCH ${VEC_BASE_ARCH} LABELS vec CASES ${Log_cases})
vec_add_test(NAME VecTrigTest FILES
    vec/math/TrigTest.cpp vec/math/TrigFloat16SweepTest.cpp vec/math/TrigBoundedTest.cpp
    FOLDER vec/math ARCH ${VEC_BASE_ARCH} LABELS vec CASES ${Trig_cases})
vec_add_test(NAME VecMemoryTest FILES vec/memory/MemoryTest.cpp vec/memory/MemoryEdgesAndContractsTest.cpp
    FOLDER vec/memory ARCH ${VEC_BASE_ARCH} LABELS vec CASES ${Memory_cases})
# These standalone probes use sparse anonymous mappings: large valid signed
# offsets exercise i32 gather/scatter overflow without allocating huge RSS.
# Keep the mmap-dependent regression on Linux with a 64-bit address space.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SIZEOF_VOID_P EQUAL 8)
    foreach(_PROBE IN ITEMS StrideRangeProbe StrideRangeLayoutProbe StrideRangeBoundsProbe)
        vecops_add_multiarch_executable(
            NAME ${_PROBE}
            FILES vec/memory/${_PROBE}.cpp
            FOLDER vec/memory
            ARCH Scalar Native
            LIBRARIES vecops
            OUT_TARGETS _STRIDE_TARGETS)
        add_dependencies(VecTests ${_STRIDE_TARGETS})
        foreach(_TARGET IN LISTS _STRIDE_TARGETS)
            vecops_test_apply_instrumentation(${_TARGET})
            add_test(NAME ${_TARGET} COMMAND $<TARGET_FILE:${_TARGET}>)
            string(REGEX REPLACE "^${_PROBE}-" "" _arch "${_TARGET}")
            set_tests_properties(${_TARGET} PROPERTIES LABELS "vec;vec_memory;vec_arch_${_arch}")
        endforeach()
    endforeach()
endif()
vec_add_test(NAME VecPrefetchTest FILES vec/memory/PrefetchTest.cpp
    FOLDER vec/memory ARCH ${VEC_BASE_ARCH} LABELS vec)
vec_add_test(NAME VecMaskConversionTest FILES vec/conversion/MaskConversionTest.cpp vec/conversion/MaskConversionFixedAndContractsTest.cpp
    FOLDER vec/conversion ARCH ${VEC_BASE_ARCH}
    LABELS vec vec_conversion CASES ${MaskConversion_cases})
vec_add_test(NAME VecConversionTest
    FILES vec/conversion/ConversionTest.cpp
        vec/conversion/ConversionDefaultTest.cpp
        vec/conversion/ConversionSubnormalTest.cpp
        vec/conversion/ConversionSpecialValuesTest.cpp
        vec/conversion/ConversionLanesTest.cpp
        vec/conversion/ConversionUnorderedTest.cpp
        vec/conversion/ConversionWrapTest.cpp
        vec/conversion/ConversionPoliciesTest.cpp vec/conversion/ConversionTypeShapeMatrixTest.cpp
    FOLDER vec/conversion ARCH ${VEC_BASE_ARCH}
    LABELS vec vec_conversion CASES ${ConversionTypeShapeMatrix_cases} ${ConversionDefault_cases})
if(VECOPS_ARCH_FAMILY STREQUAL "x86" AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    # This source already calls one oversized conversion. Bound GCC's
    # Debug compilation cost while keeping the actual shape and assertions.
    set_property(SOURCE vec/conversion/ConversionMemoryOversizedLoad.cpp APPEND PROPERTY
        COMPILE_OPTIONS "$<$<CONFIG:Debug>:-Og;-g1>")
endif()
if(ConversionMemoryScalar_cases)
    list(APPEND ConversionMemoryScalar_cases
        ${ConversionMemoryFixed_cases} ${ConversionMemoryDefault_cases})
endif()
vec_add_test(NAME VecConversionMemoryTest
    FILES vec/conversion/ConversionMemoryTest.cpp
        vec/conversion/ConversionMemoryOversizedLoad.cpp
        vec/conversion/ConversionMemoryOversizedStore.cpp
        vec/conversion/ConversionMemoryOversizedFirst.cpp
        vec/conversion/ConversionMemoryOversizedMaskedLoad.cpp
        vec/conversion/ConversionMemoryOversizedMaskedStore.cpp
        vec/conversion/ConversionMemoryDefaultTest.cpp
        vec/conversion/ConversionMemoryAddressingTest.cpp
        vec/conversion/ConversionMemoryHintsTest.cpp
        vec/conversion/ConversionMemoryGatherScatterTest.cpp
        vec/conversion/ConversionMemoryIndexedWidthsTest.cpp
        vec/conversion/ConversionMemoryIndexedFloat16Test.cpp
        vec/conversion/ConversionMemoryLayoutTest.cpp
        vec/conversion/ConversionMemoryGuardTest.cpp
        vec/conversion/ConversionMemoryPrefixTest.cpp
        vec/conversion/ConversionMemoryContractsTest.cpp
        vec/conversion/ConversionMemorySVETest.cpp vec/conversion/ConversionMemoryTypeShapeMatrixTest.cpp
    FOLDER vec/conversion ARCH ${VEC_BASE_ARCH}
    LABELS vec vec_conversion
    CASES ${ConversionMemoryTypeShapeMatrix_cases} ${ConversionMemoryFixed_cases} ${ConversionMemoryDefault_cases}
    SCALAR_CASES ${ConversionMemoryScalar_cases})
if(ConversionMemoryScalar_cases)
    target_compile_definitions(VecConversionMemoryTest-Scalar PRIVATE VECOPS_TEST_CONVERSION_PER_PAIR=1)
endif()
vec_add_test(NAME VecReductionTest FILES vec/core/ReductionTest.cpp vec/core/ReductionOptionContractsTest.cpp
    FOLDER vec/reduction ARCH ${VEC_BASE_ARCH} LABELS vec CASES ${Reduction_cases})
vec_add_test(NAME VecBitTest FILES vec/core/BitTest.cpp
    FOLDER vec/bit ARCH ${VEC_BASE_ARCH} LABELS vec CASES ${Bit_cases})
vec_add_test(NAME VecComparisonTest FILES vec/core/ComparisonTest.cpp
    FOLDER vec/comparison ARCH ${VEC_BASE_ARCH} LABELS vec CASES ${Comparison_cases})
vec_add_test(NAME VecBasicTest FILES vec/core/BasicTest.cpp vec/core/BasicBitcastResizeTest.cpp
    FOLDER vec/basic ARCH ${VEC_BASE_ARCH} LABELS vec CASES ${Basic_cases})
vec_add_test(NAME VecMaskQueryTest FILES vec/core/MaskQueryTest.cpp
    FOLDER vec/basic ARCH ${VEC_BASE_ARCH} LABELS vec CASES ${MaskQuery_cases})
vec_add_test(NAME VecSequenceTest FILES vec/core/SequenceTest.cpp
    FOLDER vec/basic ARCH ${VEC_BASE_ARCH} LABELS vec CASES ${Sequence_cases})
vec_add_test(NAME VecCopySignTest FILES vec/arithmetic/CopySignTest.cpp
    FOLDER vec/arithmetic ARCH ${VEC_BASE_ARCH} LABELS vec CASES ${CopySign_cases})
vec_add_test(NAME VecSaturatingArithmeticTest
    FILES vec/arithmetic/SaturatingArithmeticTest.cpp
    FOLDER vec/arithmetic ARCH ${VEC_BASE_ARCH} LABELS vec CASES ${SaturatingArithmetic_cases})
vec_add_test(NAME VecShuffleTest FILES vec/core/ShuffleTest.cpp
    FOLDER vec/shuffle ARCH ${VEC_BASE_ARCH} LABELS vec CASES ${Shuffle_cases})
vec_add_test(NAME VecTaglessTest FILES vec/core/TaglessTest.cpp
    FOLDER vec/tagless ARCH ${VEC_BASE_ARCH} LABELS vec)
vec_add_test(NAME VecOverloadContractTest FILES vec/core/OverloadContractTest.cpp
    FOLDER vec/overload ARCH ${VEC_BASE_ARCH} LABELS vec)

vec_add_test(NAME VecRequestTest FILES vec/memory/RequestTest.cpp
    FOLDER vec/request ARCH ${VEC_BASE_ARCH} LABELS vec)

if(VECOPS_ARCH_FAMILY STREQUAL "ARM" AND VECOPS_NATIVE_HAS_SME)
    set(_VEC_SME_ARCHES Native)
    if(VECOPS_NATIVE_FIXED_STREAMING_SVE_BITS)
        list(APPEND _VEC_SME_ARCHES NativeFixedStreamingSVE)
    endif()
    vec_add_test(
        NAME VecSMETest
        FILES vec/sme/SMETest.cpp
        FOLDER vec/sme
        ARCH ${_VEC_SME_ARCHES}
        LABELS vec sme)
    if(CMAKE_OBJDUMP)
        set(_VECOPS_SME_VEC_TARGETS VecSMETest-Native)
        if(VECOPS_NATIVE_FIXED_STREAMING_SVE_BITS)
            list(APPEND _VECOPS_SME_VEC_TARGETS
                VecSMETest-NativeFixedStreamingSVE)
        endif()
        foreach(_TARGET IN LISTS _VECOPS_SME_VEC_TARGETS)
            add_test(
                NAME ${_TARGET}-Disassembly
                COMMAND "${CMAKE_COMMAND}"
                    "-DOBJDUMP=${CMAKE_OBJDUMP}"
                    "-DBINARY=$<TARGET_FILE:${_TARGET}>"
                    "-DALLOWED_CALL_REGEX=<_ZN6vecops3vec7details3smeL17streaming_za_body"
                    -P "${CMAKE_CURRENT_LIST_DIR}/../cmake/VerifyManualSMEDisassembly.cmake")
            set_tests_properties(
                ${_TARGET}-Disassembly
                PROPERTIES LABELS "vec;sme;vec_codegen;disassembly")
        endforeach()
    endif()
endif()

function(vec_conversion_fixture name sources arch)
    set(_files "")
    foreach(_source IN LISTS sources)
        list(APPEND _files "vec/conversion/fixtures/${_source}.cpp")
    endforeach()
    vecops_add_multiarch_executable(
        NAME ${name} FILES ${_files}
        FOLDER vec/conversion ARCH ${arch}
        COMPILE_OPTIONS -O2 -ffp-contract=off ${ARGN}
        INCLUDE_DIRECTORIES "${VECOPS_SOURCE_DIR}/tests"
        LIBRARIES vecops OUT_TARGETS _targets)
    foreach(_target IN LISTS _targets)
        add_dependencies(VecTests ${_target})
        vec_configure_test_launcher(${_target} ${arch})
        get_property(_launcher TARGET ${_target} PROPERTY VECOPS_VEC_TEST_LAUNCH_PREFIX)
        if(_launcher)
            add_test(NAME ${_target} COMMAND ${_launcher} $<TARGET_FILE:${_target}>)
        else()
            add_test(NAME ${_target} COMMAND ${_target})
        endif()
        set_tests_properties(${_target} PROPERTIES
            LABELS "vec;vec_conversion;vec_arch_${arch}")
    endforeach()
endfunction()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    vec_conversion_fixture(VecOrderedF16PairLoad OrderedF16PairLoadProbe Native)
    if(VECOPS_ARCH_FAMILY STREQUAL "ARM" AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        include(CheckCXXSourceCompiles)
        check_cxx_source_compiles([=[
#ifndef __BISHENG__
#error This compiler is not BiSheng.
#endif
int main() {}
]=] VECOPS_TEST_COMPILER_IS_BISHENG)
        if(VECOPS_TEST_COMPILER_IS_BISHENG)
            # BiSheng 19.1.7 can crash emitting Debug argument locations for
            # scalable SVE tuples. Keep line tables in this fixture.
            target_compile_options(VecOrderedF16PairLoad-Native PRIVATE "$<$<CONFIG:Debug>:-g1>")
            # At -O0 the SVE registration TU can exceed the range of
            # AArch64 CALL26 relocations. Keep the scalar build at -O0,
            # where the linker succeeds and this source compiles much faster.
            set(_special_math_optimize
                "$<AND:$<CONFIG:Debug>,$<NOT:$<STREQUAL:$<TARGET_PROPERTY:NAME>,VecSpecialMathTest-Scalar>>>")
            set_property(SOURCE vec/math/SpecialMathTest.cpp APPEND PROPERTY
                COMPILE_OPTIONS "$<${_special_math_optimize}:-O1>")
        endif()
    endif()
    vec_conversion_fixture(VecOrderedF16PairStore OrderedF16PairStoreProbe Native)
    if(VECOPS_ARCH_FAMILY STREQUAL "x86" OR VECOPS_NATIVE_FIXED_SVE_BITS)
        set(_fixture_arch Native)
        if(VECOPS_ARCH_FAMILY STREQUAL "ARM")
            set(_fixture_arch NativeFixedSVE)
        endif()
        set(_float_integer_sources FloatIntegerSaturatingConversionProbe FloatIntegerSaturatingConversionFloat64)
        vec_conversion_fixture(VecFloatIntegerSaturating
            "${_float_integer_sources}" ${_fixture_arch})
        vec_conversion_fixture(VecFloatIntegerSaturatingFastMath
            "${_float_integer_sources}" ${_fixture_arch} -ffast-math)
        if(VECOPS_ARCH_FAMILY STREQUAL "x86")
            vec_conversion_fixture(VecFloatIntegerSaturatingFastMath
                "${_float_integer_sources}" AVX -ffast-math)
            vec_conversion_fixture(VecFloatIntegerSaturatingFastMath
                "${_float_integer_sources}" AVX2 -ffast-math)
        endif()
    endif()
endif()

get_target_property(_vec_binaries VecTests MANUALLY_ADDED_DEPENDENCIES)
set(_vec_manifest "")
foreach(_target IN LISTS _vec_binaries)
    string(APPEND _vec_manifest "$<TARGET_FILE:${_target}>\n")
endforeach()
get_property(_vec_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
set(_vec_manifest_name "vec-test-binaries")
if(_vec_multi_config)
    string(APPEND _vec_manifest_name ".$<CONFIG>")
endif()
file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/${_vec_manifest_name}.txt"
    CONTENT "${_vec_manifest}")

vecops_add_multiarch_executable(NAME VecMathAccuracyProbe
    FILES ../tools/vec-math/MathAccuracyProbe.cpp
    FOLDER tools/vec-math ARCH Native COMPILE_OPTIONS -O2
    LIBRARIES vecops)
set_target_properties(VecMathAccuracyProbe-Native PROPERTIES EXCLUDE_FROM_ALL TRUE)
