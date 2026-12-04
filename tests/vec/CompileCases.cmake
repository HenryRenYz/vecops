# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT

# Cases compile only the stated explicit instantiations. GoogleTest registration
# is kept in the ordinary sources attached to each executable.
function(vec_case output name header namespace code)
    set(_dir "${CMAKE_CURRENT_BINARY_DIR}/generated/vec-cases/${output}")
    file(MAKE_DIRECTORY "${_dir}")
    set(_source "${_dir}/${name}.cpp")
    string(CONFIGURE [=[
/* Generated Vec test case. */
#include "@header@"

namespace @namespace@ {
@code@
}
]=] _content @ONLY)
    _vecops_write_if_different("${_source}" "${_content}")
    list(APPEND ${output} "${_source}")
    set(${output} "${${output}}" PARENT_SCOPE)
endfunction()

function(vec_type_cases output name header namespace types body)
    foreach(_type IN LISTS ${types})
        set(type "vecops::${_type}")
        string(CONFIGURE "${body}" _instantiations @ONLY)
        vec_case(${output} "${name}_${_type}" "${header}" "${namespace}" "${_instantiations}")
    endforeach()
    set(${output} "${${output}}" PARENT_SCOPE)
endfunction()

set(narrow_floating_types bfloat16_t float16_t)
set(wide_floating_types float32_t float64_t)
set(floating_types ${narrow_floating_types} ${wide_floating_types})
set(integer_types int8_t uint8_t int16_t uint16_t int32_t uint32_t int64_t uint64_t)
set(element_types ${floating_types} ${integer_types})
set(compact_store_sources bfloat16_t float16_t ${integer_types})

vec_type_cases(Bit_cases Bit vec/core/BitCases.h
    vec_test::bit_cases "integer_types" [=[
template void run_bit_operations_test<@type@>();
#if defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)
template void run_fixed_bit_operations_test<@type@>();
#endif
]=])

vec_type_cases(CopySign_cases CopySign vec/arithmetic/CopySignCases.h
    vec_test::copy_sign_cases "floating_types" [=[
template void run_copysign_test<@type@>();
]=])

vec_type_cases(MaskQuery_cases MaskQuery vec/core/MaskQueryCases.h
    vec_test::mask_query_cases "element_types" [=[
template void run_mask_query_test<@type@>();
]=])

vec_type_cases(NegAbs_cases NegAbs vec/arithmetic/NegAbsCases.h
    vec_test::neg_abs_cases "element_types" [=[
template void run_unary_arithmetic_test<@type@>();
#if defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)
template void run_fixed_unary_arithmetic_test<@type@>();
#endif
]=])

foreach(kind IN ITEMS Floor Ceil Trunc Round RoundEven NearbyInt Rint)
    vec_type_cases(Rounding_cases "Rounding${kind}" vec/arithmetic/RoundingCases.h
        vec_test::rounding_cases floating_types
        "template void run_rounding_test<RoundingKind::${kind}, @type@>();")
endforeach()
vec_type_cases(Rounding_cases RoundingEnvironmentAndSpecialValues vec/arithmetic/RoundingCases.h
    vec_test::rounding_cases floating_types [=[
template void run_rounding_neighbors_test<@type@>();
template void run_rounding_special_values_test<@type@>();
template void run_rounding_environment_test<@type@>();
]=])

vec_type_cases(SaturatingArithmetic_cases SaturatingArithmetic vec/arithmetic/SaturatingArithmeticCases.h
    vec_test::saturating_arithmetic_cases "integer_types" [=[
template void run_saturating_arithmetic_test<@type@>();
]=])

vec_type_cases(Sequence_cases Sequence vec/core/SequenceCases.h
    vec_test::sequence_cases "element_types" [=[
template void run_sequence_test<@type@>();
]=])

vec_type_cases(Shuffle_cases Shuffle vec/core/ShuffleCases.h
    vec_test::shuffle_cases "element_types" [=[
template void run_vector_indices_shuffle_test<@type@>();
template void run_repeating_patterns_shuffle_test<@type@>();
template void run_halves_shuffle_test<@type@>();
template void run_same_width_shuffle_test<@type@>();
#if defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)
template void run_fixed_shuffle_test<@type@>();
#endif
]=])

vec_type_cases(Sqrt_cases Sqrt vec/arithmetic/SqrtCases.h
    vec_test::sqrt_cases "floating_types" [=[
template void run_floating_unary_test<@type@>();
template void run_floating_unary_special_values_test<@type@>();
#if defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)
template void run_fixed_floating_unary_test<@type@>();
#endif
]=])

vec_type_cases(Basic_cases Basic vec/core/BasicCases.h
    vec_test::basic_cases "element_types" [=[
template void run_fill_and_lane_access_test<@type@>();
template void run_masks_and_logic_test<@type@>();
template void run_blend_and_conditional_fill_test<@type@>();
template void run_bitcast_shapes_test<@type@>();
template void run_extreme_values_test<@type@>();
#if defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)
template void run_fixed_sve_basic_test<@type@>();
#endif
]=])

vec_type_cases(Reduction_cases Reduction vec/core/ReductionCases.h
    vec_test::reduction_cases "element_types" [=[
template void run_scalable_reduction_test<@type@>();
#if !defined(CPU_CAPABILITY_SVE) || defined(HAS_FIXED_SVE_BITS)
template void run_fixed_reduction_test<@type@>();
#endif
]=])

vec_type_cases(MaskConversion_cases MaskConversion vec/conversion/MaskConversionCases.h
    vec_test::mask_conversion_cases "element_types" [=[
template void run_mask_conversion_test<@type@>();
]=])

set(compact_comparison_types ${wide_floating_types} ${integer_types})
vec_type_cases(Comparison_cases Comparisons vec/core/ComparisonCases.h
    vec_test::comparison_cases compact_comparison_types [=[
template void run_comparisons_test<@type@>();
#if defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)
template void run_fixed_comparisons_test<@type@>();
#endif
]=])
foreach(op IN ITEMS CmpEq CmpNe CmpLt CmpGt CmpLe CmpGe)
    vec_type_cases(Comparison_cases "Comparison${op}" vec/core/ComparisonCases.h
        vec_test::comparison_cases narrow_floating_types
        "template void run_comparison_operation_test<vec::${op}Op, @type@>();")
endforeach()
if(VECOPS_ARCH_FAMILY STREQUAL "ARM" AND VECOPS_NATIVE_FIXED_SVE_BITS)
    vec_type_cases(Comparison_cases FixedComparisons vec/core/ComparisonCases.h
        vec_test::comparison_cases narrow_floating_types [=[
#if defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)
template void run_fixed_comparisons_test<@type@>();
#endif
]=])
endif()

vec_type_cases(Comparison_cases ComparisonBoundaries vec/core/ComparisonCases.h
    vec_test::comparison_cases element_types [=[
template void run_comparison_boundaries_test<@type@>();
]=])

vec_type_cases(Comparison_cases Classification vec/core/ComparisonCases.h
    vec_test::comparison_cases "floating_types" [=[
template void run_classification_test<@type@>();
#if defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)
template void run_fixed_classification_test<@type@>();
#endif
]=])

vec_type_cases(Arithmetic_cases Binary vec/arithmetic/ArithmeticCases.h
    vec_test::arithmetic_cases "element_types" [=[
template void run_basic_arithmetic_test<@type@>();
]=])

vec_type_cases(Arithmetic_cases Extrema vec/arithmetic/ArithmeticCases.h
    vec_test::arithmetic_cases "element_types" [=[
template void run_extrema_test<@type@>();
]=])

set(wide_fma_types float32_t float64_t ${integer_types})
set(narrow_fma_types bfloat16_t float16_t)
vec_type_cases(Arithmetic_cases Fma vec/arithmetic/ArithmeticCases.h
    vec_test::arithmetic_cases wide_fma_types [=[
template void run_fma_test<@type@>();
]=])
# Emulated narrow floating FMA can exceed the individual TU budget when
# all four operations and their masked paths are instantiated together.
foreach(operation IN ITEMS Fmadd Fmsub Fnmadd Fnmsub)
    vec_type_cases(Arithmetic_cases "${operation}" vec/arithmetic/ArithmeticCases.h
        vec_test::arithmetic_cases narrow_fma_types [=[
template void run_fma_operation_test<vecops::vec::@operation@Op, @type@>();
]=])
endforeach()

vec_type_cases(Arithmetic_cases ArithmeticEdges vec/arithmetic/ArithmeticCases.h
    vec_test::arithmetic_cases "element_types" [=[
template void run_floating_division_edge_test<@type@>();
template void run_floating_extrema_edge_test<@type@>();
#if defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)
template void run_fixed_sve_arithmetic_test<@type@>();
#endif
]=])

vec_type_cases(Clamp_cases Clamp vec/arithmetic/ClampCases.h
    vec_test::clamp_cases "element_types" [=[
template void run_clamp_case<@type@>();
]=])

vec_type_cases(ConversionTypeShapeMatrix_cases ConvertFrom vec/conversion/ConversionTypeShapeMatrixCases.h
    vec_test::conversion_type_shape_matrix_cases "element_types" [=[
template void run_scalable_conversion_exhaustive_test<@type@>();
]=])

vec_case(ConversionTypeShapeMatrix_cases ConversionTypeShapeMatrixFixedFrom1Byte vec/conversion/ConversionTypeShapeMatrixCases.h vec_test::conversion_type_shape_matrix_cases [=[
#if !defined(CPU_CAPABILITY_SVE) || defined(HAS_FIXED_SVE_BITS)
template void run_fixed_conversion_exhaustive_test<1>();
#endif
]=])

vec_case(ConversionTypeShapeMatrix_cases ConversionTypeShapeMatrixFixedFrom2Byte vec/conversion/ConversionTypeShapeMatrixCases.h vec_test::conversion_type_shape_matrix_cases [=[
#if !defined(CPU_CAPABILITY_SVE) || defined(HAS_FIXED_SVE_BITS)
template void run_fixed_conversion_exhaustive_test<2>();
#endif
]=])

vec_case(ConversionTypeShapeMatrix_cases ConversionTypeShapeMatrixFixedFrom4Byte vec/conversion/ConversionTypeShapeMatrixCases.h vec_test::conversion_type_shape_matrix_cases [=[
#if !defined(CPU_CAPABILITY_SVE) || defined(HAS_FIXED_SVE_BITS)
template void run_fixed_conversion_exhaustive_test<4>();
#endif
]=])

vec_case(ConversionTypeShapeMatrix_cases ConversionTypeShapeMatrixFixedFrom8Byte vec/conversion/ConversionTypeShapeMatrixCases.h vec_test::conversion_type_shape_matrix_cases [=[
#if !defined(CPU_CAPABILITY_SVE) || defined(HAS_FIXED_SVE_BITS)
template void run_fixed_conversion_exhaustive_test<8>();
#endif
]=])

vec_type_cases(ConversionMemoryTypeShapeMatrix_cases LoadConvertFrom vec/conversion/ConversionMemoryTypeShapeMatrixCases.h
    vec_test::conversion_memory_type_shape_matrix_cases "element_types" [=[
template void run_scalable_conversion_memory_exhaustive_test<ConversionMemoryOperation::Load, @type@>();
]=])

# Keep destination widths separate for the narrower and integer sources.
# f32/f64 sources retain one explicit instantiation per destination type.
set(conversion_destinations_1 int8_t uint8_t)
set(conversion_destinations_2 int16_t uint16_t bfloat16_t float16_t)
set(conversion_destinations_4 int32_t uint32_t float32_t)
set(conversion_destinations_8 int64_t uint64_t float64_t)
foreach(from IN LISTS compact_store_sources)
    foreach(width IN ITEMS 1 2 4 8)
        set(_stores "")
        foreach(to IN LISTS conversion_destinations_${width})
            string(APPEND _stores
                "template void run_scalable_store_conversion_test<vecops::${from}, vecops::${to}>();
")
        endforeach()
        vec_case(ConversionMemoryTypeShapeMatrix_cases "StoreConvertFrom_${from}_to${width}Byte"
            vec/conversion/ConversionMemoryTypeShapeMatrixCases.h
            vec_test::conversion_memory_type_shape_matrix_cases "${_stores}")
    endforeach()
endforeach()

foreach(from IN ITEMS float32_t float64_t)
    vec_type_cases(ConversionMemoryTypeShapeMatrix_cases "StoreConvertFrom_${from}_to"
        vec/conversion/ConversionMemoryTypeShapeMatrixCases.h
        vec_test::conversion_memory_type_shape_matrix_cases element_types
        "template void run_scalable_store_conversion_test<vecops::${from}, @type@>();")
endforeach()

set(round_trip_sources float32_t float64_t ${integer_types})
vec_type_cases(ConversionMemoryTypeShapeMatrix_cases RoundTripConvertFrom vec/conversion/ConversionMemoryTypeShapeMatrixCases.h
    vec_test::conversion_memory_type_shape_matrix_cases round_trip_sources [=[
template void run_scalable_conversion_memory_exhaustive_test<ConversionMemoryOperation::RoundTrip, @type@>();
]=])
foreach(from IN ITEMS bfloat16_t float16_t)
    foreach(width IN ITEMS 1 2 4 8)
        set(_round_trips "")
        foreach(to IN LISTS conversion_destinations_${width})
            string(APPEND _round_trips
                "template void run_scalable_round_trip_conversion_test<vecops::${from}, vecops::${to}>();
")
        endforeach()
        vec_case(ConversionMemoryTypeShapeMatrix_cases "RoundTripConvertFrom_${from}_to${width}Byte"
            vec/conversion/ConversionMemoryTypeShapeMatrixCases.h
            vec_test::conversion_memory_type_shape_matrix_cases "${_round_trips}")
    endforeach()
endforeach()

vec_case(ConversionMemoryTypeShapeMatrix_cases ConversionMemoryTypeShapeMatrixFixedFrom1Byte vec/conversion/ConversionMemoryTypeShapeMatrixCases.h vec_test::conversion_memory_type_shape_matrix_cases [=[
#if !defined(CPU_CAPABILITY_SVE) || defined(HAS_FIXED_SVE_BITS)
template void run_fixed_conversion_memory_exhaustive_test<1>();
#endif
]=])

vec_case(ConversionMemoryTypeShapeMatrix_cases ConversionMemoryTypeShapeMatrixFixedFrom2Byte vec/conversion/ConversionMemoryTypeShapeMatrixCases.h vec_test::conversion_memory_type_shape_matrix_cases [=[
#if !defined(CPU_CAPABILITY_SVE) || defined(HAS_FIXED_SVE_BITS)
template void run_fixed_conversion_memory_exhaustive_test<2>();
#endif
]=])

vec_case(ConversionMemoryTypeShapeMatrix_cases ConversionMemoryTypeShapeMatrixFixedFrom4Byte vec/conversion/ConversionMemoryTypeShapeMatrixCases.h vec_test::conversion_memory_type_shape_matrix_cases [=[
#if !defined(CPU_CAPABILITY_SVE) || defined(HAS_FIXED_SVE_BITS)
template void run_fixed_conversion_memory_exhaustive_test<4>();
#endif
]=])

vec_case(ConversionMemoryTypeShapeMatrix_cases ConversionMemoryTypeShapeMatrixFixedFrom8Byte vec/conversion/ConversionMemoryTypeShapeMatrixCases.h vec_test::conversion_memory_type_shape_matrix_cases [=[
#if !defined(CPU_CAPABILITY_SVE) || defined(HAS_FIXED_SVE_BITS)
template void run_fixed_conversion_memory_exhaustive_test<8>();
#endif
]=])

set(ConversionMemoryFixed_cases ${ConversionMemoryTypeShapeMatrix_cases})
list(FILTER ConversionMemoryFixed_cases INCLUDE REGEX "/ConversionMemoryTypeShapeMatrixFixedFrom")
list(REMOVE_ITEM ConversionMemoryTypeShapeMatrix_cases ${ConversionMemoryFixed_cases})

# The scalar x86 fallback instantiates the full shape ladder for each
# conversion pair. GCC's Debug build needs a separate TU for each pair.
if(VECOPS_ARCH_FAMILY STREQUAL "x86" AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    foreach(from IN LISTS element_types)
        vec_type_cases(ConversionMemoryScalar_cases "LoadConvertFrom_${from}_to"
            vec/conversion/ConversionMemoryTypeShapeMatrixScalarCases.h
            vec_test::conversion_memory_type_shape_matrix_cases element_types
            "template void run_scalable_load_conversion_test<vecops::${from}, @type@>();")
        vec_type_cases(ConversionMemoryScalar_cases "StoreConvertFrom_${from}_to"
            vec/conversion/ConversionMemoryTypeShapeMatrixCases.h
            vec_test::conversion_memory_type_shape_matrix_cases element_types
            "template void run_scalable_store_conversion_test<vecops::${from}, @type@>();")
        vec_type_cases(ConversionMemoryScalar_cases "RoundTripConvertFrom_${from}_to"
            vec/conversion/ConversionMemoryTypeShapeMatrixCases.h
            vec_test::conversion_memory_type_shape_matrix_cases element_types
            "template void run_scalable_round_trip_conversion_test<vecops::${from}, @type@>();")
    endforeach()
endif()

foreach(operation IN ITEMS
        ExpStrict ExpFast ExpEstimate ExpNegStrict ExpNegFast ExpNegEstimate
        Exp2Strict Exp2Fast Exp2Estimate Exp2NegStrict Exp2NegFast Exp2NegEstimate
        Exp10Strict Exp10Fast Exp10Estimate Exp10NegStrict Exp10NegFast Exp10NegEstimate)
    if(operation MATCHES "^(Exp|Exp2|Exp10)Strict$")
        set(_exp_types wide_floating_types)
        vec_type_cases(Exp_cases "${operation}SmallerShapes" vec/math/ExpCases.h
            vec_test::exp_cases narrow_floating_types
            "template void run_math_shapes_test<MathOperation::${operation}, @type@, false>();")
        vec_type_cases(Exp_cases "${operation}WidestShape" vec/math/ExpCases.h
            vec_test::exp_cases narrow_floating_types
            "template void run_math_widest_shape_test<MathOperation::${operation}, @type@>();")
        vec_type_cases(Exp_cases "${operation}Accuracy" vec/math/ExpCases.h
            vec_test::exp_cases narrow_floating_types [=[
template void run_math_dense_test<MathOperation::@operation@, @type@>();
#if defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)
template void run_fixed_sve_math_test<MathOperation::@operation@, @type@>();
#endif
]=])
    else()
        set(_exp_types floating_types)
    endif()
    vec_type_cases(Exp_cases "${operation}" vec/math/ExpCases.h
        vec_test::exp_cases "${_exp_types}" [=[
template void run_math_shapes_test<MathOperation::@operation@, @type@>();
template void run_math_dense_test<MathOperation::@operation@, @type@>();
#if defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)
template void run_fixed_sve_math_test<MathOperation::@operation@, @type@>();
#endif
]=])
endforeach()

vec_type_cases(Exp_cases ExpIeeeEdges vec/math/ExpCases.h
    vec_test::exp_cases "floating_types" [=[
template void run_math_ieee_edges_test<@type@>();
]=])

foreach(base IN ITEMS E Base2 Base10)
    vec_type_cases(MathSubnormal_cases "ExpSubnormal${base}" vec/math/MathSubnormalCases.h
        vec_test::math_subnormal_cases floating_types
        "template void check_tiers<@type@, v::ExpBase::${base}>();")
endforeach()

foreach(tier IN ITEMS Strict Fast Estimate)
    vec_type_cases(SpecialMath_cases "SpecialMath${tier}" vec/math/SpecialMathCases.h
        vec_test::special_math_cases floating_types
        "template void verify_special_tier<@type@, vec::Accuracy::${tier}>();")
endforeach()
set(quantile_integer_types uint8_t uint16_t uint32_t uint64_t)
vec_type_cases(SpecialMath_cases IntegerQuantile vec/math/SpecialMathCases.h
    vec_test::special_math_cases quantile_integer_types [=[
template void integer_quantile_precisions<@type@>();
]=])

foreach(operation IN ITEMS E Base2 Base10)
    foreach(tier IN ITEMS Strict Fast Estimate)
        set(_log_case "Log${operation}${tier}")
        vec_type_cases(Log_cases "${_log_case}" vec/math/LogCases.h
            vec_test::log_cases wide_floating_types
            "template void run_log_shape_test<vec::LogBase::${operation}, vec::Accuracy::${tier}, @type@>();")
        vec_type_cases(Log_cases "${_log_case}SmallerShapes" vec/math/LogCases.h
            vec_test::log_cases narrow_floating_types
            "template void run_log_smaller_shapes_test<vec::LogBase::${operation}, vec::Accuracy::${tier}, @type@>();")
        vec_type_cases(Log_cases "${_log_case}LargestUnmasked" vec/math/LogCases.h
            vec_test::log_cases narrow_floating_types
            "template void run_log_largest_unmasked_test<vec::LogBase::${operation}, vec::Accuracy::${tier}, @type@>();")
        vec_type_cases(Log_cases "${_log_case}LargestKeepAndZero" vec/math/LogCases.h
            vec_test::log_cases narrow_floating_types
            "template void run_log_largest_masked_test<vec::LogBase::${operation}, vec::Accuracy::${tier}, false, @type@>();")
        vec_type_cases(Log_cases "${_log_case}LargestMerge" vec/math/LogCases.h
            vec_test::log_cases narrow_floating_types
            "template void run_log_largest_masked_test<vec::LogBase::${operation}, vec::Accuracy::${tier}, true, @type@>();")
    endforeach()
endforeach()

vec_type_cases(Log_cases LogAccuracyAndSpecialValues vec/math/LogCases.h
    vec_test::log_cases "floating_types" [=[
template void run_log_accuracy_test<vec::Accuracy::Strict, @type@>();
template void run_log_accuracy_test<vec::Accuracy::Fast, @type@>();
template void run_log_accuracy_test<vec::Accuracy::Estimate, @type@>();
template void run_log_special_values_test<@type@>();
template void run_log_fixed_cpo_test<@type@>();
#if defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)
template void run_fixed_log_test<@type@>();
#endif
]=])

foreach(operation IN ITEMS Rcp Rsqrt)
    foreach(tier IN ITEMS Strict Fast Estimate)
        vec_type_cases(Reciprocal_cases "Reciprocal${operation}${tier}" vec/math/ReciprocalCases.h
            vec_test::reciprocal_cases floating_types
            "template void run_reciprocal_shape_test<RecipKind::${operation}, vec::Accuracy::${tier}, @type@>();")
    endforeach()
endforeach()

vec_type_cases(Reciprocal_cases ReciprocalAccuracyAndSpecialValues vec/math/ReciprocalCases.h
    vec_test::reciprocal_cases "floating_types" [=[
template void run_reciprocal_accuracy_test<vec::Accuracy::Strict, @type@>();
template void run_reciprocal_accuracy_test<vec::Accuracy::Fast, @type@>();
template void run_reciprocal_accuracy_test<vec::Accuracy::Estimate, @type@>();
template void run_reciprocal_special_values_test<@type@>();
template void run_reciprocal_fixed_cpo_test<@type@>();
#if defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)
template void run_fixed_reciprocal_test<@type@>();
#endif
]=])

vec_type_cases(Trig_cases TrigSin vec/math/TrigCases.h
    vec_test::trig_cases "floating_types" [=[
template void run_trig_sin_test<@type@>();
]=])

vec_type_cases(Trig_cases TrigSinShapes vec/math/TrigCases.h
    vec_test::trig_cases floating_types [=[
template void run_trig_sin_shapes_test<@type@>();
]=])

vec_type_cases(Trig_cases TrigCos vec/math/TrigCases.h
    vec_test::trig_cases "floating_types" [=[
template void run_trig_cos_test<@type@>();
]=])

vec_type_cases(Trig_cases TrigTan vec/math/TrigCases.h
    vec_test::trig_cases "floating_types" [=[
template void run_trig_tan_test<@type@>();
]=])

vec_type_cases(Trig_cases TrigSinpi vec/math/TrigCases.h
    vec_test::trig_cases "floating_types" [=[
template void run_trig_sinpi_test<@type@>();
]=])

vec_type_cases(Trig_cases TrigCospi vec/math/TrigCases.h
    vec_test::trig_cases "floating_types" [=[
template void run_trig_cospi_test<@type@>();
]=])

vec_type_cases(Trig_cases TrigTanpi vec/math/TrigCases.h
    vec_test::trig_cases "floating_types" [=[
template void run_trig_tanpi_test<@type@>();
]=])

vec_type_cases(Trig_cases TrigSincos vec/math/TrigCases.h
    vec_test::trig_cases "floating_types" [=[
template void run_trig_sincos_test<@type@>();
]=])

vec_type_cases(Trig_cases TrigSincospi vec/math/TrigCases.h
    vec_test::trig_cases "floating_types" [=[
template void run_trig_sincospi_test<@type@>();
]=])

vec_type_cases(Trig_cases TrigSpecial vec/math/TrigCases.h
    vec_test::trig_cases "floating_types" [=[
template void run_trig_special_test<@type@>();
]=])

vec_type_cases(Memory_cases ConsecutiveMemory vec/memory/MemoryCases.h
    vec_test::memory_cases "element_types" [=[
template void run_consecutive_memory_test<@type@>();
]=])

vec_type_cases(Memory_cases IndexedStores vec/memory/MemoryCases.h
    vec_test::memory_cases "element_types" [=[
template void run_indexed_stores_test<@type@>();
]=])

vec_type_cases(Memory_cases IndexedLoadsSubword vec/memory/MemoryCases.h
    vec_test::memory_cases "element_types" [=[
template void run_indexed_loads_test<@type@, IndexedLoadRange::Subword>();
]=])

vec_type_cases(Memory_cases IndexedLoadsUpToFourWords vec/memory/MemoryCases.h
    vec_test::memory_cases "element_types" [=[
template void run_indexed_loads_test<@type@, IndexedLoadRange::UpToFourWords>();
]=])

vec_type_cases(Memory_cases IndexedLoadsEightAndSixteenWords vec/memory/MemoryCases.h
    vec_test::memory_cases "element_types" [=[
template void run_indexed_loads_test<@type@, IndexedLoadRange::EightAndSixteenWords>();
]=])

# One addressing or cache-policy case per widest x86 translation unit.
set(widest_indexed_load_cases
    Index32 Index32NonTemporal StaticStride DynamicStride MaskedIndex32
    Index64 Index64NonTemporal Scale1 Scale2 Scale4 Scale8)
if(VECOPS_ARCH_FAMILY STREQUAL "x86")
    foreach(case IN LISTS widest_indexed_load_cases)
        vec_type_cases(Memory_cases "WidestIndexedLoad${case}" vec/memory/MemoryCases.h
            vec_test::memory_cases element_types
            "template void run_widest_indexed_load_test<@type@, IndexedLoadCase::${case}>();")
    endforeach()
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        # An individual i8/u8 load via i64 indices can still take minutes
        # at -O0: its 32 value words require 256 index words. Keep assertions
        # enabled and let GCC eliminate the expanded temporaries in the test.
        foreach(case IN ITEMS Index64 Index64NonTemporal)
            foreach(type IN ITEMS int8_t uint8_t)
                set_source_files_properties(
                    "${CMAKE_CURRENT_BINARY_DIR}/generated/vec-cases/Memory_cases/WidestIndexedLoad${case}_${type}.cpp"
                    PROPERTIES COMPILE_OPTIONS "$<$<CONFIG:Debug>:-Og;-g1>")
            endforeach()
        endforeach()
    endif()
else()
    set(_widest_indexed_instantiations "")
    foreach(case IN LISTS widest_indexed_load_cases)
        string(APPEND _widest_indexed_instantiations
            "template void run_widest_indexed_load_test<@type@, IndexedLoadCase::${case}>();
")
    endforeach()
    vec_type_cases(Memory_cases WidestIndexedLoads vec/memory/MemoryCases.h
        vec_test::memory_cases element_types "${_widest_indexed_instantiations}")
endif()

vec_type_cases(Memory_cases FilteredMemory vec/memory/MemoryCases.h
    vec_test::memory_cases "element_types" [=[
template void run_filtered_access_test<@type@>();
template void run_filtered_indexed_access_test<@type@>();
#if defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)
template void run_fixed_sve_memory_test<@type@>();
#endif
]=])

set(_dot_matrix "${CMAKE_CURRENT_LIST_DIR}/arithmetic/WideningDotTypes.def")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_dot_matrix}")
file(STRINGS "${_dot_matrix}" _dot_cases
    REGEX "^VEC_DOT_CASE")
foreach(_case IN LISTS _dot_cases)
    string(REGEX MATCH "^VEC_DOT_CASE\\(([a-z0-9_]+), ([a-z0-9_]+), ([a-z0-9_]+)\\)$"
        _matched "${_case}")
    if(NOT _matched)
        message(FATAL_ERROR "Invalid widening-dot case: ${_case}")
    endif()
    set(_to "${CMAKE_MATCH_1}")
    set(_left "${CMAKE_MATCH_2}")
    set(_right "${CMAKE_MATCH_3}")
    vec_case(WideningDot_cases Dot_${_to}_${_left}_${_right} vec/arithmetic/WideningDotCases.h
        vec_test::widening_dot_cases
        "template void run_widening_dot_case<vecops::${_to}, vecops::${_left}, vecops::${_right}>();")
endforeach()

vec_type_cases(ConversionDefault_cases ConversionDefault vec/conversion/ConversionDefaultCases.h
    vec_test::conversion_default_cases element_types
    "template void verify_all_destinations<@type@>();")

vec_type_cases(ConversionMemoryDefault_cases ConversionMemoryDefault vec/conversion/ConversionMemoryDefaultCases.h
    vec_test::conversion_memory_default_cases element_types
    "template void verify_all_destinations<@type@>();")
