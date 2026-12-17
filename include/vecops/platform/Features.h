// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
//
//

#ifndef VECOPS_PLATFORM_FEATURES_H
#define VECOPS_PLATFORM_FEATURES_H

/**
 * @file Features.h
 * @brief Compile-time ISA and CPU-feature detection macros.
 *
 * This header maps the predefined macros of the target compiler (GCC/Clang
 * target-feature macros, ACLE macros on ARM, _M_* macros on MSVC) onto a
 * uniform HAS_* / ARCH_* vocabulary.  Everything here reflects the
 * translation-time target only; there is deliberately no runtime CPUID
 * probing.  Runtime dispatch is achieved by compiling one translation unit
 * per capability instead.  The rest of the platform layer builds on this
 * file:
 *
 *  - platform/Capabilities.h derives the CPU_CAPABILITY selection from these
 *    macros;
 *  - CMake (VecopsMultiarchTargets.cmake) propagates target guarantees that
 *    compilers have no feature macro for (VECOPS_TARGET_FIXED_STREAMING_SVE_BITS,
 *    VECOPS_TARGET_SME_FA64);
 *  - platform/Target.h maps the architecture family to a C++ target tag.
 *
 * The HAS_* / ARCH_* names are intentionally not prefixed with VECOPS_; they
 * are the historical project-wide vocabulary.  Keep new entries consistent
 * with the existing spelling style.
 */

/**
 * Detect compiler
 */
#if defined(_MSC_VER)
  #define COMPILER_MSVC 1
#elif defined(__clang__)
  #define COMPILER_CLANG 1
#elif defined(__GNUC__)
  #define COMPILER_GCC 1
#else
  #error "Unsupported compiler"
#endif

/**
 * Detect CPU architecture
 */
// x86_64 / AMD64
#if defined(_M_X64) || defined(__x86_64__) || defined(__amd64__)
  #define ARCH_X86_64 1
  #define ARCH_X86_FAMILY 1
// x86 (32-bit)
#elif defined(_M_IX86) || defined(__i386__) || defined(__i686__)
  #define ARCH_X86 1
  #define ARCH_X86_FAMILY 1
// ARM64 / AArch64
#elif defined(_M_ARM64) || defined(__aarch64__) || defined(__arm64__)
  #define ARCH_ARM64 1
  #define ARCH_ARM_FAMILY 1
// ARM (32-bit)
#elif defined(_M_ARM) || defined(__arm__) || defined(__ARM_ARCH)
  #define ARCH_ARM 1
  #define ARCH_ARM_FAMILY 1
#endif

// ============================================================================
//                    x86/x86_64 ISA detection
// ============================================================================

#if defined(ARCH_X86_FAMILY)

// ==================== SSE family ====================

// SSE (x86-64 always has it; on 32-bit x86 MSVC reports it via _M_IX86_FP)
#if defined(COMPILER_MSVC)
  #if defined(_M_IX86_FP) && _M_IX86_FP >= 1
    #define HAS_SSE 1
  #elif defined(ARCH_X86_64)
    #define HAS_SSE 1
  #endif
#elif defined(__SSE__)
  #define HAS_SSE 1
#endif

// SSE2
#if defined(COMPILER_MSVC)
  #if defined(_M_IX86_FP) && _M_IX86_FP >= 2
    #define HAS_SSE2 1
  #elif defined(ARCH_X86_64)
    #define HAS_SSE2 1
  #endif
#elif defined(__SSE2__)
  #define HAS_SSE2 1
#endif

// SSE3 (and beyond: MSVC exposes no command-line switch for these on x86,
// so they are GCC/Clang-only)
#if defined(__SSE3__)
  #define HAS_SSE3 1
#endif

// SSSE3
#if defined(__SSSE3__)
  #define HAS_SSSE3 1
#endif

// SSE4.1
#if defined(__SSE4_1__)
  #define HAS_SSE4_1 1
#endif

// SSE4.2
#if defined(__SSE4_2__)
  #define HAS_SSE4_2 1
#endif

// F16C (half-precision <-> single-precision conversion)
#if defined(__F16C__)
  #define HAS_F16C 1
#endif

// ==================== AVX family ====================

// AVX
#if defined(__AVX__)
  #define HAS_AVX 1
#endif

// AVX2
#if defined(__AVX2__)
  #define HAS_AVX2 1
#endif

// FMA (fused multiply-add)
#if defined(__FMA__)
  #define HAS_FMA 1
#endif

// AVX-VNNI (128/256-bit VEX-encoding VNNI forms; Alder Lake, Zen 3)
#if defined(__AVXVNNI__)
  #define HAS_AVX_VNNI 1
#endif

// ==================== AVX-512 family ====================

// AVX512F (foundation, mandatory for everything below)
#if defined(__AVX512F__)
  #define HAS_AVX512F 1
#endif

// AVX512BW (byte/word operations)
#if defined(__AVX512BW__)
  #define HAS_AVX512BW 1
#endif

// AVX512CD (conflict detection)
#if defined(__AVX512CD__)
  #define HAS_AVX512CD 1
#endif

// AVX512DQ (doubleword/quadword)
#if defined(__AVX512DQ__)
  #define HAS_AVX512DQ 1
#endif

// AVX512VL (vector length: 128/256-bit forms of AVX-512)
#if defined(__AVX512VL__)
  #define HAS_AVX512VL 1
#endif

// AVX512VBMI (vector byte manipulation)
#if defined(__AVX512VBMI__)
  #define HAS_AVX512VBMI 1
#endif

// AVX512VNNI (vector neural network instructions)
#if defined(__AVX512VNNI__)
  #define HAS_AVX512VNNI 1
#endif

// AVX512BF16 (bfloat16)
#if defined(__AVX512BF16__)
  #define HAS_AVX512_BF16 1
#endif

// AVX512FP16 (fp16 arithmetic)
#if defined(__AVX512FP16__)
  #define HAS_AVX512_FP16 1
#endif

// AVX512VPOPCNTDQ (population count)
#if defined(__AVX512VPOPCNTDQ__)
  #define HAS_AVX512VPOPCNTDQ 1
#endif

// AVX512BITALG (bit algorithms)
#if defined(__AVX512BITALG__)
  #define HAS_AVX512BITALG 1
#endif

// ==================== AMX family ====================

// AMX TILE (tile architecture state and load/store)
#if defined(__AMX_TILE__)
  #define HAS_AMX_TILE 1
#endif

// AMX INT8 (int8 tile dot products)
#if defined(__AMX_INT8__)
  #define HAS_AMX_INT8 1
#endif

// AMX BF16 (bf16 tile dot products)
#if defined(__AMX_BF16__)
  #define HAS_AMX_BF16 1
#endif

// AMX FP16 (fp16 tile dot products; clang spells the macro __AMX_FP16__,
// GCC __AMXFP16__)
#if defined(__AMX_FP16__) || defined(__AMXFP16__)
  #define HAS_AMX_FP16 1
#endif

// ==================== AVX10 ====================

// ==================== Other ISA extensions ====================

// BMI2
#if defined(__BMI2__)
  #define HAS_BMI2 1
#endif

// AES-NI
#if defined(__AES__)
  #define HAS_AES_NI 1
#endif

// GFNI (Galois field instructions)
#if defined(__GFNI__)
  #define HAS_GFNI 1
#endif

// VAES (256/512-bit AES rounds)
#if defined(__VAES__)
  #define HAS_VAES 1
#endif

#endif // ARCH_X86_FAMILY


// ============================================================================
//                    ARM ISA detection (ACLE macros)
// ============================================================================

#if defined(ARCH_ARM_FAMILY)

// ==================== NEON (Advanced SIMD) ====================

// NEON support (ACLE standard macro)
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
  #define HAS_NEON 1
#endif

// NEON FP16 arithmetic (FEAT_FP16 scalar/vector arithmetic forms)
#if defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC) || defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
  #define HAS_NEON_FP16_ARITH 1
#endif

// ==================== SVE (Scalable Vector Extension) ====================

// SVE base support (__ARM_FEATURE_SVE is defined to 1; it is a flag and
// does not carry the vector length)
#if defined(__ARM_FEATURE_SVE)
  #define HAS_SVE 1
#endif

// Fixed SVE vector length (VLS mode: only defined when the compiler commits
// to a specific width, e.g. -msve-vector-bits=512)
#if defined(__ARM_FEATURE_SVE_BITS) && __ARM_FEATURE_SVE_BITS > 0
  #define HAS_FIXED_SVE_BITS 1
  #define FIXED_SVE_BITS __ARM_FEATURE_SVE_BITS
#endif

// SME streaming vector length can differ from the ordinary SVE VL.  Until
// compilers standardize a predefined macro for a fixed SVL, CMake propagates
// the target guarantee explicitly after validating/detecting the requested
// architectural width.
#if defined(VECOPS_TARGET_FIXED_STREAMING_SVE_BITS)
  #if VECOPS_TARGET_FIXED_STREAMING_SVE_BITS < 128 || \
      VECOPS_TARGET_FIXED_STREAMING_SVE_BITS > 2048 || \
      (VECOPS_TARGET_FIXED_STREAMING_SVE_BITS % 128) != 0
    #error "fixed streaming SVE bits must be a multiple of 128 in [128, 2048]"
  #endif
  #define HAS_FIXED_STREAMING_SVE_BITS 1
  #define FIXED_STREAMING_SVE_BITS VECOPS_TARGET_FIXED_STREAMING_SVE_BITS
#endif

// VecOps needs both predicate tuple widths. GCC 14 exposes only the x2
// tuple, and GCC 15 adds x4. Older GCC can still use VLS, where masks use
// sized arrays. Clang's accessors depend on the target and its compiler ABI.
#if defined(HAS_SVE) && \
    (defined(COMPILER_CLANG) || \
     (defined(COMPILER_GCC) && __GNUC__ >= 15))
  #define HAS_SVE_PREDICATE_TUPLES 1
#endif

// SVE bf16 support (FEAT_BF16 SVE view: BFMMLA lane forms and bf16 FMLA;
// distinct from the NEON __ARM_FEATURE_BF16 below)
#if defined(__ARM_FEATURE_SVE_BF16)
  #define HAS_SVE_BF16 1
#endif

// SVE matrix multiply (FMMLA): i8mm / f32mm / f64mm optional extensions
#if defined(__ARM_FEATURE_SVE_MATMUL_INT8)
  #define HAS_SVE_MATMUL_INT8 1
#endif

// ==================== SVE2 ====================

// SVE2 base support
#if defined(__ARM_FEATURE_SVE2)
  #define HAS_SVE2 1
#endif

// SVE2 AES extension
#if defined(__ARM_FEATURE_SVE2_AES)
  #define HAS_SVE2_AES 1
#endif

// Multi-vector AES with a selected shared round key.
#if defined(__ARM_FEATURE_SVE_AES2)
  #define HAS_SVE_AES2 1
#endif

// SVE2.1
#if defined(__ARM_FEATURE_SVE2p1)
  #define HAS_SVE2P1 1
#endif

// ==================== SME (Scalable Matrix Extension) ====================

// SME base support.  The non-wide f32/bf16/i16i32 outer products are part of
// base FEAT_SME and have no separate feature macro; only the optional
// variants below do.
#if defined(__ARM_FEATURE_SME)
  #define HAS_SME 1
#endif

// SME Full A64 support in Streaming SVE mode. ACLE does not currently define
// a portable feature-test macro for FEAT_SME_FA64, so native CMake targets
// propagate the accepted -march=...+sme-fa64 guarantee explicitly.
#if defined(HAS_SME) && \
    (defined(__ARM_FEATURE_SME_FA64) || defined(VECOPS_TARGET_SME_FA64))
  #define HAS_SME_FA64 1
#endif

// SME F64F64 (f64 outer product, FEAT_SME_F64F64)
#if defined(__ARM_FEATURE_SME_F64F64) || \
    (defined(HAS_SME) && defined(VECOPS_TARGET_SME_F64F64))
  #define HAS_SME_F64F64 1
#endif

// SME I16I64 (int16 -> int64 wide outer product, FEAT_SME_I16I64)
#if defined(__ARM_FEATURE_SME_I16I64)
  #define HAS_SME_I16I64 1
#endif

// SME2
#if defined(__ARM_FEATURE_SME2)
  #define HAS_SME2 1
#endif

// ==================== MVE (M-profile Vector Extension) ====================

// MVE (Cortex-M SIMD; ACLE value macro: 1 integer-only, 3 integer+float)
#if defined(__ARM_FEATURE_MVE)
  #define HAS_MVE 1
#endif

// ==================== Cryptographic extensions ====================

// AES
#if defined(__ARM_FEATURE_AES)
  #define HAS_AES 1
#endif

// ==================== Compute extensions ====================

// BFloat16 (NEON bf16 scalar/vector forms incl. BFMMLA; the SVE view is
// __ARM_FEATURE_SVE_BF16 above)
#if defined(__ARM_FEATURE_BF16)
  #define HAS_BF16 1
#endif

// ==================== MSVC specifics ====================

#if defined(COMPILER_MSVC) && defined(ARCH_ARM64)
  // MSVC for ARM64 always provides NEON
  #if defined(_M_ARM64)
    #define HAS_NEON 1
  #endif

  // MSVC ARM64 crypto.  _M_ARM64CRYPTO is not part of the documented MSVC
  // predefined-macro set; kept for compatibility, do not rely on it.
  #if defined(_M_ARM64CRYPTO)
    #define HAS_AES 1
  #endif
#endif

#endif // ARCH_ARM_FAMILY


// ============================================================================
//                           Convenience macros
// ============================================================================

// SIMD width level for the current target (applies to both architectures).
// A negative value denotes a scalable vector length (SVE); 0 means scalar.
// SVE must be probed before the fixed 128-bit ISAs: every AArch64 SVE target
// also defines NEON.
#if defined(HAS_AVX512F)
  #define SIMD_WIDTH 512
#elif defined(HAS_SVE)
  #define SIMD_WIDTH (-1)
#elif defined(HAS_AVX)
  #define SIMD_WIDTH 256
#elif defined(HAS_SSE) || defined(HAS_NEON)
  #define SIMD_WIDTH 128
#else
  #define SIMD_WIDTH 0  // Scalar
#endif

// BFloat16 support. On ARM with SVE, bf16 is available via software
// emulation (reinterpret + uint16 ops) even when __ARM_FEATURE_BF16 is not
// defined by the compiler.
#if defined(HAS_AVX512_BF16) || defined(HAS_BF16) || defined(HAS_SVE)
  #define HAS_BFLOAT16 1
#endif


// ============================================================================
//                           Helper macros
// ============================================================================

// Architecture name string
#if defined(ARCH_X86_64)
  #define ARCH_NAME "x86_64"
#elif defined(ARCH_X86)
  #define ARCH_NAME "x86"
#elif defined(ARCH_ARM64)
  #define ARCH_NAME "ARM64"
#elif defined(ARCH_ARM)
  #define ARCH_NAME "ARM"
#else
  #define ARCH_NAME "Unknown"
#endif

// Strongest enabled SIMD ISA name
#if defined(HAS_AVX512F)
  #define SIMD_NAME "AVX-512"
#elif defined(HAS_AVX2)
  #define SIMD_NAME "AVX2"
#elif defined(HAS_AVX)
  #define SIMD_NAME "AVX"
#elif defined(HAS_SVE2)
  #define SIMD_NAME "SVE2"
#elif defined(HAS_SVE)
  #define SIMD_NAME "SVE"
#elif defined(HAS_SSE4_2)
  #define SIMD_NAME "SSE4.2"
#elif defined(HAS_SSE4_1)
  #define SIMD_NAME "SSE4.1"
#elif defined(HAS_SSSE3)
  #define SIMD_NAME "SSSE3"
#elif defined(HAS_SSE3)
  #define SIMD_NAME "SSE3"
#elif defined(HAS_SSE2)
  #define SIMD_NAME "SSE2"
#elif defined(HAS_SSE)
  #define SIMD_NAME "SSE"
#elif defined(HAS_NEON)
  #define SIMD_NAME "NEON"
#elif defined(HAS_MVE)
  #define SIMD_NAME "MVE"
#else
  #define SIMD_NAME "Scalar"
#endif

#endif // VECOPS_PLATFORM_FEATURES_H
