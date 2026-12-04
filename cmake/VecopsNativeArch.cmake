# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
include_guard(GLOBAL)
include(CheckCXXCompilerFlag)

# Some compilers (including BiSheng releases) do not enable all advertised
# native extensions with the bare -march=native spelling.
set(VECOPS_MAP_ARM_Native "native")
set(VECOPS_NATIVE_HAS_SME OFF)
set(VECOPS_NATIVE_HAS_SME_FA64 OFF)
set(VECOPS_NATIVE_HAS_SME_F64F64 OFF)
set(VECOPS_NATIVE_HAS_I8MM OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$" AND EXISTS "/proc/cpuinfo")
    file(READ "/proc/cpuinfo" _VECOPS_CPUINFO)
    string(REGEX MATCH "Features[ \t]*:.*" _VECOPS_FEAT_LINE
        "${_VECOPS_CPUINFO}")
    # GCC does not permit feature modifiers after the special "native"
    # architecture name.  The 920 SME toolchain also resolves its custom CPU
    # to a generic core, so spell the architectural baseline explicitly before
    # appending the features reported by Linux.  SME and SVE2.1 imply an
    # Armv9-A baseline; the remaining advertised extensions are valid on the
    # Armv8-A baseline.
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        if(_VECOPS_FEAT_LINE MATCHES " (sme|sve2p1) ")
            set(VECOPS_MAP_ARM_Native "armv9-a")
        else()
            set(VECOPS_MAP_ARM_Native "armv8-a")
        endif()
    endif()
    # Matrix-vector fallbacks use the ordinary-SVE dot/MMLA extensions when
    # the native CPU exposes them.  These are independent of SME_FA64:
    # i8mm enables SVE integer MMLA, while f32mm/f64mm enable FP FMMLA.
    foreach(_VECOPS_FEAT IN ITEMS sve2p1 bf16 i8mm sme)
        string(FIND "${_VECOPS_FEAT_LINE}" " ${_VECOPS_FEAT} " _VECOPS_POS)
        if(NOT _VECOPS_POS EQUAL -1)
            string(APPEND VECOPS_MAP_ARM_Native "+${_VECOPS_FEAT}")
            if(_VECOPS_FEAT STREQUAL "sme")
                set(VECOPS_NATIVE_HAS_SME ON)
            elseif(_VECOPS_FEAT STREQUAL "i8mm")
                set(VECOPS_NATIVE_HAS_I8MM ON)
            endif()
        endif()
    endforeach()
    # Linux names the SVE floating matrix HWCAPs svef32mm/svef64mm,
    # whereas compiler feature modifiers omit the "sve" prefix.
    foreach(_VECOPS_MM_FEAT IN ITEMS f32mm f64mm)
        if(_VECOPS_FEAT_LINE MATCHES " (sve)?${_VECOPS_MM_FEAT} ")
            string(APPEND VECOPS_MAP_ARM_Native "+${_VECOPS_MM_FEAT}")
        endif()
    endforeach()
    # Linux reports FEAT_SME_FA64 as "smefa64", while compiler -march
    # strings use "sme-fa64". Native SME code needs the explicit compiler
    # feature because some compilers do not infer it from -march=native.
    string(FIND "${_VECOPS_FEAT_LINE}" " smefa64 " _VECOPS_SME_FA64_POS)
    if(NOT _VECOPS_SME_FA64_POS EQUAL -1)
        set(VECOPS_NATIVE_HAS_SME_FA64 ON)
        # GCC 15 recognizes the hardware and accepts SME asm, but does not
        # accept "sme-fa64" as an -march feature modifier. Clang needs the
        # explicit spelling because -march=native can omit it.
        if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            string(APPEND VECOPS_MAP_ARM_Native "+sme-fa64")
        endif()
    endif()
    string(FIND "${_VECOPS_FEAT_LINE}" " smef64f64 " _VECOPS_SME_F64_POS)
    if(NOT _VECOPS_SME_F64_POS EQUAL -1)
        set(VECOPS_NATIVE_HAS_SME_F64F64 ON)
        string(APPEND VECOPS_MAP_ARM_Native "+sme-f64f64")
    endif()

    # Linux advertises scalable AES separately from baseline SVE2.
    # BiSheng can omit it from -march=native even when the processor has it.
    if(NOT CMAKE_CROSSCOMPILING AND
       _VECOPS_FEAT_LINE MATCHES " (sveaes|sveaes2)( |\n|$)")
        check_cxx_compiler_flag("-march=${VECOPS_MAP_ARM_Native}+sve2-aes"
            VECOPS_COMPILER_ACCEPTS_ARM_NATIVE_SVE2_AES)
        if(VECOPS_COMPILER_ACCEPTS_ARM_NATIVE_SVE2_AES)
            string(APPEND VECOPS_MAP_ARM_Native "+sve2-aes")
        endif()
    endif()
    if(NOT CMAKE_CROSSCOMPILING AND _VECOPS_FEAT_LINE MATCHES " sveaes2( |\n|$)")
        check_cxx_compiler_flag("-march=${VECOPS_MAP_ARM_Native}+sve-aes2"
            VECOPS_COMPILER_ACCEPTS_ARM_NATIVE_SVE_AES2)
        if(VECOPS_COMPILER_ACCEPTS_ARM_NATIVE_SVE_AES2)
            string(APPEND VECOPS_MAP_ARM_Native "+sve-aes2")
        endif()
    endif()

    check_cxx_compiler_flag(
        "-march=${VECOPS_MAP_ARM_Native}"
        VECOPS_COMPILER_ACCEPTS_ARM_NATIVE_FEATURES)
    if(NOT VECOPS_COMPILER_ACCEPTS_ARM_NATIVE_FEATURES)
        message(STATUS
            "Compiler rejects -march=${VECOPS_MAP_ARM_Native}; "
            "falling back to -march=native")
        set(VECOPS_MAP_ARM_Native "native")
    endif()
    # This file is normally evaluated in the Vecops subdirectory, while a
    # generated kernel target is added by its parent project. Preserve the
    # detected mapping and feature facts in the CMake cache so
    # VecopsTargetArch.cmake sees the same Native contract across that
    # directory-scope boundary. Without this, BiSheng clang falls back to bare
    # -march=native and omits SME even when Linux advertises it.
    set(VECOPS_MAP_ARM_Native "${VECOPS_MAP_ARM_Native}" CACHE INTERNAL
        "Detected native ARM architecture spelling" FORCE)
    set(VECOPS_NATIVE_HAS_SME "${VECOPS_NATIVE_HAS_SME}" CACHE INTERNAL
        "Native ARM target has SME" FORCE)
    set(VECOPS_NATIVE_HAS_SME_FA64 "${VECOPS_NATIVE_HAS_SME_FA64}"
        CACHE INTERNAL "Native ARM target has SME FA64" FORCE)
    set(VECOPS_NATIVE_HAS_SME_F64F64 "${VECOPS_NATIVE_HAS_SME_F64F64}"
        CACHE INTERNAL "Native ARM target has SME F64F64" FORCE)
    set(VECOPS_NATIVE_HAS_I8MM "${VECOPS_NATIVE_HAS_I8MM}" CACHE INTERNAL
        "Native ARM target has I8MM" FORCE)
    unset(_VECOPS_CPUINFO)
    unset(_VECOPS_FEAT_LINE)
endif()
