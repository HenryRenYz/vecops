# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT

execute_process(
    COMMAND ${launcher} "${compiler}" ${compiler_flags} -std=c++20 -O3 "-march=${march}" ${extra}
        "-I${root}/include" "-I${root}/include/vecops"
        -S "${root}/tests/vec/codegen/aes/AESInstructionProbe.cpp" -o "${output}"
    RESULT_VARIABLE status ERROR_VARIABLE diagnostics)
if(NOT status EQUAL 0)
    message(FATAL_ERROR "AES probe compilation failed: ${diagnostics}")
endif()
file(READ "${output}" assembly)

function(expect_instruction function opcode)
    # A probe is an externally visible C function. The compiler ends each
    # function with its .size directive before emitting another probe.
    string(FIND "
${assembly}" "
${function}:" begin)
    if(begin EQUAL -1)
        message(FATAL_ERROR "AES probe lacks ${function} in ${output}")
    endif()
    string(SUBSTRING "
${assembly}" ${begin} -1 body)
    string(FIND "${body}" ".size" end)
    if(end EQUAL -1)
        message(FATAL_ERROR "AES probe lacks function size in ${output}")
    endif()
    string(SUBSTRING "${body}" 0 ${end} body)
    if(NOT body MATCHES "
[ 	]+${opcode}[ 	][^
]*${ARGV2}")
        message(FATAL_ERROR "${function} did not emit ${opcode} ${ARGV2} in ${output}")
    endif()
endfunction()

if(profile MATCHES "^AVX2?AES$")
    expect_instruction(aes_round_narrow "v?aesenc")
    expect_instruction(aes_round_wide "v?aesenc")
    expect_instruction(aes_inverse_columns "v?aesimc")
    expect_instruction(aes_expand "v?aeskeygenassist")
elseif(profile STREQUAL "AVX2VAES")
    expect_instruction(aes_round_narrow vaesenc "%ymm")
    expect_instruction(aes_round_wide vaesenc "%ymm")
elseif(profile STREQUAL "AVX512VAES")
    expect_instruction(aes_round_narrow vaesenc "%xmm")
    expect_instruction(aes_round_wide vaesenc "%zmm")
elseif(profile STREQUAL "SVEAES")
    expect_instruction(aes_round_narrow aese)
    expect_instruction(aes_round_narrow aesmc)
elseif(profile MATCHES "^(SVE2AES|Native)$")
    expect_instruction(aes_round_wide aese)
    expect_instruction(aes_round_wide aesmc)
    expect_instruction(aes_inverse_columns aesimc)
elseif(profile STREQUAL "SVEAES2")
    expect_instruction(aes_shared_enc2 aesemc)
    expect_instruction(aes_shared_dec2 aesdimc)
    expect_instruction(aes_shared_enc4 aese "[{]")
    expect_instruction(aes_shared_dec4 aesd "[{]")
endif()
