# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT

function(vecops_probe_scalable_sinking DIRECTORY MARCH CLANG_DRIVER)
    file(MAKE_DIRECTORY "${DIRECTORY}")
    set(_COMMAND ${ARGN})
    if(CLANG_DRIVER)
        # Retain the failure diagnostic without keeping Clang's generated
        # crash reproducers for this deliberate compile-only test.
        list(APPEND _COMMAND -fno-crash-diagnostics)
    endif()
    list(APPEND _COMMAND -O3 "-march=${MARCH}" -msve-vector-bits=scalable
        -c "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/VecopsScalableSinkProbe.cpp"
        -o "${DIRECTORY}/probe.o")
    execute_process(COMMAND ${_COMMAND} RESULT_VARIABLE _BASE_RESULT
        OUTPUT_VARIABLE _BASE_STDOUT ERROR_VARIABLE _BASE_STDERR TIMEOUT 45)
    set(_OPTION "")
    set(_FIXED_RESULT null)
    set(_BASE_EXIT "${_BASE_RESULT}")
    if(NOT "${_BASE_RESULT}" STREQUAL "0")
        if(NOT _BASE_STDERR MATCHES "Invalid size request on a scalable vector")
            message(FATAL_ERROR "ARM scalable-vector compatibility probe failed unexpectedly (${_BASE_RESULT}): ${_BASE_STDERR}")
        endif()
        set(_OPTION "-mllvm=-simplifycfg-sink-common=false")
        execute_process(COMMAND ${_COMMAND} "${_OPTION}"
            RESULT_VARIABLE _FIXED_RESULT OUTPUT_VARIABLE _FIXED_STDOUT
            ERROR_VARIABLE _FIXED_STDERR TIMEOUT 45)
        if(NOT "${_FIXED_RESULT}" STREQUAL "0")
            message(FATAL_ERROR "Scalable-vector compatibility probe still fails with common sinking disabled (${_FIXED_RESULT}): ${_FIXED_STDERR}")
        endif()
        if(NOT _BASE_EXIT MATCHES "^-?[0-9]+$")
            set(_BASE_EXIT 1)
        endif()
    endif()
    file(WRITE "${DIRECTORY}/base.stderr" "${_BASE_STDERR}")
    set(_FLAGS "[]")
    if(_OPTION)
        set(_FLAGS "[\"${_OPTION}\"]")
    endif()
    file(WRITE "${DIRECTORY}/result.json"
        "{\"base_exit\":${_BASE_EXIT},\"fixed_exit\":${_FIXED_RESULT},\"flags\":${_FLAGS}}\n")
    set(VECOPS_SCALABLE_SINK_OPTION "${_OPTION}" PARENT_SCOPE)
    set(VECOPS_SCALABLE_SINK_STATUS "${_BASE_RESULT}" PARENT_SCOPE)
endfunction()

if(CMAKE_SCRIPT_MODE_FILE STREQUAL CMAKE_CURRENT_LIST_FILE)
    # cmake -P this-file -- destination ISA clang-driver compiler [flags...]
    set(_DRIVER)
    math(EXPR _LAST "${CMAKE_ARGC} - 1")
    foreach(_ARG RANGE 7 ${_LAST})
        string(REPLACE ";" "\\;" _VALUE "${CMAKE_ARGV${_ARG}}")
        list(APPEND _DRIVER "${_VALUE}")
    endforeach()
    vecops_probe_scalable_sinking("${CMAKE_ARGV4}" "${CMAKE_ARGV5}" "${CMAKE_ARGV6}" ${_DRIVER})
endif()
