include_guard(GLOBAL)

include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/VecopsMultiarchTargets.cmake")

file(GLOB _GDB_SCRIPTS "${VECOPS_SOURCE_DIR}/scripts/*.py")

# Applies the opt-in test instrumentation selected by VECOPS_TEST_COVERAGE and
# VECOPS_TEST_UBSAN. Both default OFF and are applied only to test executables,
# so the default build flags and the production targets are unaffected.
function(vecops_test_apply_instrumentation target)
    if(VECOPS_TEST_COVERAGE)
        target_compile_options(${target} PRIVATE --coverage)
        target_link_options(${target} PRIVATE --coverage)
    endif()
    if(VECOPS_TEST_UBSAN)
        target_compile_options(${target} PRIVATE
            -fsanitize=undefined -fno-sanitize-recover=undefined)
        target_link_options(${target} PRIVATE
            -fsanitize=undefined -fno-sanitize-recover=undefined)
    endif()
endfunction()

function(vecops_add_test)
    set(options "")
    set(oneValueArgs NAME FOLDER OUT_TARGETS)
    set(multiValueArgs FILES ARCH DEFINITIONS LABELS LIBRARIES)
    cmake_parse_arguments(ARG "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})
    if(NOT ARG_NAME)
        message(FATAL_ERROR "vecops_add_test requires NAME")
    endif()
    if(NOT ARG_FILES)
        message(FATAL_ERROR "vecops_add_test(${ARG_NAME}) requires FILES")
    endif()

    if(ARG_ARCH)
        set(_ARCHES ${ARG_ARCH})
    else()
        set(_ARCHES NONE)
    endif()

    vecops_add_multiarch_executable(
        NAME ${ARG_NAME}
        FILES ${ARG_FILES}
        FOLDER ${ARG_FOLDER}
        ARCH ${_ARCHES}
        DEFINITIONS ${ARG_DEFINITIONS}
        LIBRARIES vecops gtest gtest_main ${ARG_LIBRARIES}
        INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}"
        OUT_TARGETS _TARGETS)

    foreach(_TARGET_NAME IN LISTS _TARGETS)

        vecops_test_apply_instrumentation(${_TARGET_NAME})

        if("vec" IN_LIST ARG_LABELS)
            # A CTest name must identify one ISA binary. GoogleTest's own
            # suite and case names remain independent of the build profile.
            string(REGEX REPLACE "^${ARG_NAME}-" "" _test_arch "${_TARGET_NAME}")
            vec_configure_test_launcher(${_TARGET_NAME} ${_test_arch})
            set(_test_labels ${ARG_LABELS} "vec_arch_${_test_arch}")
            set(_discovered "${_TARGET_NAME}_TESTS")
            gtest_discover_tests(${_TARGET_NAME}
                TEST_PREFIX "${_TARGET_NAME}::"
                TEST_LIST "${_discovered}"
                DISCOVERY_TIMEOUT 60)
            # CMake 3.22–3.28 can flatten a list passed to PROPERTIES.
            # Apply the full label value in CTest after discovery.
            set(_label_script "${CMAKE_CURRENT_BINARY_DIR}/${_TARGET_NAME}-labels.cmake")
            string(CONFIGURE [=[
foreach(_case IN LISTS @_discovered@)
    set_tests_properties("${_case}" PROPERTIES LABELS "@_test_labels@")
endforeach()
unset(_case)
]=] _label_content @ONLY)
            _vecops_write_if_different("${_label_script}" "${_label_content}")
            set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES "${_label_script}")
        elseif(ARG_LABELS)
            gtest_discover_tests(${_TARGET_NAME}
                PROPERTIES LABELS "${ARG_LABELS}"
                DISCOVERY_TIMEOUT 60)
        else()
            gtest_discover_tests(${_TARGET_NAME} DISCOVERY_TIMEOUT 60)
        endif()

        list(LENGTH _GDB_SCRIPTS _NUM_GDB_SCRIPTS)
        if(_NUM_GDB_SCRIPTS GREATER 0)
            set(_IMPORTS "")
            foreach(_MOD IN LISTS _GDB_SCRIPTS)
                get_filename_component(_MNAME "${_MOD}" NAME_WE)
                string(APPEND _IMPORTS
                    "try:\n    import ${_MNAME}\nexcept Exception:\n    pass\n")
            endforeach()
            set(_LOADER "${CMAKE_CURRENT_BINARY_DIR}/${_TARGET_NAME}-gdb.py")
            _vecops_write_if_different("${_LOADER}"
"import sys
sys.path.insert(0, '${VECOPS_SOURCE_DIR}/scripts')

${_IMPORTS}")
            add_custom_command(TARGET ${_TARGET_NAME} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${_LOADER}"
                    "$<TARGET_FILE_DIR:${_TARGET_NAME}>/${_TARGET_NAME}-gdb.py"
                COMMENT "Installing GDB pretty-printer for ${_TARGET_NAME}")
        endif()
    endforeach()
    if(ARG_OUT_TARGETS)
        set(${ARG_OUT_TARGETS} ${_TARGETS} PARENT_SCOPE)
    endif()
endfunction()
