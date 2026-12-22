# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.22)
project(Vecops VERSION 0.2.0 LANGUAGES C CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set_property(GLOBAL PROPERTY USE_FOLDERS ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_VERBOSE_MAKEFILE ON)

# Keep an explicit project root.  CMAKE_SOURCE_DIR belongs to the outermost
# project and is therefore wrong when Vecops is consumed with add_subdirectory.
set(VECOPS_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
set(_vecops_comm_manifest "${VECOPS_SOURCE_DIR}/src/comm/Sources.json")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_vecops_comm_manifest}")
file(READ "${_vecops_comm_manifest}" _vecops_comm_sources)
foreach(_kind IN ITEMS core private_headers torch copy mpi_core mpi_torch)
    string(JSON _count LENGTH "${_vecops_comm_sources}" ${_kind})
    math(EXPR _last "${_count} - 1")
    foreach(_index RANGE ${_last})
        string(JSON _source GET "${_vecops_comm_sources}" ${_kind} ${_index})
        list(APPEND VECOPS_COMM_${_kind} "${VECOPS_SOURCE_DIR}/${_source}")
        list(APPEND _vecops_comm_sdk_sources ${_source})
    endforeach()
endforeach()
set(_VECOPS_SME_MATMUL_LEAF_SOURCES
    "${VECOPS_SOURCE_DIR}/src/arch/sme/FusedSkinnyF64.cpp"
    "${VECOPS_SOURCE_DIR}/src/arch/sme/RuntimeQuantInt8.cpp"
    "${VECOPS_SOURCE_DIR}/src/arch/sme/MixedSignSkinnyInt8.cpp")

# Address sanitizer

# ---------------------------------- Options -----------------------------------
set(VECOPS_GITHUB_ENDPOINT "https://github.com" CACHE STRING "Set endpoint address for GitHub repositories")
option(VECOPS_ENABLE_OPENMP
       "Use OpenMP for vecops CPU parallel execution" ON)
option(VECOPS_BUILD_COMPILER "Build the C++ kernel compiler" ON)
option(VECOPS_BUILD_PYTHON "Build the optional Python extension" OFF)
option(VECOPS_BUILD_TORCH_RUNTIME "Install native runtime extensions for the selected Python's Torch" OFF)
if(VECOPS_BUILD_TORCH_RUNTIME AND NOT VECOPS_BUILD_PYTHON)
    message(FATAL_ERROR "VECOPS_BUILD_TORCH_RUNTIME requires VECOPS_BUILD_PYTHON")
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(_VECOPS_COMM_DEFAULT ON)
else()
    set(_VECOPS_COMM_DEFAULT OFF)
endif()
option(VECOPS_BUILD_COMMUNICATION "Build Linux coherent shared-memory collectives" ${_VECOPS_COMM_DEFAULT})
option(VECOPS_BUILD_MPI "Build the MPI network progress engine when available" ON)
if(VECOPS_BUILD_COMMUNICATION AND NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "vecops::comm currently requires Linux")
endif()
set(_VECOPS_NUMA_LOADER_DEFAULT OFF)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND (VECOPS_BUILD_PYTHON OR VECOPS_BUILD_NUMA_LOADER))
    include(CheckCSourceCompiles)
    check_c_source_compiles("#define _GNU_SOURCE\n#include <features.h>\n#include <link.h>\n#ifndef __GLIBC__\n#error glibc required\n#endif\nint main(void) { return LAV_CURRENT + LA_SER_ORIG; }" VECOPS_HAVE_GLIBC_AUDIT)
    if(VECOPS_BUILD_PYTHON AND VECOPS_HAVE_GLIBC_AUDIT)
        set(_VECOPS_NUMA_LOADER_DEFAULT ON)
    endif()
endif()
option(VECOPS_BUILD_NUMA_LOADER "Build the Linux/glibc LD_AUDIT NUMA loader" ${_VECOPS_NUMA_LOADER_DEFAULT})
option(VECOPS_BUILD_TESTING "Build Vecops tests" OFF)
option(VECOPS_BUILD_BENCHMARKS "Build Vecops benchmarks" OFF)
# Test-only instrumentation. These are OFF by default and never touch the
# production library or the default build flags; they are applied by
# tests/cmake/VecopsTestTargets.cmake to the test executables only.
option(VECOPS_TEST_COVERAGE
    "Instrument test targets with GCC/Clang --coverage" OFF)
option(VECOPS_TEST_UBSAN
    "Instrument test targets with -fsanitize=undefined" OFF)
set(VECOPS_BUILD_MEMORY "AUTO" CACHE STRING
    "Build heterogeneous-memory support: AUTO, ON, or OFF")
set_property(CACHE VECOPS_BUILD_MEMORY PROPERTY STRINGS AUTO ON OFF)
set(_VECOPS_MEMORY_TOOLS_DEFAULT OFF)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/memory/CMakeLists.txt")
    set(_VECOPS_MEMORY_TOOLS_DEFAULT ON)
endif()
option(VECOPS_BUILD_MEMORY_TOOLS "Build memory inspection and measurement tools" ${_VECOPS_MEMORY_TOOLS_DEFAULT})
if(NOT VECOPS_BUILD_MEMORY MATCHES "^(AUTO|ON|OFF)$")
    message(FATAL_ERROR "VECOPS_BUILD_MEMORY must be AUTO, ON, or OFF")
endif()
set(VECOPS_FIXED_SVE_BITS "" CACHE STRING
    "SVE vector width in bits for fixed-SVE targets; empty detects the host maximum")
set(VECOPS_FIXED_STREAMING_SVE_BITS "" CACHE STRING
    "SME streaming vector width in bits; empty detects the native host maximum")

if(VECOPS_BUILD_COMPILER AND NOT UNIX)
    message(FATAL_ERROR
        "The initial vecops C++ compiler implementation requires a POSIX host; "
        "configure with VECOPS_BUILD_COMPILER=OFF on other platforms")
endif()

if(VECOPS_BUILD_NUMA_LOADER)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT VECOPS_HAVE_GLIBC_AUDIT)
        message(FATAL_ERROR "VECOPS_BUILD_NUMA_LOADER requires the Linux/glibc audit interface")
    endif()
    add_subdirectory(tools/numa-loader)
endif()

include(cmake/VecopsMultiarchTargets.cmake)
include(cmake/VecopsKernelOptimizations.cmake)

# -------------------------------- Dependencies --------------------------------
include(FetchContent)

if(VECOPS_ENABLE_OPENMP)
    find_package(OpenMP REQUIRED COMPONENTS CXX)
endif()
if(VECOPS_BUILD_MPI AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_package(MPI QUIET COMPONENTS CXX)
endif()

# ------------------------------- Source Config --------------------------------
add_subdirectory(src)

if(TARGET vecops::memory AND VECOPS_BUILD_MEMORY_TOOLS)
    add_executable(vecops-memory-info tools/memory/MemoryInfo.cpp)
    target_compile_features(vecops-memory-info PRIVATE cxx_std_20)
    target_link_libraries(vecops-memory-info PRIVATE vecops::memory)
    install(TARGETS vecops-memory-info
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
endif()

if(VECOPS_BUILD_MEMORY_TOOLS AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_subdirectory(tools/memory)
endif()

if(VECOPS_BUILD_PYTHON)
    set(PYBIND11_FINDPYTHON ON)
    find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
    find_package(pybind11 CONFIG REQUIRED)
    add_subdirectory(python/bindings)
    if(VECOPS_BUILD_TORCH_RUNTIME)
        include(cmake/VecopsTorchRuntime.cmake)
    endif()

    configure_file(
        cmake/VecopsPythonSdkTargets.cmake.in
        "${CMAKE_CURRENT_BINARY_DIR}/VecopsPythonSdkTargets.cmake"
        @ONLY
    )

    # Editable installs may consume this same SDK while both sides of the
    # installation receipt still match. Never bless a mid-build edit.
    set(_sdk_receipt "${CMAKE_CURRENT_SOURCE_DIR}/python/vecops/_sdk_receipt.py")
    set(_sdk_inputs "${CMAKE_CURRENT_BINARY_DIR}/editable-inputs.json")
    execute_process(COMMAND "${Python_EXECUTABLE}" -B "${_sdk_receipt}"
        "${CMAKE_CURRENT_SOURCE_DIR}" "${_sdk_inputs}" COMMAND_ERROR_IS_FATAL ANY)
    # Ninja alone cannot see edits which preserve timestamps. Make the
    # configured input digest a build dependency even on incremental installs.
    file(SHA256 "${_sdk_inputs}" _sdk_hash)
    foreach(_dir src python/bindings)
        get_property(_native_targets DIRECTORY "${_dir}" PROPERTY BUILDSYSTEM_TARGETS)
        foreach(_native IN LISTS _native_targets)
            get_target_property(_type "${_native}" TYPE)
            if(_type MATCHES "^(STATIC|SHARED|MODULE|OBJECT)_LIBRARY$")
                target_compile_definitions("${_native}" PRIVATE VECOPS_SDK_INPUTS_${_sdk_hash}=1)
            endif()
        endforeach()
    endforeach()
    install(
        DIRECTORY include/vecops
        DESTINATION vecops/_sdk/include
        COMPONENT python
    )
    install(
        FILES "$<TARGET_FILE:vecops>"
        DESTINATION vecops/_sdk/lib
        COMPONENT python
    )
    install(
        FILES "${CMAKE_CURRENT_BINARY_DIR}/VecopsPythonSdkTargets.cmake"
        RENAME VecopsTargets.cmake
        DESTINATION vecops/_sdk/lib/cmake/Vecops
        COMPONENT python
    )
    install(
        FILES
            cmake/VecopsKernelTargets.cmake
            cmake/VecopsScalableSinkProbe.cmake
            cmake/VecopsScalableSinkProbe.cpp
            cmake/VecopsTargetArch.cmake
            cmake/VecopsSMEMatmulLeaves.cmake
            cmake/VecopsSMELeafCache.py
            "${CMAKE_CURRENT_BINARY_DIR}/VecopsConfig.cmake"
            "${CMAKE_CURRENT_BINARY_DIR}/VecopsConfigVersion.cmake"
        DESTINATION vecops/_sdk/lib/cmake/Vecops
        COMPONENT python
    )
    install(FILES ${_VECOPS_SME_MATMUL_LEAF_SOURCES}
        DESTINATION vecops/_sdk/lib/cmake/Vecops/sme
        COMPONENT python)
    install(FILES LICENSE THIRD_PARTY_NOTICES.md
        DESTINATION vecops/_sdk/share/licenses/vecops
        COMPONENT python)
    foreach(_source IN LISTS _vecops_comm_sdk_sources)
        get_filename_component(_directory "${_source}" DIRECTORY)
        install(FILES "${_source}" DESTINATION "vecops/_sdk/comm-native/${_directory}" COMPONENT python)
    endforeach()
    install(FILES "${_vecops_comm_manifest}" DESTINATION vecops/_sdk/comm-native/src/comm COMPONENT python)
    install(DIRECTORY configs/communication/
        DESTINATION vecops/_sdk/share/vecops/communication COMPONENT python)
    install(DIRECTORY configs/memory/
        DESTINATION vecops/_sdk/share/vecops/memory COMPONENT python)
    if(TARGET vecops_comm)
        install(FILES "$<TARGET_FILE:vecops_comm>"
            DESTINATION vecops/_sdk/lib COMPONENT python)
    endif()
    if(TARGET vecops_memory)
        install(FILES "$<TARGET_FILE:vecops_memory>"
            DESTINATION vecops/_sdk/lib COMPONENT python)
    endif()
    install(DIRECTORY LICENSES/
        DESTINATION vecops/_sdk/share/licenses/vecops/LICENSES
        COMPONENT python)
    install(CODE "
        execute_process(COMMAND \"${Python_EXECUTABLE}\" -B \"${_sdk_receipt}\"
            \"${CMAKE_CURRENT_SOURCE_DIR}\" \"${_sdk_inputs}\"
            \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/vecops/$<TARGET_FILE_NAME:_C>\"
            COMMAND_ERROR_IS_FATAL ANY)
    " COMPONENT python)
endif()

# -------------------------------- Test Config ---------------------------------
if(VECOPS_BUILD_TESTING)
    enable_testing()
    # Vecops owns installation of its SDK only.  Do not let an opt-in test
    # dependency add GoogleTest/GoogleMock artifacts to `cmake --install`.
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
            googletest
            GIT_REPOSITORY "${VECOPS_GITHUB_ENDPOINT}/google/googletest.git"
            GIT_TAG        v1.17.0
    )
    FetchContent_MakeAvailable(googletest)
    include(GoogleTest)
    add_subdirectory(tests)
endif()

if(VECOPS_BUILD_BENCHMARKS)
    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
            googlebenchmark
            GIT_REPOSITORY "${VECOPS_GITHUB_ENDPOINT}/google/benchmark.git"
            GIT_TAG        v1.8.3
    )
    FetchContent_MakeAvailable(googlebenchmark)
    add_subdirectory(benchmarks)
endif()

# ------------------------------- Installation --------------------------------
install(DIRECTORY configs/communication/
    DESTINATION "${CMAKE_INSTALL_DATADIR}/vecops/communication")
install(DIRECTORY configs/memory/
    DESTINATION "${CMAKE_INSTALL_DATADIR}/vecops/memory")
install(FILES LICENSE THIRD_PARTY_NOTICES.md
    DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/vecops")
install(DIRECTORY LICENSES/
    DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/vecops/LICENSES")
install(
    DIRECTORY include/vecops
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)

set(_VECOPS_INSTALL_TARGETS vecops vecops_optimize_for_kernels)
if(TARGET vecops_threadpool_openmp)
    list(APPEND _VECOPS_INSTALL_TARGETS vecops_threadpool_openmp)
endif()
if(TARGET vecops_memory)
    list(APPEND _VECOPS_INSTALL_TARGETS vecops_memory)
endif()
if(TARGET vecops_comm)
    list(APPEND _VECOPS_INSTALL_TARGETS vecops_comm)
endif()
install(
    TARGETS ${_VECOPS_INSTALL_TARGETS}
    EXPORT VecopsTargets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    INCLUDES DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)
if(TARGET vecops_compiler)
    install(
        TARGETS vecops_compiler
        EXPORT VecopsTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
        INCLUDES DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    )
endif()

install(
    EXPORT VecopsTargets
    FILE VecopsTargets.cmake
    NAMESPACE vecops::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/Vecops"
)
install(
    FILES
        cmake/VecopsKernelTargets.cmake
        cmake/VecopsTargetArch.cmake
        cmake/VecopsScalableSinkProbe.cmake
        cmake/VecopsScalableSinkProbe.cpp
        cmake/VecopsSMEMatmulLeaves.cmake
        cmake/VecopsSMELeafCache.py
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/Vecops"
)
install(FILES ${_VECOPS_SME_MATMUL_LEAF_SOURCES}
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/Vecops/sme")

configure_package_config_file(
    cmake/VecopsConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/VecopsConfig.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/Vecops"
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/VecopsConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMajorVersion
)
install(
    FILES
        "${CMAKE_CURRENT_BINARY_DIR}/VecopsConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/VecopsConfigVersion.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/Vecops"
)

# Let a generated JIT project consume an uninstalled build tree with the same
# find_package(Vecops CONFIG) contract as an installed SDK.
export(
    EXPORT VecopsTargets
    FILE "${CMAKE_CURRENT_BINARY_DIR}/VecopsTargets.cmake"
    NAMESPACE vecops::
)
configure_file(
    cmake/VecopsKernelTargets.cmake
    "${CMAKE_CURRENT_BINARY_DIR}/VecopsKernelTargets.cmake"
    COPYONLY
)
configure_file(
    cmake/VecopsTargetArch.cmake
    "${CMAKE_CURRENT_BINARY_DIR}/VecopsTargetArch.cmake"
    COPYONLY
)
configure_file(cmake/VecopsScalableSinkProbe.cmake "${CMAKE_CURRENT_BINARY_DIR}/VecopsScalableSinkProbe.cmake" COPYONLY)
configure_file(cmake/VecopsScalableSinkProbe.cpp "${CMAKE_CURRENT_BINARY_DIR}/VecopsScalableSinkProbe.cpp" COPYONLY)
configure_file(
    cmake/VecopsSMEMatmulLeaves.cmake
    "${CMAKE_CURRENT_BINARY_DIR}/VecopsSMEMatmulLeaves.cmake"
    COPYONLY
)
configure_file(cmake/VecopsSMELeafCache.py "${CMAKE_CURRENT_BINARY_DIR}/VecopsSMELeafCache.py" COPYONLY)
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/sme")
foreach(_VECOPS_SME_SOURCE IN LISTS _VECOPS_SME_MATMUL_LEAF_SOURCES)
    get_filename_component(_VECOPS_SME_FILENAME "${_VECOPS_SME_SOURCE}" NAME)
    configure_file("${_VECOPS_SME_SOURCE}"
        "${CMAKE_CURRENT_BINARY_DIR}/sme/${_VECOPS_SME_FILENAME}" COPYONLY)
endforeach()
