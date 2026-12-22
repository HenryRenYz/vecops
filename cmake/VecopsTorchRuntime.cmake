# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT

# Use the chosen interpreter's libtorch, including CPU libraries from a
# CUDA-enabled distribution, without requiring the CUDA toolkit at build time.
# Native Torch builds may emit diagnostics on stdout before or after import.
# Keep the JSON payload on a separate channel.
set(_config_file "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/vecops-torch.json")
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c [=[
import json
import runpy
import sys
import sysconfig
from pathlib import Path
import torch
from torch.utils.cpp_extension import include_paths, library_paths
parallel = torch.__config__.parallel_info()
openmp = ''
openmp_library = ''
if 'ATen parallel backend: OpenMP' in parallel:
    helpers = runpy.run_path(sys.argv[1])
    runtime = helpers['torch_openmp_library'](tuple(map(Path, library_paths('cpu'))))
    openmp_library = str(runtime)
    openmp = helpers['_openmp_runtime_kind'](runtime.name)
Path(sys.argv[2]).write_text(json.dumps({
    'torch': str(torch.__version__),
    'git': torch.version.git_version,
    'cxx11_abi': int(torch.compiled_with_cxx11_abi()),
    'python_soabi': sysconfig.get_config_var('SOABI'),
    'openmp': openmp,
    'openmp_library': openmp_library,
    'include': include_paths('cpu'),
    'lib': library_paths('cpu'),
}), encoding="utf-8")
]=] "${VECOPS_SOURCE_DIR}/python/vecops/_torch_openmp.py"
    "${_config_file}"
    COMMAND_ERROR_IS_FATAL ANY
)
file(READ "${_config_file}" _vecops_torch_config)
foreach(_key IN ITEMS include lib)
    string(JSON _count LENGTH "${_vecops_torch_config}" ${_key})
    math(EXPR _last "${_count} - 1")
    foreach(_index RANGE ${_last})
        string(JSON _path GET "${_vecops_torch_config}" ${_key} ${_index})
        list(APPEND _vecops_torch_${_key} "${_path}")
    endforeach()
endforeach()
foreach(_name IN ITEMS torch torch_cpu c10 torch_python)
    find_library(_library_${_name} NAMES ${_name}
        PATHS ${_vecops_torch_lib} NO_DEFAULT_PATH NO_CACHE REQUIRED)
endforeach()
string(JSON _torch_abi GET "${_vecops_torch_config}" cxx11_abi)

# The communication adapter and SDK core share C++ types across their link
# boundary. An ABI mismatch must be resolved for the whole SDK at configure time.
include(CheckCXXSourceCompiles)
unset(VECOPS_TORCH_MATCHES_CXX_ABI CACHE)
check_cxx_source_compiles("
    #include <string>
    #ifdef _GLIBCXX_USE_CXX11_ABI
    static_assert(_GLIBCXX_USE_CXX11_ABI == ${_torch_abi});
    #endif
    int main() {}
" VECOPS_TORCH_MATCHES_CXX_ABI)
if(NOT VECOPS_TORCH_MATCHES_CXX_ABI)
    message(FATAL_ERROR "The VecOps toolchain C++ ABI does not match the selected Torch build")
endif()

set(_torch_runtime_dest vecops/_sdk/torch)
function(_vecops_torch_module target output)
    add_library(${target} MODULE ${ARGN})
    target_compile_features(${target} PRIVATE cxx_std_20)
    target_include_directories(${target} SYSTEM PRIVATE ${_vecops_torch_include})
    target_link_libraries(${target} PRIVATE "${_library_torch}" "${_library_torch_cpu}" "${_library_c10}")
    set_target_properties(${target} PROPERTIES PREFIX "" OUTPUT_NAME "${output}"
        INSTALL_RPATH "$ORIGIN/../../../torch/lib;$ORIGIN/../lib")
    install(TARGETS ${target} LIBRARY DESTINATION "${_torch_runtime_dest}" COMPONENT python)
endfunction()

set(_replay_source "${VECOPS_SOURCE_DIR}/python/vecops/graph/_replay.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_replay_source}")
file(SHA256 "${_replay_source}" _replay_digest)
string(SUBSTRING "${_replay_digest}" 0 24 _replay_key)
set(_namespace "vecops_graph_replay_installed_${_replay_key}")
set(_bridge_source "${VECOPS_SOURCE_DIR}/python/vecops/_torch_bridge.cpp")
file(STRINGS "${_bridge_source}" _bridge_symbol REGEX "vecops_torch_bridge_register_v[0-9]+\\(")
string(REGEX MATCH "vecops_torch_bridge_register_v([0-9]+)" _matched "${_bridge_symbol}")
if(NOT _matched)
    message(FATAL_ERROR "Could not identify the Torch operator bridge registration ABI")
endif()
set(_bridge_abi "${CMAKE_MATCH_1}")
_vecops_torch_module(vecops_torch_rt libvecops_torch_rt "${_replay_source}" "${_bridge_source}")
target_include_directories(vecops_torch_rt PRIVATE "${VECOPS_SOURCE_DIR}/include")
target_link_libraries(vecops_torch_rt PRIVATE Python::Module "${_library_torch_python}")
target_compile_definitions(vecops_torch_rt PRIVATE VECOPS_GRAPH_REPLAY_NAMESPACE=${_namespace})
set_property(SOURCE "${_replay_source}" APPEND PROPERTY COMPILE_OPTIONS
    "$<$<AND:$<CONFIG:Release>,$<CXX_COMPILER_ID:GNU,Clang,AppleClang>>:-O2>")

string(JSON _torch_openmp GET "${_vecops_torch_config}" openmp)
set(_direct_gomp false)
if(_torch_openmp STREQUAL "gomp")
    # Use the already loaded Torch runtime through the adapter function table.
    set(_direct_gomp true)
elseif(_torch_openmp)
    string(JSON _torch_openmp_library GET "${_vecops_torch_config}" openmp_library)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        message(FATAL_ERROR "The Torch runtime requires a compiler compatible with libomp")
    endif()
    set_property(SOURCE "${_bridge_source}" APPEND PROPERTY COMPILE_OPTIONS "-fopenmp=libomp")
    target_link_libraries(vecops_torch_rt PRIVATE "${_torch_openmp_library}")
endif()

set(_allocator_built false)
if(TARGET vecops::memory)
    set(_allocator_built true)
    target_sources(vecops_torch_rt PRIVATE "${VECOPS_SOURCE_DIR}/python/vecops/memory/TorchAllocator.cpp")
    # The allocator and _C must share the SDK's pybind11 type registry.
    target_include_directories(vecops_torch_rt SYSTEM BEFORE PRIVATE "${pybind11_INCLUDE_DIR}")
    target_link_libraries(vecops_torch_rt PRIVATE vecops::memory pybind11::module)
endif()

set(_mpi_wrapper "")
set(_communication_built false)
if(TARGET vecops_comm)
    set(_communication_built true)
    _vecops_torch_module(vecops_torch_comm libvecops_torch_comm ${VECOPS_COMM_torch})
    target_link_libraries(vecops_torch_comm PRIVATE vecops_comm Python::Module "${_library_torch_python}")
    target_compile_definitions(vecops_torch_comm PRIVATE TORCH_EXTENSION_NAME=_vecops_comm)
    if(TARGET vecops_comm_mpi)
        target_sources(vecops_torch_comm PRIVATE ${VECOPS_COMM_mpi_torch})
        target_compile_definitions(vecops_torch_comm PRIVATE VECOPS_COMM_HAS_MPI=1)
        target_link_libraries(vecops_torch_comm PRIVATE vecops_comm_mpi MPI::MPI_CXX)
        set(_mpi_wrapper "${MPI_CXX_COMPILER}")
    endif()
endif()

string(JSON _vecops_torch_config REMOVE "${_vecops_torch_config}" include)
string(JSON _vecops_torch_config REMOVE "${_vecops_torch_config}" lib)
string(JSON _vecops_torch_config REMOVE "${_vecops_torch_config}" openmp_library)
string(JSON _vecops_torch_config SET "${_vecops_torch_config}" executor_namespace "\"${_namespace}\"")
string(JSON _vecops_torch_config SET "${_vecops_torch_config}" mpi_wrapper "\"${_mpi_wrapper}\"")
string(JSON _vecops_torch_config SET "${_vecops_torch_config}" communication ${_communication_built})
string(JSON _vecops_torch_config SET "${_vecops_torch_config}" allocator ${_allocator_built})
string(JSON _vecops_torch_config SET "${_vecops_torch_config}" direct_gomp ${_direct_gomp})
string(JSON _vecops_torch_config SET "${_vecops_torch_config}" bridge_abi ${_bridge_abi})
string(JSON _vecops_torch_config SET "${_vecops_torch_config}" tensor_metadata_abi 1)
string(JSON _vecops_torch_config SET "${_vecops_torch_config}" replay_abi 3)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/vecops-torch-runtime.json" "${_vecops_torch_config}\n")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/vecops-torch-runtime.json" DESTINATION "${_torch_runtime_dest}"
    RENAME runtime.json COMPONENT python)
