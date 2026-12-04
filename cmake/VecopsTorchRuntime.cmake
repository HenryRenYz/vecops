# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT

# Use the chosen interpreter's libtorch, including CPU libraries from a
# CUDA-enabled distribution, without requiring the CUDA toolkit at build time.
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c [=[
import json
import sysconfig
import torch
from torch.utils.cpp_extension import include_paths, library_paths
print(json.dumps({
    'torch': str(torch.__version__),
    'git': torch.version.git_version,
    'cxx11_abi': int(torch.compiled_with_cxx11_abi()),
    'python_soabi': sysconfig.get_config_var('SOABI'),
    'include': include_paths('cpu'),
    'lib': library_paths('cpu'),
}))
]=]
    OUTPUT_VARIABLE _vecops_torch_config
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY
)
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
file(SHA256 "${_replay_source}" _replay_digest)
string(SUBSTRING "${_replay_digest}" 0 24 _replay_key)
set(_namespace "vecops_graph_replay_installed_${_replay_key}")
_vecops_torch_module(vecops_torch_replay executor "${_replay_source}")
target_include_directories(vecops_torch_replay PRIVATE "${VECOPS_SOURCE_DIR}/include")
target_compile_definitions(vecops_torch_replay PRIVATE VECOPS_GRAPH_REPLAY_NAMESPACE=${_namespace})
target_compile_options(vecops_torch_replay PRIVATE
    "$<$<AND:$<CONFIG:Release>,$<CXX_COMPILER_ID:GNU,Clang,AppleClang>>:-O2>")

if(TARGET vecops::memory)
    _vecops_torch_module(vecops_torch_allocator _allocator
        "${VECOPS_SOURCE_DIR}/python/vecops/memory/TorchAllocator.cpp")
    # MemoryArena crosses the _C/allocator binding boundary. Both modules must
    # see the SDK's pybind11 headers before the headers bundled with Torch.
    target_include_directories(vecops_torch_allocator SYSTEM BEFORE PRIVATE "${pybind11_INCLUDE_DIR}")
    target_link_libraries(vecops_torch_allocator PRIVATE vecops::memory pybind11::module)
endif()

set(_mpi_wrapper "")
set(_communication_built false)
if(TARGET vecops_comm)
    set(_communication_built true)
    _vecops_torch_module(vecops_torch_comm _vecops_comm ${VECOPS_COMM_torch})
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
string(JSON _vecops_torch_config SET "${_vecops_torch_config}" executor_namespace "\"${_namespace}\"")
string(JSON _vecops_torch_config SET "${_vecops_torch_config}" mpi_wrapper "\"${_mpi_wrapper}\"")
string(JSON _vecops_torch_config SET "${_vecops_torch_config}" communication ${_communication_built})
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/vecops-torch-runtime.json" "${_vecops_torch_config}\n")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/vecops-torch-runtime.json" DESTINATION "${_torch_runtime_dest}"
    RENAME runtime.json COMPONENT python)
