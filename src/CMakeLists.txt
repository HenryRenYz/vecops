
file(GLOB_RECURSE _VECOPS_SRCS
    "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp"
)
# Architecture-specialized objects are compiled with the target ISA by
# VecopsMultiarchTargets.cmake.  They must not enter the generic libvecops.a.
list(FILTER _VECOPS_SRCS EXCLUDE REGEX "/arch/")
list(FILTER _VECOPS_SRCS EXCLUDE REGEX "/compiler/")
list(FILTER _VECOPS_SRCS EXCLUDE REGEX "/memory/")
list(FILTER _VECOPS_SRCS EXCLUDE REGEX "/comm/")
list(FILTER _VECOPS_SRCS EXCLUDE REGEX "/OpenMPThreadPool\\.cpp$")

add_library(vecops ${_VECOPS_SRCS})
add_library(vecops::vecops ALIAS vecops)
target_compile_features(vecops PUBLIC cxx_std_20)
target_include_directories(vecops
    PUBLIC
        "$<BUILD_INTERFACE:${VECOPS_SOURCE_DIR}/include>"
        "$<BUILD_INTERFACE:${VECOPS_SOURCE_DIR}/include/vecops>"
        "$<INSTALL_INTERFACE:include>"
        "$<INSTALL_INTERFACE:include/vecops>"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}"
)
set_target_properties(vecops PROPERTIES
    EXPORT_NAME vecops
    POSITION_INDEPENDENT_CODE ON
)

target_compile_definitions(vecops PUBLIC "$<$<CONFIG:Debug>:VECOPS_DEBUG>")
target_compile_options(vecops PUBLIC
    "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Wno-ignored-attributes>")
find_package(Threads REQUIRED)
target_link_libraries(vecops PUBLIC ${CMAKE_DL_LIBS} Threads::Threads)
if(VECOPS_ENABLE_OPENMP)
    add_library(vecops_threadpool_openmp SHARED OpenMPThreadPool.cpp)
    add_library(vecops::threadpool_openmp ALIAS vecops_threadpool_openmp)
    target_compile_features(vecops_threadpool_openmp PUBLIC cxx_std_20)
    target_include_directories(vecops_threadpool_openmp PUBLIC
        "$<BUILD_INTERFACE:${VECOPS_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:include>")
    target_link_libraries(vecops_threadpool_openmp PRIVATE OpenMP::OpenMP_CXX)
    set_target_properties(vecops_threadpool_openmp PROPERTIES
        EXPORT_NAME threadpool_openmp
        POSITION_INDEPENDENT_CODE ON)
endif()

# Runtime selection keeps prebuilt byte transfer libraries safe on older CPUs.
function(vecops_byte_transfer_variant target source family variant)
    set(variant_target ${target}_bytes_${variant})
    add_library(${variant_target} OBJECT ${source})
    target_compile_features(${variant_target} PRIVATE cxx_std_20)
    target_include_directories(${variant_target} PRIVATE
        "${VECOPS_SOURCE_DIR}/include" "${VECOPS_SOURCE_DIR}/include/vecops")
    target_compile_definitions(${variant_target} PRIVATE ${family}_VARIANT=${variant})
    target_compile_options(${variant_target} PRIVATE ${ARGN}
        "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Wno-ignored-attributes>"
        "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-fvisibility=hidden>"
        "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-fvisibility-inlines-hidden>")
    set_target_properties(${variant_target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_sources(${target} PRIVATE $<TARGET_OBJECTS:${variant_target}>)
endfunction()

function(vecops_byte_transfer_variants target source family)
    vecops_byte_transfer_variant(${target} "${source}" ${family} portable -DCPU_CAPABILITY_GENERIC=1)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
        vecops_byte_transfer_variant(${target} "${source}" ${family} avx2 -mavx2)
        vecops_byte_transfer_variant(${target} "${source}" ${family} avx512 -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512cd)
        target_compile_definitions(${target} PRIVATE ${family}_AVX2=1 ${family}_AVX512=1)
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
        vecops_byte_transfer_variant(${target} "${source}" ${family} sve -march=armv8-a+sve)
        target_compile_definitions(${target} PRIVATE ${family}_SVE=1)
    endif()
endfunction()

if(NOT VECOPS_BUILD_MEMORY STREQUAL "OFF")
    find_package(Threads REQUIRED)
    add_library(vecops_memory memory/ResourceModel.cpp memory/Calibration.cpp memory/LinuxBackend.cpp memory/Serialization.cpp memory/CapacityLedger.cpp memory/HardwareTemplate.cpp memory/LinuxDiscovery.cpp memory/LinuxCgroupBudget.cpp memory/HostEvents.cpp memory/Allocation.cpp memory/RuntimeCore.cpp memory/MemoryArena.cpp memory/LinuxRuntime.cpp memory/LinuxTransfer.cpp memory/LinuxSdma.cpp memory/LinuxSdmaCopy.cpp memory/RuntimePolicy.cpp memory/SharedCapacityAuthority.cpp)
    target_sources(vecops_memory PRIVATE memory/HostByteTransfer.cpp)
    vecops_byte_transfer_variants(vecops_memory "${CMAKE_CURRENT_SOURCE_DIR}/memory/HostByteTransfer.cpp" VECOPS_HOST_TRANSFER)
    add_library(vecops::memory ALIAS vecops_memory)
    target_compile_features(vecops_memory PUBLIC cxx_std_20)
    target_link_libraries(vecops_memory PUBLIC Threads::Threads)
    target_link_libraries(vecops_memory PUBLIC ${CMAKE_DL_LIBS})
    set(VECOPS_MEMORY_RUNTIME_SDMA "AUTO" CACHE STRING "Runtime SDMA SDK: AUTO, ON, OFF")
    set_property(CACHE VECOPS_MEMORY_RUNTIME_SDMA PROPERTY STRINGS AUTO ON OFF)
    if(NOT VECOPS_MEMORY_RUNTIME_SDMA MATCHES "^(AUTO|ON|OFF)$")
        message(FATAL_ERROR "VECOPS_MEMORY_RUNTIME_SDMA requires AUTO, ON, or OFF")
    endif()
    if(NOT VECOPS_MEMORY_RUNTIME_SDMA STREQUAL "OFF")
        find_path(VECOPS_RUNTIME_SDMA_INCLUDE_DIR mdk_sdma.h)
        if(VECOPS_RUNTIME_SDMA_INCLUDE_DIR)
            target_include_directories(vecops_memory SYSTEM PRIVATE "${VECOPS_RUNTIME_SDMA_INCLUDE_DIR}")
            target_compile_definitions(vecops_memory PRIVATE VECOPS_RUNTIME_HAVE_SDMA=1)
        elseif(VECOPS_MEMORY_RUNTIME_SDMA STREQUAL "ON")
            message(FATAL_ERROR "Runtime SDMA requires installed official mdk_sdma.h")
        endif()
    endif()
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_link_libraries(vecops_memory PUBLIC rt)
    endif()
    target_include_directories(vecops_memory
        PUBLIC
            "$<BUILD_INTERFACE:${VECOPS_SOURCE_DIR}/include>"
            "$<INSTALL_INTERFACE:include>"
    )
    set_target_properties(vecops_memory PROPERTIES
        EXPORT_NAME memory
        POSITION_INDEPENDENT_CODE ON
    )
    target_compile_definitions(vecops PRIVATE VECOPS_HAS_MEMORY_RUNTIME=1)
    target_link_libraries(vecops PUBLIC vecops_memory)
endif()

if(VECOPS_BUILD_MPI AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND MPI_FOUND)
    find_package(Threads REQUIRED)
    add_library(vecops_comm_mpi STATIC ${VECOPS_COMM_mpi_core})
    target_compile_features(vecops_comm_mpi PUBLIC cxx_std_20)
    target_include_directories(vecops_comm_mpi PRIVATE "${VECOPS_SOURCE_DIR}/include")
    set_target_properties(vecops_comm_mpi PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(vecops_comm_mpi PRIVATE vecops MPI::MPI_CXX Threads::Threads)
elseif(VECOPS_BUILD_MPI)
    message(WARNING "The VecOps MPI transport was requested but a supported MPI C++ build was not found.")
endif()

if(VECOPS_BUILD_COMMUNICATION)
    if(NOT TARGET vecops_memory)
        message(FATAL_ERROR "Communication payloads require VECOPS_BUILD_MEMORY")
    endif()
    find_package(Threads REQUIRED)
    add_library(vecops_comm ${VECOPS_COMM_core} ${VECOPS_COMM_private_headers})
    add_library(vecops::comm ALIAS vecops_comm)
    target_compile_features(vecops_comm PUBLIC cxx_std_20)
    target_include_directories(vecops_comm PUBLIC
        "$<BUILD_INTERFACE:${VECOPS_SOURCE_DIR}/include>"
        "$<BUILD_INTERFACE:${VECOPS_SOURCE_DIR}/include/vecops>"
        "$<INSTALL_INTERFACE:include>")
    vecops_byte_transfer_variants(vecops_comm "${VECOPS_COMM_copy}" VECOPS_COMM_COPY)
    set_target_properties(vecops_comm PROPERTIES EXPORT_NAME comm POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(vecops_comm PUBLIC vecops_memory Threads::Threads rt PRIVATE vecops)
endif()

if(VECOPS_BUILD_COMPILER)
    add_library(vecops_compiler compiler/Compiler.cpp compiler/KernelCompiler.cpp)
    add_library(vecops::compiler ALIAS vecops_compiler)
    target_compile_features(vecops_compiler PUBLIC cxx_std_20)
    target_include_directories(vecops_compiler PUBLIC
        "$<BUILD_INTERFACE:${VECOPS_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:include>"
    )
    set_target_properties(vecops_compiler PROPERTIES
        EXPORT_NAME compiler
        POSITION_INDEPENDENT_CODE ON
    )
    target_link_libraries(vecops_compiler PUBLIC vecops)

    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND (VECOPS_BUILD_PYTHON OR VECOPS_BUILD_TESTING))
        find_package(OpenSSL QUIET COMPONENTS Crypto)
        if(OpenSSL_FOUND)
            find_package(Threads REQUIRED)
            add_library(vecops_content_hash STATIC compiler/ContentHash.cpp)
            target_compile_features(vecops_content_hash PUBLIC cxx_std_20)
            target_include_directories(vecops_content_hash PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/compiler")
            target_link_libraries(vecops_content_hash PRIVATE OpenSSL::Crypto Threads::Threads)
            set_target_properties(vecops_content_hash PROPERTIES POSITION_INDEPENDENT_CODE ON)
        endif()
    endif()
endif()
