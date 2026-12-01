# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
add_library(vecops_numa_loader SHARED NumaLoader.c)
set_target_properties(vecops_numa_loader PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
target_compile_options(vecops_numa_loader PRIVATE -Wall -Wextra -Werror -fvisibility=hidden)
install(TARGETS vecops_numa_loader LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT numa-loader)
if(VECOPS_BUILD_PYTHON)
  install(TARGETS vecops_numa_loader LIBRARY DESTINATION vecops/_sdk/lib COMPONENT python)
endif()
install(FILES "${VECOPS_SOURCE_DIR}/LICENSE"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/vecops-numa-loader"
  COMPONENT numa-loader)
