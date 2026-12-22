// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include "ContentHash.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

PYBIND11_MODULE(_content_hash_native, module) {
    module.def("hash_files", [](const std::vector<std::string>& paths,
                                const std::vector<int>& cpu_list) {
        return vecops::compiler::internal::hash_file_contents(paths, cpu_list);
    }, py::call_guard<py::gil_scoped_release>());
    module.def("hash_inventories", [](const std::vector<std::string>& roots, const std::string& omit,
                                      const std::vector<int>& cpu_list) {
        return vecops::compiler::internal::hash_inventories(roots, omit, cpu_list);
    }, py::call_guard<py::gil_scoped_release>());
    module.def("regular_files", &vecops::compiler::internal::regular_files,
               py::call_guard<py::gil_scoped_release>());
    module.def("hash_file_blocks", [](const std::string& path, const std::vector<int>& cpu_list) {
        return vecops::compiler::internal::hash_file_blocks(path, cpu_list);
    }, py::call_guard<py::gil_scoped_release>());
}
