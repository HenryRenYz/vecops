// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <span>
#include <string>
#include <vector>

namespace vecops::compiler::internal {

// Read each path to EOF and return its lowercase SHA-256 or a filesystem error
// record in input order. Each selected CPU runs one reader. An empty CPU list
// uses a single reader with the caller's affinity.
std::vector<std::string> hash_file_contents(std::span<const std::string> paths,
                                           std::span<const int> cpu_list);

// Fresh directory inventory with file symlink traversal, but no directory
// symlink traversal. The caller supplies the omitted basename and optional
// extension. Enumeration errors throw so the caller can report diagnostics.
std::vector<std::string> regular_files(const std::string& root, const std::string& omit,
                                       const std::string& extension);

// One independent digest per directory, sharing file reads for overlapping
// inventories in this call only. Hash sorted raw path NUL hex-SHA256 NUL
// records. Errors throw to allow detailed per-path diagnostics by the caller.
std::vector<std::string> hash_inventories(std::span<const std::string> roots,
                                          const std::string& omit, std::span<const int> cpu_list);

// SHA-256 of the version tag (including NUL), little-endian uint64 byte
// length, and the ordered SHA-256 digests of fixed 8 MiB blocks. All bytes
// are read from one descriptor. Worker count does not enter the format.
std::string hash_file_blocks(const std::string& path, std::span<const int> cpu_list);

} // namespace vecops::compiler::internal
