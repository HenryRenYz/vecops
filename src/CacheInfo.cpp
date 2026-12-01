// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
//
//

#include "vecops/platform/CacheInfo.h"
#include "vecops/platform/Isolation.h"

#include <bit>
#include <charconv>
#include <cstdlib>
#include <new>
#include <stdexcept>
#include <string_view>

#if defined(__linux__)
#include <sched.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#include <cpuid.h>
#endif

namespace vecops::platform {
namespace {

CacheInfo fallback_cache_info() { return {}; }

CacheInfo complete_detected_cache_info(
    CacheInfo result, bool found_l1, bool found_l2, bool found_l3) {
  const CacheInfo fallback = fallback_cache_info();
  if (result.line_bytes <= 0) result.line_bytes = fallback.line_bytes;
  if (!found_l1) result.l1d_bytes = fallback.l1d_bytes;
  if (!found_l2) result.l2_bytes = result.l1d_bytes;
  if (!found_l3) result.l3_bytes = result.l2_bytes;
  result.l2_bytes = std::max(result.l2_bytes, result.l1d_bytes);
  result.l3_bytes = std::max(result.l3_bytes, result.l2_bytes);
  result.fallback = !(found_l1 && found_l2);
  result.l3_present = found_l3;
  return result;
}

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
CacheInfo detect_x86_cache_info() {
  CacheInfo result{0, 0, 0, 0, true};
  unsigned int max_leaf = __get_cpuid_max(0, nullptr);
  if (max_leaf < 4) return fallback_cache_info();

  bool found_l1 = false;
  bool found_l2 = false;
  bool found_l3 = false;
  for (unsigned int index = 0;; ++index) {
    unsigned int eax = 0;
    unsigned int ebx = 0;
    unsigned int ecx = 0;
    unsigned int edx = 0;
    __cpuid_count(4, index, eax, ebx, ecx, edx);
    const unsigned int type = eax & 0x1fU;
    if (type == 0) break;
    const unsigned int level = (eax >> 5U) & 0x7U;
    const nint_t line = static_cast<nint_t>((ebx & 0xfffU) + 1U);
    const nint_t partitions =
        static_cast<nint_t>(((ebx >> 12U) & 0x3ffU) + 1U);
    const nint_t ways =
        static_cast<nint_t>(((ebx >> 22U) & 0x3ffU) + 1U);
    const nint_t sets = static_cast<nint_t>(ecx) + 1;
    const nint_t bytes = line * partitions * ways * sets;
    if ((type == 1 || type == 3) && level >= result.llc_level) {
      result.llc_bytes = level > result.llc_level ? bytes : std::max(result.llc_bytes,bytes);
      result.llc_level = level;
    }
    result.line_bytes = std::max(result.line_bytes, line);
    if (level == 1 && (type == 1 || type == 3)) {
      result.l1d_bytes = std::max(result.l1d_bytes, bytes);
      found_l1 = true;
    } else if (level == 2) {
      result.l2_bytes = std::max(result.l2_bytes, bytes);
      found_l2 = true;
    } else if (level == 3) {
      result.l3_bytes = std::max(result.l3_bytes, bytes);
      found_l3 = true;
    }
  }
  return complete_detected_cache_info(
      result, found_l1, found_l2, found_l3);
}
#endif

#if defined(__linux__)
nint_t parse_cache_size(const char* text) {
  if (text == nullptr || *text == '\0') return 0;
  char* suffix = nullptr;
  const long long value = std::strtoll(text, &suffix, 10);
  if (suffix == text || value <= 0) return 0;
  while (*suffix == ' ' || *suffix == '\t') ++suffix;
  nint_t multiplier = 1;
  if (*suffix == 'K' || *suffix == 'k') {
    multiplier = 1024;
  } else if (*suffix == 'M' || *suffix == 'm') {
    multiplier = 1024 * 1024;
  }
  return static_cast<nint_t>(value) * multiplier;
}

template <std::size_t N>
bool read_line(const char* path, char (&value)[N]) {
  FILE* stream = std::fopen(path, "r");
  if (stream == nullptr) return false;
  const bool read = std::fgets(value, static_cast<int>(N), stream) != nullptr;
  std::fclose(stream);
  return read;
}

std::size_t data_cache_line(int cpu) {
  std::size_t bytes = 0;
  for (int index = 0; index < 16; ++index) {
    char path[128];
    char type[32];
    std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index%d/type", cpu, index);
    if (!read_line(path, type))
      break;
    if (type[0] != 'D' && type[0] != 'U')
      continue;
    char line[32];
    std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index%d/coherency_line_size", cpu, index);
    if (read_line(path, line))
      bytes = std::max(bytes, static_cast<std::size_t>(parse_cache_size(line)));
  }
  return bytes;
}

CacheInfo detect_sysfs_cache_info() {
  CacheInfo result{0, 0, 0, 0, true};
  bool found_l1 = false;
  bool found_l2 = false;
  bool found_l3 = false;
  constexpr const char* root = "/sys/devices/system/cpu/cpu0/cache/index";
  for (int index = 0; index < 16; ++index) {
    char path[160];
    char level_text[16];
    char type[32];
    char size_text[32];
    std::snprintf(path, sizeof(path), "%s%d/level", root, index);
    if (!read_line(path, level_text)) continue;
    std::snprintf(path, sizeof(path), "%s%d/type", root, index);
    if (!read_line(path, type)) continue;
    std::snprintf(path, sizeof(path), "%s%d/size", root, index);
    if (!read_line(path, size_text)) {
      continue;
    }
    const int level = level_text[0] - '0';
    const nint_t bytes = parse_cache_size(size_text);
    if (bytes <= 0) continue;
    if ((type[0] == 'D' || type[0] == 'U') && level >= static_cast<int>(result.llc_level)) {
      result.llc_bytes = level > static_cast<int>(result.llc_level) ? bytes : std::max(result.llc_bytes,bytes);
      result.llc_level = static_cast<unsigned>(level);
    }
    if (level == 1 &&
        (type[0] == 'D' || type[0] == 'U')) {
      result.l1d_bytes = std::max(result.l1d_bytes, bytes);
      found_l1 = true;
    } else if (level == 2) {
      result.l2_bytes = std::max(result.l2_bytes, bytes);
      found_l2 = true;
    } else if (level == 3) {
      result.l3_bytes = std::max(result.l3_bytes, bytes);
      found_l3 = true;
    }
    char line_text[32];
    std::snprintf(
        path, sizeof(path), "%s%d/coherency_line_size", root, index);
    if ((type[0] == 'D' || type[0] == 'U') && read_line(path, line_text)) {
      result.line_bytes = std::max(
          result.line_bytes, parse_cache_size(line_text));
    }
  }
  return complete_detected_cache_info(
      result, found_l1, found_l2, found_l3);
}
#endif

} // namespace

CacheInfo detect_cache_info() {
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
  auto result = detect_x86_cache_info();
  if (!result.fallback) return result;
#endif
#if defined(__linux__)
  return detect_sysfs_cache_info();
#else
  return fallback_cache_info();
#endif
}

const CacheInfo& cache_info() {
  static const CacheInfo info = detect_cache_info();
  return info;
}

const Isolation& isolation() {
  static const Isolation value = [] {
    auto line = static_cast<std::size_t>(cache_info().line_bytes);
#if defined(__linux__)
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
      for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
        if (CPU_ISSET(cpu, &allowed))
          line = std::max(line, data_cache_line(cpu));
    }
#endif
    if (!std::has_single_bit(line))
      throw std::runtime_error("invalid CPU cache line size");
    auto local = line;
#if defined(__cpp_lib_hardware_interference_size)
    local = std::max(local, std::hardware_destructive_interference_size);
#endif
    const char* profile = std::getenv("VECOPS_PLATFORM_PROFILE");
    auto remote = local;
    if (profile && *profile) {
      if (std::string_view(profile) != "lx2")
        throw std::invalid_argument("unknown VECOPS_PLATFORM_PROFILE");
      // LX2 experiments observe coupling of two adjacent 64-byte lines.
      remote = std::max(local, std::size_t{128});
    }
    if (const char* override_bytes = std::getenv("VECOPS_INTER_NUMA_BYTES")) {
      const std::string_view text(override_bytes);
      const auto [end, status] = std::from_chars(text.data(), text.data() + text.size(), remote);
      if (status != std::errc{} || end != text.data() + text.size() ||
          !std::has_single_bit(remote) || remote < local)
        throw std::invalid_argument("VECOPS_INTER_NUMA_BYTES must be a power of two at least as large as local isolation");
    }
    return Isolation{line, local, remote};
  }();
  return value;
}

} // namespace vecops::platform
