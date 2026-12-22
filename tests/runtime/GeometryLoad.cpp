// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "vecops/platform/Geometry.h"
#include <dlfcn.h>
#include <iostream>
#include <string_view>
#include <sys/resource.h>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 3)
    return 2;
  const bool share = std::string_view(argv[1]) == "share";
  const auto host = vecops::platform::geometry();
  std::vector<void*> modules;
  for (int i = 2; i < argc; ++i) {
    auto handle = dlopen(argv[i], RTLD_LOCAL | RTLD_NOW);
    if (!handle) {
      std::cerr << dlerror() << '\n';
      return 1;
    }
    modules.push_back(handle);
    auto probe = reinterpret_cast<int (*)(const VecopsPlatformGeometry*)>(dlsym(handle, "probe"));
    if (!probe || probe(share ? &host : nullptr))
      return 1;
  }
  for (auto handle : modules)
    dlclose(handle);
  rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) != 0)
    return 1;
  std::cout << argv[1] << " modules=" << modules.size()
            << " system_us=" << usage.ru_stime.tv_sec * 1000000 + usage.ru_stime.tv_usec << '\n';
}
