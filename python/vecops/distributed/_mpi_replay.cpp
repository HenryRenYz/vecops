// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <ATen/ATen.h>
#include <torch/library.h>
#include "vecops/comm/MpiSharedPlan.h"

namespace {

using vecops::comm::MpiSharedSlot;

MpiSharedSlot& slot(const at::Tensor& control, const at::Tensor& input,
                    const at::Tensor& output, at::IntArrayRef geometry) {
  const auto control_bytes = MpiSharedSlot::storage_bytes();
  TORCH_CHECK(control.device().is_cpu() && control.scalar_type() == at::kByte &&
              control.is_contiguous() && control.nbytes() == control_bytes,
              "MPI replay requires the agent's mapped control slot");
  TORCH_CHECK(geometry.size() == 4, "invalid MPI replay geometry");
  const auto base = reinterpret_cast<uintptr_t>(control.mutable_data_ptr());
  TORCH_CHECK(base % control_bytes == 0, "unaligned MPI control slot");
  const auto* storage = control.storage().unsafeGetStorageImpl();
  auto validate = [&](const at::Tensor& tensor, int64_t offset, int64_t count) {
    TORCH_CHECK(offset >= int64_t(control_bytes) && count >= 0 &&
                tensor.device().is_cpu() && tensor.is_contiguous() &&
                uint64_t(count) == tensor.nbytes() &&
                tensor.storage().unsafeGetStorageImpl() == storage &&
                uint64_t(offset) <= UINTPTR_MAX - base &&
                (!count || reinterpret_cast<uintptr_t>(tensor.const_data_ptr()) == base + uint64_t(offset)),
                "MPI replay payload changed its registered offset, size or storage");
  };
  validate(input, geometry[0], geometry[1]);
  validate(output, geometry[2], geometry[3]);
  const auto separation = geometry[2] - geometry[0];
  TORCH_CHECK(separation >= geometry[1] || -separation >= geometry[3],
              "MPI replay does not permit overlapping send and receive slots");
  return *reinterpret_cast<MpiSharedSlot*>(base);
}

auto timeout(int64_t milliseconds) {
  const auto maximum = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::nanoseconds::max());
  TORCH_CHECK(milliseconds > 0 && milliseconds <= maximum.count(), "invalid MPI replay timeout");
  return std::chrono::milliseconds(milliseconds);
}

void start(const at::Tensor& control, const at::Tensor& input, const at::Tensor& output,
           at::IntArrayRef geometry, int64_t timeout_ms) {
  (void)timeout(timeout_ms);
  TORCH_CHECK(slot(control, input, output, geometry).start(),
              "MPI replay slot is still in use by a previous invocation");
}

void ready(const at::Tensor& control, const at::Tensor& input, const at::Tensor& output,
           at::IntArrayRef geometry, int64_t timeout_ms) {
  TORCH_CHECK(slot(control, input, output, geometry).wait_receive_for(timeout(timeout_ms)),
              "MPI replay timed out waiting for receive completion");
}

void retire(const at::Tensor& control, const at::Tensor& input, const at::Tensor& output,
            at::IntArrayRef geometry, int64_t timeout_ms) {
  auto& completion = slot(control, input, output, geometry);
  TORCH_CHECK(completion.wait_for(timeout(timeout_ms)) && completion.retire(),
              "MPI replay slot cannot retire while transport is in flight");
}

void meta(const at::Tensor&, const at::Tensor&, const at::Tensor&, at::IntArrayRef, int64_t) {}

} // namespace

TORCH_LIBRARY_FRAGMENT(vecops_comm, m) {
  m.def("mpi_start(Tensor(a!) slot, Tensor input, Tensor(b!) output, int[] geometry, int timeout_ms) -> ()");
  m.def("mpi_ready(Tensor(a!) slot, Tensor input, Tensor(b!) output, int[] geometry, int timeout_ms) -> ()");
  m.def("mpi_retire(Tensor(a!) slot, Tensor input, Tensor output, int[] geometry, int timeout_ms) -> ()");
}
TORCH_LIBRARY_IMPL(vecops_comm, CPU, m) {
  m.impl("mpi_start", TORCH_FN(start));
  m.impl("mpi_ready", TORCH_FN(ready));
  m.impl("mpi_retire", TORCH_FN(retire));
}
TORCH_LIBRARY_IMPL(vecops_comm, Meta, m) {
  m.impl("mpi_start", TORCH_FN(meta));
  m.impl("mpi_ready", TORCH_FN(meta));
  m.impl("mpi_retire", TORCH_FN(meta));
}
