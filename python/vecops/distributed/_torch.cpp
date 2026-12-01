// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
// Dispatcher and pybind entry to the optional c10d adapter.
#include "torch/Prepared.h"

#include <torch/library.h>
#include <pybind11/stl.h>

using namespace vecops::comm::torch_bridge;

#ifdef VECOPS_COMM_HAS_MPI
namespace vecops::comm::torch_bridge {
void register_mpi_backend(py::module_&);
}
#endif

TORCH_LIBRARY(vecops_comm,m) {
  m.def("run(int plan, Tensor(a!)[] outputs, Tensor[] inputs) -> ()");
  m.def("start_publication(Tensor(a!)[] outputs, Tensor[] inputs, int plan) -> Tensor");
  m.def("wait_publication(Tensor(a!) ticket, Tensor(b!)[] outputs, Tensor[] inputs, int plan) -> ()");
  m.def("consume(int plan, Tensor(a!) output, Tensor input) -> ()");
  m.def("exchange(int plan, int phase, int slot, Tensor(a!)[] storage) -> ()");
  m.def("p2p(int endpoint, int phase, Tensor(a!) slot) -> ()");
  m.def("p2p_copy(Tensor(a!) output, Tensor slot) -> ()");
}
TORCH_LIBRARY_IMPL(vecops_comm,CPU,m){m.impl("run",run);m.impl("consume",consume);m.impl("exchange",exchange_phase);m.impl("p2p",p2p_phase);m.impl("p2p_copy",p2p_copy);}
TORCH_LIBRARY_IMPL(vecops_comm,Meta,m){m.impl("run",meta_run);m.impl("consume",meta_consume);m.impl("exchange",meta_exchange);m.impl("p2p",meta_p2p_phase);m.impl("p2p_copy",meta_p2p_copy);}
TORCH_LIBRARY_IMPL(vecops_comm,CPU,m){m.impl("start_publication",start_publication);m.impl("wait_publication",wait_publication);}
TORCH_LIBRARY_IMPL(vecops_comm,Meta,m){m.impl("start_publication",meta_start_publication);m.impl("wait_publication",meta_wait_publication);}
// Barrier has no tensor dispatch key. Use an explicit fallback: CatchAll is
// registered as CompositeImplicitAutograd and FakeTensor decomposes it before
// considering Meta, which would execute raw communication on fake addresses.
TORCH_LIBRARY_IMPL(vecops_comm,CompositeExplicitAutograd,m){m.impl("run",run);m.impl("consume",consume);m.impl("exchange",exchange_phase);}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
  py::register_exception<vc::ExchangeCapacityError>(m,"ExchangeCapacityError",PyExc_RuntimeError);
  m.def("p2p_phase",p2p_phase,py::call_guard<py::gil_scoped_release>());
  m.def("p2p_send_add",p2p_send_add,py::call_guard<py::gil_scoped_release>());
  m.def("p2p_recv_copy",p2p_recv_copy,py::call_guard<py::gil_scoped_release>());
  m.def("abort_exchange",abort_exchange);
  m.def("close_exchange",close_exchange,py::call_guard<py::gil_scoped_release>());
  m.def("copy_exchange",copy_exchange,py::call_guard<py::gil_scoped_release>());
  m.def("qualifies_deferred",qualifies_deferred);
  register_resident(m);
  register_backend(m);
#ifdef VECOPS_COMM_HAS_MPI
  register_mpi_backend(m);
#endif
}
