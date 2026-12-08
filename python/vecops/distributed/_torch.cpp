// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
// Dispatcher and pybind entry to the optional c10d adapter.
#include "torch/Prepared.h"
#include "vecops/comm/details/PhaseTrace.h"

#include <torch/library.h>
#include <pybind11/stl.h>

using namespace vecops::comm::torch_bridge;

#ifdef VECOPS_COMM_HAS_MPI
namespace vecops::comm::torch_bridge {
void register_mpi_transport(py::module_&);
}
#endif

TORCH_LIBRARY(vecops_comm,m) {
  m.def("run(int plan, Tensor(a!)[] outputs, Tensor[] inputs) -> ()");
  m.def("start_publication(Tensor(a!)[] outputs, Tensor[] inputs, int plan) -> Tensor");
  m.def("wait_publication(Tensor(a!) ticket, Tensor(b!)[] outputs, Tensor[] inputs, int plan) -> ()");
  m.def("consume(int plan, Tensor(a!) output, Tensor input) -> ()");
  m.def("exchange(int plan, int phase, int slot, Tensor(a!)[] storage) -> ()");
  m.def("p2p(int endpoint, int phase, Tensor(a!) slot) -> ()");
}
TORCH_LIBRARY_IMPL(vecops_comm,CPU,m){m.impl("run",run);m.impl("consume",consume);m.impl("exchange",exchange_phase);m.impl("p2p",p2p_phase);}
TORCH_LIBRARY_IMPL(vecops_comm,Meta,m){m.impl("run",meta_run);m.impl("consume",meta_consume);m.impl("exchange",meta_exchange);m.impl("p2p",meta_p2p_phase);}
TORCH_LIBRARY_IMPL(vecops_comm,CPU,m){m.impl("start_publication",start_publication);m.impl("wait_publication",wait_publication);}
TORCH_LIBRARY_IMPL(vecops_comm,Meta,m){m.impl("start_publication",meta_start_publication);m.impl("wait_publication",meta_wait_publication);}
// Barrier has no tensor dispatch key. Use an explicit fallback: CatchAll is
// registered as CompositeImplicitAutograd and FakeTensor decomposes it before
// considering Meta, which would execute raw communication on fake addresses.
TORCH_LIBRARY_IMPL(vecops_comm,CompositeExplicitAutograd,m){m.impl("run",run);m.impl("consume",consume);m.impl("exchange",exchange_phase);}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
  namespace trace = vecops::comm::detail::phase_trace;
  using namespace py::literals;
  m.def("begin_phase_trace", &trace::Trace::begin);
  m.def("end_phase_trace", [] {
    const auto receipt = trace::Trace::end();
    const char* kinds[] = {"cpu", "mpi", "sdma", "wait"};
    py::list intervals;
    size_t id = 0;
    for (const auto& item : receipt.intervals) {
      intervals.append(py::dict("kind"_a=kinds[static_cast<unsigned>(item.kind)], "site"_a=item.site,
                                "id"_a=id++,
                                "start_ns"_a=item.begin_ns, "end_ns"_a=item.end_ns,
                                "thread"_a=item.thread, "completed"_a=item.completed));
    }
    py::dict coverage;
    for (const char* kind : kinds) coverage[py::str(kind)] = "partial";
    if (!receipt.dropped && receipt.clock != trace::Clock::read_failed) {
      coverage["mpi"] = "complete";
      coverage["sdma"] = "complete";
    }
    py::dict result("intervals"_a=intervals, "coverage"_a=coverage, "dropped_intervals"_a=receipt.dropped);
    if (receipt.clock == trace::Clock::monotonic) result["interval_clock"] = "CLOCK_MONOTONIC";
    if (receipt.clock == trace::Clock::read_failed) {
      result["reason"] = "native phase trace clock read failed";
      result["interval_clock_reason"] = "native phase trace clock read failed";
    } else if (receipt.dropped) {
      result["reason"] = "native phase trace buffer exhausted";
    }
    return result;
  });
  py::register_exception<vc::ExchangeCapacityError>(m,"ExchangeCapacityError",PyExc_RuntimeError);
  m.def("p2p_phase",p2p_phase,py::call_guard<py::gil_scoped_release>());
  m.def("abort_exchange",abort_exchange);
  m.def("close_exchange",close_exchange,py::call_guard<py::gil_scoped_release>());
  m.def("copy_exchange",copy_exchange,py::call_guard<py::gil_scoped_release>());
  register_resident(m);
  register_reduction_resident(m);
  register_backend(m);
#ifdef VECOPS_COMM_HAS_MPI
  register_mpi_transport(m);
#endif
}
