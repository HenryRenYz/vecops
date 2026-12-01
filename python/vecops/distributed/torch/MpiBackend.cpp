// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include "vecops/comm/MpiProgress.h"

#include <ATen/ATen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/csrc/distributed/c10d/Backend.hpp>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <torch/csrc/utils/pybind.h>
#include <torch/library.h>

#include <mpi.h>

#include <climits>
#include <cstring>
#include <array>
#include <deque>
#include <mutex>
#include <shared_mutex>
#include <thread>

namespace vecops::comm::torch_bridge {
namespace {

using Tensor = at::Tensor;
using WorkPtr = c10::intrusive_ptr<c10d::Work>;

int mpi_count(size_t value) {
  TORCH_CHECK(value <= INT_MAX, "MPI buffer count or displacement exceeds INT_MAX");
  return static_cast<int>(value);
}

const Tensor& one(const std::vector<Tensor>& tensors) {
  TORCH_CHECK(tensors.size() == 1, "MPI expects one tensor per local device");
  const auto& tensor = tensors.front();
  TORCH_CHECK(tensor.device().is_cpu() && tensor.is_contiguous(),
              "MPI transport requires a contiguous CPU tensor");
  return tensor;
}

void check_operand(const Tensor& tensor, at::ScalarType dtype) {
  TORCH_CHECK(tensor.device().is_cpu() && tensor.is_contiguous() && tensor.scalar_type() == dtype,
              "MPI transport requires contiguous CPU tensors with matching dtypes");
}

MpiElement numeric_element(at::ScalarType dtype) {
  switch (dtype) {
  case at::kByte: return MpiElement::u8;
  case at::kChar: return MpiElement::i8;
  case at::kShort: return MpiElement::i16;
  case at::kInt: return MpiElement::i32;
  case at::kLong: return MpiElement::i64;
  case at::kFloat: return MpiElement::f32;
  case at::kDouble: return MpiElement::f64;
  default: TORCH_CHECK(false, "MPI reduction requires a supported numeric dtype, got ", dtype);
  }
}

MpiReduction reduction(c10d::ReduceOp op) {
  switch (static_cast<c10d::ReduceOp::RedOpType>(op)) {
  case c10d::ReduceOp::SUM: return MpiReduction::sum;
  case c10d::ReduceOp::PRODUCT: return MpiReduction::product;
  case c10d::ReduceOp::MIN: return MpiReduction::minimum;
  case c10d::ReduceOp::MAX: return MpiReduction::maximum;
  default: TORCH_CHECK(false, "unsupported MPI reduction");
  }
}

void byte_splits(const Tensor& tensor, const std::vector<int64_t>& requested,
                 int peers, std::vector<int>& counts, std::vector<int>& offsets) {
  TORCH_CHECK(tensor.dim() > 0, "MPI AllToAll requires a nonscalar tensor");
  const auto rows = tensor.size(0);
  if (requested.empty()) {
    TORCH_CHECK(rows % peers == 0, "uneven MPI AllToAll requires explicit splits");
  } else {
    TORCH_CHECK(requested.size() == static_cast<size_t>(peers), "invalid MPI AllToAll split count");
  }
  // A zero leading dimension has no payload regardless of trailing shape.
  const auto row_bytes = rows == 0 ? 0 : tensor.nbytes() / rows;
  int64_t consumed = 0;
  counts.reserve(peers);
  offsets.reserve(peers);
  for (int peer = 0; peer < peers; ++peer) {
    const auto count = requested.empty() ? rows / peers : requested[peer];
    TORCH_CHECK(count >= 0 && count <= rows - consumed, "invalid MPI AllToAll split sizes");
    offsets.push_back(mpi_count(consumed * row_bytes));
    counts.push_back(mpi_count(count * row_bytes));
    consumed += count;
  }
  TORCH_CHECK(consumed == rows, "MPI AllToAll splits must cover dimension zero");
}

struct MpiSession {
  explicit MpiSession(std::shared_ptr<ProgressExecutor> owner) : executor(std::move(owner)) {
    int initialized = 0;
    TORCH_CHECK(MPI_Initialized(&initialized) == MPI_SUCCESS && !initialized,
                "Vecops MPI must initialize the process before any other MPI backend");
    const int required = executor->dedicated() ? MPI_THREAD_SERIALIZED : MPI_THREAD_FUNNELED;
    int provided = MPI_THREAD_SINGLE;
    TORCH_CHECK(MPI_Init_thread(nullptr, nullptr, required, &provided) == MPI_SUCCESS,
                "MPI_Init_thread failed");
    if (provided < required) {
      MPI_Finalize();
      TORCH_CHECK(false, "MPI lacks the required thread support level");
    }
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
  }

  void finalize() {
    TORCH_CHECK(initialization_thread == std::this_thread::get_id(),
                "MPI must finalize on its initialization thread");
    TORCH_CHECK(groups == 0, "destroy all Vecops process groups before finalizing MPI");
    if (!finalized) {
      TORCH_CHECK(MPI_Finalize() == MPI_SUCCESS, "MPI_Finalize failed");
      finalized = true;
    }
  }

  std::pair<std::string, int> share_store_address(const std::string& own_host, int own_port) {
    TORCH_CHECK(initialization_thread == std::this_thread::get_id() && groups == 0 && !finalized,
                "bootstrap the store before creating MPI process groups");
    std::array<char, MPI_MAX_PROCESSOR_NAME + 1> host{};
    if (rank == 0) {
      if (own_host.empty() || own_host.size() >= host.size() || own_port <= 0 || own_port > 65535)
        MPI_Abort(MPI_COMM_WORLD, 1);
      std::copy(own_host.begin(), own_host.end(), host.begin());
    }
    TORCH_CHECK(MPI_Bcast(host.data(), host.size(), MPI_CHAR, 0, MPI_COMM_WORLD) == MPI_SUCCESS &&
                MPI_Bcast(&own_port, 1, MPI_INT, 0, MPI_COMM_WORLD) == MPI_SUCCESS,
                "MPI failed to broadcast the store address");
    return {host.data(), own_port};
  }

  [[noreturn]] void abort() {
    executor->on_owner_thread([] { MPI_Abort(MPI_COMM_WORLD, 1); });
    std::terminate();
  }

  std::unique_ptr<MpiProgress> group(std::span<const int> members) {
    TORCH_CHECK(!finalized, "cannot create a process group after MPI finalization");
    // Communicator creation calls are serialized by the rank's cold owner.
    // 512 request entries cover receive+send waves for the supported groups.
    const size_t wave = std::max<size_t>(512, (members.empty() ? size : members.size()) * 2);
    if (members.empty()) return std::make_unique<MpiProgress>(*executor, 64, wave);
    return std::make_unique<MpiProgress>(*executor, members, 0, 64, wave);
  }

  std::shared_ptr<ProgressExecutor> executor;
  const std::thread::id initialization_thread = std::this_thread::get_id();
  int rank = -1, size = 0;
  size_t groups = 0;
  bool finalized = false;
};

struct InFlight {
  std::unique_ptr<MpiBatch> batch;
  std::shared_ptr<std::shared_mutex> wait_lifetime;
  std::vector<Tensor> operands;
  std::atomic<bool> released{false};

  void release_operands() {
    if (!released.load(std::memory_order_relaxed) &&
        !released.exchange(true, std::memory_order_acq_rel)) operands.clear();
  }
};

class MpiWork final : public c10d::Work {
public:
  MpiWork(int rank, c10d::OpType type, std::shared_ptr<InFlight> active, std::vector<Tensor> outputs)
      : c10d::Work(rank, type), active_(std::move(active)), outputs_(std::move(outputs)) {}

  bool isCompleted() override { return isSuccess(); }
  bool isSuccess() const override {
    if (!active_) return true;
    if (!active_->batch->ready()) return false;
    active_->release_operands();
    return true;
  }
  std::vector<Tensor> result() override { return outputs_; }

  bool wait(std::chrono::milliseconds timeout = std::chrono::milliseconds::zero()) override {
    if (!active_) return true;
    auto& batch = *active_->batch;
    if (!batch.ready()) {
      // A held Work can outlive its process group. Check readiness again
      // while the native wait is protected from communicator destruction.
      std::shared_lock lock(*active_->wait_lifetime);
      if (!batch.ready()) {
        if (timeout == std::chrono::milliseconds::zero()) batch.wait();
        else {
          const auto now = std::chrono::steady_clock::now();
          const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
              std::chrono::steady_clock::time_point::max() - now);
          if (!batch.wait_until(now + std::min(timeout, remaining))) return false;
        }
      }
    }
    // A graph that has waited can release its arena at close even when this
    // was the communicator's last submission.
    active_->release_operands();
    return true;
  }

private:
  std::shared_ptr<InFlight> active_;
  std::vector<Tensor> outputs_;
};

class MpiBackend final : public c10d::Backend {
public:
  MpiBackend(std::shared_ptr<MpiSession> session, int rank, int size,
             std::vector<int> members)
      : c10d::Backend(rank, size), session_(std::move(session)),
        collective_(session_->group(members)), lists_(session_->group(members)), members_(std::move(members)) {
    TORCH_CHECK(collective_->rank() == rank && collective_->size() == size,
                "MPI communicator differs from configured rank order");
    ++session_->groups;
  }

  ~MpiBackend() override {
    // All posted work is retained until a successful shutdown drains it.
    shutdown();
  }

  const std::string getBackendName() const override { return "vecops_mpi"; }

  void shutdown() override {
    std::lock_guard lock(mutex_);
    if (!collective_) return;
    for (auto& request : pending_) {
      request->batch->wait();
      request->release_operands();
    }
    pending_.clear();
    // Drain before waiting for readers so the caller-driven owner can
    // complete requests awaited by another thread. After this fence, a
    // late reader can only observe a ready batch and skip the native wait.
    {
      std::unique_lock waiters(*wait_lifetime_);
    }
    relay_.reset();
    lists_.reset();
    collective_.reset();
    --session_->groups;
  }

  void abort() override {
    std::lock_guard lock(mutex_);
    if (collective_) collective_->abort();
  }

  // Cold configuration; all members must supply the same measured route.
  void configure_broadcast_relay(std::vector<int> domains,
                                 std::vector<std::pair<size_t,size_t>> bands, size_t window) {
    std::lock_guard lock(mutex_);
    TORCH_CHECK(collective_ && !relay_ && pending_.empty(), "broadcast relay requires an idle MPI group");
    TORCH_CHECK(domains.size() == static_cast<size_t>(getSize()) && bands.size() &&
                window && window <= 64, "invalid MPI broadcast relay configuration");
    size_t lower = 0;
    for (const auto& [threshold, segment] : bands) {
      TORCH_CHECK(threshold > lower && segment && segment <= INT_MAX,
                  "MPI relay bands must be ordered by increasing positive threshold");
      lower = threshold;
    }
    relay_ = session_->group(members_);
    relay_domains_ = std::move(domains);
    relay_bands_ = std::move(bands);
    relay_window_ = window;
  }

  WorkPtr barrier(const c10d::BarrierOptions&) override {
    return start(c10d::OpType::BARRIER, MpiCollective{MpiOperation::barrier});
  }

  WorkPtr broadcast(std::vector<Tensor>& tensors, const c10d::BroadcastOptions& opts) override {
    const auto& payload = one(tensors);
    TORCH_CHECK(opts.rootTensor == 0 && opts.rootRank >= 0 && opts.rootRank < getSize(),
                "invalid MPI broadcast root");
    std::lock_guard lock(mutex_);
    TORCH_CHECK(collective_, "the MPI process group is closed");
    const auto bytes = payload.nbytes();
    if (relay_ && bytes >= relay_bands_.front().first) {
      auto band = relay_bands_.rbegin();
      while (bytes < band->first) ++band;
      std::span buffer(static_cast<std::byte*>(payload.data_ptr()), bytes);
      return enqueue(*relay_, c10d::OpType::BROADCAST,
                     relay_->prepare_relay_broadcast(buffer, opts.rootRank, relay_domains_,
                                                     band->second, relay_window_), tensors, {});
    }
    auto spec = MpiCollective{.operation = MpiOperation::broadcast, .destination = payload.data_ptr(),
        .count = mpi_count(bytes), .root = static_cast<int>(opts.rootRank)};
    return enqueue(*collective_, c10d::OpType::BROADCAST, collective_->prepare(std::move(spec)), tensors, {});
  }

  WorkPtr allreduce(std::vector<Tensor>& tensors, const c10d::AllreduceOptions& opts) override {
    const auto& payload = one(tensors);
    return start(c10d::OpType::ALLREDUCE, MpiCollective{
        .operation = MpiOperation::all_reduce, .element = numeric_element(payload.scalar_type()),
        .reduction = reduction(opts.reduceOp), .source = payload.const_data_ptr(),
        .destination = payload.data_ptr(), .count = mpi_count(payload.numel())}, tensors);
  }

  WorkPtr _allgather_base(Tensor& output, Tensor& input, const c10d::AllgatherOptions&) override {
    check_operand(input, output.scalar_type());
    check_operand(output, input.scalar_type());
    const auto peers = static_cast<size_t>(getSize());
    TORCH_CHECK(output.nbytes() % peers == 0 && output.nbytes() / peers == input.nbytes(),
                "MPI AllGather joined size differs from input size times group size");
    return start(c10d::OpType::_ALLGATHER_BASE, MpiCollective{
        .operation = MpiOperation::all_gather, .source = input.const_data_ptr(),
        .destination = output.data_ptr(), .count = mpi_count(input.nbytes())}, {output}, {input});
  }

  WorkPtr all_gatherv(Tensor output, Tensor input, const std::vector<int64_t>& counts) {
    check_operand(input, output.scalar_type());
    check_operand(output, input.scalar_type());
    TORCH_CHECK(counts.size() == static_cast<size_t>(getSize()), "invalid MPI AllGatherv counts");
    MpiCollective spec{.operation = MpiOperation::all_gather_v, .source = input.const_data_ptr(),
                       .destination = output.data_ptr(), .count = mpi_count(input.nbytes())};
    const auto width = output.element_size();
    int64_t consumed = 0;
    spec.receive_counts.reserve(counts.size());
    spec.receive_offsets.reserve(counts.size());
    for (auto count : counts) {
      TORCH_CHECK(count >= 0 && count <= output.numel() - consumed, "invalid MPI AllGatherv count");
      spec.receive_counts.push_back(mpi_count(count * width));
      spec.receive_offsets.push_back(mpi_count(consumed * width));
      consumed += count;
    }
    TORCH_CHECK(consumed == output.numel(), "MPI AllGatherv must cover the output tensor");
    return start(c10d::OpType::ALLGATHER, std::move(spec), {std::move(output)}, {std::move(input)});
  }

  WorkPtr allgather(std::vector<std::vector<Tensor>>& outputs, std::vector<Tensor>& inputs,
                    const c10d::AllgatherOptions&) override {
    const auto& input = one(inputs);
    TORCH_CHECK(outputs.size() == 1, "MPI expects one output list for the local device");
    return exchange_lists(c10d::OpType::ALLGATHER, outputs.front(), inputs, &input);
  }

  WorkPtr alltoall(std::vector<Tensor>& outputs, std::vector<Tensor>& inputs,
                  const c10d::AllToAllOptions&) override {
    return exchange_lists(c10d::OpType::ALLTOALL, outputs, inputs, nullptr);
  }

  WorkPtr scatter(std::vector<Tensor>& outputs, std::vector<std::vector<Tensor>>& inputs,
                  const c10d::ScatterOptions& opts) override {
    const auto& output = one(outputs);
    TORCH_CHECK(opts.rootRank >= 0 && opts.rootRank < getSize(), "invalid MPI scatter root");
    const auto root = static_cast<int>(opts.rootRank);
    if (getRank() != root)
      return start(c10d::OpType::SCATTER, MpiCollective{
          .operation = MpiOperation::scatter, .destination = output.data_ptr(),
          .count = mpi_count(output.nbytes()), .root = root}, outputs);
    TORCH_CHECK(inputs.size() == 1 && inputs.front().size() == static_cast<size_t>(getSize()),
                "MPI scatter root requires one tensor per rank");
    for (const auto& input : inputs.front()) {
      check_operand(input, output.scalar_type());
      TORCH_CHECK(input.sizes() == output.sizes(), "MPI scatter input and output shapes differ");
    }
    // c10d presents separate tensor storages. This compatibility operation is
    // eager; the root owns this assembled buffer until MPI releases it.
    auto packed = at::stack(inputs.front());
    return start(c10d::OpType::SCATTER, MpiCollective{
        .operation = MpiOperation::scatter, .source = packed.const_data_ptr(),
        .destination = output.data_ptr(), .count = mpi_count(output.nbytes()), .root = root},
        outputs, {packed});
  }

  WorkPtr alltoall_base(Tensor& output, Tensor& input, std::vector<int64_t>& output_splits,
                       std::vector<int64_t>& input_splits, const c10d::AllToAllOptions&) override {
    check_operand(input, output.scalar_type());
    check_operand(output, input.scalar_type());
    MpiCollective spec{.operation = MpiOperation::all_to_all_v, .source = input.const_data_ptr(),
                       .destination = output.data_ptr()};
    byte_splits(input, input_splits, getSize(), spec.send_counts, spec.send_offsets);
    byte_splits(output, output_splits, getSize(), spec.receive_counts, spec.receive_offsets);
    return start(c10d::OpType::ALLTOALL_BASE, std::move(spec), {output}, {input});
  }

  // Only call with a count fixed by the communicator's cold graph plan.
  WorkPtr all_to_all_equal(const Tensor& output, const Tensor& input, int64_t peer_bytes) {
    check_operand(input, output.scalar_type());
    check_operand(output, input.scalar_type());
    const auto bytes = input.nbytes();
    const auto peers = static_cast<size_t>(getSize());
    TORCH_CHECK(peer_bytes > 0 && peer_bytes <= INT_MAX && bytes == output.nbytes() &&
                bytes % peers == 0 && bytes / peers == static_cast<size_t>(peer_bytes),
                "MPI AllToAll operands changed their prepared byte count");
    const auto source = reinterpret_cast<uintptr_t>(input.const_data_ptr());
    const auto destination = reinterpret_cast<uintptr_t>(output.data_ptr());
    TORCH_CHECK((source < destination ? destination - source : source - destination) >= bytes,
                "MPI AllToAll requires disjoint input and output buffers");
    return start(c10d::OpType::ALLTOALL_BASE, MpiCollective{
        .operation = MpiOperation::all_to_all, .source = input.const_data_ptr(),
        .destination = output.data_ptr(), .count = static_cast<int>(peer_bytes)}, {output}, {input});
  }

  WorkPtr send(std::vector<Tensor>& tensors, int peer, int tag) override {
    return point_to_point(c10d::OpType::SEND, one(tensors), peer, tag, true);
  }

  WorkPtr recv(std::vector<Tensor>& tensors, int peer, int tag) override {
    return point_to_point(c10d::OpType::RECV, one(tensors), peer, tag, false);
  }

private:
  void reap_completed() {
    while (!pending_.empty()) {
      if (!pending_.front()->batch->ready()) {
        if (pending_.size() > 1) {
          // MPI may finish later batches first. Move the stalled retention
          // record aside so the next submission can reclaim completed operands.
          pending_.push_back(std::move(pending_.front()));
          pending_.pop_front();
        }
        return;
      }
      pending_.front()->release_operands();
      pending_.pop_front();
    }
  }

  WorkPtr enqueue(MpiProgress& engine, c10d::OpType type, std::unique_ptr<MpiBatch> batch,
                  std::vector<Tensor> outputs, std::vector<Tensor> inputs) {
    reap_completed();
    std::shared_ptr<InFlight> active;
    if (batch) {
      active = std::make_shared<InFlight>();
      active->wait_lifetime = wait_lifetime_;
      active->batch = std::move(batch);
      active->operands = std::move(inputs);
      active->operands.insert(active->operands.end(), outputs.begin(), outputs.end());
    }
    auto request = c10::make_intrusive<MpiWork>(getRank(), type, active, std::move(outputs));
    if (active) {
      pending_.push_back(active);
      try {
        engine.submit(*active->batch);
      } catch (...) {
        pending_.pop_back();
        throw;
      }
    }
    return request;
  }

  WorkPtr start(c10d::OpType type, MpiCollective spec,
                std::vector<Tensor> outputs = {}, std::vector<Tensor> inputs = {}) {
    std::lock_guard lock(mutex_);
    TORCH_CHECK(collective_, "the MPI process group is closed");
    return enqueue(*collective_, type, collective_->prepare(std::move(spec)),
                   std::move(outputs), std::move(inputs));
  }

  WorkPtr point_to_point(c10d::OpType type, const Tensor& tensor, int peer, int tag, bool sending) {
    std::lock_guard lock(mutex_);
    TORCH_CHECK(collective_, "the MPI process group is closed");
    auto* address = tensor.numel() ? tensor.data_ptr() : &empty_;
    const MpiTransfer transfer{.peer = peer, .tag = tag, .bytes = tensor.nbytes(),
                               .source = sending ? address : nullptr,
                               .destination = sending ? nullptr : address};
    return enqueue(*collective_, type, collective_->prepare(std::span(&transfer, 1)),
                   sending ? std::vector<Tensor>{} : std::vector<Tensor>{tensor},
                   sending ? std::vector<Tensor>{tensor} : std::vector<Tensor>{});
  }

  WorkPtr exchange_lists(c10d::OpType type, const std::vector<Tensor>& outputs,
                         const std::vector<Tensor>& inputs, const Tensor* broadcast_input) {
    const auto peers = getSize();
    const auto rank = getRank();
    TORCH_CHECK(outputs.size() == static_cast<size_t>(peers) &&
                (broadcast_input || inputs.size() == outputs.size()), "invalid MPI peer tensor list");
    const auto dtype = inputs.front().scalar_type();
    for (const auto& tensor : inputs) check_operand(tensor, dtype);
    for (const auto& tensor : outputs) check_operand(tensor, dtype);
    const auto& local = broadcast_input ? *broadcast_input : inputs[rank];
    TORCH_CHECK(local.nbytes() == outputs[rank].nbytes(), "MPI self-transfer byte counts disagree");

    std::lock_guard lock(mutex_);
    TORCH_CHECK(lists_, "the MPI process group is closed");
    std::vector<MpiTransfer> transfers;
    transfers.reserve(2 * (peers - 1));
    // List operations use a private MPI matching context isolated from user
    // tags. Each peer posts its ordered receives first, then ordered sends.
    for (int peer = 0; peer < peers; ++peer) {
      const auto& output = outputs[peer];
      if (peer != rank && output.numel()) transfers.push_back({.peer = peer, .tag = 0, .bytes = output.nbytes(),
          .destination = output.data_ptr()});
    }
    for (int peer = 0; peer < peers; ++peer) {
      const auto& input = broadcast_input ? *broadcast_input : inputs[peer];
      if (peer != rank && input.numel()) transfers.push_back({.peer = peer, .tag = 0, .bytes = input.nbytes(),
          .source = input.const_data_ptr()});
    }
    auto batch = transfers.empty() ? nullptr : lists_->prepare(transfers);
    if (local.nbytes() && local.const_data_ptr() != outputs[rank].const_data_ptr())
      std::memmove(outputs[rank].data_ptr(), local.const_data_ptr(), local.nbytes());
    return enqueue(*lists_, type, std::move(batch), outputs, inputs);
  }

  std::shared_ptr<MpiSession> session_;
  std::unique_ptr<MpiProgress> collective_, lists_, relay_;
  std::vector<int> members_, relay_domains_;
  std::vector<std::pair<size_t,size_t>> relay_bands_;
  size_t relay_window_ = 0;
  std::mutex mutex_;
  std::deque<std::shared_ptr<InFlight>> pending_;
  std::shared_ptr<std::shared_mutex> wait_lifetime_ = std::make_shared<std::shared_mutex>();
  std::byte empty_{};
};

WorkPtr all_to_all_equal(const Tensor& output, const Tensor& input,
                        const c10::intrusive_ptr<c10d::ProcessGroup>& group, int64_t peer_bytes) {
  auto backend = group->getBackend(c10::DeviceType::CPU);
  auto* mpi = dynamic_cast<MpiBackend*>(backend.get());
  TORCH_CHECK(mpi, "prepared fixed-count AllToAll requires a Vecops MPI group");
  return mpi->all_to_all_equal(output, input, peer_bytes);
}

TORCH_LIBRARY_FRAGMENT(vecops_comm, module) {
  module.def("_mpi_all_to_all_equal(Tensor(a!) output, Tensor input, "
             "__torch__.torch.classes.c10d.ProcessGroup group, int peer_bytes) "
             "-> __torch__.torch.classes.c10d.Work");
}

TORCH_LIBRARY_IMPL(vecops_comm, CPU, module) {
  module.impl("_mpi_all_to_all_equal", TORCH_FN(all_to_all_equal));
}

} // namespace

void register_mpi_backend(pybind11::module_& module) {
  namespace py = pybind11;
  py::class_<MpiSession, std::shared_ptr<MpiSession>>(module, "MpiSession")
      .def(py::init<std::shared_ptr<ProgressExecutor>>(), py::call_guard<py::gil_scoped_release>())
      .def_readonly("rank", &MpiSession::rank)
      .def_readonly("size", &MpiSession::size)
      .def("finalize", &MpiSession::finalize, py::call_guard<py::gil_scoped_release>())
      .def("abort", &MpiSession::abort, py::call_guard<py::gil_scoped_release>())
      .def("share_store_address", &MpiSession::share_store_address, py::call_guard<py::gil_scoped_release>());
  py::class_<MpiBackend,c10d::Backend,c10::intrusive_ptr<MpiBackend>>(module, "MpiBackend")
      .def("configure_broadcast_relay", &MpiBackend::configure_broadcast_relay,
           py::call_guard<py::gil_scoped_release>())
      .def("all_gatherv", &MpiBackend::all_gatherv, py::call_guard<py::gil_scoped_release>());
  module.def("mpi_backend", [](std::shared_ptr<MpiSession> session, int rank, int size,
                               std::vector<int> members) {
    return c10::make_intrusive<MpiBackend>(std::move(session), rank, size, std::move(members));
  }, py::call_guard<py::gil_scoped_release>());
}

} // namespace vecops::comm::torch_bridge
