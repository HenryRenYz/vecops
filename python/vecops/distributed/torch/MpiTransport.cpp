// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "Transport.h"
#include "vecops/comm/MpiProgress.h"
#include "vecops/comm/Progress.h"

#include <mpi.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace vecops::comm::torch_bridge {
namespace py = pybind11;

namespace {

void check(int result, const char* operation) {
  if (result != MPI_SUCCESS) throw std::runtime_error(operation);
}

bool trace_enabled() {
  const char* setting = std::getenv("VECOPS_COMM_TRACE");
  return setting && std::string_view(setting) == "1";
}

class MpiRequest final : public RemoteRequest {
  friend class MpiTransport;
  std::unique_ptr<MpiBatch> batch_;
  std::shared_ptr<void> lifetime_;
public:
  MpiRequest(std::unique_ptr<MpiBatch> batch, std::shared_ptr<void> lifetime)
      : batch_(std::move(batch)), lifetime_(std::move(lifetime)) {}
  bool ready() const noexcept override { return batch_->ready(); }
  bool wait_until(std::chrono::steady_clock::time_point deadline) noexcept override {
    return batch_->wait_until(deadline);
  }
};

class MpiTransport final : public RemoteTransport {
  const int rank_, context_;
  const bool trace_;
  const std::vector<int> hosts_;
  const std::vector<int> members_;
  const std::shared_ptr<ProgressExecutor> owner_;
  const std::chrono::milliseconds timeout_;
  MpiProgress mpi_;
  MpiProgress messages_;
  std::mutex mutex_;
  std::deque<std::shared_ptr<MpiRequest>> pending_;

public:
  MpiTransport(std::shared_ptr<ProgressExecutor> owner, std::vector<int> members,
               std::vector<int> hosts, int rank, int context, std::chrono::milliseconds timeout)
      : rank_(rank), context_(context), trace_(trace_enabled()), hosts_(std::move(hosts)),
        members_(std::move(members)), owner_(std::move(owner)), timeout_(timeout),
        mpi_(*owner_, members_, context, 64, std::max<size_t>(512, 32 * members_.size())),
        messages_(*owner_, members_, context, 64, 512) {
    if (mpi_.rank() != rank_ || hosts_.size() != members_.size() ||
        std::any_of(hosts_.begin(), hosts_.end(), [](int host) { return host < 0; }))
      throw std::invalid_argument("invalid VecOps MPI group placement");
  }

  ~MpiTransport() override {
    drain();
  }

  int tag_upper_bound() const noexcept override { return mpi_.tag_upper_bound(); }
  Profile profile() const noexcept override {
    const auto a=mpi_.profile(), b=messages_.profile();
    return {a.post_calls+b.post_calls,a.post_ns+b.post_ns,a.poll_calls+b.poll_calls,
            a.poll_ns+b.poll_ns,a.completions+b.completions};
  }
  bool cross_host_peer(int peer) const noexcept {
    return peer>=0 && static_cast<size_t>(peer)<hosts_.size() && hosts_[peer]!=hosts_[rank_];
  }

  bool graph_payload_qualified(const GraphPayload& payload) const noexcept override {
    // MPI_BYTE specifies a contiguous range. It does not constrain MPI's
    // payload protocol or certify that a registration failure cannot copy.
    return payload.bytes==0 && cross_host_peer(payload.peer);
  }

private:
  enum class Channel { plan, user, consensus };

  std::shared_ptr<RemoteRequest> submit(std::span<const RemoteTransfer> descriptors,
                                       std::shared_ptr<void> lifetime,
                                       Channel channel, bool owner_visit) {
    auto& engine = channel==Channel::user ? messages_ : mpi_;
    std::vector<MpiTransfer> transfers;
    for (const auto& d : descriptors) {
      if (!cross_host_peer(d.peer))
        throw std::invalid_argument("VecOps MPI transport accepts only known cross-host peers");
      if ((d.source == nullptr) == (d.destination == nullptr))
        throw std::invalid_argument("VecOps MPI transfer requires precisely one operand");
      if (owner_->dedicated() && channel!=Channel::consensus && !graph_payload_qualified(d.payload()))
        throw std::invalid_argument(d.source
            ? "MPI provider does not qualify transfer-only send on the dedicated communication owner"
            : "MPI provider does not qualify transfer-only receive on the dedicated communication owner");
      for (std::size_t first = 0; first < d.bytes || (d.bytes == 0 && first == 0);) {
        const auto count = std::min(d.bytes - first, static_cast<std::size_t>(INT_MAX));
        const auto* from = static_cast<const std::byte*>(d.source);
        auto* to = static_cast<std::byte*>(d.destination);
        transfers.push_back({.peer=d.peer, .tag=d.tag, .bytes=count,
                             .source=from ? from + first : nullptr,
                             .destination=to ? to + first : nullptr});
        if (!count) break;
        first += count;
      }
    }
    auto request = std::make_shared<MpiRequest>(engine.prepare(transfers),std::move(lifetime));
    if (owner_visit) {
      if (!enqueue(engine,request,true)) return {};
    } else {
      if (!owner_->dedicated() && !owner_->on_owner())
        throw std::logic_error("caller-driven MPI requires the initialization thread");
      const auto deadline=std::chrono::steady_clock::now()+timeout_;
      while (!enqueue(engine,request,false)) {
        if (std::chrono::steady_clock::now()>=deadline) engine.abort();
        if (owner_->dedicated()) std::this_thread::yield();
        else owner_->progress_once();
      }
      if (!owner_->dedicated()) owner_->progress_once();
    }
    if (trace_) {
      for (const auto& descriptor : descriptors) {
        const size_t chunks = descriptor.bytes ? 1 + (descriptor.bytes - 1) / INT_MAX : 1;
        std::fprintf(stderr, "[vecops-mpi] phase=queued context=%d channel=%s world_rank=%d world_peer=%d "
                             "host=%d peer_host=%d io=%s tag=%d bytes=%zu requests=%zu\n",
                     context_, channel==Channel::consensus ? "control" :
                         channel==Channel::user ? "user" : "plan",
                     members_[rank_], members_[descriptor.peer],
                     hosts_[rank_], hosts_[descriptor.peer], descriptor.source ? "send" : "recv",
                     descriptor.tag, descriptor.bytes, chunks);
      }
    }
    return request;
  }

  bool enqueue(MpiProgress& engine,const std::shared_ptr<MpiRequest>& request,bool owner_visit) {
    std::unique_lock lock(mutex_,std::defer_lock);
    if (owner_visit) {
      if (!lock.try_lock()) return false;
    } else {
      lock.lock();
    }
    std::erase_if(pending_,[](const auto& active) {return active->ready();});
    pending_.push_back(request);
    if (engine.try_submit(*request->batch_)) return true;
    pending_.pop_back();
    return false;
  }

public:
  bool agree(std::span<const int> representatives, int tag, bool value) override {
    const uint8_t vote=value;
    std::vector<uint8_t> votes(representatives.size(),1);
    std::vector<RemoteTransfer> transfers;
    for (size_t i=0;i<representatives.size();++i) {
      const auto peer=representatives[i];
      if (peer==rank_) continue;
      transfers.push_back({peer,tag,1,nullptr,&votes[i]});
      transfers.push_back({peer,tag,1,&vote,nullptr});
    }
    auto request=submit(transfers,{},Channel::consensus,false);
    if (!request->wait_until(std::chrono::steady_clock::now()+timeout_)) abort();
    return vote && std::all_of(votes.begin(),votes.end(),[](uint8_t received) {return received==1;});
  }

  std::shared_ptr<RemoteRequest> start(std::span<const RemoteTransfer> descriptors,
                                      std::shared_ptr<void> lifetime,
                                      bool user_message) override {
    return submit(descriptors,std::move(lifetime),user_message ? Channel::user : Channel::plan,false);
  }

  std::shared_ptr<RemoteRequest> try_start(const RemoteTransfer& transfer) override {
    return submit(std::span(&transfer,1),{},Channel::plan,true);
  }

  void drain() override {
    std::lock_guard lock(mutex_);
    const auto deadline = std::chrono::steady_clock::now() + timeout_;
    for (auto& request : pending_)
      if (!request->wait_until(deadline)) mpi_.abort();
    pending_.clear();
  }

  [[noreturn]] void abort() override { mpi_.abort(); }
};

class MpiSession {
  std::shared_ptr<ProgressExecutor> owner_;
  std::thread::id main_thread_;
  bool finalized_ = false;
  const bool trace_ = trace_enabled();
  int rank_ = -1;
  int size_ = 0;
  int context_limit_ = 0;
  std::vector<std::weak_ptr<RemoteTransport>> groups_;
  std::vector<std::string> rank_hosts_;

public:
  explicit MpiSession(std::shared_ptr<ProgressExecutor> owner)
      : owner_(std::move(owner)), main_thread_(std::this_thread::get_id()) {
    int initialized = 0;
    check(MPI_Initialized(&initialized), "MPI_Initialized failed");
    if (initialized) throw std::logic_error("VecOps must initialize MPI before another runtime");

    const int required = owner_->dedicated() ? MPI_THREAD_SERIALIZED : MPI_THREAD_FUNNELED;
    int granted = MPI_THREAD_SINGLE;
    check(MPI_Init_thread(nullptr, nullptr, required, &granted), "MPI_Init_thread failed");
    try {
      if (granted < required) throw std::runtime_error("MPI does not provide the requested owner thread mode");
      check(MPI_Comm_rank(MPI_COMM_WORLD, &rank_), "MPI_Comm_rank failed");
      check(MPI_Comm_size(MPI_COMM_WORLD, &size_), "MPI_Comm_size failed");
      int found = 0;
      int* limit = nullptr;
      check(MPI_Comm_get_attr(MPI_COMM_WORLD, MPI_TAG_UB, &limit, &found), "MPI_TAG_UB query failed");
      if (!found || !limit || *limit < 1) throw std::runtime_error("MPI does not report a valid tag limit");
      context_limit_ = *limit;
    } catch (...) {
      MPI_Abort(MPI_COMM_WORLD, 1);
      throw;
    }
  }

  int rank() const noexcept { return rank_; }
  int size() const noexcept { return size_; }
  int context_limit() const noexcept { return context_limit_; }

  void bind_rank_hosts(std::vector<std::string> hosts) {
    if (finalized_ || !rank_hosts_.empty() || hosts.size() != static_cast<std::size_t>(size_) ||
        std::any_of(hosts.begin(), hosts.end(), [](const auto& host) { return host.empty(); }))
      throw std::logic_error("invalid VecOps launcher host roster");
    rank_hosts_ = std::move(hosts);
  }

  std::vector<std::string> exchange_host_records(std::vector<int> representatives, int rank,
                                                  int context, std::string own_record,
                                                  std::int64_t timeout_ms) {
    if (finalized_ || rank_hosts_.empty() || representatives.size() < 2 ||
        rank < 0 || static_cast<std::size_t>(rank) >= representatives.size() ||
        representatives[rank] != rank_ || context < 0 || context > context_limit_ ||
        own_record.size() > INT_MAX || timeout_ms <= 0)
      throw std::invalid_argument("invalid VecOps MPI bootstrap request");
    std::unordered_set<std::string_view> hosts;
    for (const int peer : representatives) {
      if (peer < 0 || peer >= size_ || !hosts.insert(rank_hosts_[peer]).second)
        throw std::invalid_argument("VecOps bootstrap requires distinct physical hosts");
    }

    const auto participants = representatives.size();
    MpiProgress exchange(*owner_, representatives, context, 2,
                         std::max<std::size_t>(1, 2 * (participants - 1)));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    std::vector<std::uint64_t> lengths(participants, 0);
    lengths[rank] = own_record.size();
    std::vector<MpiTransfer> requests;
    requests.reserve(2 * (participants - 1));
    const auto run = [&] {
      auto batch = exchange.prepare(requests);
      exchange.submit(*batch);
      if (!batch->wait_until(deadline)) exchange.abort();
      requests.clear();
    };
    for (std::size_t peer = 0; peer < participants; ++peer)
      if (peer != static_cast<std::size_t>(rank))
        requests.push_back({.peer=static_cast<int>(peer), .tag=0, .bytes=sizeof(std::uint64_t),
                            .destination=&lengths[peer]});
    for (std::size_t peer = 0; peer < participants; ++peer)
      if (peer != static_cast<std::size_t>(rank))
        requests.push_back({.peer=static_cast<int>(peer), .tag=0, .bytes=sizeof(std::uint64_t),
                            .source=&lengths[rank]});
    run();

    std::vector<std::string> records(participants);
    records[rank] = std::move(own_record);
    for (std::size_t peer = 0; peer < participants; ++peer) {
      if (peer == static_cast<std::size_t>(rank)) continue;
      if (lengths[peer] > INT_MAX) exchange.abort();
      records[peer].resize(static_cast<std::size_t>(lengths[peer]));
      requests.push_back({.peer=static_cast<int>(peer), .tag=1, .bytes=records[peer].size(),
                          .destination=records[peer].data()});
    }
    for (std::size_t peer = 0; peer < participants; ++peer)
      if (peer != static_cast<std::size_t>(rank))
        requests.push_back({.peer=static_cast<int>(peer), .tag=1, .bytes=records[rank].size(),
                            .source=records[rank].data()});
    run();
    if (trace_) {
      for (std::size_t peer = 0; peer < participants; ++peer) {
        if (peer == static_cast<std::size_t>(rank)) continue;
        std::fprintf(stderr, "[vecops-mpi] phase=bootstrap context=%d world_rank=%d world_peer=%d "
                             "sent_bytes=%zu recv_bytes=%zu\n",
                     context, rank_, representatives[peer], records[rank].size(), records[peer].size());
      }
    }
    return records;
  }

  std::shared_ptr<RemoteTransport> group(std::vector<int> members, int rank, int context,
                                        std::int64_t timeout_ms) {
    if (finalized_ || rank_hosts_.empty() || context < 0 || context > context_limit_ || timeout_ms <= 0 ||
        rank < 0 || static_cast<std::size_t>(rank) >= members.size() || members[rank] != rank_)
      throw std::logic_error("invalid VecOps MPI matching context");
    std::unordered_map<std::string_view, int> host_ids;
    std::vector<int> hosts;
    hosts.reserve(members.size());
    for (const int peer : members) {
      if (peer < 0 || peer >= size_) throw std::invalid_argument("invalid VecOps MPI group member");
      hosts.push_back(host_ids.try_emplace(rank_hosts_[peer], static_cast<int>(host_ids.size())).first->second);
    }
    if (host_ids.size() <= 1) throw std::invalid_argument("host-local groups cannot create an MPI transport");
    auto remote = std::make_shared<MpiTransport>(owner_, std::move(members), std::move(hosts), rank, context,
                                                  std::chrono::milliseconds(timeout_ms));
    std::erase_if(groups_, [](const auto& group) { return group.expired(); });
    groups_.push_back(remote);
    return remote;
  }

  void finalize() {
    if (std::this_thread::get_id() != main_thread_)
      throw std::logic_error("Finalize VecOps MPI on its initialization thread");
    if (std::any_of(groups_.begin(), groups_.end(), [](const auto& group) { return !group.expired(); }))
      throw std::logic_error("Destroy all VecOps transport groups before finalizing MPI");
    if (finalized_) return;
    check(MPI_Finalize(), "MPI_Finalize failed");
    finalized_ = true;
  }

  [[noreturn]] void abort() {
    owner_->on_owner_thread([] { MPI_Abort(MPI_COMM_WORLD, 1); });
    std::terminate();
  }
};

} // namespace

void register_mpi_transport(py::module_& module) {
  py::class_<MpiSession, std::shared_ptr<MpiSession>>(module, "MpiSession")
      .def(py::init<std::shared_ptr<ProgressExecutor>>(), py::call_guard<py::gil_scoped_release>())
      .def_property_readonly("rank", &MpiSession::rank)
      .def_property_readonly("size", &MpiSession::size)
      .def_property_readonly("context_limit", &MpiSession::context_limit)
      .def("finalize", &MpiSession::finalize, py::call_guard<py::gil_scoped_release>())
      .def("abort", &MpiSession::abort, py::call_guard<py::gil_scoped_release>())
      .def("bind_rank_hosts", &MpiSession::bind_rank_hosts)
      .def("exchange_host_records", &MpiSession::exchange_host_records, py::call_guard<py::gil_scoped_release>())
      .def("group", &MpiSession::group, py::call_guard<py::gil_scoped_release>());
}

} // namespace vecops::comm::torch_bridge
