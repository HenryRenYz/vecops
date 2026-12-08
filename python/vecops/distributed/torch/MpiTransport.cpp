// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "Transport.h"
#include "vecops/comm/MpiProgress.h"
#include "vecops/comm/Progress.h"

#include <mpi.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <atomic>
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

using WireContract = std::array<std::uint64_t,2>;

class TypedMpiRequest final : public RemoteRequest {
  friend class MpiTransport;
  const std::shared_ptr<ProgressExecutor> owner_;
  const RemoteTransfer transfer_;
  const std::shared_ptr<void> lifetime_;
  const WireContract expected_;
  WireContract received_{};
  std::byte empty_discard_{};
  std::unique_ptr<std::byte[]> discarded_;
  std::unique_ptr<MpiBatch> header_, payload_;
  std::weak_ptr<TypedMpiRequest> preceding_;
  bool header_posted_ = false;
  bool receive_checked_ = false;
  std::atomic<bool> payload_posted_{false};

public:
  TypedMpiRequest(std::shared_ptr<ProgressExecutor> owner, RemoteTransfer transfer,
                  std::uint64_t scalar_type, std::shared_ptr<void> lifetime)
      : owner_(std::move(owner)), transfer_(transfer), lifetime_(std::move(lifetime)),
        expected_{transfer.bytes,scalar_type} {}

  bool ready() const noexcept override {
    return payload_posted_.load(std::memory_order_acquire) && payload_->ready() && header_->ready();
  }
  bool wait_until(std::chrono::steady_clock::time_point deadline) noexcept override {
    while (!ready() && std::chrono::steady_clock::now()<deadline) {
      if (owner_->on_owner()) owner_->progress_once();
      else std::this_thread::yield();
    }
    return ready();
  }
  void check() const override {
    if (!ready())
      throw std::logic_error("MPI point-to-point contract checked before completion");
    if (transfer_.destination && received_!=expected_) {
      throw std::runtime_error("VecOps MPI point-to-point dtype or size mismatch from peer "+
          std::to_string(transfer_.peer)+" tag "+std::to_string(transfer_.tag)+
          ": expected "+std::to_string(expected_[0])+" bytes (type "+std::to_string(expected_[1])+
          "), received "+std::to_string(received_[0])+" bytes (type "+std::to_string(received_[1])+")");
    }
  }
};

class MpiTransport final : public RemoteTransport, private ProgressSource {
  static constexpr std::size_t plan_ingress_slots = 64;
  const int rank_, context_;
  const bool trace_;
  const std::vector<int> hosts_;
  const std::vector<int> members_;
  const std::shared_ptr<ProgressExecutor> owner_;
  const std::chrono::milliseconds timeout_;
  MpiProgress mpi_;
  MpiProgress messages_;
  MpiProgress contracts_;
  std::mutex mutex_;
  std::deque<std::shared_ptr<MpiRequest>> pending_;
  std::deque<std::shared_ptr<TypedMpiRequest>> typed_;
  std::weak_ptr<TypedMpiRequest> discarding_;
  std::atomic<bool> typed_pending_{false};

public:
  MpiTransport(std::shared_ptr<ProgressExecutor> owner, std::vector<int> members,
               std::vector<int> hosts, int rank, int context, std::chrono::milliseconds timeout)
      : rank_(rank), context_(context), trace_(trace_enabled()), hosts_(std::move(hosts)),
        members_(std::move(members)), owner_(std::move(owner)), timeout_(timeout),
        mpi_(*owner_, members_, context, plan_ingress_slots, std::max<size_t>(512, 32 * members_.size())),
        messages_(*owner_, members_, context, 64, 512),
        contracts_(*owner_, members_, context, 64, 512) {
    if (mpi_.rank() != rank_ || hosts_.size() != members_.size() ||
        std::any_of(hosts_.begin(), hosts_.end(), [](int host) { return host < 0; }))
      throw std::invalid_argument("invalid VecOps MPI group placement");
    owner_->attach(*this);
  }

  ~MpiTransport() override {
    drain();
    owner_->detach(*this);
  }

  int tag_upper_bound() const noexcept override { return mpi_.tag_upper_bound(); }
  Profile profile() const noexcept override {
    const auto a=mpi_.profile(), b=messages_.profile(), c=contracts_.profile();
    return {a.post_calls+b.post_calls+c.post_calls,a.post_ns+b.post_ns+c.post_ns,
            a.poll_calls+b.poll_calls+c.poll_calls,a.poll_ns+b.poll_ns+c.poll_ns,
            a.completions+b.completions+c.completions};
  }
  bool cross_host_peer(int peer) const noexcept {
    return peer>=0 && static_cast<size_t>(peer)<hosts_.size() && hosts_[peer]!=hosts_[rank_];
  }

private:
  enum class Channel { plan, user, consensus };

  void check_descriptor(const RemoteTransfer& descriptor) const {
    if (!cross_host_peer(descriptor.peer))
      throw std::invalid_argument("VecOps MPI transport accepts only known cross-host peers");
    if ((descriptor.source == nullptr) == (descriptor.destination == nullptr))
      throw std::invalid_argument("VecOps MPI transfer requires precisely one operand");
  }

  static void append_transfers(const RemoteTransfer& descriptor, std::vector<MpiTransfer>& transfers) {
    const auto* source = static_cast<const std::byte*>(descriptor.source);
    auto* destination = static_cast<std::byte*>(descriptor.destination);
    for (std::size_t first = 0;;) {
      const auto count = std::min(descriptor.bytes-first,static_cast<std::size_t>(INT_MAX));
      transfers.push_back({.peer=descriptor.peer,.tag=descriptor.tag,.bytes=count,
                           .source=source ? source+first : nullptr,
                           .destination=destination ? destination+first : nullptr});
      first += count;
      if (first==descriptor.bytes) break;
    }
  }

  void trace_transfer(const RemoteTransfer& descriptor, Channel channel) const {
    if (!trace_) return;
    const size_t chunks = descriptor.bytes ? 1+(descriptor.bytes-1)/INT_MAX : 1;
    std::fprintf(stderr, "[vecops-mpi] phase=queued context=%d channel=%s world_rank=%d world_peer=%d "
                         "host=%d peer_host=%d io=%s tag=%d bytes=%zu requests=%zu\n",
                 context_, channel==Channel::consensus ? "control" :
                     channel==Channel::user ? "user" : "plan",
                 members_[rank_], members_[descriptor.peer],
                 hosts_[rank_], hosts_[descriptor.peer], descriptor.source ? "send" : "recv",
                 descriptor.tag, descriptor.bytes, chunks);
  }

  std::unique_ptr<MpiBatch> prepare_batch(MpiProgress& engine, std::span<const RemoteTransfer> descriptors) {
    if (descriptors.size() == 1 && descriptors.front().bytes <= INT_MAX) {
      const auto& d = descriptors.front();
      check_descriptor(d);
      const MpiTransfer transfer{d.peer,d.tag,d.bytes,d.source,d.destination};
      return engine.prepare(std::span(&transfer,1));
    }
    std::vector<MpiTransfer> transfers;
    for (const auto& d : descriptors) {
      check_descriptor(d);
      append_transfers(d,transfers);
    }
    return engine.prepare(transfers);
  }

  std::shared_ptr<RemoteRequest> submit(std::span<const RemoteTransfer> descriptors,
                                       std::shared_ptr<void> lifetime,
                                       Channel channel, bool owner_visit) {
    auto& engine = channel==Channel::user ? messages_ : mpi_;
    auto request = std::make_shared<MpiRequest>(prepare_batch(engine,descriptors),std::move(lifetime));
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
    if (trace_) for (const auto& descriptor : descriptors) trace_transfer(descriptor,channel);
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

  std::unique_ptr<MpiBatch> prepare_user_payload(const RemoteTransfer& transfer) {
    std::vector<MpiTransfer> transfers;
    append_transfers(transfer,transfers);
    return messages_.prepare(transfers);
  }

  void prepare_receive(TypedMpiRequest& request) {
    auto transfer=request.transfer_;
    if (request.received_!=request.expected_) {
      const auto bytes=request.received_[0];
      // MPI cannot deliver just part of an individual message. The
      // exceptional drain is bounded in memory and one at a time per group.
      constexpr std::uint64_t max_rejected_bytes=64u<<20;
      if (bytes>max_rejected_bytes) {
        std::fprintf(stderr,"VecOps MPI cannot safely drain a rejected point-to-point payload "
                            "from peer %d tag %d (%llu bytes)\n",
                     transfer.peer,transfer.tag,static_cast<unsigned long long>(bytes));
        abort();
      }
      transfer.bytes=static_cast<std::size_t>(bytes);
      // Drain the peer's exact payload, including rendezvous sends. No MPI
      // truncation is required and user storage remains completely untouched.
      if (transfer.bytes) {
        request.discarded_=std::make_unique_for_overwrite<std::byte[]>(transfer.bytes);
        transfer.destination=request.discarded_.get();
      } else {
        transfer.destination=&request.empty_discard_;
      }
      request.payload_=prepare_user_payload(transfer);
    }
    request.receive_checked_=true;
  }

  void retire_typed() {
    std::erase_if(typed_,[](const auto& request) {
      if (!request->ready()) return false;
      request->discarded_.reset();
      return true;
    });
  }

  ProgressResult advance(std::size_t budget) noexcept override {
    if (!typed_pending_.load(std::memory_order_acquire)) return {};
    std::unique_lock lock(mutex_,std::try_to_lock);
    if (!lock.owns_lock()) return {false,true};
    bool progressed=false;
    bool headers_open=true, payloads_open=true;
    try {
      retire_typed();
      for (const auto& request : typed_) {
        if (!budget) break;
        if (!request->header_posted_ && headers_open) {
          headers_open=contracts_.try_submit(*request->header_);
          if (headers_open) {
            request->header_posted_=true;
            progressed=true;
            --budget;
          }
        }
        if (!budget || !payloads_open || !request->header_posted_ ||
            request->payload_posted_.load(std::memory_order_relaxed))
          continue;
        // A later contract on the same directional stream can complete
        // first. Posting data by remote readiness alone would swap messages.
        if (const auto prior=request->preceding_.lock();
            prior && !prior->payload_posted_.load(std::memory_order_relaxed))
          continue;
        if (request->transfer_.destination && !request->receive_checked_) {
          if (!request->header_->ready()) continue;
          if (request->received_!=request->expected_) {
            if (const auto other=discarding_.lock(); other && !other->ready()) continue;
            discarding_=request;
          }
          prepare_receive(*request);
        }
        payloads_open=messages_.try_submit(*request->payload_);
        if (payloads_open) {
          request->payload_posted_.store(true,std::memory_order_release);
          progressed=true;
          --budget;
        }
      }
    } catch (const std::exception& error) {
      std::fprintf(stderr,"VecOps MPI point-to-point progress: %s\n",error.what());
      abort();
    }
    typed_pending_.store(!typed_.empty(),std::memory_order_release);
    return {progressed,!typed_.empty()};
  }

public:
  bool agree(std::span<const int> representatives, int tag, bool value,uint64_t signature) override {
    using Vote=std::array<uint64_t,2>;
    const Vote vote{signature,value};
    std::vector<Vote> votes(representatives.size(),vote);
    std::vector<RemoteTransfer> transfers;
    for (size_t i=0;i<representatives.size();++i) {
      const auto peer=representatives[i];
      if (peer==rank_) continue;
      transfers.push_back({peer,tag,sizeof(Vote),nullptr,&votes[i]});
      transfers.push_back({peer,tag,sizeof(Vote),&vote,nullptr});
    }
    auto request=submit(transfers,{},Channel::consensus,false);
    if (!request->wait_until(std::chrono::steady_clock::now()+timeout_)) abort();
    return value && std::all_of(votes.begin(),votes.end(),[&](const Vote& received) {return received==vote;});
  }

  std::shared_ptr<RemoteRequest> start(std::span<const RemoteTransfer> descriptors,
                                      std::shared_ptr<void> lifetime) override {
    return submit(descriptors,std::move(lifetime),Channel::plan,false);
  }

  bool agree_user_endpoints(std::span<const UserEndpoint> endpoints, int tag,
                            bool graph_payloads) override {
    using Record = std::array<std::uint64_t,4>;
    using Roster = std::array<std::uint64_t,2>;
    std::vector<std::vector<Record>> expected(members_.size()), incoming(members_.size());
    bool valid=true;
    for (const auto& edge : endpoints) {
      if (!cross_host_peer(edge.peer) || edge.tag<0 || edge.tag>tag_upper_bound() || !edge.scalar_type) {
        valid=false;
        continue;
      }
      expected[edge.peer].push_back({static_cast<std::uint64_t>(edge.tag),edge.bytes,
                                    edge.scalar_type,edge.sending});
    }
    std::vector<Roster> outgoing(members_.size()), offered(members_.size());
    std::vector<RemoteTransfer> exchanges;
    const auto deadline=std::chrono::steady_clock::now()+timeout_;
    const auto run=[&] {
      if (exchanges.empty()) return;
      auto request=submit(exchanges,{},Channel::consensus,false);
      if (!request->wait_until(deadline)) abort();
      exchanges.clear();
    };
    for (int peer=0; peer<static_cast<int>(members_.size()); ++peer) {
      if (!cross_host_peer(peer)) continue;
      outgoing[peer]={expected[peer].size(),graph_payloads};
      exchanges.push_back({peer,tag,sizeof(Roster),&outgoing[peer],nullptr});
      exchanges.push_back({peer,tag,sizeof(Roster),nullptr,&offered[peer]});
    }
    run();
    for (int peer=0; peer<static_cast<int>(members_.size()); ++peer) {
      if (!cross_host_peer(peer)) continue;
      valid &= offered[peer][1]==graph_payloads;
      if (offered[peer][0]>INT_MAX/sizeof(Record)) abort();
      incoming[peer].resize(offered[peer][0]);
      if (!expected[peer].empty())
        exchanges.push_back({peer,tag,expected[peer].size()*sizeof(Record),expected[peer].data(),nullptr});
      if (!incoming[peer].empty())
        exchanges.push_back({peer,tag,incoming[peer].size()*sizeof(Record),nullptr,incoming[peer].data()});
    }
    run();
    for (std::size_t peer=0;peer<expected.size();++peer) {
      for (auto& record : expected[peer]) record[3]^=1;
      std::sort(expected[peer].begin(),expected[peer].end());
      std::sort(incoming[peer].begin(),incoming[peer].end());
      valid &= expected[peer]==incoming[peer];
    }
    return valid;
  }

  std::shared_ptr<RemoteRequest> start_user(const RemoteTransfer& transfer,
      std::uint64_t scalar_type, std::shared_ptr<void> lifetime) override {
    check_descriptor(transfer);
    if (!owner_->dedicated() && !owner_->on_owner())
      throw std::logic_error("caller-driven MPI requires the initialization thread");
    if (!scalar_type)
      throw std::invalid_argument("MPI point-to-point requires a scalar type");
    auto request=std::make_shared<TypedMpiRequest>(owner_,transfer,scalar_type,std::move(lifetime));
    const MpiTransfer header{transfer.peer,transfer.tag,sizeof(WireContract),
        transfer.source ? &request->expected_ : nullptr,transfer.destination ? &request->received_ : nullptr};
    request->header_=contracts_.prepare(std::span(&header,1));
    request->payload_=prepare_user_payload(transfer);
    {
      std::lock_guard lock(mutex_);
      for (auto it=typed_.rbegin();it!=typed_.rend();++it) {
        const auto& previous=(*it)->transfer_;
        if (previous.peer==transfer.peer && previous.tag==transfer.tag &&
            bool(previous.source)==bool(transfer.source)) {
          request->preceding_=*it;
          break;
        }
      }
      typed_.push_back(request);
      typed_pending_.store(true,std::memory_order_release);
    }
    trace_transfer(transfer,Channel::user);
    owner_->notify();
    if (!owner_->dedicated()) {
      // The first visit feeds the two private queues, then the engines
      // issue their MPI calls. The send can advance during caller compute.
      owner_->progress_once();
      owner_->progress_once();
    }
    return request;
  }

  std::shared_ptr<RemoteRequest> start_prepared_user(
      const RemoteTransfer& transfer, std::shared_ptr<void> lifetime) override {
    return submit(std::span(&transfer,1),std::move(lifetime),Channel::user,false);
  }

  std::shared_ptr<RemoteRequest> try_start(const RemoteTransfer& transfer) override {
    return submit(std::span(&transfer,1),{},Channel::plan,true);
  }

  std::size_t try_start_many(std::span<const RemoteAdmission> admissions) override {
    if (admissions.empty()) return 0;
    if (admissions.size()==1) {
      auto& entry=admissions.front();
      if (entry.receipt) throw std::invalid_argument("MPI admission receipt is already bound");
      entry.receipt=try_start(entry.transfer);
      return entry.receipt ? 1 : 0;
    }
    std::unique_lock lock(mutex_,std::try_to_lock);
    if (!lock.owns_lock()) return 0;
    const auto count=std::min(admissions.size(),mpi_.submission_slots());
    if (!count) return 0;

    std::erase_if(pending_,[](const auto& active) {return active->ready();});
    const auto offset=pending_.size();
    std::array<MpiBatch*,plan_ingress_slots> batches;
    try {
      for (std::size_t i=0;i<count;++i) {
        const auto& entry=admissions[i];
        if (entry.receipt) throw std::invalid_argument("MPI admission receipt is already bound");
        auto batch=prepare_batch(mpi_,std::span(&entry.transfer,1));
        batches[i]=batch.get();
        pending_.push_back(std::make_shared<MpiRequest>(std::move(batch),nullptr));
      }
    } catch (...) {
      pending_.resize(offset);
      throw;
    }
    const auto accepted=mpi_.try_submit_prefix(std::span(batches).first(count));
    for (std::size_t i=0;i<accepted;++i) admissions[i].receipt=pending_[offset+i];
    pending_.resize(offset+accepted);
    lock.unlock();
    if (trace_) for (const auto& entry : admissions.first(accepted)) trace_transfer(entry.transfer,Channel::plan);
    return accepted;
  }

  void drain() override {
    const auto deadline = std::chrono::steady_clock::now() + timeout_;
    for (;;) {
      std::shared_ptr<RemoteRequest> request;
      {
        std::lock_guard lock(mutex_);
        std::erase_if(pending_,[](const auto& active) {return active->ready();});
        retire_typed();
        if (!pending_.empty()) request=pending_.front();
        else if (!typed_.empty()) request=typed_.front();
        else break;
      }
      if (!request->wait_until(deadline)) mpi_.abort();
    }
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
