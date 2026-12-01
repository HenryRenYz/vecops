// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include "vecops/comm/HostTransfers.h"
#include "vecops/comm/MpiProgress.h"
#include "vecops/comm/MpiSharedPlan.h"

#include <mpi.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace vc = vecops::comm;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

namespace {

void require(bool condition, const char* message) {
  if (condition) return;
  std::fprintf(stderr, "%s\n", message);
  MPI_Abort(MPI_COMM_WORLD, 1);
  std::abort();
}

void check(int result) {
  require(result == MPI_SUCCESS, "MPI call failed");
}

void pin(int cpu) {
  cpu_set_t mask;
  CPU_ZERO(&mask);
  CPU_SET(cpu, &mask);
  if (sched_setaffinity(0, sizeof(mask), &mask) != 0) {
    std::perror("sched_setaffinity");
    std::abort();
  }
}

std::vector<int> allowed_cpus() {
  cpu_set_t mask;
  if (sched_getaffinity(0, sizeof(mask), &mask) != 0) std::abort();
  std::vector<int> cpus;
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
    if (CPU_ISSET(cpu, &mask)) cpus.push_back(cpu);
  if (cpus.size() < 2) {
    std::fprintf(stderr, "The probe needs a distinct MPI CPU and producer CPU per rank\n");
    std::abort();
  }
  return cpus;
}

constexpr size_t max_payload = 64 << 20;
struct SharedProbe {
  std::atomic<bool> done{false};
  double seconds = 0;
  int failure = 0;
  static size_t bytes() { return 2 * vc::MpiSharedSlot::storage_bytes() + 2 * max_payload; }
  vc::MpiSharedSlot& slot() {
    auto* region = reinterpret_cast<std::byte*>(this);
    return *reinterpret_cast<vc::MpiSharedSlot*>(region + vc::MpiSharedSlot::storage_bytes());
  }
  std::span<std::byte> payload() {
    auto* region = reinterpret_cast<std::byte*>(this);
    return {region + 2 * vc::MpiSharedSlot::storage_bytes(), 2 * max_payload};
  }
};

struct Command {
  int rounds;
  bool wait_receive;
  uint8_t source_byte;
  uint8_t expected_byte;
};

bool read_command(int fd, Command& command) {
  size_t used = 0;
  auto* bytes = reinterpret_cast<char*>(&command);
  while (used < sizeof(command)) {
    const auto count = read(fd, bytes + used, sizeof(command) - used);
    if (count < 0 && errno == EINTR) continue;
    if (count <= 0) return false;
    used += count;
  }
  return true;
}

struct Worker {
  explicit Worker(int cpu) {
    const auto slot_bytes = vc::MpiSharedSlot::storage_bytes();
    const auto page_bytes = sysconf(_SC_PAGESIZE);
    if (slot_bytes < sizeof(SharedProbe) || page_bytes <= 0 || page_bytes % slot_bytes)
      std::abort();
    const int backing = memfd_create("vecops-mpi-progress-probe", MFD_CLOEXEC);
    if (backing < 0 || ftruncate(backing, SharedProbe::bytes()) != 0) std::abort();
    void* mapping = mmap(nullptr, SharedProbe::bytes(), PROT_READ | PROT_WRITE, MAP_SHARED, backing, 0);
    if (mapping == MAP_FAILED) std::abort();
    shared = new (mapping) SharedProbe;
    new (static_cast<std::byte*>(mapping) + slot_bytes) vc::MpiSharedSlot;
    int commands[2];
    if (pipe(commands) != 0) std::abort();
    pid = fork(); // All processes are created before initializing MPI.
    if (pid < 0) std::abort();
    if (pid == 0) {
      close(commands[1]);
      pin(cpu);
      // Use a distinct mapping address so this exercises shared offsets.
      auto* view = static_cast<SharedProbe*>(
          mmap(nullptr, SharedProbe::bytes(), PROT_READ | PROT_WRITE, MAP_SHARED, backing, 0));
      if (view == MAP_FAILED || munmap(mapping, SharedProbe::bytes()) != 0) _exit(1);
      close(backing);
      Command command;
      while (read_command(commands[0], command)) {
        const auto begin = Clock::now();
        for (int i = 0; i < command.rounds; ++i) {
          if (command.source_byte) view->payload()[0] = std::byte(command.source_byte);
          if (!view->slot().start() ||
              (command.wait_receive && !view->slot().wait_receive_for(10s)) ||
              (command.source_byte && view->payload()[max_payload] != std::byte(command.expected_byte)) ||
              !view->slot().wait_for(10s) || !view->slot().retire()) {
            view->failure = 1;
            break;
          }
        }
        view->seconds = std::chrono::duration<double>(Clock::now() - begin).count();
        view->done.store(true, std::memory_order_release);
      }
      _exit(0);
    }
    close(backing);
    close(commands[0]);
    command_fd = commands[1];
  }

  ~Worker() {
    close(command_fd);
    int status = 0;
    if (waitpid(pid, &status, 0) != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 0)
      std::abort();
    munmap(shared, SharedProbe::bytes());
  }

  double exchange(vc::MpiProgress& engine, vc::MpiSharedPlan& plan, int rounds,
                  uint8_t source_byte = 0, uint8_t expected_byte = 0) const {
    shared->done.store(false, std::memory_order_relaxed);
    const Command command{rounds, source_byte != 0, source_byte, expected_byte};
    require(write(command_fd, &command, sizeof(command)) == sizeof(command), "probe worker unavailable");
    const auto deadline = Clock::now() + 15s;
    size_t polls = 0;
    while (!shared->done.load(std::memory_order_acquire)) {
      plan.poll();
      engine.progress();
      if ((++polls & 0x3fff) == 0) require(Clock::now() < deadline, "probe worker timed out");
    }
    require(!shared->failure, "cross-process slot failed to submit, wait or retire");
    return shared->seconds;
  }

  SharedProbe* shared;
  pid_t pid;
  int command_fd;
};

// A 1+3 placement in interleaved logical rank order. Each host builds a
// contiguous receive buffer from a local publication and remote messages.
void check_gather(vc::MpiProgress& engine) {
  const std::array agents{1, 0, 1, 1};
  const std::array<size_t, 4> bytes{5, 17, 0, 9};
  const std::array receivers{0, 1};
  const auto plan = vc::plan_host_gather(agents, bytes, receivers);
  require(plan.local.size() == 3 && plan.remote.size() == 3, "gather duplicates a host payload");
  const auto directed = vc::plan_host_gather(agents, bytes, std::span(receivers).first(1));
  require(directed.local.size() == 1 && directed.remote.size() == 2, "directed gather has incorrect fanout");

  const int me = engine.rank();
  std::array<std::vector<uint8_t>, agents.size()> sources;
  std::vector<uint8_t> output(31);
  for (size_t i = 0; i < agents.size(); ++i)
    if (agents[i] == me) sources[i].assign(bytes[i], uint8_t(i + 1));
  for (const auto& edge : plan.local) {
    if (edge.source_agent != me) continue;
    std::memcpy(output.data() + edge.destination_offset, sources[edge.source_rank].data(), edge.bytes);
  }
  std::vector<vc::MpiTransfer> messages;
  for (const auto& edge : plan.remote) {
    if (edge.source_agent == me)
      messages.push_back({edge.destination_agent, edge.source_rank, edge.bytes,
                          sources[edge.source_rank].data()});
    if (edge.destination_agent == me)
      messages.push_back({edge.source_agent, edge.source_rank, edge.bytes, nullptr,
                          output.data() + edge.destination_offset});
  }
  auto batch = engine.prepare(messages);
  require(engine.try_submit(*batch), "cannot submit topology gather");
  while (!batch->ready()) engine.progress();
  size_t offset = 0;
  for (size_t i = 0; i < bytes.size(); ++i) {
    require(std::all_of(output.begin() + offset, output.begin() + offset + bytes[i],
                       [i](uint8_t item) { return item == i + 1; }), "wrong gather bytes");
    offset += bytes[i];
  }

  const std::array<size_t, 16> matrix{1,2,0,3, 4,5,6,0, 0,7,8,9, 1,0,2,3};
  const auto a2a = vc::plan_host_all_to_all(agents, matrix);
  require(a2a.remote.size() == 4, "all-to-all has incorrect remote edges");
  const auto value = [](int source, int destination) { return uint8_t(source * 4 + destination + 1); };
  std::array<std::array<uint8_t, 32>, 4> outgoing{}, incoming{};
  messages.clear();
  for (const auto* edges : {&a2a.local, &a2a.remote}) {
    for (const auto& edge : *edges) {
      const int s = edge.source_rank, d = edge.destination_rank;
      auto* source = outgoing[s].data() + edge.source_offset;
      auto* destination = incoming[d].data() + edge.destination_offset;
      if (edge.source_agent == me) std::fill_n(source, edge.bytes, value(s, d));
      if (edge.source_agent == me && edge.destination_agent == me) {
        std::memcpy(destination, source, edge.bytes);
      } else if (edge.source_agent == me) {
        messages.push_back({edge.destination_agent, s * 4 + d, edge.bytes, source});
      } else if (edge.destination_agent == me) {
        messages.push_back({edge.source_agent, s * 4 + d, edge.bytes, nullptr, destination});
      }
    }
  }
  batch = engine.prepare(messages);
  require(engine.try_submit(*batch), "cannot submit topology all-to-all");
  while (!batch->ready()) engine.progress();
  for (int d = 0; d < 4; ++d) {
    if (agents[d] != me) continue;
    const auto* next = incoming[d].data();
    for (int s = 0; s < 4; ++s) {
      const auto* end = next + matrix[s * 4 + d];
      require(std::all_of(next, end, [&](uint8_t item) { return item == value(s, d); }),
              "wrong topology all-to-all payload");
      next = end;
    }
  }
  for (const auto& edge : a2a.remote) {
    const auto s = edge.source_rank;
    const auto d = edge.destination_rank;
    size_t in = 0;
    size_t out = 0;
    for (int p = 0; p < d; ++p) in += matrix[s * 4 + p];
    for (int p = 0; p < s; ++p) out += matrix[p * 4 + d];
    require(edge.source_offset == in && edge.destination_offset == out &&
            edge.bytes == matrix[s * 4 + d], "all-to-all lost rank order");
  }
}

void check_request_window(int rank) {
  // Two waves fit the same request window and use the same tag. MPI must
  // preserve their relative order when the engine posts both up front.
  vc::MpiProgress engine(2, 4);
  const int peer = 1 - rank;
  std::array<int, 3> inputs{10 + rank, 20 + rank, 30 + rank};
  std::array<int, 3> outputs{};
  std::array<std::unique_ptr<vc::MpiBatch>, 3> batches;
  for (size_t i = 0; i < batches.size(); ++i) {
    const std::array transfers{
        vc::MpiTransfer{peer, 7, sizeof(int), &inputs[i]},
        vc::MpiTransfer{peer, 7, sizeof(int), nullptr, &outputs[i]}};
    batches[i] = engine.prepare(transfers);
  }
  require(engine.try_submit(*batches[0]) && engine.try_submit(*batches[1]),
          "cannot fill the submission ring");
  require(!engine.try_submit(*batches[0]) && !engine.try_submit(*batches[2]),
          "submission ring accepted an active or excess batch");
  while (!batches[0]->ready() || !batches[1]->ready()) engine.progress();
  require(engine.try_submit(*batches[2]), "cannot reuse a drained submission ring");
  while (!batches[2]->ready()) engine.progress();
  require(outputs == std::array{10 + peer, 20 + peer, 30 + peer}, "matching waves were reordered");
}

double direct(int peer, const uint8_t* source, uint8_t* output, int bytes, int rounds, int tiles) {
  const int tile_bytes = bytes / tiles;
  std::vector<MPI_Request> requests(2 * tiles);
  std::vector<int> indices(requests.size());
  const auto start = Clock::now();
  for (int i = 0; i < rounds; ++i) {
    for (int tile = 0; tile < tiles; ++tile)
      check(MPI_Irecv(output + tile * tile_bytes, tile_bytes, MPI_BYTE, peer, 0,
                      MPI_COMM_WORLD, &requests[tile]));
    for (int tile = 0; tile < tiles; ++tile)
      check(MPI_Isend(source + tile * tile_bytes, tile_bytes, MPI_BYTE, peer, 0,
                      MPI_COMM_WORLD, &requests[tiles + tile]));
    int completed = 0;
    while (completed < 2 * tiles) {
      int count = 0;
      check(MPI_Testsome(int(requests.size()), requests.data(), &count, indices.data(), MPI_STATUSES_IGNORE));
      completed += count;
    }
  }
  return std::chrono::duration<double>(Clock::now() - start).count();
}

double queued(vc::MpiProgress& engine, vc::MpiBatch& batch, int cpu, int rounds, bool verify_overlap) {
  std::atomic<bool> start{false}, done{false};
  std::atomic<int> failure{0};
  double seconds = 0;
  std::thread producer([&] {
    pin(cpu);
    start.wait(false);
    const auto begin = Clock::now();
    for (int i = 0; i < rounds; ++i) {
      if (!engine.try_submit(batch)) {
        failure = 1;
        break;
      }
      if (verify_overlap) {
        // Simulate independent work. No wait()/MPI call provides progress.
        const auto until = Clock::now() + std::chrono::milliseconds(10);
        while (Clock::now() < until && !batch.ready()) {}
        if (!batch.ready()) failure = 2;
      }
      batch.wait();
    }
    seconds = std::chrono::duration<double>(Clock::now() - begin).count();
    done.store(true, std::memory_order_release);
  });
  start.store(true, std::memory_order_release);
  start.notify_one();
  while (!done.load(std::memory_order_acquire)) engine.progress();
  producer.join();
  require(!failure, "producer submission or independent progress check failed");
  return seconds;
}

void benchmark(vc::MpiProgress& engine, const Worker& worker, int cpu, int bytes, int tiles = 1) {
  const int me = engine.rank(), peer = 1 - me;
  auto* source = reinterpret_cast<uint8_t*>(worker.shared->payload().data());
  auto* output = source + max_payload;
  std::fill_n(source, bytes, uint8_t(me + 1));
  std::fill_n(output, bytes, uint8_t(0));
  const size_t tile_bytes = bytes / tiles;
  std::vector<vc::MpiTransfer> messages;
  std::vector<vc::MpiSharedTransfer> shared_messages;
  for (int tile = 0; tile < tiles; ++tile) {
    const size_t offset = tile_bytes * tile;
    messages.push_back({peer, 0, tile_bytes, nullptr, output + offset});
    messages.push_back({peer, 0, tile_bytes, source + offset});
    shared_messages.push_back({peer, 0, max_payload + offset, tile_bytes, true});
    shared_messages.push_back({peer, 0, offset, tile_bytes, false});
  }
  vc::MpiSharedPlan plan(engine, worker.shared->slot(), worker.shared->payload(), shared_messages);
  auto batch = engine.prepare(messages);
  const int rounds = std::clamp((256 << 20) / bytes, 12, 4096);
  direct(peer, source, output, bytes, 4, tiles);
  queued(engine, *batch, cpu, 4, false);
  worker.exchange(engine, plan, 4);
  MPI_Barrier(MPI_COMM_WORLD);
  double direct_time = direct(peer, source, output, bytes, rounds, tiles);
  MPI_Barrier(MPI_COMM_WORLD);
  double queue_time = queued(engine, *batch, cpu, rounds, false);
  require(std::all_of(output, output + bytes, [peer](uint8_t x) { return x == peer + 1; }),
          "bad in-process probe payload");
  std::fill_n(source, bytes, uint8_t(me + 8));
  MPI_Barrier(MPI_COMM_WORLD);
  double shared_time = worker.exchange(engine, plan, rounds);
  require(std::all_of(output, output + bytes, [peer](uint8_t x) { return x == peer + 8; }),
          "bad cross-process probe payload");
  // Change the actual source before verifying that readiness progresses
  // independently of the producer calling wait().
  if (bytes == 1) {
    source[0] = uint8_t(me + 100);
    MPI_Barrier(MPI_COMM_WORLD);
    queued(engine, *batch, cpu, 1, true);
    require(output[0] == peer + 100, "asynchronous probe returned stale data");
    worker.exchange(engine, plan, 1, uint8_t(me + 110), uint8_t(peer + 110));
  }
  double maxima[3];
  const double local[3]{direct_time, queue_time, shared_time};
  check(MPI_Reduce(local, maxima, 3, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD));
  if (me == 0)
    std::printf("bytes=%d tiles=%d rounds=%d direct_us=%.3f progress_us=%.3f shared_us=%.3f "
                "direct_GBps=%.3f progress_GBps=%.3f shared_GBps=%.3f\n",
                bytes, tiles, rounds, maxima[0] * 1e6 / rounds, maxima[1] * 1e6 / rounds,
                maxima[2] * 1e6 / rounds, double(bytes) * rounds / maxima[0] / 1e9,
                double(bytes) * rounds / maxima[1] / 1e9, double(bytes) * rounds / maxima[2] / 1e9);
}

void check_node_topology(int expected_agents, int argc, char** argv) {
  pin(allowed_cpus()[1]);
  int provided = MPI_THREAD_SINGLE;
  check(MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided));
  require(provided >= MPI_THREAD_FUNNELED, "MPI_THREAD_FUNNELED unavailable");
  {
    int world_size = 0;
    check(MPI_Comm_size(MPI_COMM_WORLD, &world_size));
    MPI_Comm reported_local = MPI_COMM_NULL;
    check(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                              &reported_local));
    int reported_local_size = 0;
    check(MPI_Comm_size(reported_local, &reported_local_size));
    check(MPI_Comm_free(&reported_local));
    auto node = vc::MpiProgress::for_node_leaders(2, size_t(world_size) * world_size);
    const int agent = node.rank_agents[node.world_rank];
    std::array<char, 256> hostname{};
    require(gethostname(hostname.data(), hostname.size()) == 0, "cannot read hostname");
    std::printf("world_rank=%d host=%s mpi_reported_local_size=%d detected_hosts=%zu\n",
                node.world_rank, hostname.data(), reported_local_size, node.leader_world_ranks.size());
    std::fflush(stdout);
    require(node.leader_world_ranks.size() == size_t(expected_agents), "unexpected host count");
    std::vector<decltype(hostname)> hostnames(node.rank_agents.size());
    check(MPI_Allgather(hostname.data(), hostname.size(), MPI_CHAR, hostnames.data(),
                        hostname.size(), MPI_CHAR, MPI_COMM_WORLD));
    int local_size = 0, local_rank = 0;
    for (size_t peer = 0; peer < hostnames.size(); ++peer) {
      const bool same_host = hostname == hostnames[peer];
      require(same_host == (node.rank_agents[peer] == agent), "agent mapping splits a host");
      if (same_host) {
        ++local_size;
        if (peer < size_t(node.world_rank)) ++local_rank;
      }
    }
    require(local_rank == node.local_rank && local_size == node.local_size &&
            (node.local_rank == 0) == (node.leader_world_ranks[agent] == node.world_rank),
            "local rank ordering differs from MPI world rank order");
    require(bool(node.progress) == (local_rank == 0 && expected_agents > 1),
            "incorrect node leader activation");
    if (node.progress) {
      require(node.progress->rank() == agent && node.progress->size() == expected_agents,
              "agent index differs from transport rank");
      const size_t ranks = node.rank_agents.size();
      std::vector<int> outputs(ranks, -1);
      std::vector<int> shards(ranks);
      std::vector<size_t> sizes(ranks, sizeof(int));
      std::vector<std::span<std::byte>> sources(ranks);
      std::vector<int> receivers;
      receivers.reserve(expected_agents);
      for (int id = 0; id < expected_agents; ++id) receivers.push_back(id);
      const auto transfers = vc::plan_host_gather(node.rank_agents, sizes, receivers);
      for (size_t rank = 0; rank < ranks; ++rank) {
        if (node.rank_agents[rank] != agent) continue;
        shards[rank] = int(rank);
        sources[rank] = std::as_writable_bytes(std::span(&shards[rank], 1));
      }
      for (const auto& edge : transfers.local) {
        if (edge.source_agent == agent)
          outputs[edge.source_rank] = shards[edge.source_rank];
      }
      // Multiple producer buffers bind directly to each agent's common gather
      // result. Only the off-host shards require transport.
      vc::MpiSharedSlot slot;
      vc::MpiSharedPlan plan(*node.progress, slot, transfers, sources, {},
                            std::as_writable_bytes(std::span(outputs)), 7);
      require(slot.start(), "cannot start node leader gather");
      while (!slot.ready()) {
        plan.poll();
        node.progress->progress();
      }
      for (size_t rank = 0; rank < ranks; ++rank)
        require(outputs[rank] == int(rank), "bad node leader gather payload");
      require(slot.retire(), "cannot retire node leader gather");
    }
    std::printf("world_rank=%d host=%s local_rank=%d local_size=%d agents=%d agent=%d "
                "leader_world_rank=%d transport_active=%d cpu=%d\n",
                node.world_rank, hostname.data(), node.local_rank, node.local_size,
                expected_agents, agent, node.leader_world_ranks[agent],
                bool(node.progress), sched_getcpu());
  }
  check(MPI_Finalize());
}

} // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::strcmp(argv[1], "--node-topology") == 0) {
    check_node_topology(std::stoi(argv[2]), argc, argv);
    return 0;
  }
  const auto cpus = allowed_cpus();
  const Worker worker(cpus[0]);
  pin(cpus[1]);
  int provided = MPI_THREAD_SINGLE;
  check(MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided));
  require(provided >= MPI_THREAD_FUNNELED, "MPI_THREAD_FUNNELED unavailable");
  {
    vc::MpiProgress engine(8, 64);
    require(engine.size() == 2, "the vecops progress probe requires two MPI ranks");
    std::array<char, 256> name{};
    gethostname(name.data(), name.size() - 1);
    std::printf("rank=%d host=%s mpi_cpu=%d producer_cpu=%d thread_level=%d\n",
                engine.rank(), name.data(), sched_getcpu(), cpus[0], provided);
    check_gather(engine);
    check_request_window(engine.rank());
    for (int bytes : {1, 4096, 64 << 10, 1 << 20, 16 << 20, 64 << 20}) benchmark(engine, worker, cpus[0], bytes);
    benchmark(engine, worker, cpus[0], 64 << 10, 16);
    benchmark(engine, worker, cpus[0], 16 << 20, 16);
  }
  check(MPI_Finalize());
}
