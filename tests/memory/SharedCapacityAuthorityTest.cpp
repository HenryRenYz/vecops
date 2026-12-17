// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "vecops/memory/details/SharedCapacityAuthority.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <future>
#include <limits>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace vecops::memory::model::details {
namespace {
using U = std::uint64_t;
template <class T>
T take(Result<T> r) {
  if (!r) throw std::runtime_error(std::get<Error>(r.state).code + ": " + std::get<Error>(r.state).message);
  return std::move(r).value();
}
struct Directory {
  std::filesystem::path path;
  Directory() {
    const auto base = std::filesystem::path(__FILE__).parent_path().parent_path().parent_path() /
                      "build/memory-migration";
    std::filesystem::create_directories(base);
    auto pattern = (base / "shared-capacity-XXXXXX").string();
    auto* result = ::mkdtemp(pattern.data());
    if (!result) throw std::runtime_error("mkdtemp failed");
    path = result;
  }
  ~Directory() { std::error_code ec; std::filesystem::remove_all(path, ec); }
};
struct Fixture {
  Directory directory;
  std::vector<SharedCapacityGroup> groups{{"uma", 100, 80}, {"cowos_superdie", 100, 80}, {"other", 100, 80}};
  std::vector<BudgetConstraint> constraints;
  std::map<std::string, U> free{{"uma", 100}, {"cowos_superdie", 100}, {"other", 100}};
  std::shared_ptr<SharedCapacityAuthority> open(std::string participant = "rank-0") {
    return take(SharedCapacityAuthority::open(directory.path, groups, constraints, std::move(participant)));
  }
  std::unique_ptr<SharedCapacityGrant> reserve(const std::shared_ptr<SharedCapacityAuthority>& a,
                                               std::map<std::string, U> request) {
    return take(a->reserve(request, take(a->snapshot()).epoch, free));
  }
};
const SharedCapacityGroupSnapshot& group(const SharedCapacitySnapshot& snapshot, const std::string& id) {
  auto it = std::find_if(snapshot.groups.begin(), snapshot.groups.end(), [&](const auto& g) { return g.id == id; });
  if (it == snapshot.groups.end()) throw std::runtime_error("missing group");
  return *it;
}
std::string read(const std::filesystem::path& path) {
  std::ifstream file(path);
  return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}
void write(const std::filesystem::path& path, const std::string& text) {
  std::ofstream file(path, std::ios::trunc); file << text;
  if (!file) throw std::runtime_error("metadata write failed");
}
void byte(int fd, char value) {
  for (;;) {
    const auto n = ::write(fd, &value, 1);
    if (n == 1) return;
    if (n < 0 && errno == EINTR) continue;
    throw std::runtime_error("pipe write failed");
  }
}
char byte(int fd) {
  char value;
  for (;;) {
    const auto n = ::read(fd, &value, 1);
    if (n == 1) return value;
    if (n < 0 && errno == EINTR) continue;
    throw std::runtime_error("pipe read failed");
  }
}
TEST(SharedCapacityAuthority, GroupCreditChargesRootsWithoutChangingFileEpoch) {
  Fixture f;
  f.constraints = {{"overlap", {"uma", "cowos_superdie"}, 75}};
  auto a = f.open();
  auto b = f.open("rank-1");
  auto sampler = [&]() -> Result<std::map<std::string, U>> { return {f.free}; };
  auto batch = take(a->reserve_batch("uma", 20, 60, sampler));
  const auto initial = take(b->snapshot()).epoch;
  auto first = take(batch->claim(20));
  auto second = take(batch->claim(15));
  first->materialized();
  second->materialized();
  auto live = take(b->snapshot());
  EXPECT_EQ(live.epoch, initial);
  EXPECT_EQ(group(live, "uma").committed_bytes, 35u);
  EXPECT_EQ(group(live, "uma").pending_bytes, 25u);
  EXPECT_FALSE(b->reserve_batch("cowos_superdie", 16, 16, sampler));
  batch.reset();
  first.reset();
  EXPECT_TRUE(second->refund_idle(5));
  auto released = take(b->snapshot());
  EXPECT_EQ(released.epoch, initial);
  EXPECT_EQ(group(released, "uma").committed_bytes, 10u);
  EXPECT_EQ(group(released, "uma").pending_bytes, 0u);
  EXPECT_TRUE(released.roots.empty());
  second.reset();
  EXPECT_TRUE(take(b->snapshot()).grants.empty());
}

TEST(SharedCapacityAuthority, ExactAdmissionRetainsCreditOnFailureAndHonorsHeldBytes) {
  Fixture f;
  auto owner = f.open();
  auto samples = [&]() -> Result<std::map<std::string, U>> { return {f.free}; };
  auto batch = take(owner->reserve_batch("uma", 20, 60, samples));
  auto live = take(batch->claim(20));
  live->materialized();
  auto held = take(batch->claim(10));
  const std::array releasable{batch.get()};
  const auto initial = take(owner->snapshot());
  ASSERT_EQ(batch->available(), 30u);
  ASSERT_EQ(group(initial, "uma").pending_bytes, 40u);

  EXPECT_FALSE(owner->reserve_exact_batches({{"uma", 50}}, initial.epoch - 1, samples, releasable));
  f.free["uma"] = 50;
  EXPECT_FALSE(owner->reserve_exact_batches({{"uma", 50}}, initial.epoch, samples, releasable));
  EXPECT_EQ(batch->available(), 30u);
  EXPECT_EQ(take(owner->snapshot()).epoch, initial.epoch);

  f.free["uma"] = 100;
  auto plan = take(owner->reserve_exact_batches({{"uma", 50}}, initial.epoch, samples, releasable));
  const auto accepted = take(owner->snapshot());
  EXPECT_EQ(batch->available(), 0u);
  EXPECT_EQ(plan.at("uma")->available(), 50u);
  EXPECT_EQ(group(accepted, "uma").pending_bytes, 60u);
  EXPECT_EQ(group(accepted, "uma").committed_bytes, 20u);
  EXPECT_EQ(group(accepted, "uma").hard_remaining_bytes, 0u);
  held->materialized();
  const auto completed = take(owner->snapshot());
  EXPECT_EQ(group(completed, "uma").pending_bytes, 50u);
  EXPECT_EQ(group(completed, "uma").committed_bytes, 30u);
}

TEST(SharedCapacityAuthority, FailedExactPublicationRestoresPriorCredit) {
  Fixture f;
  auto owner = f.open();
  auto sampler = [&]() -> Result<std::map<std::string, U>> { return {f.free}; };
  auto batch = take(owner->reserve_batch("uma", 20, 60, sampler));
  const auto initial = take(owner->snapshot());
  ASSERT_EQ(initial.grants.size(), 1u);
  const auto& id = initial.grants.front().id;
  const auto nonce = id.substr(6, id.rfind('/') - 6);
  const auto collision = f.directory.path /
    (".capacity-" + nonce + "-" + std::to_string(initial.epoch + 1) + ".tmp");
  const std::array releasable{batch.get()};
  auto obstructed_publication = [&]() -> Result<std::map<std::string, U>> {
    write(collision, "block the metadata temporary file");
    return sampler();
  };
  auto failure = owner->reserve_exact_batches({{"uma", 50}}, initial.epoch, obstructed_publication, releasable);
  ASSERT_FALSE(failure);
  EXPECT_EQ(std::get<Error>(failure.state).code, "shared_capacity.io");
  EXPECT_EQ(batch->available(), 60u);
  const auto after_failure = take(owner->snapshot());
  EXPECT_EQ(after_failure.epoch, initial.epoch);
  EXPECT_EQ(after_failure.grants.size(), 1u);
  EXPECT_EQ(group(after_failure, "uma").pending_bytes, 60u);
  EXPECT_EQ(std::ranges::count_if(std::filesystem::directory_iterator(f.directory.path),
    [](const auto& file) { return file.path().filename().string().starts_with(".credit-"); }), 1);
  ASSERT_TRUE(std::filesystem::remove(collision));
  EXPECT_TRUE(owner->reserve_exact_batches({{"uma", 50}}, initial.epoch, sampler, releasable));
}

TEST(SharedCapacityAuthority, PhysicalPageClassesKeepIndependentPendingCredit) {
  Fixture f;
  auto a = f.open();
  auto b = f.open("rank-1");
  const auto samples = []() -> Result<std::map<std::string, U>> { return {std::map<std::string, U>{{"uma", 30}}}; };
  auto ordinary = take(a->reserve_batch("uma", 30, 30, samples));
  auto huge = take(b->reserve_batch("uma", 30, 30, samples, 2 << 20));
  auto snapshot = take(a->snapshot());
  EXPECT_EQ(group(snapshot, "uma").pending_pages.at(0), 30u);
  EXPECT_EQ(group(snapshot, "uma").pending_pages.at(2 << 20), 30u);
  EXPECT_FALSE(b->reserve_batch("uma", 1, 1, samples));
  EXPECT_FALSE(b->reserve_batch("uma", 1, 1, samples, 2 << 20));
}
TEST(SharedCapacityAuthority, DeadBatchStillRequiresItsRemoteWitnessToClose) {
  Fixture f;
  auto parent = f.open("receiver");
  auto samples = [&]() -> Result<std::map<std::string, U>> { return {f.free}; };
  int offer[2], reply[2];
  ASSERT_EQ(::pipe(offer), 0);
  ASSERT_EQ(::pipe(reply), 0);
  const auto child = ::fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    ::close(offer[0]);
    ::close(reply[1]);
    try {
      auto owner = f.open("publisher");
      auto batch = take(owner->reserve_batch("uma", 80, 80, samples));
      auto physical = take(batch->claim(80));
      physical->materialized();
      const int fd = physical->witness_fd();
      if (::write(offer[1], &fd, sizeof(fd)) != sizeof(fd) || byte(reply[0]) != 'L') ::_exit(2);
      ::_exit(0);
    } catch (...) { ::_exit(1); }
  }
  ::close(offer[1]);
  ::close(reply[0]);
  int fd = -1;
  const auto received = ::read(offer[0], &fd, sizeof(fd));
  const auto source = "/proc/" + std::to_string(child) + "/fd/" + std::to_string(fd);
  const int witness = received == sizeof(fd) ? ::open(source.c_str(), O_RDONLY | O_CLOEXEC) : -1;
  const bool held = witness >= 0 && ::flock(witness, LOCK_SH | LOCK_NB) == 0;
  if (received == sizeof(fd)) byte(reply[1], held ? 'L' : 'E');
  ::close(offer[0]);
  ::close(reply[1]);
  int status = 0;
  ASSERT_EQ(::waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  ASSERT_EQ(WEXITSTATUS(status), 0);
  EXPECT_FALSE(parent->reserve_batch("uma", 80, 80, samples));
  ASSERT_EQ(::close(witness), 0);
  EXPECT_TRUE(parent->reserve_batch("uma", 80, 80, samples));
}

TEST(SharedCapacityAuthority, GrantCommitCancelAndFinalAliasReleaseHaveOnePhysicalCharge) {
  Fixture f;
  auto a = f.open(); auto b = f.open("rank-1");
  auto grant = f.reserve(a, {{"uma", 70}});
  auto snapshot = take(b->snapshot());
  EXPECT_EQ(group(snapshot, "uma").pending_bytes, 70u);
  EXPECT_EQ(group(snapshot, "uma").hard_remaining_bytes, 10u);
  auto root = take(grant->commit("uma", 30, "canonical-root"));
  snapshot = take(b->snapshot());
  EXPECT_EQ(group(snapshot, "uma").committed_bytes, 30u);
  EXPECT_EQ(group(snapshot, "uma").pending_bytes, 40u);
  EXPECT_EQ(snapshot.roots.front().owner.participant, "rank-0");
  EXPECT_EQ(snapshot.roots.front().owner.state, SharedCapacityOwnerState::alive);
  grant.reset();
  auto alias = root;
  const auto epoch = take(a->snapshot()).epoch;
  for (unsigned i = 0; i < 10000; ++i) { auto cache_slice = alias; (void)cache_slice; }
  root.reset();
  snapshot = take(a->snapshot());
  EXPECT_EQ(snapshot.epoch, epoch); // cache suballocation never touches authority
  EXPECT_EQ(group(snapshot, "uma").pending_bytes, 0u);
  EXPECT_EQ(group(snapshot, "uma").committed_bytes, 30u);
  alias.reset();
  snapshot = take(b->snapshot());
  EXPECT_EQ(group(snapshot, "uma").committed_bytes, 0u);
  EXPECT_TRUE(snapshot.roots.empty()); EXPECT_TRUE(snapshot.grants.empty());
  EXPECT_FALSE(a->cleanup_error());
}
TEST(SharedCapacityAuthority, CoordinatorIdentityUsesTheSameLockInodeAcrossPathAliases) {
  Fixture f;
  auto first = f.open();
  auto alias = take(SharedCapacityAuthority::open(f.directory.path / ".", f.groups, f.constraints, "rank-1"));
  Fixture other;
  auto independent = other.open();
  EXPECT_FALSE(first->namespace_id().empty());
  EXPECT_EQ(first->namespace_id(), alias->namespace_id());
  EXPECT_NE(first->namespace_id(), independent->namespace_id());
}
TEST(SharedCapacityAuthority, SplitPlacementUsesTheAdmissionSampleAndRetainsEveryCharge) {
  Fixture f;
  auto first = f.open(), second = f.open("rank-1");
  auto pending = f.reserve(first, {{"uma", 20}});
  using Amounts = SharedCapacityAuthority::Amounts;
  auto sample = []() -> Result<Amounts> { return {Amounts{{"uma", 30}, {"other", 45}}}; };
  auto plan = [](const SharedCapacitySnapshot& state, const Amounts& free) -> Result<Amounts> {
    const U local = free.at("uma") - group(state, "uma").pending_bytes;
    return {Amounts{{"uma", local}, {"other", 50 - local}}};
  };
  auto held = take(second->reserve_planned_batches(plan, std::nullopt, sample));
  EXPECT_EQ(held.at("uma")->available(), 10u);
  EXPECT_EQ(held.at("other")->available(), 40u);
  auto excessive = [](const auto&, const auto&) -> Result<Amounts> {
    return {Amounts{{"other", 6}}};
  };
  EXPECT_FALSE(first->reserve_planned_batches(excessive, std::nullopt, sample));
  EXPECT_EQ(group(take(first->snapshot()), "other").pending_bytes, 40u);
  held.clear();
  EXPECT_EQ(group(take(first->snapshot()), "uma").pending_bytes, 20u);
  EXPECT_EQ(group(take(first->snapshot()), "other").pending_bytes, 0u);
}

TEST(SharedCapacityAuthority, PhysicalShortfallReportsTheRejectingGroupAndNetFree) {
  Fixture f;
  auto first = f.open(), second = f.open("rank-1");
  auto pending = f.reserve(first, {{"uma", 20}});
  auto sampler = []() -> Result<std::map<std::string, U>> {
    return {std::map<std::string, U>{{"uma", 30}}};
  };
  SharedPhysicalShortfall feedback;
  auto batch = second->reserve_batch("uma", 16, 16, sampler, 0, &feedback);
  ASSERT_FALSE(batch);
  EXPECT_EQ(feedback.group, "uma");
  EXPECT_EQ(feedback.requested, 16u);
  EXPECT_EQ(feedback.available, 10u);

  feedback = {};
  auto exact = second->reserve_exact_batches({{"uma", 16}}, std::nullopt, sampler, {}, &feedback);
  ASSERT_FALSE(exact);
  EXPECT_EQ(feedback.group, "uma");
  EXPECT_EQ(feedback.requested, 16u);
  EXPECT_EQ(feedback.available, 10u);
  EXPECT_EQ(group(take(second->snapshot()), "uma").pending_bytes, 20u);
}

TEST(SharedCapacityAuthority, CurrentAdmissionRetainsPendingChargeWhileCommitCanProceed) {
  using namespace std::chrono_literals;
  Fixture f;
  auto first = f.open(), second = f.open("rank-1");
  auto pending = f.reserve(first, {{"uma", 30}});
  std::promise<void> sampling, release_sample, committing;
  auto release = release_sample.get_future().share();
  auto admission = std::async(std::launch::async, [&] {
    return second->reserve_current({{"uma", 50}}, [&]() -> Result<std::map<std::string, U>> {
      sampling.set_value();
      release.wait();
      // The pending owner's physical pages already exist. The pre-sample
      // pending charge still covers them if the owner commits during sampling.
      return {std::map<std::string, U>{{"uma", 70}}};
    });
  });
  sampling.get_future().wait();
  auto commit = std::async(std::launch::async, [&] {
    committing.set_value();
    return pending->commit("uma", 30, "materializing-root");
  });
  committing.get_future().wait();
  const auto commit_state = commit.wait_for(1s);
  release_sample.set_value(); // always release before assertions/future cleanup
  EXPECT_EQ(commit_state, std::future_status::ready);
  auto rejected = admission.get();
  ASSERT_FALSE(rejected);
  EXPECT_EQ(std::get<Error>(rejected.state).code, "shared_capacity.physical_free");
  const auto& message=std::get<Error>(rejected.state).message;
  EXPECT_NE(message.find("group=uma"),std::string::npos);
  EXPECT_NE(message.find("requested_bytes=50"),std::string::npos);
  EXPECT_NE(message.find("sampled_free_bytes=70"),std::string::npos);
  EXPECT_NE(message.find("pending_bytes=30"),std::string::npos);
  auto root = take(commit.get());
  const auto snapshot = take(second->snapshot());
  EXPECT_EQ(group(snapshot, "uma").committed_bytes, 30u);
  EXPECT_EQ(group(snapshot, "uma").pending_bytes, 0u);
  // Use a request within both the current hard remainder and physical free.
  auto next = take(second->reserve_current({{"uma", 50}}, []() -> Result<std::map<std::string, U>> {
    return {std::map<std::string, U>{{"uma", 70}}};
  }));
  EXPECT_EQ(group(take(second->snapshot()), "uma").pending_bytes, 50u);
}
TEST(SharedCapacityAuthority, NewGrantsWaitForSamplingButReadersCanProgress) {
  using namespace std::chrono_literals;
  Fixture f;
  auto first = f.open(), second = f.open("rank-1");
  std::promise<void> sampling, release_sample, competing;
  auto release = release_sample.get_future().share();
  auto pending = std::async(std::launch::async, [&] {
    return first->reserve_batch("uma", 60, 60, [&]() -> Result<std::map<std::string, U>> {
      sampling.set_value();
      release.wait();
      return {f.free};
    });
  });
  sampling.get_future().wait();
  auto reader = std::async(std::launch::async, [&] { return second->snapshot(); });
  auto competitor = std::async(std::launch::async, [&] {
    competing.set_value();
    return second->reserve_batch("uma", 60, 60, [&]() -> Result<std::map<std::string, U>> {
      return {f.free};
    });
  });
  competing.get_future().wait();
  const auto reader_state = reader.wait_for(1s);
  const auto competitor_state = competitor.wait_for(30ms);
  release_sample.set_value();
  EXPECT_EQ(reader_state, std::future_status::ready);
  EXPECT_EQ(competitor_state, std::future_status::timeout);
  EXPECT_TRUE(reader.get());
  const auto accepted = pending.get();
  EXPECT_TRUE(accepted);
  EXPECT_FALSE(competitor.get());
}

TEST(SharedCapacityAuthority, CurrentAdmissionPropagatesSamplerFailureWithoutMutationOrRetry) {
  Fixture f;
  auto a = f.open();
  const auto before = take(a->snapshot());
  unsigned calls = 0;
  auto rejected = a->reserve_current({{"uma", 1}}, [&]() -> Result<std::map<std::string, U>> {
    ++calls;
    return {Error{"probe.unavailable", "free-capacity source unavailable"}};
  });
  ASSERT_FALSE(rejected);
  EXPECT_EQ(std::get<Error>(rejected.state).code, "probe.unavailable");
  EXPECT_EQ(calls, 1u);
  const auto after = take(a->snapshot());
  EXPECT_EQ(after.epoch, before.epoch);
  EXPECT_TRUE(after.grants.empty());
  EXPECT_TRUE(after.roots.empty());
  EXPECT_FALSE(a->reserve_current({{"uma", 1}}, {}));
  auto grant = take(a->reserve_current({{"uma", 1}}, [&]() -> Result<std::map<std::string, U>> {
    return {f.free};
  }));
  // The automatic path must not weaken the explicit planner's stale contract.
  auto stale = a->reserve({{"uma", 1}}, before.epoch, f.free);
  ASSERT_FALSE(stale);
  EXPECT_EQ(std::get<Error>(stale.state).code, "shared_capacity.stale");
}
TEST(SharedCapacityAuthority, AllGroupsAndOverlappingConstraintsAreAtomic) {
  Fixture f;
  f.constraints = {{"fabric-A", {"uma", "cowos_superdie"}, 60},
                   {"fabric-B", {"cowos_superdie", "other"}, 50}};
  auto a = f.open(); auto b = f.open("rank-1");
  auto grant = f.reserve(a, {{"uma", 10}, {"cowos_superdie", 30}, {"other", 10}});
  auto before = take(a->snapshot());
  auto rejected = b->reserve({{"uma", 1}, {"other", 11}}, before.epoch, f.free);
  EXPECT_FALSE(rejected);
  auto after = take(a->snapshot());
  EXPECT_EQ(after.epoch, before.epoch);
  EXPECT_EQ(group(after, "uma").pending_bytes, 10u);
  EXPECT_EQ(group(after, "other").pending_bytes, 10u);
  EXPECT_EQ(after.constraints[0].remaining_bytes, 20u);
  EXPECT_EQ(after.constraints[1].remaining_bytes, 10u);
  EXPECT_TRUE(b->reserve({{"uma", 20}, {"other", 10}}, after.epoch, f.free));
}
TEST(SharedCapacityAuthority, PhysicalFreeSamplesSubtractPendingButNotCommittedAgain) {
  Fixture f; auto a = f.open(); auto b = f.open("rank-1");
  auto pending = take(a->reserve({{"uma", 30}}, take(a->snapshot()).epoch, {{"uma", 50}}));
  auto snapshot = take(b->snapshot());
  EXPECT_FALSE(b->reserve({{"uma", 21}}, snapshot.epoch, {{"uma", 50}}));
  auto second = take(b->reserve({{"uma", 20}}, snapshot.epoch, {{"uma", 50}}));
  auto root = take(pending->commit("uma", 30, "physical-30"));
  pending.reset(); second.reset();
  // OS reports 50 free after the committed 30; only new pending is subtracted.
  EXPECT_TRUE(b->reserve({{"uma", 50}}, take(b->snapshot()).epoch, {{"uma", 50}}));
  EXPECT_FALSE(b->reserve({{"uma", 1}}, take(b->snapshot()).epoch, {}));
  EXPECT_FALSE(b->reserve({{"uma", 1}}, take(b->snapshot()).epoch, {{"uma", 101}}));
}
TEST(SharedCapacityAuthority, SharedHeadroomSubtractsPendingAndChecksPolicyIdentity) {
  Fixture f;
  f.groups.front().min_free_bytes = 10;
  f.free["uma"] = 35;
  auto a = f.open();
  auto b = f.open("rank-1");
  auto accepted = f.reserve(a, {{"uma", 20}});
  const auto epoch = take(b->snapshot()).epoch;
  EXPECT_FALSE(b->reserve({{"uma", 6}}, epoch, f.free));
  auto second = take(b->reserve({{"uma", 5}}, epoch, f.free));
  f.groups.front().min_free_bytes = 0;
  EXPECT_FALSE(SharedCapacityAuthority::open(f.directory.path, f.groups, f.constraints, "rank-2"));
}
TEST(SharedCapacityAuthority, StaleSnapshotsAndDuplicatePhysicalCommitAreRejected) {
  Fixture f; auto a = f.open(); auto b = f.open("rank-1");
  const auto epoch = take(b->snapshot()).epoch;
  auto first = f.reserve(a, {{"uma", 20}});
  auto stale = b->reserve({{"uma", 1}}, epoch, f.free);
  ASSERT_FALSE(stale); EXPECT_EQ(std::get<Error>(stale.state).code, "shared_capacity.stale");
  auto second = f.reserve(b, {{"uma", 20}});
  auto root = take(first->commit("uma", 20, "one-physical-backing"));
  EXPECT_FALSE(second->commit("uma", 20, "one-physical-backing"));
  EXPECT_FALSE(second->commit("uma", 21, "other-backing"));
  EXPECT_EQ(group(take(b->snapshot()), "uma").pending_bytes, 20u);
  EXPECT_FALSE(first->commit("uma", 1, "already-consumed"));
}
TEST(SharedCapacityAuthority, ActiveConfigurationMismatchFailsAndEmptyReconfigurationAdvancesEpoch) {
  Fixture f; auto a = f.open();
  auto grant = f.reserve(a, {{"uma", 10}});
  auto changed = f.groups; changed[0].hard_limit_bytes = 70;
  auto rejected = SharedCapacityAuthority::open(f.directory.path, changed, {}, "rank-1");
  ASSERT_FALSE(rejected); EXPECT_EQ(std::get<Error>(rejected.state).code, "shared_capacity.config_active");
  grant.reset(); const auto before = take(a->snapshot()).epoch;
  auto newer = take(SharedCapacityAuthority::open(f.directory.path, changed, {}, "rank-1"));
  EXPECT_GT(take(newer->snapshot()).epoch, before);
  EXPECT_FALSE(a->snapshot());
  // Configuration ordering is irrelevant when another rank joins.
  std::reverse(changed.begin(), changed.end());
  EXPECT_TRUE(SharedCapacityAuthority::open(f.directory.path, changed, {}, "rank-2"));
}
TEST(SharedCapacityAuthority, PrivateFilesAndStableLockInodeAreEnforced) {
  Fixture f; auto a = f.open();
  struct stat lock_before{}, lock_after{}, metadata{}, directory{};
  ASSERT_EQ(::stat((f.directory.path / "lock").c_str(), &lock_before), 0);
  { auto grant = f.reserve(a, {{"uma", 10}}); }
  ASSERT_EQ(::stat((f.directory.path / "lock").c_str(), &lock_after), 0);
  ASSERT_EQ(::stat((f.directory.path / "capacity.toml").c_str(), &metadata), 0);
  ASSERT_EQ(::stat(f.directory.path.c_str(), &directory), 0);
  EXPECT_EQ(lock_before.st_ino, lock_after.st_ino);
  EXPECT_EQ(metadata.st_mode & 0777, 0600u); EXPECT_EQ(directory.st_mode & 0777, 0700u);
  ASSERT_EQ(::chmod(f.directory.path.c_str(), 0755), 0);
  EXPECT_FALSE(SharedCapacityAuthority::open(f.directory.path, f.groups, {}, "rank-2"));
  ASSERT_EQ(::chmod(f.directory.path.c_str(), 0700), 0);
}
TEST(SharedCapacityAuthority, InvalidMetadataAndOtherHostBootAreNeverSilentlyReset) {
  Fixture f; auto a = f.open(); const auto path = f.directory.path / "capacity.toml";
  const auto good = read(path);
  write(path, "broken = ["); EXPECT_FALSE(a->snapshot());
  write(path, good + "\nunknown_metadata = true\n"); EXPECT_FALSE(a->snapshot());
  auto foreign = good;
  const auto start = foreign.find("boot_id = '");
  // toml++ may choose either quote style; replace the whole assignment.
  (void)start;
  const auto line = foreign.find("boot_id = "); ASSERT_NE(line, std::string::npos);
  foreign.replace(line, foreign.find('\n', line) - line, "boot_id = 'other-host-boot'");
  write(path, foreign);
  auto rejected = SharedCapacityAuthority::open(f.directory.path, f.groups, {}, "rank-1");
  ASSERT_FALSE(rejected); EXPECT_EQ(std::get<Error>(rejected.state).code, "shared_capacity.host");
  EXPECT_FALSE(a->snapshot());
  write(path, good); EXPECT_TRUE(a->snapshot());
}
TEST(SharedCapacityAuthority, ConcurrentThreadsCannotReserveMoreThanTheSharedCap) {
  Fixture f; auto a = f.open(); auto b = f.open("rank-1");
  std::vector<std::future<std::unique_ptr<SharedCapacityGrant>>> tasks;
  for (unsigned i = 0; i < 8; ++i)
    tasks.push_back(std::async(std::launch::async, [&, i]() -> std::unique_ptr<SharedCapacityGrant> {
      const auto& authority = i % 2 ? a : b;
      for (;;) {
        auto snap = take(authority->snapshot());
        auto grant = authority->reserve({{"uma", 20}}, snap.epoch, f.free);
        if (grant) return std::move(grant).value();
        if (std::get<Error>(grant.state).code != "shared_capacity.stale") return {};
      }
    }));
  std::vector<std::unique_ptr<SharedCapacityGrant>> winners;
  for (auto& task : tasks) if (auto grant = task.get()) winners.push_back(std::move(grant));
  EXPECT_EQ(winners.size(), 4u);
  EXPECT_EQ(group(take(a->snapshot()), "uma").pending_bytes, 80u);
}
TEST(SharedCapacityAuthority, ForkedRanksJointlyOwnOneGlobalHardCap) {
  Fixture f; auto parent = f.open("parent");
  std::array<int, 2> results{}, gate{};
  ASSERT_EQ(::pipe(results.data()), 0); ASSERT_EQ(::pipe(gate.data()), 0);
  std::vector<pid_t> children;
  for (unsigned rank = 0; rank < 8; ++rank) {
    const auto child = ::fork(); ASSERT_GE(child, 0);
    if (!child) {
      ::close(results[0]); ::close(gate[1]);
      const int status = [&] {
        try {
          auto authority = f.open("child-" + std::to_string(rank));
          std::unique_ptr<SharedCapacityGrant> grant;
          for (;;) {
            auto snapshot = take(authority->snapshot());
            auto attempt = authority->reserve({{"uma", 20}}, snapshot.epoch, f.free);
            if (attempt) { grant = std::move(attempt).value(); break; }
            if (std::get<Error>(attempt.state).code != "shared_capacity.stale") break;
          }
          std::shared_ptr<SharedCapacityCharge> root;
          if (grant && rank % 2) root = take(grant->commit("uma", 20, "child-root-" + std::to_string(rank)));
          byte(results[1], grant ? 'W' : 'L');
          byte(gate[0]);
          return 0;
        } catch (...) { byte(results[1], 'E'); return 1; }
      }();
      ::_exit(status);
    }
    children.push_back(child);
  }
  ::close(results[1]); ::close(gate[0]);
  unsigned winners = 0;
  for (unsigned i = 0; i < children.size(); ++i) {
    const auto result = byte(results[0]); EXPECT_NE(result, 'E'); winners += result == 'W';
  }
  EXPECT_EQ(winners, 4u);
  const auto snap = take(parent->snapshot());
  EXPECT_EQ(group(snap, "uma").committed_bytes + group(snap, "uma").pending_bytes, 80u);
  for (unsigned i = 0; i < children.size(); ++i) byte(gate[1], 'X');
  ::close(results[0]); ::close(gate[1]);
  for (const auto child : children) {
    int status; ASSERT_EQ(::waitpid(child, &status, 0), child);
    EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0);
  }
  auto after = take(parent->snapshot());
  EXPECT_EQ(group(after, "uma").hard_remaining_bytes, 80u);
  EXPECT_TRUE(after.grants.empty()); EXPECT_TRUE(after.roots.empty());
}
TEST(SharedCapacityAuthority, DeadOwnerReceiptsRemainChargedAndInheritedHandlesCannotRefund) {
  Fixture f; auto parent = f.open("parent");
  const auto child = ::fork(); ASSERT_GE(child, 0);
  if (!child) {
    if (parent->snapshot()) ::_exit(2); // inherited authority is not child authority
    try {
      auto authority = f.open("dead-rank");
      auto grant = f.reserve(authority, {{"uma", 60}});
      auto root = take(grant->commit("uma", 40, "orphan-root"));
      (void)root;
      ::_exit(0); // simulate crash: neither destructor may refund
    } catch (...) { ::_exit(1); }
  }
  int status; ASSERT_EQ(::waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0);
  const auto snapshot = take(parent->snapshot());
  EXPECT_EQ(group(snapshot, "uma").committed_bytes, 40u);
  EXPECT_EQ(group(snapshot, "uma").pending_bytes, 20u);
  ASSERT_EQ(snapshot.roots.size(), 1u); ASSERT_EQ(snapshot.grants.size(), 1u);
  EXPECT_EQ(snapshot.roots.front().owner.state, SharedCapacityOwnerState::owner_dead);
  EXPECT_EQ(snapshot.grants.front().owner.state, SharedCapacityOwnerState::owner_dead);
  EXPECT_FALSE(parent->reserve({{"uma", 21}}, snapshot.epoch, f.free));
}
TEST(SharedCapacityAuthority, FullUint64CapacitiesRemainExactInMetadata) {
  Fixture f; const U max = std::numeric_limits<U>::max();
  f.groups = {{"opaque", max, max}}; f.free = {{"opaque", max}};
  auto a = f.open();
  auto grant = f.reserve(a, {{"opaque", max - 1}});
  EXPECT_EQ(group(take(a->snapshot()), "opaque").pending_bytes, max - 1);
  auto root = take(grant->commit("opaque", max - 1, "large-root"));
  grant.reset();
  EXPECT_EQ(group(take(a->snapshot()), "opaque").committed_bytes, max - 1);
  root.reset(); EXPECT_EQ(group(take(a->snapshot()), "opaque").hard_remaining_bytes, max);
}
TEST(SharedCapacityAuthority, ChargesKeepTheirAuthorityAliveAfterPublicHandleDestruction) {
  Fixture f; auto authority = f.open();
  auto grant = f.reserve(authority, {{"uma", 40}});
  auto root = take(grant->commit("uma", 40, "long-lived-root"));
  grant.reset(); authority.reset();
  auto observer = f.open("observer");
  EXPECT_EQ(group(take(observer->snapshot()), "uma").committed_bytes, 40u);
  root.reset();
  EXPECT_EQ(group(take(observer->snapshot()), "uma").hard_remaining_bytes, 80u);
}
TEST(SharedCapacityAuthority, RefundFailureReportsDiagnosticAndPreservesPersistedCharge) {
  Fixture f; auto authority = f.open();
  auto grant = f.reserve(authority, {{"uma", 40}});
  auto root = take(grant->commit("uma", 40, "retained-on-error"));
  grant.reset();
  const auto path = f.directory.path / "capacity.toml";
  const auto good = read(path);
  write(path, "broken = [");
  root.reset();
  EXPECT_TRUE(authority->cleanup_error());
  write(path, good);
  auto snapshot = take(authority->snapshot());
  EXPECT_EQ(group(snapshot, "uma").committed_bytes, 40u);
  EXPECT_EQ(snapshot.roots.front().physical_identity, "retained-on-error");
}
} // namespace
} // namespace vecops::memory::model::details
