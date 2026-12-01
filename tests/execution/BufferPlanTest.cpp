// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "vecops/execution/BufferPlan.h"

namespace {

using namespace vecops;
using namespace vecops::execution;

TEST(BufferPlanTest, SequentialScopesReuseButOverlappingSitesDoNot) {
  BufferTrace trace{"kernel", {11, 22}};
  BufferSiteId first;
  BufferSiteId second;
  {
    auto phase = trace.serial_scope("first");
    first = trace.request("scratch", {.bytes = 256});
    trace.request("peer", {.bytes = 128});
  }
  {
    auto phase = trace.serial_scope("second");
    second = trace.request("scratch", {.bytes = 192});
  }
  auto logical = trace.finish();
  auto placement = place_buffers(logical, 1024, 1024);
  ASSERT_EQ(placement.entries.size(), 3u);
  EXPECT_EQ(placement.fast_bytes, 384);

  std::vector<std::byte> fast(static_cast<std::size_t>(placement.fast_bytes + 64));
  BoundBufferPlan bound{placement, fast.data(), nint_t(fast.size()), nullptr, 0};
  EXPECT_NE(bound.find(first).base, nullptr);
  EXPECT_NE(bound.find(second).base, nullptr);
}

TEST(BufferPlanTest, WorkerLocalSlotsArePaddedAndReplicated) {
  BufferTrace trace{"parallel"};
  auto workers = trace.serial_scope("workers");
  const auto site =
    trace.request("lane", {.bytes = 33, .alignment = 16, .domain = BufferDomain::WorkerLocal, .replicas = 4});
  workers.close();
  auto placement = place_buffers(trace.finish());
  ASSERT_EQ(placement.entries.size(), 1u);
  const auto isolation = static_cast<nint_t>(platform::isolation().inter_numa);
  const auto stride = buffer_plan_details::checked_align_up(33, isolation);
  EXPECT_EQ(placement.entries[0].replica_stride, stride);
  EXPECT_EQ(placement.entries[0].alignment, isolation);
  EXPECT_EQ(placement.fast_bytes, 4 * stride);

  std::vector<std::byte> fast(placement.fast_bytes + isolation);
  BoundBufferPlan bound{placement, fast.data(), nint_t(fast.size()), nullptr, 0};
  const auto slot =
    bound.find(site, {.bytes = 33, .alignment = 16, .domain = BufferDomain::WorkerLocal, .replicas = 4});
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(slot.replica()) % isolation, 0u);
  EXPECT_EQ(static_cast<std::byte*>(slot.replica(3)) - static_cast<std::byte*>(slot.replica(0)), 3 * stride);
}

TEST(BufferPlanTest, PlacementSpillsPreferredButKeepsRequiredFast) {
  BufferTrace trace{"tiers"};
  auto phase = trace.serial_scope("all");
  const auto required = trace.request("required", {.bytes = 128, .placement = BufferPlacementPolicy::FastRequired});
  const auto preferred =
    trace.request("preferred", {.bytes = 128, .placement = BufferPlacementPolicy::FastPreferred});
  phase.close();
  auto placement = place_buffers(trace.finish(), 128, 128);
  ASSERT_EQ(placement.entries.size(), 2u);
  for (const auto& entry : placement.entries) {
    if (entry.site == required)
      EXPECT_EQ(entry.tier, BufferTier::Fast);
    if (entry.site == preferred)
      EXPECT_EQ(entry.tier, BufferTier::Slow);
  }
}

TEST(BufferPlanTest, RepeatedDynamicSiteWidensCapacityAndReplicas) {
  BufferTrace trace{"dynamic-repeat"};
  BufferSiteId site;
  {
    auto phase = trace.serial_scope("phase");
    site =
      trace.request("scratch", {.bytes = 33, .alignment = 16, .domain = BufferDomain::WorkerLocal, .replicas = 2});
  }
  {
    auto phase = trace.serial_scope("phase");
    trace.request("scratch", {.bytes = 97, .alignment = 16, .domain = BufferDomain::WorkerLocal, .replicas = 4});
  }
  auto logical = trace.finish();
  ASSERT_EQ(logical.allocations.size(), 1u);
  EXPECT_EQ(logical.allocations.front().request.bytes, 97);
  EXPECT_EQ(logical.allocations.front().request.replicas, 4);
  EXPECT_EQ(logical.allocations.front().lifetimes.size(), 2u);

  auto placement = place_buffers(logical);
  std::vector<std::byte> fast(placement.fast_bytes + 64);
  BoundBufferPlan bound{placement, fast.data(), nint_t(fast.size()), nullptr, 0};
  auto smaller =
    bound.find(site, {.bytes = 65, .alignment = 16, .domain = BufferDomain::WorkerLocal, .replicas = 3});
  EXPECT_GE(smaller.bytes, 97);
  EXPECT_GE(smaller.replicas, 4);
}

TEST(BufferPlanTest, SimultaneouslyLiveDuplicateSiteIsRejectedInReleaseBuilds) {
  BufferTrace trace{"duplicate-live-site"};
  auto phase = trace.serial_scope("phase");
  trace.request("scratch", {.bytes = 64});
  EXPECT_THROW(trace.request("scratch", {.bytes = 64}), std::runtime_error);
}

TEST(BufferPlanTest, DynamicAxisAndDecisionFingerprintGuardReplay) {
  BufferTrace trace{"guard", {7, 9}};
  trace.add_axis(AxisContract::from(meta::dyn<8, 8, 256>(128), 192));
  {
    auto phase = trace.serial_scope("phase");
    trace.request("scratch", {.bytes = 64});
  }
  auto placement = place_buffers(trace.finish());
  std::vector<std::byte> fast(placement.fast_bytes + 64);
  BoundBufferPlan bound{placement, fast.data(), nint_t(fast.size()), nullptr, 0};
  EXPECT_TRUE(bound.accepts({7, 9}, {192}));
  EXPECT_FALSE(bound.accepts({7, 9}, {200}));
  EXPECT_FALSE(bound.accepts({7, 10}, {128}));
}

TEST(BufferPlanTest, FirstFitKeepsAlignmentReservationsAndLifetimeReuse) {
  LogicalBufferPlan logical;
  auto append = [&](std::uint64_t site, const char* name, nint_t bytes, nint_t alignment,
                    double priority, BufferLifetime life) {
    logical.allocations.push_back({{site, 0}, name,
      {.bytes = bytes, .alignment = alignment,
       .estimated_traffic_bytes = priority * bytes}, {life}});
  };
  append(1, "a", 64, 64, 4, {0, 4});
  append(2, "b", 96, 64, 3, {0, 4});
  append(3, "c", 96, 128, 2, {0, 4});
  append(4, "later", 64, 64, 1, {4, 8});
  const std::vector<BufferReservation> reserved{
      {BufferTier::Fast, 64, 64}, {BufferTier::Fast, 256, 128}};
  const auto placed = place_buffers(logical, 512, 0, reserved);
  ASSERT_EQ(placed.entries.size(), 4u);
  EXPECT_EQ(placed.entries[0].offset, 0);
  EXPECT_EQ(placed.entries[1].offset, 128);
  EXPECT_EQ(placed.entries[2].offset, 384);
  EXPECT_EQ(placed.entries[3].offset, 0);
  EXPECT_EQ(placed.fast_bytes, 512);
  EXPECT_EQ(placed.slow_bytes, 0);
}

} // namespace
