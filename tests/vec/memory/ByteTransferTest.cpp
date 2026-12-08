// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "vecops/ops/ByteTransfer.h"
#include "vecops/ops/ByteLayout.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <gtest/gtest.h>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {
using namespace vecops::ops;

TEST(ByteTransfer, CoalescesOnlyCommonDenseSuffixAndClipsPartialRanges) {
  // The singleton's strides are irrelevant. Each logical 3x2 block is
  // dense, with a different gap between blocks on each side.
  const int64_t sizes[]{2, 3, 1, 2};
  const int64_t from[]{6, 2, 61, 1};
  const int64_t to[]{8, 2, 73, 1};
  std::array<uint8_t,12> source{};
  std::array<uint8_t,16> destination{};
  for (size_t i=0;i<source.size();++i) source[i]=i+1;
  std::vector<size_t> calls;
  copy_byte_layout({destination.data(),source.data(),sizes,to,from,4,1,1,11},
      [&](void* out,const void* in,size_t bytes) {
        calls.push_back(bytes);
        copy_bytes(out,in,bytes);
      });
  EXPECT_EQ(calls,(std::vector<size_t>{5,5}));
  EXPECT_EQ(destination,(std::array<uint8_t,16>{0,2,3,4,5,6,0,0,7,8,9,10,11,0,0,0}));
}

TEST(ByteTransfer, StridedInnerCopiesPreserveHolesAndPartialRows) {
  const int64_t sizes[]{2,73};
  const int64_t dense[]{73,1};
  const int64_t strided[]{227,3};
  for (const size_t bytes : {1,2,4,8}) {
    for (const bool pack : {false,true}) {
      const auto* from=pack ? strided : dense;
      const auto* to=pack ? dense : strided;
      std::vector<uint8_t> source(448*bytes+2), destination(source.size(),0xa7);
      for (size_t i=0;i<source.size();++i)
        source[i]=static_cast<uint8_t>(i*31+i/127);
      auto expected=destination;
      for (size_t i=17;i<137;++i) {
        const size_t row=i/73,column=i%73;
        for (size_t byte=0;byte<bytes;++byte)
          expected[1+(row*to[0]+column*to[1])*bytes+byte]
              =source[1+(row*from[0]+column*from[1])*bytes+byte];
      }
      copy_byte_layout({destination.data()+1,source.data()+1,sizes,to,from,2,bytes,17,137},copy_bytes);
      EXPECT_EQ(destination,expected);
    }
  }
}

TEST(ByteTransfer, AffineCopiesPreserveHolesWithDifferentStridesAndAlignment) {
  const int64_t sizes[]{2,73};
  const std::array<std::array<int64_t,2>,4> sources{{{73,1},{149,2},{227,3},{89,0}}};
  const std::array<std::array<int64_t,2>,3> targets{{{73,1},{155,2},{231,3}}};
  for (const size_t bytes : {1,2,3,4,5,8,16}) {
    for (const auto& from : sources) for (const auto& to : targets) {
      for (const size_t input_offset : {0,1}) for (const size_t output_offset : {0,1}) {
        SCOPED_TRACE(::testing::Message() << "bytes=" << bytes << " read stride=" << from[1]
                                         << " write stride=" << to[1] << " offsets="
                                         << input_offset << ',' << output_offset);
        std::vector<uint8_t> source(456*bytes+3),destination(source.size(),0xa7);
        for (size_t i=0;i<source.size();++i) source[i]=static_cast<uint8_t>(i*37+i/256);
        auto expected=destination;
        for (size_t i=1;i<146;++i) {
          const auto row=i/73,column=i%73;
          for (size_t byte=0;byte<bytes;++byte)
            expected[output_offset+(row*to[0]+column*to[1])*bytes+byte]=
                source[input_offset+(row*from[0]+column*from[1])*bytes+byte];
        }
        copy_byte_layout({destination.data()+output_offset,source.data()+input_offset,
                          sizes,to.data(),from.data(),2,bytes,1,146},copy_bytes);
        EXPECT_EQ(destination,expected);
      }
    }
  }
}

TEST(ByteTransfer, CopiesFloatRepresentationWithoutInterpretingNaNs) {
  const int64_t sizes[]{65}, from[]{2}, to[]{3};
  const auto guard=std::bit_cast<float>(0x12345678u);
  std::array<float,130> source;
  std::array<float,195> destination;
  destination.fill(guard);
  for (uint32_t i=0;i<source.size();++i) source[i]=std::bit_cast<float>(0x7f800001u+i);
  copy_byte_layout({destination.data(),source.data(),sizes,to,from,1,sizeof(float),0,65},copy_bytes);
  for (size_t i=0;i<destination.size();++i)
    EXPECT_EQ(std::bit_cast<uint32_t>(destination[i]),
              i%3 ? std::bit_cast<uint32_t>(guard) : std::bit_cast<uint32_t>(source[i/3*2]));
}

#if defined(__linux__)
TEST(ByteTransfer, AffineWordsMaskBothGuardPageTails) {
  const auto page_bytes=sysconf(_SC_PAGESIZE);
  ASSERT_GT(page_bytes,0);
  const auto page=static_cast<size_t>(page_bytes);
  struct GuardedBuffer {
    uint8_t* address;
    size_t page;
    ~GuardedBuffer() { if (address!=MAP_FAILED) munmap(address,2*page); }
  };
  const auto allocate=[&] {
    return GuardedBuffer{static_cast<uint8_t*>(mmap(nullptr,2*page,PROT_READ|PROT_WRITE,
                                                 MAP_PRIVATE|MAP_ANONYMOUS,-1,0)),page};
  };
  auto input=allocate();
  auto output=allocate();
  ASSERT_NE(input.address,MAP_FAILED);
  ASSERT_NE(output.address,MAP_FAILED);
  ASSERT_EQ(mprotect(input.address+page,page,PROT_NONE),0);
  ASSERT_EQ(mprotect(output.address+page,page,PROT_NONE),0);
  for (size_t i=0;i<page;++i) input.address[i]=static_cast<uint8_t>(i*53+i/107);
  for (const int64_t size : {1,2,15,16,17,31,32,33}) {
    for (const int64_t read : {0,1,2,3}) for (const int64_t write : {1,2,3}) {
      for (const size_t gap : {0,1}) {
        SCOPED_TRACE(::testing::Message() << "size=" << size << " strides=" << read << ',' << write
                                         << " gap=" << gap);
        const auto first=page-gap-4*(1+(size-1)*read);
        const auto last=page-gap-4*(1+(size-1)*write);
        std::fill_n(output.address,page,0xa7);
        std::vector<uint8_t> expected(page,0xa7);
        for (int64_t i=0;i<size;++i) for (size_t byte=0;byte<4;++byte)
          expected[last+4*i*write+byte]=input.address[first+4*i*read+byte];
        copy_byte_layout({output.address+last,input.address+first,&size,&write,&read,1,4,0,
                          static_cast<size_t>(size)},copy_bytes);
        EXPECT_TRUE(std::equal(expected.begin(),expected.end(),output.address));
      }
    }
  }
}
#endif

#if defined(__linux__) && INTPTR_MAX > INT32_MAX
TEST(ByteTransfer, SparseViewOffsetsCanExceedVectorIndexWidth) {
  const int64_t sizes[]{2}, dense[]{1}, sparse[]{(int64_t{1}<<32)+64};
  const auto span=static_cast<size_t>(sparse[0])+1;
  auto* storage=static_cast<uint8_t*>(mmap(nullptr,span,PROT_READ|PROT_WRITE,
                                        MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE,-1,0));
  ASSERT_NE(storage,MAP_FAILED);
  storage[0]=91;
  storage[sparse[0]]=153;
  storage[sparse[0]-1]=219;
  std::array<uint8_t,2> payload{};
  copy_byte_layout({payload.data(),storage,sizes,dense,sparse,1,1,0,2},copy_bytes);
  EXPECT_EQ(payload,(std::array<uint8_t,2>{91,153}));
  payload={48,72};
  copy_byte_layout({storage,payload.data(),sizes,sparse,dense,1,1,0,2},copy_bytes);
  EXPECT_EQ(storage[0],48);
  EXPECT_EQ(storage[sparse[0]],72);
  EXPECT_EQ(storage[sparse[0]-1],219);
  EXPECT_EQ(munmap(storage,span),0);
}

TEST(ByteTransfer, FourByteStridesOutsideSignedLaneOffsetsUseFullAddresses) {
  const int64_t sizes[]{2}, dense[]{1}, sparse[]{INT32_MAX / (15 * 4) + 1};
  const auto offset=static_cast<size_t>(sparse[0])*4;
  const auto extent=offset+4;
  auto* storage=static_cast<uint8_t*>(mmap(nullptr,extent,PROT_READ|PROT_WRITE,
                                        MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE,-1,0));
  ASSERT_NE(storage,MAP_FAILED);
  const std::array<uint8_t,8> first{91,10,23,40,153,53,23,98};
  for (size_t i=0;i<4;++i) {
    storage[i]=first[i];
    storage[offset+i]=first[4+i];
  }
  storage[offset-1]=219;
  std::array<uint8_t,8> payload{};
  copy_byte_layout({payload.data(),storage,sizes,dense,sparse,1,4,0,2},copy_bytes);
  EXPECT_EQ(payload,first);
  std::reverse(payload.begin(),payload.end());
  copy_byte_layout({storage,payload.data(),sizes,sparse,dense,1,4,0,2},copy_bytes);
  EXPECT_TRUE(std::equal(payload.begin(),payload.begin()+4,storage));
  EXPECT_TRUE(std::equal(payload.begin()+4,payload.end(),storage+offset));
  EXPECT_EQ(storage[offset-1],219);
  EXPECT_EQ(munmap(storage,extent),0);
}
#endif

TEST(ByteTransfer, UnalignedTailsAndZeroSizePreserveCanaries) {
  constexpr std::array<std::size_t, 15> lengths{
      0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 294912};
  std::vector<std::uint8_t> source(lengths.back() + 64);
  for (std::size_t i = 0; i < source.size(); ++i)
    source[i] = static_cast<std::uint8_t>(i * 37 + i / 256);
  copy_bytes(nullptr, nullptr, 0);
  move_bytes(nullptr, nullptr, 0);
  fill_bytes(nullptr, 0, 0);

  for (const auto size : lengths) {
    SCOPED_TRACE(size);
    for (const auto offset : {std::size_t{1}, std::size_t{17}, std::size_t{32}}) {
      std::vector<std::uint8_t> actual(size + offset + 1, 0xa7);
      auto expected = actual;
      std::copy_n(source.data() + 3, size, expected.data() + offset);
      copy_bytes(actual.data() + offset, source.data() + 3, size);
      EXPECT_EQ(actual, expected);
      std::fill_n(expected.data() + offset, size, 0xfd);
      fill_bytes(actual.data() + offset, 0xfd, size);
      EXPECT_EQ(actual, expected);
    }
  }
}

TEST(ByteTransfer, MovePreservesBothOverlapDirectionsAndExactAlias) {
  for (const auto distance : {0, 1, 3, 15, 31, 63, 64, 257}) {
    for (const auto size : {1, 15, 63, 64, 65, 129, 293}) {
      SCOPED_TRACE(::testing::Message() << "distance=" << distance << " size=" << size);
      for (const bool backward : {false, true}) {
        std::array<std::uint8_t, 576> actual;
        for (std::size_t i = 0; i < actual.size(); ++i)
          actual[i] = static_cast<std::uint8_t>(i * 73 + i / 256);
        auto expected = actual;
        const auto input = 3 + (backward ? 0 : distance);
        const auto output = 3 + (backward ? distance : 0);
        std::memmove(expected.data() + output, expected.data() + input, size);
        move_bytes(actual.data() + output, actual.data() + input, size);
        EXPECT_EQ(actual, expected);
      }
    }
  }
}
} // namespace
