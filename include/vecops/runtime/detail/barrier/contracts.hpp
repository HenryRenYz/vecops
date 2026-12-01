// SPDX-FileCopyrightText: 2026 HenryRenYz and contributors
// SPDX-License-Identifier: MIT
#pragma once
#include "vecops/platform/Isolation.h"
#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <thread>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace vecops::runtime::detail::barrier {
using WorkerId = std::uint32_t;
using DomainId = std::uint32_t;
using Epoch = std::uint64_t;
struct WaitControl {
    void* context{};
    bool (*failed)(void*) noexcept{};
    bool yield_on_stall{};
};
using Kernel = bool (*)(void*, Epoch, const WaitControl&) noexcept;
inline constexpr std::size_t minimum_lane_bytes = 16 * 1024;
static_assert(std::atomic_ref<Epoch>::is_always_lock_free);

struct Domain {
    DomainId id;
    std::vector<std::uint32_t> ancestors; // outer to inner
};
struct Worker {
    WorkerId id;
    DomainId domain;
};
struct GroupShape {
    DomainId domain;
    std::span<const std::uint32_t> ancestors;
    std::size_t width;
};

namespace detail {
inline void pause() noexcept {
#if defined(__aarch64__)
    __asm__ __volatile__("yield");
#elif defined(__x86_64__)
    _mm_pause();
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}
inline void send(Epoch* p, Epoch e) noexcept {
    std::atomic_ref<Epoch>(*p).store(e, std::memory_order_release);
}
inline bool receive(const Epoch* p, Epoch e, const WaitControl& control) noexcept {
    const std::atomic_ref<const Epoch> word(*p);
    unsigned spins = 0;
    while (word.load(std::memory_order_acquire) < e) {
        pause();
        if ((++spins & 1023) == 0) {
            if (control.failed && control.failed(control.context)) return false;
            if (control.yield_on_stall && (spins & 65535) == 0) std::this_thread::yield();
        }
    }
    return true;
}
inline void expect(bool condition, const char* reason) {
    if (!condition) throw std::invalid_argument(reason);
}
inline std::size_t align_up(std::size_t bytes, std::size_t quantum) {
    expect(std::has_single_bit(quantum), "invalid barrier alignment");
    if (bytes > std::numeric_limits<std::size_t>::max() - (quantum - 1))
        throw std::bad_array_new_length();
    return (bytes + quantum - 1) & ~(quantum - 1);
}

template<class T>
class IsolatedArray {
public:
    template<class Make>
    IsolatedArray(std::size_t size, std::size_t isolation, const Make& make)
        : alignment_(std::max(isolation, alignof(T))), stride_(align_up(sizeof(T), alignment_)) {
        if (size > std::numeric_limits<std::size_t>::max() / stride_) throw std::bad_array_new_length();
        data_ = static_cast<std::byte*>(::operator new(size * stride_, std::align_val_t(alignment_)));
        try {
            for (; size_ < size; ++size_)
                std::construct_at(pointer(size_), make(size_));
        } catch (...) {
            release();
            throw;
        }
    }
    ~IsolatedArray() { release(); }
    IsolatedArray(const IsolatedArray&) = delete;
    IsolatedArray& operator=(const IsolatedArray&) = delete;
    T& operator[](std::size_t index) noexcept { return *pointer(index); }
private:
    T* pointer(std::size_t index) noexcept { return reinterpret_cast<T*>(data_ + index * stride_); }
    void release() noexcept {
        while (size_) std::destroy_at(pointer(--size_));
        ::operator delete(data_, std::align_val_t(alignment_));
    }
    std::size_t alignment_, stride_, size_{};
    std::byte* data_;
};
} // namespace detail

struct Group {
    DomainId domain;
    std::vector<std::uint32_t> path;
    std::vector<std::size_t> lanes;
};
struct TeamView {
    std::span<const WorkerId> members; // indexed by the dense lane number
    std::span<const Group> groups;
};

// Signal references are relative to the arena, independent of a process's VA.
struct Signal {
    static constexpr auto absent = std::numeric_limits<std::size_t>::max();
    std::size_t owner = absent;
    std::size_t slot = 0;
};
class SignalLayout {
public:
    explicit SignalLayout(std::size_t width, std::size_t isolation = vecops::platform::isolation().inter_numa)
        : width_(width), isolation_(isolation) {
        detail::expect(std::has_single_bit(isolation_) &&
                       isolation_ >= std::atomic_ref<Epoch>::required_alignment,
                       "invalid barrier signal isolation");
    }
    std::size_t signal_bytes() const noexcept { return isolation_; }
    void set_stride_units(unsigned units) {
        detail::expect(!used_ && std::has_single_bit(units) &&
                       isolation_ <= Signal::absent / units,
                       "invalid barrier signal stride units");
        isolation_ *= units;
    }

    Signal word(std::size_t owner, std::size_t slot) {
        detail::expect(owner < width_ && slot < Signal::absent / isolation_,
                       "invalid barrier signal position");
        used_ = std::max(used_, (slot + 1) * isolation_);
        return {owner, slot};
    }
    std::size_t lane_bytes(std::size_t page_bytes) const {
        const auto stride = detail::align_up(std::max(used_, minimum_lane_bytes),
                                                    std::max(page_bytes, isolation_));
        detail::expect(width_ <= Signal::absent / stride, "barrier arena size overflow");
        return stride;
    }
private:
    std::size_t width_;
    std::size_t isolation_;
    std::size_t used_ = 0;
};
struct SignalMapping {
    std::byte* base;
    std::size_t lane_bytes;
    std::size_t signal_bytes = vecops::platform::isolation().inter_numa;
    std::span<std::byte* const> owners{};

    std::size_t offset(Signal signal) const noexcept {
        return signal.owner * lane_bytes + signal.slot * signal_bytes;
    }
    Epoch* address(Signal signal) const noexcept {
        if (signal.owner == Signal::absent) return nullptr;
        return reinterpret_cast<Epoch*>(owners.empty() ? base + offset(signal) :
                                        owners[signal.owner] + signal.slot * signal_bytes);
    }
    std::vector<Epoch*> addresses(std::span<const Signal> words) const {
        std::vector<Epoch*> result;
        for (auto word : words) result.push_back(address(word));
        return result;
    }
};

// Backends return one wait target per requested local lane, in binding order.
// storage owns the targets. Wait kernels never load a vtable.
struct WaitTarget {
    void* context;
    Epoch* epoch;
};
struct BoundProgram {
    Kernel wait;
    std::shared_ptr<void> storage;
    std::vector<WaitTarget> lanes;
};
template<class State>
struct LaneState {
    State schedule;
    Epoch epoch = 0;
};

// Schedules and mutable per-lane epochs can use different packing. All
// allocations and alignment decisions happen during binding.
template<Kernel Wait, bool SeparateEpoch = false, class MakeState>
BoundProgram bind_program(std::span<const std::size_t> indexes, MakeState make_state,
                          std::size_t isolation = vecops::platform::isolation().inter_numa) {
    using State = decltype(make_state(indexes.front()));
    BoundProgram result{Wait, {}, {}};
    result.lanes.reserve(indexes.size());
    if constexpr (SeparateEpoch) {
        struct Storage {
            explicit Storage(std::size_t size, std::size_t quantum) : epochs(size, quantum, [](auto) { return Epoch{0}; }) {
                states.reserve(size);
            }
            detail::IsolatedArray<Epoch> epochs;
            std::vector<State> states;
        };
        auto storage = std::make_shared<Storage>(indexes.size(), isolation);
        for (auto index : indexes) storage->states.push_back(make_state(index));
        for (std::size_t i = 0; i < indexes.size(); ++i)
            result.lanes.push_back({&storage->states[i], &storage->epochs[i]});
        result.storage = std::move(storage);
    } else {
        auto storage = std::make_shared<detail::IsolatedArray<LaneState<State>>>(
            indexes.size(), isolation, [&](std::size_t i) { return LaneState<State>{make_state(indexes[i])}; });
        for (std::size_t i = 0; i < indexes.size(); ++i) {
            auto& state = (*storage)[i];
            result.lanes.push_back({&state.schedule, &state.epoch});
        }
        result.storage = std::move(storage);
    }
    return result;
}

class Program {
public:
    virtual ~Program() = default;
    virtual BoundProgram bind(SignalMapping mapping, std::span<const std::size_t> local_lanes) const = 0;
};

class Backend {
public:
    virtual ~Backend() = default;
    virtual std::string_view name() const noexcept = 0;
    virtual std::unique_ptr<const Program> compile(TeamView team, SignalLayout& layout) const = 0;
};
} // namespace vecops::runtime::detail::barrier
