// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef _GNU_SOURCE
#  define _GNU_SOURCE
#endif
#include "vecops/memory/LinuxBackend.h"
#include "vecops/memory/ResourceModel.h"

#include <algorithm>
#include <atomic>
#include <array>
#include <charconv>
#include <cerrno>
#include <bit>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <sstream>
#include <tuple>
#include <thread>

#if defined(__linux__)
#  include <fcntl.h>
#  include <linux/magic.h>
#  include <linux/memfd.h>
#  include <linux/mempolicy.h>
#  include <sched.h>
#  include <sys/file.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <sys/syscall.h>
#  include <sys/sysmacros.h>
#  include <sys/vfs.h>
#  include <unistd.h>
#endif

namespace vecops::memory::model {
namespace {
using U = std::uint64_t;
struct PageClassUnavailable : std::system_error {
  using std::system_error::system_error;
};
void require(bool ok, const char* message) {
  if (!ok)
    throw std::invalid_argument(message);
}
void os_require(bool ok, const char* operation) {
  if (!ok)
    throw std::system_error(errno, std::generic_category(), operation);
}
std::string kernel_uuid(const char* failure) {
  std::ifstream random("/proc/sys/kernel/random/uuid");
  std::string nonce;
  std::getline(random, nonce);
  require(nonce.size() == 36 && std::all_of(nonce.begin(), nonce.end(), [](unsigned char ch) {
            return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || ch == '-';
          }), failure);
  return nonce;
}
U end(U offset, U bytes) {
  require(bytes && bytes <= std::numeric_limits<U>::max() - offset, "invalid byte range");
  return offset + bytes;
}
bool power2(U n) {
  return n && !(n & (n - 1));
}
template <class F>
auto checked(F&& fn) -> Result<decltype(fn())> {
  using T = decltype(fn());
  try {
    if constexpr (std::is_void_v<T>) {
      fn();
      return {};
    } else
      return {fn()};
  } catch (const PageClassUnavailable& e) {
    return {Error{"page_class_unavailable", e.what()}};
  } catch (const std::system_error& e) {
    return {Error{"os_error", e.what()}};
  } catch (const std::invalid_argument& e) {
    return {Error{"invalid_argument", e.what()}};
  } catch (const std::overflow_error& e) {
    return {Error{"overflow", e.what()}};
  }
}
#if defined(__linux__)
U system_page() {
  const auto n = ::sysconf(_SC_PAGESIZE);
  require(n > 0, "unknown system page size");
  return static_cast<U>(n);
}
void geometry(U bytes, U q) {
  require(power2(q) && q >= system_page() && bytes && bytes % q == 0, "invalid mapping geometry");
  require(bytes <= static_cast<U>(std::numeric_limits<std::ptrdiff_t>::max()) &&
            q <= static_cast<U>(std::numeric_limits<std::ptrdiff_t>::max()) - bytes,
          "mapping exceeds process address range");
}
std::string inode_identity(int fd) {
  struct stat st {};
  os_require(::fstat(fd, &st) == 0, "fstat backing");
  std::ifstream boot("/proc/sys/kernel/random/boot_id");
  std::string id;
  std::getline(boot, id);
  require(!id.empty(), "cannot certify host boot identity");
  return "linux:" + id + ":" + std::to_string(st.st_dev) + ":" + std::to_string(st.st_ino);
}
U huge_alignment() {
  static const U result = [] {
    U n = 0;
    std::ifstream input("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size");
    input >> n;
    return power2(n) && n >= system_page() && n <= (1ULL << 30) ? n : system_page();
  }();
  return result;
}
// When ordinary anonymous mappings already qualify for THP, asking for
// huge pages before the faults can additionally request direct compaction.
// Keep opportunistic allocation and defer only that extra hint. Probe at
// allocation time because administrators may change the policy at runtime.
bool defer_huge_advice(U bytes) {
  if (bytes < huge_alignment()) return false;
  std::string enabled, defrag;
  std::ifstream mode("/sys/kernel/mm/transparent_hugepage/enabled");
  if (!std::getline(mode, enabled) || enabled.find("[always]") == std::string::npos)
    return false;
  std::ifstream policy("/sys/kernel/mm/transparent_hugepage/defrag");
  return std::getline(policy, defrag) &&
         (defrag.find("[madvise]") != std::string::npos ||
          defrag.find("[defer+madvise]") != std::string::npos);
}
// The whole mapping already has its final mbind policy. Fault disjoint PMD
// ranges before publication. Keep the caller's cpuset, include the caller
// in the team and join every writer before inspecting or moving the root.
void populate_private(void* base, U bytes) {
  auto* data = static_cast<volatile unsigned char*>(base);
  const U page = system_page();
  const U grain = std::max<U>(huge_alignment(), 8ULL << 20);
  const auto touch = [=](U begin, U end) noexcept {
    for (U offset = begin; offset < end; offset += page) data[offset] = 0;
  };
  cpu_set_t cpus{};
  if (bytes < grain * 4 || ::sched_getaffinity(0, sizeof(cpus), &cpus) != 0)
    return touch(0, bytes);
  const U lanes = std::min<U>({8, static_cast<U>(CPU_COUNT(&cpus)), bytes / (2 * grain)});
  if (lanes < 2) return touch(0, bytes);
  std::atomic<U> cursor{0};
  const auto work = [&]() noexcept {
    for (;;) {
      const U offset = cursor.fetch_add(grain, std::memory_order_relaxed);
      if (offset >= bytes) break;
      touch(offset, std::min(bytes, offset + grain));
    }
  };
  std::vector<std::jthread> writers;
  writers.reserve(lanes - 1);
  for (U i = 1; i < lanes; ++i) {
    try {
      writers.emplace_back(work);
    } catch (const std::system_error&) {
      break;  // The caller can finish even with a restricted thread quota.
    }
  }
  work();
}

void* aligned_reservation(U bytes, U alignment) {
  require(alignment <= static_cast<U>(std::numeric_limits<std::ptrdiff_t>::max()) &&
            bytes <= static_cast<U>(std::numeric_limits<std::ptrdiff_t>::max()) - alignment,
          "aligned reservation exceeds process address range");
  const U total = bytes + alignment;
  void* base = ::mmap(nullptr, total, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  os_require(base != MAP_FAILED, "reserve aligned address");
  const auto raw = reinterpret_cast<std::uintptr_t>(base);
  const U aligned = (raw + alignment - 1) & ~(alignment - 1);
  const U prefix = aligned - raw, suffix = total - prefix - bytes;
  if (prefix) ::munmap(base, prefix);
  if (suffix) ::munmap(reinterpret_cast<void*>(aligned + bytes), suffix);
  return reinterpret_cast<void*>(aligned);
}
struct AnonymousRoot {
  void* parking = MAP_FAILED;
  U bytes = 0;
  pid_t creator = ::getpid();
  bool active = false;
  void* location = MAP_FAILED;
  // Allocate the holder before fork. Child teardown deliberately drops no
  // creator-owned callback/ledger lock; its copied holder dies with the process.
  std::unique_ptr<std::shared_ptr<void>> lifetime;
  std::mutex mutex;
  ~AnonymousRoot() {
    if (creator != ::getpid()) { (void)lifetime.release(); return; }
    // DONTFORK prevents child COW allocation; never touch inherited stale VAs.
    if (creator == ::getpid() && parking != MAP_FAILED) {
      if (active) std::terminate();
      ::munmap(parking, bytes);
    }
  }
};
void same_process(const AnonymousRoot& root) {
  require(root.creator == ::getpid(), "private_movable backing cannot be inherited across fork");
}
/** Source and destination must be wholly owned, locked and quiescent. On
 * failure Linux may already have removed the target. Recover only with
 * NOREPLACE; uncertainty/rollback failure uses the existing backend fail-stop
 * policy rather than overwriting a foreign VMA or returning an invalid range. */
void move_anonymous(void* source, void* target, U bytes) {
#if defined(MREMAP_DONTUNMAP) && defined(MAP_FIXED_NOREPLACE)
  void* moved = ::mremap(source, bytes, bytes, MREMAP_MAYMOVE | MREMAP_FIXED | MREMAP_DONTUNMAP, target);
  if (moved == MAP_FAILED) {
    const int error = errno;
    void* placeholder = ::mmap(target, bytes, PROT_NONE,
                                MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0);
    if (placeholder != target) std::terminate();
    // Registration or advice can split a live root into multiple VMAs.
    // Kernels requiring a single source VMA reject a spanning move with
    // EFAULT. Keep the common one-call path and bisect only that failure.
    // The caller holds both ranges quiescent for the entire transaction.
    if (error == EFAULT && bytes > system_page()) {
      const U prefix = (bytes / system_page() / 2) * system_page();
      move_anonymous(source, target, prefix);
      try {
        move_anonymous(static_cast<char*>(source) + prefix,
                       static_cast<char*>(target) + prefix, bytes - prefix);
      } catch (...) {
        // Restore the original pages and permissions and make the
        // partially populated target inaccessible again before returning.
        try { move_anonymous(target, source, prefix); }
        catch (...) { std::terminate(); }
        throw;
      }
      return;
    }
    throw std::system_error(error, std::generic_category(), "move private_movable backing");
  }
  if (moved != target || ::mprotect(source, bytes, PROT_NONE)) std::terminate();
#else
  (void)source; (void)target; (void)bytes;
  throw std::invalid_argument("private_movable requires Linux DONTUNMAP/NOREPLACE support");
#endif
}
void attach_anonymous(AnonymousRoot& root, void* target, int prot) {
  same_process(root);
  require(!root.active, "private_movable permits only one active whole-root mapping");
  move_anonymous(root.parking, target, root.bytes);
  if (::mprotect(target, root.bytes, prot)) {
    const int error = errno;
    try { move_anonymous(target, root.parking, root.bytes); }
    catch (...) { std::terminate(); }
    if (::mprotect(root.parking, root.bytes, PROT_READ | PROT_WRITE)) std::terminate();
    throw std::system_error(error, std::generic_category(), "protect private_movable mapping");
  }
  root.active = true;
  root.location = target;
}
void park_anonymous(AnonymousRoot& root, void* target, int old_prot) {
  same_process(root);
  require(root.active && root.location == target, "private_movable active mapping differs");
  // An external registration provider may restore inheritance on a subrange.
  // Reapply the root's fork policy while quiescent, before moving any pages.
  os_require(::madvise(target,root.bytes,MADV_DONTFORK)==0,
             "restore private_movable fork policy");
  move_anonymous(target, root.parking, root.bytes);
  if (::mprotect(root.parking, root.bytes, PROT_READ | PROT_WRITE)) {
    const int error = errno;
    try { move_anonymous(root.parking, target, root.bytes); }
    catch (...) { std::terminate(); }
    if (::mprotect(target, root.bytes, old_prot)) std::terminate();
    throw std::system_error(error, std::generic_category(), "protect parked private_movable backing");
  }
  root.active = false;
  root.location = root.parking;
}
std::vector<U> anonymous_page_sizes(void* address, U bytes) {
  // Cold observation only, not a persistent THP guarantee. Do not attribute
  // merged-VMA totals to a subrange or infer physical pages from logical q.
  std::ifstream file("/proc/self/smaps");
  std::string line;
  bool exact = false;
  while (std::getline(file, line)) {
    if (line.find('-') != std::string::npos && line.find(':') > line.find(' ')) {
      std::istringstream row(line); std::string extent; row >> extent;
      const auto dash = extent.find('-');
      if (dash == std::string::npos) continue;
      const U a = std::stoull(extent.substr(0, dash), nullptr, 16),
              z = std::stoull(extent.substr(dash + 1), nullptr, 16);
      exact = a == reinterpret_cast<std::uintptr_t>(address) && z - a == bytes;
    } else if (exact && line.starts_with("AnonHugePages:")) {
      U kb = 0; std::istringstream row(line.substr(14)); row >> kb;
      if (!row || kb > bytes / 1024) return {};
      if (!kb) return {system_page()};
      if (kb * 1024 == bytes) return {huge_alignment()};
      return {system_page(), huge_alignment()};
    }
  }
  return {};
}
struct Descriptor {
  int fd = -1;
  int imported_lease = -1;
  int imported_capacity_witness = -1;
  int capacity_witness = -1; // Borrowed from lifetime.
  pid_t creator_pid = ::getpid();
  std::shared_ptr<void> lifetime;
  ~Descriptor() {
    if (fd >= 0)
      ::close(fd);
    if (imported_capacity_witness >= 0)
      ::close(imported_capacity_witness);
    if (imported_lease >= 0)
      ::close(imported_lease);
  }
};
int open_memory_file(U huge_page) {
  unsigned flags = MFD_CLOEXEC;
  if (huge_page)
    flags |= MFD_HUGETLB | (static_cast<unsigned>(std::countr_zero(huge_page)) << MFD_HUGE_SHIFT);
  return static_cast<int>(::syscall(SYS_memfd_create, "vecops-pool", flags));
}

struct PublicationRecord {
  U pid, fd, offset, bytes, physical_page, capacity_witness;
  std::array<char, 36> nonce;
};

struct PublicationAddress {
  U pid, fd;
  std::string_view nonce;
};
PublicationAddress publication_address(std::string_view name) {
  constexpr std::string_view prefix = "/vecops-";
  require(name.starts_with(prefix), "invalid backing publication token");
  name.remove_prefix(prefix.size());
  const auto decimal = [&] {
    const auto delimiter = name.find('-');
    require(delimiter != std::string_view::npos && delimiter > 0, "invalid publication descriptor");
    U result = 0;
    auto stop = name.data() + delimiter;
    const auto parsed = std::from_chars(name.data(), stop, result);
    require(parsed.ec == std::errc{} && parsed.ptr == stop, "invalid publication descriptor");
    name.remove_prefix(delimiter + 1);
    return result;
  };
  const U pid = decimal(), fd = decimal();
  require(pid && pid <= std::numeric_limits<pid_t>::max() && fd <= std::numeric_limits<int>::max() && name.size() == 36,
          "invalid backing publication token");
  return {pid, fd, name};
}

// The independent control inode owns a kernel lease, so importing and
// withdrawing a name cannot race with reclaiming the referenced range.
struct Publication {
  std::shared_ptr<Descriptor> control = std::make_shared<Descriptor>();
  std::shared_ptr<Descriptor> data;
  std::shared_ptr<void> parent, range;
  std::string name;
  std::unique_ptr<Publication> next;
  bool withdrawn = false;

  void withdraw() {
    if (withdrawn)
      return;
    const U revoked = 0;
    ssize_t written;
    do {
      written = ::pwrite(control->fd, &revoked, sizeof(revoked), 0);
    } while (written < 0 && errno == EINTR);
    os_require(written == sizeof(revoked), "revoke shared backing publication");
    withdrawn = true;
  }

  bool quiescent() const {
    return withdrawn && ::flock(control->fd, LOCK_EX | LOCK_NB) == 0;
  }
};

// Only cross-rank aliases that outlive the publisher enter this queue.
// Destructors do not wait for another rank while holding runtime locks.
class PublicationRetirements {
public:
  void defer(std::unique_ptr<Publication> entry) {
    std::lock_guard lock(mutex_);
    entry->next = std::move(pending_);
    pending_ = std::move(entry);
    nonempty_.store(true, std::memory_order_release);
  }

  void poll() {
    if (!nonempty_.load(std::memory_order_acquire))
      return;
    std::unique_ptr<Publication> complete;
    {
      std::lock_guard lock(mutex_);
      auto* current = &pending_;
      while (*current) {
        auto& entry = **current;
        // A child cannot complete or unlock a publisher's retirement.
        if (entry.control->creator_pid == ::getpid() && entry.quiescent()) {
          auto ready = std::move(*current);
          *current = std::move(ready->next);
          ready->next = std::move(complete);
          complete = std::move(ready);
        } else {
          current = &entry.next;
        }
      }
      nonempty_.store(bool(pending_), std::memory_order_release);
    }
    while (complete) {
      auto next = std::move(complete->next);
      complete = std::move(next);
    }
  }

private:
  std::mutex mutex_;
  std::unique_ptr<Publication> pending_;
  std::atomic<bool> nonempty_{false};
};
PublicationRetirements& publication_retirements() {
  // Root charges must not be released by static teardown while a peer has a
  // lease. The kernel closes this process's descriptors at process exit.
  struct ProcessQueue {
    pid_t pid = ::getpid();
    PublicationRetirements queue;
  };
  static std::atomic<ProcessQueue*> active{nullptr};
  auto* current = active.load(std::memory_order_acquire);
  if (!current || current->pid != ::getpid()) {
    auto candidate = std::make_unique<ProcessQueue>();
    while (!current || current->pid != candidate->pid) {
      if (active.compare_exchange_weak(current, candidate.get(), std::memory_order_acq_rel))
        return candidate.release()->queue;
    }
  }
  return current->queue;
}
// One sparse file per compatible private bank. An extent can be returned while
// other allocations of the same inode remain mapped at higher offsets.
class SparseFile {
public:
  explicit SparseFile(U huge_page) : descriptor(std::make_shared<Descriptor>()) {
    descriptor->fd = open_memory_file(huge_page);
    os_require(descriptor->fd >= 0, "create private page bank");
    identity = inode_identity(descriptor->fd);
  }

  struct Span {
    U offset = 0;
    U bytes = 0;
    U owner = 0;
  };
  Span acquire(U bytes, const std::shared_ptr<void>& lifetime) {
    require(descriptor->creator_pid == ::getpid(), "private page bank cannot be inherited across fork");
    const std::lock_guard lock(mutex_);
    require(next_ != std::numeric_limits<U>::max(), "private backing generation exhausted");
    const U owner = next_++;
    for (auto it = extents_.begin(); it != extents_.end(); ++it) {
      auto& extent = it->second;
      if (extent.owner || extent.bytes < bytes)
        continue;
      if (extent.bytes > bytes)
        extents_.emplace(it->first + bytes, Extent{extent.bytes - bytes, 0, {}});
      extent = {bytes, owner, lifetime};
      return {it->first, bytes, owner};
    }

    const auto offset = size_;
    const auto next = end(offset, bytes);
    require(next <= static_cast<U>(std::numeric_limits<off_t>::max()), "page bank exceeds off_t range");
    auto it = extents_.emplace(offset, Extent{bytes, owner, lifetime}).first;
    if (::ftruncate(descriptor->fd, static_cast<off_t>(next)) != 0) {
      const auto error = errno;
      extents_.erase(it);
      throw std::system_error(error, std::generic_category(), "grow private page bank");
    }
    size_ = next;
    return {offset, bytes, owner};
  }

  void discard(const Span& root, U offset, U bytes) {
    std::shared_ptr<void> retired;
    {
      const std::lock_guard lock(mutex_);
      auto after = extents_.upper_bound(offset);
      require(after != extents_.begin(), "idle range has no associated file extent");
      auto it = std::prev(after);
      const U stop = end(offset, bytes), limit = end(it->first, it->second.bytes);
      require(it->second.owner == root.owner && stop <= limit, "idle discard crosses backing ownership");
      std::map<U, Extent> additions;
      if (offset != it->first)
        additions.emplace(offset, Extent{bytes, 0, {}});
      if (stop != limit)
        additions.emplace(stop, Extent{limit - stop, root.owner, it->second.lifetime});
      os_require(punch(descriptor->fd, offset, bytes), "discard idle private file pages");
      if (offset != it->first) {
        it->second.bytes = offset - it->first;
      } else {
        retired = std::move(it->second.lifetime);
        it->second = {bytes, 0, {}};
      }
      extents_.merge(additions);
      coalesce(extents_.find(offset));
    }
  }

  void release(const Span& root) noexcept {
    if (descriptor->creator_pid != ::getpid())
      return;
    // Retire the charge outside the extent lock; its deleter can acquire the
    // runtime lock. Recycled interior ranges are now owned by another lease.
    std::shared_ptr<void> retired;
    {
      const std::lock_guard lock(mutex_);
      auto it = extents_.lower_bound(root.offset);
      while (it != extents_.end() && it->first < root.offset + root.bytes) {
        auto& extent = it->second;
        if (extent.owner == root.owner && punch(descriptor->fd, it->first, extent.bytes)) {
          retired = std::move(extent.lifetime);
          extent.owner = 0;
          it = std::next(coalesce(it));
        } else {
          // Retain charges for failed holes until file destruction.
          ++it;
        }
      }
    }
  }

  static bool punch(int fd, U offset, U bytes) noexcept {
    int rc;
    do {
      rc = ::fallocate(fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE,
                       static_cast<off_t>(offset), static_cast<off_t>(bytes));
    } while (rc != 0 && errno == EINTR);
    return rc == 0;
  }

  ~SparseFile() {
    // Physical retirement must precede the release of quarantined charges.
    if (descriptor->fd >= 0) {
      ::close(descriptor->fd);
      descriptor->fd = -1;
    }
  }

  const std::shared_ptr<Descriptor> descriptor;
  std::string identity;

private:
  struct Extent {
    U bytes;
    U owner;
    std::shared_ptr<void> lifetime;
  };
  using Extents = std::map<U, Extent>;
  Extents::iterator coalesce(Extents::iterator it) {
    auto next = std::next(it);
    if (next != extents_.end() && !next->second.owner) {
      it->second.bytes += next->second.bytes;
      extents_.erase(next);
    }
    if (it != extents_.begin()) {
      auto prev = std::prev(it);
      if (!prev->second.owner) {
        prev->second.bytes += it->second.bytes;
        extents_.erase(it);
        return prev;
      }
    }
    return it;
  }

  std::mutex mutex_;
  Extents extents_;
  U size_ = 0;
  U next_ = 1;
};
struct FileRange {
  std::unique_ptr<std::shared_ptr<SparseFile>> owner = std::make_unique<std::shared_ptr<SparseFile>>();
  SparseFile::Span span;
  SparseFile& file() const { return **owner; }
  ~FileRange() {
    if (!span.owner)
      return;
    if (file().descriptor->creator_pid == ::getpid())
      file().release(span);
    else
      (void)owner.release(); // Never enter a creator-owned lock from its forked child.
  }
};
class Backing final : public SharedBacking {
public:
  AllocationInfo allocation;
  std::shared_ptr<AnonymousRoot> anonymous;
  std::unique_ptr<FileRange> file_range;
  std::shared_ptr<Descriptor> descriptor;
  // Keep the immediate parent, not only its fd: it may own an arena slice
  // ticket in addition to the descriptor's root physical-capacity charge.
  std::shared_ptr<Backing> parent;
  std::shared_ptr<void> lifetime;
  std::string identity;
  U file_offset = 0;
  U physical_page = 0;
  mutable std::mutex publication_mutex;
  mutable std::unique_ptr<Publication> publication;
  const AllocationInfo& info() const override {
    return allocation;
  }
  ~Backing() override;
  Result<PhysicalBackingLocation> physical_location() const override {
    return checked([&] {
      if (anonymous) same_process(*anonymous);
      return PhysicalBackingLocation{identity, file_offset};
    });
  }
  Result<std::any> export_handle() const override;
  Result<void> withdraw_export() const override;
};
struct ReservationState {
  void* address = MAP_FAILED;
  U bytes = 0, q = 0;
  std::mutex mutex;
  std::map<U, U> mapped;
  pid_t creator = ::getpid();
  ~ReservationState() {
    if (creator == ::getpid() && address != MAP_FAILED)
      ::munmap(address, static_cast<std::size_t>(bytes));
  }
};
class Reservation final : public VirtualReservation {
public:
  std::shared_ptr<ReservationState> state;
  U size_bytes() const override {
    return state->bytes;
  }
  U page_bytes() const override {
    return state->q;
  }
};
int protection(std::span<const AccessMode> access) {
  if (access.empty())
    return PROT_READ | PROT_WRITE;
  int p = 0;
  for (auto a : access) {
    require(a == AccessMode::read || a == AccessMode::write, "unknown mapping right");
    const int bit = a == AccessMode::read ? PROT_READ : PROT_WRITE;
    require(!(p & bit), "duplicate mapping right");
    p |= bit;
  }
  return p;
}
} // namespace
class details::LinuxMappedRange final : public MappedRange {
public:
  std::shared_ptr<ReservationState> reservation;
  std::shared_ptr<Backing> backing;
  MapRequest request{};
  int prot = PROT_READ | PROT_WRITE;
  std::atomic<U> version{1};
  mutable std::weak_ptr<void> view_owner; // protected by reservation->mutex
  bool complete = true;
  ~LinuxMappedRange() override {
    if (!reservation || reservation->creator != ::getpid())
      return;
    std::lock_guard lock(reservation->mutex);
    auto* address = static_cast<char*>(reservation->address) + request.target_offset_bytes;
    if (backing->anonymous) {
      std::lock_guard root_lock(backing->anonymous->mutex);
      try { park_anonymous(*backing->anonymous, address, prot); }
      catch (...) { std::terminate(); }
      reservation->mapped.erase(request.target_offset_bytes);
      return;
    }
    // Existing reservation, size and alignment were certified at map time.
    // mmap replacing an existing VMA atomically removes the physical mapping.
    const auto result = ::mmap(address, static_cast<std::size_t>(request.size_bytes), PROT_NONE,
                               MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0);
    if (result == MAP_FAILED)
      std::terminate(); // never leave a stale live mapping silently
    reservation->mapped.erase(request.target_offset_bytes);
  }
  Result<void*> data() const override {
    if (reservation->creator != ::getpid()) return {Error{"invalid_argument", "mapping cannot be inherited across fork"}};
    return {static_cast<char*>(reservation->address) + request.target_offset_bytes};
  }
  U generation() const override {
    return version.load();
  }

private:
  Result<PinnedMapping> pin_view(std::shared_ptr<MappedRange>, const std::string& id) const override;
};
namespace {
using Mapping = details::LinuxMappedRange;
std::shared_ptr<Backing> as_backing(std::shared_ptr<SharedBacking> b) {
  auto p = std::dynamic_pointer_cast<Backing>(std::move(b));
  require(p != nullptr, "backing belongs to a different backend");
  return p;
}
void validate_map(const ReservationState& s, const Backing& b, const MapRequest& r) {
  require(s.creator == ::getpid(), "virtual reservation cannot be inherited across fork");
  require(end(r.target_offset_bytes, r.size_bytes) <= s.bytes &&
            end(r.backing_offset_bytes, r.size_bytes) <= b.info().mapped_bytes,
          "mapping outside reservation/backing");
  if (b.anonymous) {
    same_process(*b.anonymous);
    require(r.backing_offset_bytes == 0 && r.size_bytes == b.info().mapped_bytes,
            "private_movable mapping must cover its whole root");
  }
  const U q = std::max({s.q, b.info().page_bytes, b.physical_page});
  require((reinterpret_cast<std::uintptr_t>(s.address) + r.target_offset_bytes) % q == 0 &&
            (b.file_offset + r.backing_offset_bytes) % q == 0, "unaligned physical page mapping");
  require(s.q >= b.info().page_bytes && r.target_offset_bytes % q == 0 && r.backing_offset_bytes % q == 0 &&
            r.size_bytes % q == 0,
          "unaligned backing mapping");
}
void map_at(const ReservationState& s, const Backing& b, const MapRequest& r, int prot) {
  auto* address = static_cast<char*>(s.address) + r.target_offset_bytes;
  void* p = ::mmap(address, static_cast<std::size_t>(r.size_bytes), prot, MAP_SHARED | MAP_FIXED, b.descriptor->fd,
                   static_cast<off_t>(b.file_offset + r.backing_offset_bytes));
  os_require(p != MAP_FAILED, "map backing into reserved address");
  if (!b.allocation.shareable && ::madvise(p, r.size_bytes, MADV_DONTFORK) != 0) {
    const int error = errno;
    if (::mmap(address, r.size_bytes, PROT_NONE,
               MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0) == MAP_FAILED)
      std::terminate();
    throw std::system_error(error, std::generic_category(), "exclude private mapping from fork");
  }
}
void bind_address(void* p, U bytes, const std::vector<unsigned>& nodes) {
  if (!nodes.empty()) {
    const unsigned highest = *std::max_element(nodes.begin(), nodes.end());
    require(highest < 1048576, "NUMA identifier exceeds backend mask limit");
    constexpr auto bits = 8 * sizeof(unsigned long);
    std::vector<unsigned long> mask(highest / bits + 1);
    for (auto n : nodes)
      mask[n / bits] |= 1UL << (n % bits);
    // The Linux nodemask ABI reserves one sentinel bit beyond the usable mask.
    // Passing highest+1 drops that highest selected bit (node0 becomes empty).
    os_require(::syscall(SYS_mbind, p, static_cast<unsigned long>(bytes), MPOL_BIND, mask.data(),
                         static_cast<unsigned long>(mask.size() * bits) + 1, MPOL_MF_STRICT) == 0,
               "bind backing NUMA policy");
  }
 }
// fallocate() faults the file without using a user VMA. Its NUMA policy must
// be in force on this thread, including named tmpfs and hugetlbfs backings.
class FileAllocationPolicy {
public:
  explicit FileAllocationPolicy(const std::vector<unsigned>& nodes) {
    if (nodes.empty())
      return;
    constexpr U bits = sizeof(unsigned long) * 8;
    static const U highest_possible = [] {
      std::ifstream input("/sys/devices/system/node/possible");
      std::string range;
      input >> range;
      if (range.empty())
        return U{0};
      const auto last = range.find_last_of("-,");
      return static_cast<U>(std::stoull(range.substr(last == std::string::npos ? 0 : last + 1)));
    }();
    const U highest = std::max<U>(highest_possible, *std::max_element(nodes.begin(), nodes.end()));
    require(highest < 1048576, "NUMA identifier exceeds backend mask limit");
    previous_.resize(highest / bits + 1);
    std::vector<unsigned long> selected(previous_.size());
    for (auto node : nodes)
      selected[node / bits] |= 1UL << (node % bits);
    maxnode_ = selected.size() * bits + 1;
    os_require(::syscall(SYS_get_mempolicy, &mode_, previous_.data(), maxnode_, nullptr, 0) == 0,
               "read file allocation NUMA policy");
    if (mode_ != MPOL_BIND || selected != previous_) {
      os_require(::syscall(SYS_set_mempolicy, MPOL_BIND, selected.data(), maxnode_) == 0,
                 "bind file allocation NUMA policy");
      restore_ = true;
    }
  }

  ~FileAllocationPolicy() {
    if (!restore_)
      return;
    const bool empty_policy = std::all_of(previous_.begin(), previous_.end(), [](auto mask) { return !mask; });
    if (::syscall(SYS_set_mempolicy, mode_, empty_policy ? nullptr : previous_.data(),
                  empty_policy ? 0 : maxnode_) != 0)
      std::terminate();
  }

private:
  int mode_ = MPOL_DEFAULT;
  U maxnode_ = 0;
  std::vector<unsigned long> previous_;
  bool restore_ = false;
};
void commit_file_pages(int fd, U offset, U bytes, const std::vector<unsigned>& nodes) {
  const FileAllocationPolicy placement(nodes);
  int result;
  do {
    result = ::fallocate(fd, 0, static_cast<off_t>(offset), static_cast<off_t>(bytes));
  } while (result && errno == EINTR);
  os_require(result == 0, "commit file backing pages");
}
bool has_hugetlb(U page, U bytes, const std::vector<unsigned>& nodes) {
  if (page <= system_page() || nodes.empty())
    return false;
  U available = 0;
  for (auto node : nodes) {
    const U free = LinuxPageStore::huge_page_free(node, page);
    if (free >= bytes - available)
      return true;
    available += free;
  }
  return false;
}

#endif
} // namespace
U LinuxPageStore::huge_page_free(unsigned node, U page) {
  std::ifstream file("/sys/devices/system/node/node" + std::to_string(node) +
                     "/hugepages/hugepages-" + std::to_string(page / 1024) + "kB/free_hugepages");
  U free = 0;
  return file >> free && page && free <= std::numeric_limits<U>::max() / page ? free * page : 0;
}

std::vector<U> LinuxPageStore::huge_page_candidates(const BackingRequest& r, U alignment) const {
  std::vector<U> choices;
#if defined(__linux__)
  if (!alignment || r.mode != BackingMode::shareable_remappable)
    return choices;
  const auto pool = std::find_if(bindings_.begin(), bindings_.end(), [&](const auto& b) { return b.pool == r.pool; });
  if (pool == bindings_.end() || pool->numa_nodes.empty())
    return choices;
  static const auto sizes = [] {
    std::vector<U> result;
    std::error_code error;
    const std::filesystem::directory_iterator last;
    auto entry = std::filesystem::directory_iterator("/sys/kernel/mm/hugepages", error);
    for (; !error && entry != last; entry.increment(error)) {
      const auto name = entry->path().filename().string();
      if (!name.starts_with("hugepages-") || !name.ends_with("kB"))
        continue;
      try {
        const U kib = std::stoull(name.substr(10, name.size() - 12));
        if (kib <= std::numeric_limits<U>::max() / 1024 && power2(kib * 1024) && kib * 1024 > system_page())
          result.push_back(kib * 1024);
      } catch (const std::logic_error&) {
      }
    }
    std::sort(result.rbegin(), result.rend());
    return result;
  }();
  for (const auto page : sizes)
    if (alignment % page == 0 && r.bytes % page == 0 && has_hugetlb(page, r.bytes, pool->numa_nodes))
      choices.push_back(page);
#else
  (void)r;
  (void)alignment;
#endif
  return choices;
}
struct LinuxPageStore::Files {
#if defined(__linux__)
  std::mutex mutex;
  std::map<std::tuple<std::string, U, U>, std::weak_ptr<SparseFile>> private_banks;
#endif
};
LinuxPageStore::LinuxPageStore(std::vector<LinuxPoolBinding> bindings)
  : files_(std::make_shared<Files>()), bindings_(std::move(bindings)) {
  std::map<std::string, bool> seen;
  for (const auto& b : bindings_)
    require(!b.pool.empty() && !b.address_space.empty() && seen.emplace(b.pool, true).second,
            "duplicate or empty pool backend binding");
}
bool LinuxPageStore::private_movable_supported() {
#if defined(__linux__) && defined(MREMAP_DONTUNMAP) && defined(MAP_FIXED_NOREPLACE)
  static const bool supported = [] {
    const U n = system_page();
    void* source = ::mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (source == MAP_FAILED) return false;
    // Probe NOREPLACE without releasing an existing VMA, including old kernels
    // that ignore unknown mmap flags and return a different address.
    errno = 0;
    void* collision = ::mmap(source, n, PROT_NONE,
                              MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0);
    const bool noreplace = collision == MAP_FAILED && errno == EEXIST;
    if (collision != MAP_FAILED) ::munmap(collision, n);
    bool success = false;
    if (noreplace && ::madvise(source, n, MADV_DONTFORK) == 0) {
      *static_cast<volatile unsigned char*>(source) = 93;
      // Kernel-selected target means unsupported flags cannot destroy a caller
      // placeholder during this capability probe.
      // libc consumes the fifth argument for DONTUNMAP even without FIXED.
      // An explicit null selects the kernel target on every supported ABI.
      void* target = ::mremap(source, n, n, MREMAP_MAYMOVE | MREMAP_DONTUNMAP, nullptr);
      if (target != MAP_FAILED) {
        success = *static_cast<volatile unsigned char*>(target) == 93 && ::mprotect(source, n, PROT_NONE) == 0;
        ::munmap(target, n);
      }
    }
    ::munmap(source, n);
    return success;
  }();
  return supported;
#else
  return false;
#endif
}
Result<std::shared_ptr<SharedBacking>> LinuxPageStore::allocate(const BackingRequest& r,
                                                                std::shared_ptr<void> lifetime,
                                                                std::optional<U> physical_page,
                                                                int capacity_witness) const {
  return checked([&]() -> std::shared_ptr<SharedBacking> {
#if defined(__linux__)
    geometry(r.bytes, r.page_bytes);
    require(r.mode == BackingMode::private_memory || r.mode == BackingMode::shareable_remappable || r.mode == BackingMode::private_movable,
            "unknown backing mode");
    require(!r.id.empty() && !r.owner.empty(), "empty backing identity");
    require(r.bytes <= static_cast<U>(std::numeric_limits<off_t>::max()), "backing exceeds off_t range");
    auto out = std::make_shared<Backing>();
    if (r.mode == BackingMode::private_movable) {
      require(private_movable_supported(), "private_movable unsupported by this Linux kernel");
      require(r.export_to.empty(), "private_movable cannot be exported");
      const auto it = std::find_if(bindings_.begin(), bindings_.end(), [&](const auto& b) { return b.pool == r.pool; });
      require(it != bindings_.end(), "unknown pool backend binding");
      auto root = std::make_shared<AnonymousRoot>();
      root->bytes = r.bytes; root->lifetime = std::make_unique<std::shared_ptr<void>>(std::move(lifetime));
      root->parking = aligned_reservation(r.bytes, std::max(r.page_bytes, huge_alignment()));
      void* memory = root->parking;
      os_require(::mprotect(memory, r.bytes, PROT_READ | PROT_WRITE) == 0, "materialize private_movable backing");
      os_require(::madvise(memory, r.bytes, MADV_DONTFORK) == 0, "exclude private_movable from fork");
      bind_address(memory, r.bytes, it->numa_nodes);
      // Advisory only; ordinary physical pages remain a valid result.
      const bool defer = defer_huge_advice(r.bytes);
      if (!defer) ::madvise(memory, r.bytes, MADV_HUGEPAGE);
      populate_private(memory, r.bytes);
      if (defer) ::madvise(memory, r.bytes, MADV_HUGEPAGE);
      root->location = root->parking;
      out->anonymous = std::move(root);
      std::ifstream boot("/proc/sys/kernel/random/boot_id"); std::string host; std::getline(boot, host);
      require(!host.empty(), "cannot certify host boot identity");
      const auto nonce = kernel_uuid("cannot mint private_movable kernel root identity");
      out->identity = "linux-anon:" + host + ":" + nonce;
      out->allocation = {r.id, it->address_space, r.bytes, r.bytes, r.page_bytes,
                         anonymous_page_sizes(memory, r.bytes), {{0, r.bytes, r.pool}}, false, true, 1, r.mode};
      return out;
    }
    const auto it = std::find_if(bindings_.begin(), bindings_.end(), [&](const auto& b) { return b.pool == r.pool; });
    require(it != bindings_.end(), "unknown pool backend binding");
    U actual_page = system_page();
    if (r.mode == BackingMode::shareable_remappable) {
      out->descriptor = std::make_shared<Descriptor>();
      out->descriptor->lifetime = std::move(lifetime);
      out->descriptor->capacity_witness = capacity_witness;
      const U chosen = physical_page.value_or(system_page());
      geometry(r.bytes, chosen);
      try {
        out->descriptor->fd = open_memory_file(chosen == system_page() ? 0 : chosen);
        os_require(out->descriptor->fd >= 0, "create shareable backing file");
        os_require(::ftruncate(out->descriptor->fd, static_cast<off_t>(r.bytes)) == 0, "size shared backing");
        out->identity = inode_identity(out->descriptor->fd);
        commit_file_pages(out->descriptor->fd, 0, r.bytes, it->numa_nodes);
      } catch (const std::system_error& failure) {
        const auto err = failure.code().value();
        if (physical_page && (err == ENOMEM || err == ENOSPC || err == EPERM || err == EOPNOTSUPP))
          throw PageClassUnavailable(failure.code(), failure.what());
        throw;
      }
      actual_page = chosen;
    } else {
      const auto allocate_range = [&](U huge) {
        auto range = std::make_unique<FileRange>();
        {
          const std::lock_guard lock(files_->mutex);
          auto& bank = files_->private_banks[{r.pool, r.page_bytes, huge}];
          auto& file = *range->owner;
          file = bank.lock();
          if (!file || file->descriptor->creator_pid != ::getpid()) {
            file = std::make_shared<SparseFile>(huge);
            bank = file;
          }
        }
        range->span = range->file().acquire(r.bytes, lifetime);
        commit_file_pages(range->file().descriptor->fd, range->span.offset, r.bytes, it->numa_nodes);
        return range;
      };
      std::unique_ptr<FileRange> range;
      if (has_hugetlb(r.page_bytes, r.bytes, it->numa_nodes)) {
        try {
          range = allocate_range(r.page_bytes);
          actual_page = r.page_bytes;
        } catch (const std::system_error& failure) {
          switch (failure.code().value()) {
          case ENOMEM:
          case ENOSPC:
          case EPERM:
          case EOPNOTSUPP:
          case EINVAL:
            break;
          default:
            throw;
          }
        }
      }
      if (!range)
        range = allocate_range(0);
      out->descriptor = range->file().descriptor;
      out->file_offset = range->span.offset;
      out->identity = range->file().identity;
      out->file_range = std::move(range);
    }
    out->physical_page = actual_page;
    out->allocation = {r.id,
                       it->address_space,
                       r.bytes,
                       r.bytes,
                       r.page_bytes,
                       {actual_page},
                       {{0, r.bytes, r.pool}},
                       r.mode == BackingMode::shareable_remappable,
                       true,
                       out->file_range ? out->file_range->span.owner : 1, r.mode};
    return out;
#else
    (void)r;
    (void)lifetime;
    (void)physical_page;
    (void)capacity_witness;
    throw std::invalid_argument("Linux page store unavailable on this platform");
#endif
  });
}
Result<std::shared_ptr<SharedBacking>> LinuxPageStore::import_backing(const LinuxBackingHandle& handle) const {
  return checked([&]() -> std::shared_ptr<SharedBacking> {
#if defined(__linux__)
    const auto address = publication_address(handle.name);
    require(handle.allocation.mode == BackingMode::shareable_remappable && handle.allocation.shareable && handle.allocation.remappable, "invalid shared backing metadata");
    geometry(handle.allocation.mapped_bytes, handle.allocation.page_bytes);
    auto out = std::make_shared<Backing>();
    out->descriptor = std::make_shared<Descriptor>();
    auto& descriptor = *out->descriptor;
    const auto path = "/proc/" + std::to_string(address.pid) + "/fd/";
    descriptor.imported_lease = ::open((path + std::to_string(address.fd)).c_str(), O_RDONLY | O_CLOEXEC);
    os_require(descriptor.imported_lease >= 0, "open shared backing publication");
    os_require(::flock(descriptor.imported_lease, LOCK_SH | LOCK_NB) == 0, "lease shared backing publication");
    PublicationRecord record{};
    ssize_t count;
    do {
      count = ::pread(descriptor.imported_lease, &record, sizeof(record), 0);
    } while (count < 0 && errno == EINTR);
    require(count == sizeof(record) && record.pid == address.pid &&
                record.fd <= std::numeric_limits<int>::max() &&
                std::equal(record.nonce.begin(), record.nonce.end(), address.nonce.begin()),
            "invalid or withdrawn shared backing publication");
    if (record.capacity_witness) {
      require(record.capacity_witness - 1 <= std::numeric_limits<int>::max(), "invalid capacity lease descriptor");
      const auto witness = path + std::to_string(record.capacity_witness - 1);
      descriptor.imported_capacity_witness = ::open(witness.c_str(), O_RDONLY | O_CLOEXEC);
      os_require(descriptor.imported_capacity_witness >= 0, "open shared capacity witness");
      os_require(::flock(descriptor.imported_capacity_witness, LOCK_SH | LOCK_NB) == 0, "lease shared capacity witness");
    }
    const auto data = path + std::to_string(record.fd);
    descriptor.fd = ::open(data.c_str(), O_RDWR | O_CLOEXEC);
    os_require(descriptor.fd >= 0, "open published backing descriptor");
    out->identity = inode_identity(descriptor.fd);
    require(out->identity == handle.physical_identity, "shared backing identity mismatch");
    struct stat st {};
    os_require(::fstat(descriptor.fd, &st) == 0, "stat shared backing");
    struct statfs filesystem {};
    os_require(::fstatfs(descriptor.fd, &filesystem) == 0, "certify shared backing page class");
    const U actual_page = filesystem.f_type == HUGETLBFS_MAGIC ? static_cast<U>(filesystem.f_bsize) : system_page();
    require((filesystem.f_type == HUGETLBFS_MAGIC || filesystem.f_type == TMPFS_MAGIC) &&
                actual_page == record.physical_page, "shared backing page class mismatch");
    const U stop = end(handle.backing_offset_bytes, handle.allocation.mapped_bytes);
    require(st.st_size >= 0 && stop <= static_cast<U>(st.st_size) &&
                handle.backing_offset_bytes >= record.offset && stop <= end(record.offset, record.bytes),
            "shared backing exceeds published range");
    geometry(handle.allocation.mapped_bytes, record.physical_page);
    require(handle.backing_offset_bytes % std::max(handle.allocation.page_bytes, record.physical_page) == 0,
            "unaligned exported backing offset");
    out->file_offset = handle.backing_offset_bytes;
    out->physical_page = record.physical_page;
    out->allocation = handle.allocation;
    out->allocation.actual_page_sizes_bytes = {record.physical_page};
    return out;
#else
    (void)handle;
    throw std::invalid_argument("Linux page store unavailable on this platform");
#endif
  });
}
#if defined(__linux__)
Backing::~Backing() {
  if (!publication || publication->control->creator_pid != ::getpid())
    return;
  try {
    publication->withdraw();
  } catch (...) {
    // Keep the range charged if withdrawal cannot be certified.
  }
  if (!publication->quiescent())
    publication_retirements().defer(std::move(publication));
}

Result<std::any> Backing::export_handle() const {
  return checked([&]() -> std::any {
    require(allocation.shareable && descriptor && descriptor->creator_pid == ::getpid() &&
                descriptor->imported_lease < 0, "only the owning process can publish a backing range");
    std::lock_guard lock(publication_mutex);
    if (!publication) {
      auto entry = std::make_unique<Publication>();
      entry->data = descriptor;
      entry->parent = parent;
      entry->range = lifetime;
      auto& fd = entry->control->fd;
      fd = open_memory_file(0);
      os_require(fd >= 0, "create shared backing publication");
      const auto nonce = kernel_uuid("mint backing publication token");
      entry->name = "/vecops-" + std::to_string(::getpid()) + "-" + std::to_string(fd) + "-" + nonce;
      PublicationRecord record{static_cast<U>(::getpid()), static_cast<U>(descriptor->fd),
                               file_offset, allocation.mapped_bytes, physical_page,
                               static_cast<U>(descriptor->capacity_witness + 1), {}};
      std::copy(nonce.begin(), nonce.end(), record.nonce.begin());
      ssize_t written;
      do {
        written = ::pwrite(fd, &record, sizeof(record), 0);
      } while (written < 0 && errno == EINTR);
      if (written >= 0 && written != sizeof(record)) errno = EIO;
      os_require(written == sizeof(record), "write shared backing publication");
      publication = std::move(entry);
    }
    require(!publication->withdrawn, "backing export was withdrawn");
    return LinuxBackingHandle{publication->name, identity, allocation, file_offset};
  });
}

Result<void> Backing::withdraw_export() const {
  return checked([&] {
    std::lock_guard lock(publication_mutex);
    require(publication && publication->control->creator_pid == ::getpid(),
            "only the owner can withdraw a published backing range");
    publication->withdraw();
  });
}
#endif
void LinuxPageStore::poll_retired_publications() {
#if defined(__linux__)
  publication_retirements().poll();
#endif
}
Result<std::unique_ptr<VirtualReservation>> LinuxPageStore::reserve(U bytes, U q, U base_alignment) const {
  return checked([&]() -> std::unique_ptr<VirtualReservation> {
#if defined(__linux__)
    geometry(bytes, q);
    require(base_alignment == 0 || power2(base_alignment), "invalid virtual base alignment");
    const U alignment = std::max(q, base_alignment);
    auto state = std::make_shared<ReservationState>();
    const U preferred = bytes >= huge_alignment() ? std::max(alignment, huge_alignment()) : alignment;
    state->address = aligned_reservation(bytes, preferred);
    state->bytes = bytes;
    state->q = q;
    auto out = std::make_unique<Reservation>();
    out->state = std::move(state);
    return out;
#else
    (void)bytes;
    (void)q;
    (void)base_alignment;
    throw std::invalid_argument("Linux page store unavailable on this platform");
#endif
  });
}
Result<std::unique_ptr<MappedRange>> LinuxPageStore::map(VirtualReservation& target,
                                                         std::shared_ptr<SharedBacking> backing,
                                                         const MapRequest& request,
                                                         std::span<const AccessMode> access) const {
  return checked([&]() -> std::unique_ptr<MappedRange> {
#if defined(__linux__)
    auto* reservation = dynamic_cast<Reservation*>(&target);
    require(reservation != nullptr, "reservation belongs to different backend");
    auto b = as_backing(std::move(backing));
    auto out = std::make_unique<Mapping>();
    auto state = reservation->state;
    std::lock_guard lock(state->mutex);
    validate_map(*state, *b, request);
    auto next = state->mapped.lower_bound(request.target_offset_bytes);
    require(next == state->mapped.end() || end(request.target_offset_bytes, request.size_bytes) <= next->first,
            "mapping overlaps existing range");
    require(next == state->mapped.begin() || std::prev(next)->second <= request.target_offset_bytes,
            "mapping overlaps existing range");
    const int prot = protection(access);
    // Reserve bookkeeping before OS mutation, so allocation failure cannot orphan
    // a mapping with an unowned lifetime after successful MAP_FIXED.
    auto inserted =
      state->mapped.emplace(request.target_offset_bytes, end(request.target_offset_bytes, request.size_bytes));
    try {
      if (b->anonymous) {
        std::lock_guard root_lock(b->anonymous->mutex);
        attach_anonymous(*b->anonymous, static_cast<char*>(state->address) + request.target_offset_bytes, prot);
      } else map_at(*state, *b, request, prot);
    } catch (...) {
      state->mapped.erase(inserted.first);
      throw;
    }
    out->reservation = state;
    out->backing = std::move(b);
    out->request = request;
    out->prot = prot;
    return out;
#else
    (void)target;
    (void)backing;
    (void)request;
    (void)access;
    throw std::invalid_argument("Linux page store unavailable on this platform");
#endif
  });
}
Result<void> LinuxPageStore::replace_quiescent(MappedRange& target, std::shared_ptr<SharedBacking> backing,
                                               const MapRequest& request, std::span<const AccessMode> access) const {
  return checked([&] {
#if defined(__linux__)
    auto* range = dynamic_cast<Mapping*>(&target);
    require(range != nullptr, "mapping belongs to different backend");
    auto b = as_backing(std::move(backing));
    auto state = range->reservation;
    std::lock_guard lock(state->mutex);
    validate_map(*state, *b, request);
    require(range->view_owner.expired(), "cannot replace an imported mapping");
    require(range->request.target_offset_bytes == request.target_offset_bytes &&
              range->request.size_bytes == request.size_bytes,
            "rebind must preserve reserved range");
    require(range->version != std::numeric_limits<U>::max(), "mapping generation exhausted");
    const int prot = protection(access);
    auto old = range->backing;
    std::unique_lock<std::mutex> old_lock, new_lock;
    if (old->anonymous) old_lock = std::unique_lock<std::mutex>(old->anonymous->mutex, std::defer_lock);
    if (b->anonymous && b->anonymous != old->anonymous)
      new_lock = std::unique_lock<std::mutex>(b->anonymous->mutex, std::defer_lock);
    if (old_lock.mutex() && new_lock.mutex()) std::lock(old_lock, new_lock);
    else if (old_lock.mutex()) old_lock.lock();
    else if (new_lock.mutex()) new_lock.lock();
    auto* address = static_cast<char*>(state->address) + request.target_offset_bytes;
    if (b->anonymous && b->anonymous == old->anonymous) {
      same_process(*b->anonymous);
      os_require(::mprotect(address, request.size_bytes, prot) == 0, "protect existing private_movable mapping");
    } else {
      if (b->anonymous) {
        same_process(*b->anonymous);
        require(!b->anonymous->active, "private_movable already actively mapped");
      }
      // Parking failure restores its own target placeholder and leaves old
      // active data unchanged; do not begin replacing until parking succeeds.
      if (old->anonymous) park_anonymous(*old->anonymous, address, range->prot);
      try {
        if (b->anonymous) attach_anonymous(*b->anonymous, address, prot);
        else map_at(*state, *b, request, prot);
      } catch (...) {
        try {
          if (old->anonymous) attach_anonymous(*old->anonymous, address, range->prot);
          else map_at(*state, *old, range->request, range->prot);
        } catch (...) { std::terminate(); }
        throw;
      }
    }
    range->prot = prot;
    range->backing = std::move(b);
    range->request.backing_offset_bytes = request.backing_offset_bytes;
    range->complete = true;
    ++range->version;
#else
    (void)target;
    (void)backing;
    (void)request;
    (void)access;
    throw std::invalid_argument("Linux page store unavailable on this platform");
#endif
  });
}
namespace details {
Result<void> discard_idle_file_mapping(MappedRange& source, U offset, U bytes) {
  return checked([&] {
#if defined(__linux__)
    auto* range = dynamic_cast<Mapping*>(&source);
    require(range, "idle discard requires a Linux page mapping");
    auto& reservation = *range->reservation;
    const std::lock_guard lock(reservation.mutex);
    require(!range->backing->anonymous, "idle discard requires a file-backed mapping");
    require(range->view_owner.expired(), "cannot discard an imported mapping");
    require(end(offset, bytes) <= range->request.size_bytes && offset % reservation.q == 0 &&
            bytes % reservation.q == 0 && reservation.creator == ::getpid(), "invalid idle discard range");
    const MapRequest part{range->request.backing_offset_bytes + offset,
                          range->request.target_offset_bytes + offset, bytes};
    auto* address = static_cast<char*>(reservation.address) + part.target_offset_bytes;
    os_require(::mmap(address, bytes, PROT_NONE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0) == address,
               "evict idle mapping");
    try {
      const U physical_offset = range->backing->file_offset + part.backing_offset_bytes;
      if (auto& file = range->backing->file_range)
        file->file().discard(file->span, physical_offset, bytes);
      else
        os_require(SparseFile::punch(range->backing->descriptor->fd, physical_offset, bytes),
                   "discard idle shared backing");
    } catch (...) {
      try { map_at(reservation, *range->backing, part, range->prot); }
      catch (...) { std::terminate(); }
      throw;
    }
    range->complete = false;
#else
    (void)source;
    (void)offset;
    (void)bytes;
    throw std::invalid_argument("Linux page store unavailable");
#endif
  });
}
} // namespace details

Result<std::shared_ptr<SharedBacking>> LinuxPageStore::slice(std::shared_ptr<SharedBacking> owner, U offset, U bytes,
                                                             const std::string& id,
                                                             std::shared_ptr<void> lifetime) const {
  return checked([&]() -> std::shared_ptr<SharedBacking> {
#if defined(__linux__)
    auto b = as_backing(std::move(owner));
    require(!b->anonymous, "private_movable cannot be sliced");
    const U alignment = std::max(b->allocation.page_bytes, b->physical_page);
    require(!id.empty() && end(offset, bytes) <= b->allocation.mapped_bytes && offset % alignment == 0 &&
              bytes % alignment == 0,
            "invalid backing slice");
    auto out = std::make_shared<Backing>();
    out->descriptor = b->descriptor;
    out->identity = b->identity;
    out->physical_page = b->physical_page;
    out->file_offset = b->file_offset + offset;
    out->parent = b;
    out->lifetime = std::move(lifetime);
    out->allocation = b->allocation;
    out->allocation.id = id;
    out->allocation.requested_bytes = bytes;
    out->allocation.mapped_bytes = bytes;
    out->allocation.segments.clear();
    for (const auto& s : b->allocation.segments) {
      const U a = std::max(offset, s.offset_bytes), z = std::min(offset + bytes, s.offset_bytes + s.size_bytes);
      if (a < z)
        out->allocation.segments.push_back({a - offset, z - a, s.pool});
    }
    return out;
#else
    (void)owner;
    (void)offset;
    (void)bytes;
    (void)id;
    (void)lifetime;
    throw std::invalid_argument("Linux page store unavailable");
#endif
  });
}
Result<void*> LinuxPageStore::address(VirtualReservation& reservation) {
  return checked([&]() -> void* {
#if defined(__linux__)
    auto* r = dynamic_cast<Reservation*>(&reservation);
    require(r != nullptr, "reservation belongs to a different backend");
    require(r->state->creator == ::getpid(), "virtual reservation cannot be inherited across fork");
    return r->state->address;
#else
    (void)reservation;
    throw std::invalid_argument("Linux page store unavailable");
#endif
  });
}

#if defined(__linux__)
Result<PinnedMapping> details::LinuxMappedRange::pin_view(std::shared_ptr<MappedRange> mapping,
                                                        const std::string& id) const {
  return checked([&] {
    require(reservation->creator == ::getpid(), "mapping cannot be inherited across fork");
    const std::lock_guard lock(reservation->mutex);
    require(complete, "mapped import needs a complete mapping");
    const auto& info = backing->info();
    TransferEndpoint endpoint{info.address_space, {}};
    const U limit = end(request.backing_offset_bytes, request.size_bytes);
    U cursor = request.backing_offset_bytes;
    for (const auto& segment : info.segments) {
      const auto begin = std::max(request.backing_offset_bytes, segment.offset_bytes);
      const auto stop = std::min(limit, end(segment.offset_bytes, segment.size_bytes));
      if (begin < stop) {
        require(begin == cursor, "mapped import placement contains a hole or overlap");
        endpoint.segments.push_back({begin - request.backing_offset_bytes, stop - begin, segment.pool});
        cursor = stop;
      }
    }
    require(cursor == limit, "mapped import placement does not cover the mapping");
    auto owner = view_owner.lock();
    if (!owner) {
      owner = std::make_shared<std::shared_ptr<MappedRange>>(mapping);
      view_owner = owner;
    }
    const auto* address = static_cast<char*>(reservation->address) + request.target_offset_bytes;
    ExternalMemoryView view{id, {info.address_space, reinterpret_cast<std::uintptr_t>(address)},
                            request.size_bytes, {}, std::move(owner), !(prot & PROT_WRITE), {}};
    if (endpoint.segments.size() == 1)
      view.known_pool = endpoint.segments.front().pool;
    return PinnedMapping{std::move(view), std::move(endpoint)};
  });
}
#endif
namespace {
#if defined(__linux__)
class ExternalMappings {
  struct Mapping {
    U begin, end, offset;
    std::string permissions;
    std::optional<std::string> identity;
  };
  std::vector<Mapping> mappings_;

public:
  ExternalMappings(U first, U limit) {
    std::ifstream maps("/proc/self/maps");
    require(maps.good(), "cannot inspect external mappings");
    std::ifstream boot("/proc/sys/kernel/random/boot_id");
    std::string host;
    std::getline(boot, host);
    require(!host.empty(), "cannot certify external host identity");
    const auto private_identity = "linux-private:" + host + ":" + std::to_string(::getpid());
    std::string line;
    while (std::getline(maps, line)) {
      std::istringstream row(line);
      std::string extent, permissions, offset, device;
      U inode = 0;
      row >> extent >> permissions >> offset >> device >> inode;
      const auto dash = extent.find('-');
      if (dash == std::string::npos)
        continue;
      const U begin = std::stoull(extent.substr(0, dash), nullptr, 16);
      const U finish = std::stoull(extent.substr(dash + 1), nullptr, 16);
      if (begin >= limit)
        break;
      if (finish <= first)
        continue;
      require(permissions.size() >= 4 && begin < finish &&
              (mappings_.empty() || mappings_.back().end <= begin), "invalid external mapping observation");
      std::optional<std::string> identity;
      U physical = begin;
      if (permissions[3] == 'p') {
        // Private/COW writes cannot alter another private alias.
        identity = private_identity;
      } else if (inode) {
        const auto colon = device.find(':');
        require(colon != std::string::npos, "invalid shared mapping device");
        const auto dev = ::makedev(static_cast<unsigned>(std::stoul(device.substr(0, colon), nullptr, 16)),
                                   static_cast<unsigned>(std::stoul(device.substr(colon + 1), nullptr, 16)));
        identity = "linux:" + host + ":" + std::to_string(dev) + ":" + std::to_string(inode);
        physical = std::stoull(offset, nullptr, 16);
      }
      mappings_.push_back({begin, finish, physical, std::move(permissions), std::move(identity)});
      if (finish >= limit)
        break;
    }
  }

  MemoryDescriptor describe(const ExternalMemoryView& view, const std::string& symbol, U generation) const {
    require(!symbol.empty() && !view.address.address_space.empty() && view.owner != nullptr,
            "external memory needs symbol, address space and stable owner");
    const U stop = end(view.address.value, view.bytes);
    MemoryDescriptor out{MemoryRefKind::external, symbol, view.address.address_space, view.bytes, generation, {}};
    U cursor = view.address.value;
    auto row = std::partition_point(mappings_.begin(), mappings_.end(),
                                    [cursor](const auto& mapping) { return mapping.end <= cursor; });
    for (; cursor < stop && row != mappings_.end(); ++row) {
      require(row->begin <= cursor, "external memory crosses an unmapped hole");
      const U bytes = std::min(stop, row->end) - cursor;
      std::vector<AccessMode> access;
      if (row->permissions[0] == 'r')
        access.push_back(AccessMode::read);
      if (row->permissions[1] == 'w' && !view.read_only)
        access.push_back(AccessMode::write);
      require(!access.empty(), "external memory has no requested accessible bytes");
      const U delta = cursor - row->begin;
      require(delta <= std::numeric_limits<U>::max() - row->offset, "external mapping offset overflows");
      const U physical = row->offset + delta;
      out.spans.push_back({cursor - view.address.value, bytes, row->identity, physical,
                           std::move(access), view.known_pool});
      cursor += bytes;
    }
    require(cursor == stop, "external memory is not completely mapped");
    return out;
  }
};
#endif
} // namespace

Result<MemoryDescriptor> LinuxPageStore::describe_external(const ExternalMemoryView& view, const std::string& symbol,
                                                           U generation) {
  return checked([&] {
#if defined(__linux__)
    const ExternalMappings mappings(view.address.value, end(view.address.value, view.bytes));
    return mappings.describe(view, symbol, generation);
#else
    (void)view;
    (void)symbol;
    (void)generation;
    throw std::invalid_argument("Linux page store unavailable");
    return MemoryDescriptor{};
#endif
  });
}

Result<std::vector<Result<MemoryDescriptor>>> LinuxPageStore::describe_external_batch(
    std::span<const ExternalMemoryView> views) {
  return checked([&] {
    std::vector<Result<MemoryDescriptor>> results;
#if defined(__linux__)
    if (views.empty())
      return results;
    U first = std::numeric_limits<U>::max(), limit = 0;
    for (const auto& view : views) {
      if (view.owner && view.bytes && view.bytes <= std::numeric_limits<U>::max() - view.address.value) {
        first = std::min(first, view.address.value);
        limit = std::max(limit, view.address.value + view.bytes);
      }
    }
    const ExternalMappings mappings(first, limit);
    results.reserve(views.size());
    for (const auto& view : views)
      results.push_back(checked([&] { return mappings.describe(view, view.id, 0); }));
#else
    (void)views;
    throw std::invalid_argument("Linux page store unavailable");
#endif
    return results;
  });
}
Result<ResidencyObservation> LinuxPageStore::observe_external(
    const ExternalMemoryView& input, std::span<const std::string> accessible_pools) const {
  return checked([&] {
#if defined(__linux__)
    static std::atomic<U> sample{0};
    auto view=input;
    view.known_pool.reset();
    require(view.address.address_space=="host", "Linux residency requires host address space");
    auto described=describe_external(view,"residency",0);
    if(!described) throw std::invalid_argument(std::get<Error>(described.state).message);
    const auto& spans=described.value().spans;
    std::string identity;
    if(!spans.empty() && spans.front().physical_identity) {
      identity=*spans.front().physical_identity;
      for(const auto& span:spans)
        if(span.physical_identity!=std::optional<std::string>{identity}) {identity.clear();break;}
    }
    ResidencyObservation out{identity,0,{},true,++sample};
    const U stop=end(view.address.value,view.bytes), q=system_page();
    U cursor=view.address.value/q*q, resident=0;
    bool residency_known=true;
    constexpr U batch=4096;
    std::vector<void*> pages;
    std::vector<int> statuses;
    pages.reserve(batch);statuses.reserve(batch);
    while(cursor<stop) {
      const U count=std::min(batch,(stop-cursor-1)/q+1);
      pages.clear();statuses.assign(count,-EIO);
      for(U i=0;i<count;++i) pages.push_back(reinterpret_cast<void*>(cursor+i*q));
      // nodes=null queries placement only. It neither faults nor migrates data.
      const long result=::syscall(SYS_move_pages,0,static_cast<unsigned long>(count),pages.data(),
                                  nullptr,statuses.data(),0);
      if(result<0) {
        out.complete=false;
        residency_known=false;
        break;
      }
      for(U i=0;i<count;++i) {
        const U address=cursor+i*q;
        const U start=std::max(view.address.value,address), finish=stop-address<q?stop:address+q;
        const U bytes=finish-start;
        const int node=statuses[i];
        if(node<0) {
          out.complete=false;
          if(node!=-ENOENT) residency_known=false;
          continue;
        }
        resident+=bytes;
        std::optional<std::string> pool;
        bool ambiguous=false;
        for(const auto& binding:bindings_)
          if(binding.address_space=="host" &&
             std::find(binding.numa_nodes.begin(),binding.numa_nodes.end(),static_cast<unsigned>(node))!=binding.numa_nodes.end()) {
            if(pool && *pool!=binding.pool) {ambiguous=true;break;}
            pool=binding.pool;
          }
        if(!pool || ambiguous ||
           std::find(accessible_pools.begin(),accessible_pools.end(),*pool)==accessible_pools.end()) {
          out.complete=false;continue;
        }
        const U offset=start-view.address.value;
        if(!out.observed_placement.empty() && out.observed_placement.back().pool==*pool &&
           out.observed_placement.back().offset_bytes+out.observed_placement.back().size_bytes==offset)
          out.observed_placement.back().size_bytes+=bytes;
        else out.observed_placement.push_back({offset,bytes,*pool});
      }
      // Avoid overflow when the final queried page abuts the address-space end.
      if(stop-cursor<=count*q) break;
      cursor+=count*q;
    }
    if(residency_known) out.resident_bytes=resident;
    else out.resident_bytes.reset();
    return out;
#else
    (void)input;(void)accessible_pools;
    throw std::invalid_argument("Linux page residency unavailable");
    return ResidencyObservation{};
#endif
  });
}
} // namespace vecops::memory::model
