// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
// A static CPU entry point into Torch's existing C++ interpreter. It deliberately
// does not use GraphExecutor's profiling, fusion, specialization or DCE passes:
// every data operation and mutable/void native call must survive unchanged.
// Pure views of guarded inputs may move into the submission prologue.
#include <ATen/core/Tensor.h>
#include <ATen/ScalarOps.h>
#include <ATen/Context.h>
#include <ATen/record_function.h>
#include <ATen/autocast_mode.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/core/InferenceMode.h>
#include <c10/core/CPUAllocator.h>
#include <c10/core/impl/LocalDispatchKeySet.h>
#include <torch/custom_class.h>
#include <torch/library.h>
#include <torch/csrc/jit/ir/ir.h>
#include <torch/csrc/jit/ir/irparser.h>
#include <torch/csrc/jit/runtime/interpreter.h>
#include <torch/csrc/jit/runtime/operator.h>
#include <atomic>
#include <algorithm>
#include <chrono>
#include <limits>
#include <mutex>
#include <optional>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <functional>
#include "vecops/runtime/KernelPlanAbi.h"
#include "vecops/graph/Relocation.h"
#include "vecops/graph/Shape.h"

// Torch identifies custom classes by their C++ RTTI in addition to the
// registered name. A packaged runtime and a source build can coexist in
// one process, so qualify both Executor and CaptureLease by artifact.
namespace VECOPS_GRAPH_REPLAY_NAMESPACE {
namespace {
std::mutex replay_mutex;
class CaptureLease : public torch::CustomClassHolder {
 public:
  CaptureLease() : lock_(replay_mutex, std::try_to_lock) {
    TORCH_CHECK(lock_.owns_lock(), "concurrent graph capture/execution is unsupported");
  }
  void release() {
    if (lock_.owns_lock()) lock_.unlock();
  }
 private:
  std::unique_lock<std::mutex> lock_;
};
// Pool activation is an ordinary recorded native side effect. Keep the exact
// provider's C ABI functions, not a callback into the Python region wrapper.
// Successful enters are unwound on interpreter errors as well as normal exits.
using PoolBegin = void (*)(uint32_t);
using PoolEnd = void (*)();
struct PoolRegions;
thread_local PoolRegions* active_pool_regions = nullptr;
struct PoolRegions {
  std::vector<PoolEnd>& exits;
  explicit PoolRegions(std::vector<PoolEnd>& storage) : exits(storage) {
    TORCH_CHECK(active_pool_regions == nullptr && exits.empty(), "nested graph pool context is unsupported");
    active_pool_regions = this;
  }
  void enter(PoolBegin begin, PoolEnd end, uint32_t threads) {
    TORCH_INTERNAL_ASSERT(exits.size() < exits.capacity());
    begin(threads);
    exits.push_back(end);
  }
  void leave(PoolEnd end) {
    TORCH_CHECK(!exits.empty() && exits.back() == end, "unbalanced graph native-pool region");
    exits.pop_back();
    end();
  }
  ~PoolRegions() {
    // Native pool C ABI end functions are nonthrowing. The provider DSO stays
    // strongly owned by the executable until this scope has finished.
    while (!exits.empty()) {
      const auto end = exits.back(); exits.pop_back(); end();
    }
    active_pool_regions = nullptr;
  }
};

void check_tensor_keys(const at::Tensor& t, size_t index) {
  TORCH_CHECK(t.defined(), "graph input ", index, " must be defined");
  const c10::DispatchKeySet allowed({c10::DispatchKey::CPU,
      c10::DispatchKey::ADInplaceOrView, c10::DispatchKey::AutogradCPU,
      c10::DispatchKey::AutocastCPU});
  // Inspect native keys before any potentially virtual metadata access on a
  // wrapper TensorImpl; rejecting it must not invoke Python to ask its sizes.
  for (auto key : t.key_set()) {
    TORCH_CHECK(allowed.has(key), "graph input ", index,
                " has unsupported Python/functional/batched dispatch key ", key);
  }
}

using vecops::graph::AxisGuard;

struct Guard {
  std::vector<AxisGuard> dynamic;
  vecops::graph::AxisOrder order;
  std::vector<int64_t> sizes, strides;
  int64_t offset;
  c10::ScalarType dtype;
  bool requires_grad;
  size_t storage_bytes;
  explicit Guard(const at::Tensor& t)
      : sizes(t.sizes().vec()), strides(t.strides().vec()),
        offset(t.storage_offset()), dtype(t.scalar_type()),
        requires_grad(t.requires_grad()), storage_bytes(t.storage().nbytes()) {}
  void check(const at::Tensor& t, size_t index, const std::vector<at::Tensor>& inputs) const {
    check_tensor_keys(t, index);
    TORCH_CHECK(t.defined() && t.device().is_cpu() && t.layout() == c10::kStrided &&
                    !t.is_quantized() && !t.is_nested() && !t.is_conj() && !t.is_neg(),
                "graph input ", index, " must be a plain dense-strided CPU tensor");
    if (!dynamic.empty()) {
      TORCH_CHECK(t.sizes().size() == sizes.size() && vecops::graph::dense_layout(t.sizes(), t.strides(), order) && t.storage_offset() == 0 &&
                  t.storage().nbytes() == t.nbytes() && t.scalar_type() == dtype &&
                  t.requires_grad() == requires_grad, "dynamic layout guard failed at input ", index);
      for (size_t d = 0; d < sizes.size(); ++d)
        TORCH_CHECK(sizes[d] < 0 || t.size(d) == sizes[d], "static axis guard failed at input ", index);
      for (const auto& bound : dynamic) {
        const auto size = t.size(bound.axis);
        TORCH_CHECK(bound.accepts(size, inputs[bound.source].size(bound.source_axis)),
                    "dynamic axis guard failed at input ", index, " axis ", bound.axis);
      }
      return;
    }
    TORCH_CHECK(t.sizes().equals(sizes) && t.strides().equals(strides) &&
                    t.storage_offset() == offset && t.scalar_type() == dtype &&
                    t.requires_grad() == requires_grad && t.storage().nbytes() == storage_bytes,
                "static metadata guard failed for graph input ", index);
  }
};

struct StorageIdentity {
  uintptr_t owner, base;
  size_t bytes;
  bool operator==(const StorageIdentity&) const = default;
};

bool private_cpu_storage(const at::Tensor& tensor) {
  return tensor.storage().allocator()==c10::GetDefaultCPUAllocator();
}

StorageIdentity storage_identity(const at::Tensor& tensor) {
  auto* storage = tensor.storage().unsafeGetStorageImpl();
  return {reinterpret_cast<uintptr_t>(storage), reinterpret_cast<uintptr_t>(storage->data()),
          storage->nbytes()};
}

std::vector<int64_t> aliases(const std::vector<at::Tensor>& tensors) {
  std::unordered_map<const c10::StorageImpl*, int64_t> groups;
  std::vector<int64_t> result;
  for (const auto& t : tensors) {
    auto [it, inserted] = groups.emplace(t.storage().unsafeGetStorageImpl(), groups.size());
    result.push_back(it->second);
  }
  return result;
}

// Distinct StorageImpls can still overlap (from_blob/frombuffer). Record their
// connected byte-interval components and relative offsets in O(n log n), not
// just StorageImpl equality. Component IDs follow input order, so moving an
// independent allocation to another address remains legal.
std::vector<std::vector<uint64_t>> byte_aliases(const std::vector<at::Tensor>& tensors,
                                                const std::vector<Guard>& guards) {
  struct Span { uintptr_t begin, end; size_t index; };
  std::unordered_map<const c10::StorageImpl*, size_t> unique;
  std::vector<size_t> tensor_storage;
  std::vector<Span> spans;
  for (const auto& t : tensors) {
    auto* storage = t.storage().unsafeGetStorageImpl();
    auto [it, inserted] = unique.emplace(storage, spans.size());
    tensor_storage.push_back(it->second);
    if (inserted) {
      auto begin = reinterpret_cast<uintptr_t>(storage->data());
      auto bytes = storage->nbytes();
      TORCH_CHECK(bytes <= std::numeric_limits<uintptr_t>::max() - begin, "storage address overflow");
      spans.push_back({begin, begin + bytes, spans.size()});
    }
  }
  auto ordered = spans;
  std::sort(ordered.begin(), ordered.end(), [](const Span& a, const Span& b) {
    return a.begin < b.begin || (a.begin == b.begin && a.index < b.index);
  });
  std::vector<size_t> component(spans.size());
  std::vector<uintptr_t> origin(spans.size());
  uintptr_t end = 0, start = 0; size_t current = 0; bool first = true;
  for (const auto& span : ordered) {
    if (span.begin == span.end) {
      // Empty spans are independent but must not truncate a live nonempty
      // component that happens to contain their address.
      component[span.index] = span.index; origin[span.index] = span.begin;
      continue;
    }
    if (first || span.begin >= end) {
      current = span.index; start = span.begin; end = span.end; first = false;
    } else {
      end = std::max(end, span.end);
    }
    component[span.index] = current; origin[span.index] = start;
  }
  std::unordered_map<size_t, size_t> canonical;
  std::vector<std::vector<uint64_t>> result;
  std::vector<size_t> counts(spans.size());
  for (auto index : tensor_storage) ++counts[component[index]];
  for (auto index : tensor_storage) {
    auto [it, inserted] = canonical.emplace(component[index], canonical.size());
    const bool dynamic = !guards[result.size()].dynamic.empty();
    TORCH_CHECK(!dynamic || counts[component[index]] == 1, "dynamic input may not alias other storage");
    result.push_back({it->second, spans[index].begin - origin[index],
                      dynamic ? 0 : spans[index].end - spans[index].begin});
  }
  return result;
}

// A retained C ABI plan replaces the native wrapper, metadata conversion and
// source entry. Its runtime metadata is fixed by this graph's static program;
// only logical data addresses/scalar payloads are patched from the JIT stack.
std::vector<int64_t> plan_indices(const std::string& text) {
  std::vector<int64_t> values;
  size_t begin = 0;
  while (begin < text.size()) {
    const auto end = text.find(',', begin);
    const auto token = text.substr(begin, end - begin);
    size_t consumed = 0;
    values.push_back(std::stoll(token, &consumed));
    TORCH_CHECK(consumed == token.size(), "invalid native plan index table");
    if (end == std::string::npos) break;
    begin = end + 1;
  }
  return values;
}

struct EffectDependency {
  int64_t ordinal = -1;
  int64_t token = -1;
  std::string action, phase;
  std::vector<int64_t> after;
};
void record_tensor_write(const c10::IValue& value) {
  if (value.isTensor()) {
    const auto& tensor = value.toTensor();
    if (tensor.defined() && !tensor.is_inference()) tensor.unsafeGetTensorImpl()->bump_version();
  } else if (value.isList()) {
    for (const auto& item : value.toListRef()) record_tensor_write(item);
  }
}

class PlanBinding {
 public:
  PlanBinding(int64_t address, std::vector<int64_t> flags, std::vector<int64_t> dtypes,
              std::vector<int64_t> outputs,size_t arguments,EffectDependency effect,
              std::vector<int64_t> version_targets)
      : flags_(std::move(flags)),dtypes_(std::move(dtypes)),outputs_(std::move(outputs)),
        arguments_(arguments),effect_(std::move(effect)),version_targets_(std::move(version_targets)) {
    TORCH_CHECK(address, "null native kernel plan");
    const auto* source = reinterpret_cast<const VecopsPreparedKernelV1*>(static_cast<uintptr_t>(address));
    TORCH_CHECK(source->struct_size >= offsetof(VecopsPreparedKernelV1, inplace_count) && source->abi_major == 1 &&
        source->retain && source->destroy && source->bind_prevalidated &&
        source->execution_context, "invalid retained native kernel plan");
    TORCH_CHECK(flags_.size() == dtypes_.size() && flags_.size() <= arguments_, "invalid native plan argument table");
    for (auto index : outputs_) TORCH_CHECK(index >= 0 && static_cast<size_t>(index) < flags_.size(), "invalid plan output");
    for (auto index : version_targets_)
      TORCH_CHECK(index >= 0 && static_cast<size_t>(index) < arguments_, "invalid plan version target");
    values_.resize(flags_.size()); results_.resize(outputs_.size());
    std::memcpy(&abi_, source, std::min<std::size_t>(source->struct_size, sizeof(abi_)));
    if (source->struct_size<offsetof(VecopsPreparedKernelV1,graph_action)+sizeof(abi_.graph_action))
      abi_.graph_action=nullptr;
    TORCH_CHECK(static_cast<bool>(abi_.graph_action)==!effect_.action.empty(),
                "replay graph-action metadata and prepared ABI disagree");
    if (const auto* action=abi_.graph_action) {
      TORCH_CHECK(action->struct_size>=sizeof(VecopsPreparedGraphActionV1) &&
          action->abi_major==1 && action->step && !(action->flags & ~VECOPS_GRAPH_ACTION_CAN_RUN_GRID) &&
          (!(action->flags & VECOPS_GRAPH_ACTION_CAN_RUN_GRID) || abi_.run_lane),
          "invalid prepared graph-action extension");
      TORCH_CHECK(outputs_.empty() && abi_.enter && abi_.leave,
                  "a graph action must be an out-style effect with enter/leave");
      const auto* pool=abi_.thread_pool;
      TORCH_CHECK(pool && pool->struct_size>=sizeof(VecopsThreadPoolV1) &&
          (pool->flags & VECOPS_THREAD_POOL_RESIDENT_CALLER) && pool->team_executor &&
          pool->team_executor->struct_size>=sizeof(VecopsTeamExecutorV1) &&
          pool->team_executor->abi_major==1 && pool->team_executor->run,
          "graph action requires a resident team that includes the physical replay caller");
    } else TORCH_CHECK(abi_.replay,"ordinary native kernel plan lacks replay");
    abi_.retain(abi_.context);
    for (size_t i = 0; i < values_.size(); ++i) {
      values_[i].struct_size = sizeof(VecopsValue);
    }
  }
  PlanBinding(const PlanBinding&) = delete;
  ~PlanBinding() { abi_.destroy(abi_.context); }
  const VecopsPreparedKernelV1& abi() const { return abi_; }
  size_t arguments() const { return arguments_; }
  const EffectDependency& effect() const noexcept {return effect_;}
  bool records_writes() const noexcept { return !version_targets_.empty(); }
  void record_writes(const torch::jit::Stack& stack, size_t offset) const {
    for (auto index : version_targets_) record_tensor_write(stack[offset + index]);
  }
  void bind(const torch::jit::Stack& stack, size_t base) {
    RECORD_FUNCTION("vecops::plan_bind", c10::ArrayRef<c10::IValue>());
    TORCH_CHECK(stack.size() >= base + arguments_, "native plan stack underflow");
    for (size_t i = 0; i < values_.size(); ++i) {
      const auto& value = stack[base + i]; auto& item = values_[i];
      if (flags_[i]) {
        if (value.isNone()) { item.kind = VECOPS_VALUE_NONE; continue; }
        const auto& tensor = value.toTensor();
        item.kind = VECOPS_VALUE_TENSOR;
        // Tensor meta/layout was lowered at compile time. data_ptr includes
        // the current storage offset, so the symbolic view starts at zero.
        item.value.tensor = {};
        item.value.tensor.struct_size = sizeof(VecopsTensorView);
        item.value.tensor.data = const_cast<void*>(tensor.const_data_ptr());
      } else {
        item.kind = VECOPS_VALUE_SCALAR;
        item.value.scalar = {};
        item.value.scalar.struct_size = sizeof(VecopsScalar);
        item.value.scalar.dtype = static_cast<uint32_t>(dtypes_[i]);
        if (dtypes_[i] == VECOPS_DTYPE_BOOL) item.value.scalar.value.u64 = value.toBool();
        else if (dtypes_[i] >= VECOPS_DTYPE_F16) item.value.scalar.value.f64 = value.toDouble();
        else if (dtypes_[i] == VECOPS_DTYPE_U8 || dtypes_[i] == VECOPS_DTYPE_U16 ||
                 dtypes_[i] == VECOPS_DTYPE_U32 || dtypes_[i] == VECOPS_DTYPE_U64)
          item.value.scalar.value.u64 = static_cast<uint64_t>(value.toInt());
        else item.value.scalar.value.i64 = value.toInt();
      }
    }
    VecopsCall call{sizeof(VecopsCall), static_cast<uint32_t>(values_.size()), values_.data(), nullptr, 0,
                     abi_.execution_context};
    char message[1024]{}; VecopsError error{sizeof(VecopsError), 0, message, sizeof(message), 0};
    TORCH_CHECK(abi_.bind_prevalidated(abi_.context, &call, &error) == VECOPS_STATUS_OK,
                "native plan binding failed: ", message);
  }
  void call(torch::jit::Stack& stack) {
    RECORD_FUNCTION("vecops::kernel_plan", c10::ArrayRef<c10::IValue>());
    TORCH_CHECK(stack.size() >= arguments_, "native plan stack underflow");
    const auto base = stack.size() - arguments_;
    TORCH_CHECK(!abi_.graph_action,"resident graph action escaped its compiled island");
    bind(stack, base);
    char message[1024]{}; VecopsError error{sizeof(VecopsError), 0, message, sizeof(message), 0};
    const auto status = abi_.replay(abi_.context, &error);
    record_writes(stack, base);
    TORCH_CHECK(status == VECOPS_STATUS_OK, "native plan execution failed: ", message);
    for (size_t i = 0; i < outputs_.size(); ++i) results_[i] = stack[base + outputs_[i]];
    stack.resize(base);
    for (auto& output : results_) stack.push_back(std::move(output));
  }
 private:
  VecopsPreparedKernelV1 abi_{};
  std::vector<int64_t> flags_, dtypes_, outputs_;
  size_t arguments_;
  std::vector<VecopsValue> values_;
  std::vector<c10::IValue> results_;
  EffectDependency effect_;
  std::vector<int64_t> version_targets_;
};

// A token can outlive one resident team when the graph contains an ordinary
// boxed effect or another provider. Only the physical replay caller touches
// this journal. Tensor owners are retained until the terminal action leaves.
struct CrossActionSlot {
  static constexpr size_t absent=std::numeric_limits<size_t>::max();
  size_t index=absent;
  size_t first=0;
  bool terminal=false;
};

struct CrossActionJournal {
  struct Stage {
    const PlanBinding* plan;
    std::vector<c10::IValue> owners;
    size_t previous=CrossActionSlot::absent;
    size_t next=CrossActionSlot::absent;
    bool active=false;
  };

  size_t add(const PlanBinding& plan) {
    const auto index=stages.size();
    stages.push_back({&plan,std::vector<c10::IValue>(plan.arguments())});
    return index;
  }
  std::vector<Stage> stages;
};

struct CrossActionInvocation;
thread_local CrossActionInvocation* current_cross_actions=nullptr;
struct CrossActionInvocation {
  explicit CrossActionInvocation(CrossActionJournal& journal):journal_(journal) {
    TORCH_CHECK(!current_cross_actions,"nested cross-island graph actions are unsupported");
    current_cross_actions=this;
  }
  CrossActionInvocation(const CrossActionInvocation&)=delete;
  ~CrossActionInvocation() {
    while (newest_!=CrossActionSlot::absent) retire(newest_,false);
    current_cross_actions=nullptr;
  }

  void check(size_t index) const {
    TORCH_CHECK(index<journal_.stages.size() && !journal_.stages[index].active,
                "cross-island action lost its replay lifetime");
  }
  void retain(size_t index,const torch::jit::Stack& stack,size_t offset) noexcept {
    auto& stage=journal_.stages[index];
    std::copy_n(stack.begin()+offset,stage.owners.size(),stage.owners.begin());
    stage.active=true;
    stage.previous=newest_;
    if (newest_!=CrossActionSlot::absent) journal_.stages[newest_].next=index;
    newest_=index;
  }
  void finish(const CrossActionSlot& terminal) noexcept {
    for (auto index=terminal.index+1;index>terminal.first;) retire(--index,true);
  }
  bool empty() const noexcept {return newest_==CrossActionSlot::absent;}

 private:
  void retire(size_t index,bool successful) noexcept {
    auto& stage=journal_.stages[index];
    if (!stage.active) return;
    const auto& abi=stage.plan->abi();
    abi.leave(abi.context,successful);
    for (auto& owner:stage.owners) owner=c10::IValue{};
    stage.active=false;
    if (stage.previous!=CrossActionSlot::absent) journal_.stages[stage.previous].next=stage.next;
    if (stage.next!=CrossActionSlot::absent) journal_.stages[stage.next].previous=stage.previous;
    else newest_=stage.previous;
    stage.previous=stage.next=CrossActionSlot::absent;
  }

  CrossActionJournal& journal_;
  size_t newest_=CrossActionSlot::absent;
};

struct ProgressPoint {
  void* context = nullptr;
  void (*poll)(void*) = nullptr;
  void operator()() const { if (poll) poll(context); }
};

using ProgressBoundary = void (*)(void*) noexcept;

struct ProgressReplayScope {
  void* context;
  ProgressBoundary leave;

  ProgressReplayScope(void* owner, ProgressBoundary enter, ProgressBoundary end) noexcept
      : context(owner), leave(end) {
    if (enter) enter(context);
  }
  ~ProgressReplayScope() { if (leave) leave(context); }
  ProgressReplayScope(const ProgressReplayScope&) = delete;
  ProgressReplayScope& operator=(const ProgressReplayScope&) = delete;
};

// Consecutive out-style kernels have no interpreter-produced intermediate
// values. Bind them once and let one physical team advance the entire island.
class PlanSequenceBinding {
 public:
  struct Timing {
    using Clock = std::chrono::steady_clock;
    using Events = std::vector<std::tuple<int64_t,std::optional<double>>>;
    int64_t id;
    Events& events;
    Clock::time_point start;

    void begin() {
      events.emplace_back(id, std::nullopt);
      start = Clock::now();
    }

    void finish() const {
      const auto elapsed = std::chrono::duration<double,std::micro>(Clock::now()-start).count();
      events.emplace_back(id, elapsed);
    }
  };
  using ProfileRow = std::tuple<int64_t, std::string, int64_t, int64_t, int64_t, int64_t, int64_t>;

  std::vector<std::string> operators() const {
    // A varying scan may omit a suffix of the nominal operator sequence.
    return {operators_.begin(), operators_.begin() + plans_.size()};
  }

  void bind_cross_stages(const std::unordered_map<const PlanBinding*,CrossActionSlot>& slots) {
    crossed_.resize(plans_.size());
    for (size_t i=0;i<plans_.size();++i)
      if (const auto found=slots.find(plans_[i].get());found!=slots.end()) crossed_[i]=found->second;
  }

  void arm_profile() { lane_samples_.assign(plans_.size() * workers_, {}); }
  void clear_profile() { lane_samples_.clear(); }
  std::vector<ProfileRow> profile_rows() const {
    std::vector<ProfileRow> rows;
    for (size_t i = 0; i < lane_samples_.size(); ++i) {
      const auto& sample = lane_samples_[i];
      if (sample.start)
        rows.emplace_back(i / workers_, operators_[i / workers_], i % workers_, sample.start,
                          sample.elapsed, sample.barrier_ns, sample.barrier_calls);
    }
    return rows;
  }
  using Markers = std::pair<std::shared_ptr<Timing>, std::shared_ptr<Timing>>;
  explicit PlanSequenceBinding(std::vector<std::shared_ptr<PlanBinding>> plans,
                               std::vector<Markers> markers, std::vector<std::string> operators,
                               ProgressPoint progress)
      : operators_(std::move(operators)), plans_(std::move(plans)),
        markers_(std::move(markers)), progress_(progress) {
    bool joined = false;
    for (const auto& plan : plans_) {
      if (plan->records_writes()) version_plans_.emplace_back(plan.get(), arguments_);
      arguments_ += plan->arguments();
      const auto& abi = plan->abi();
      workers_ = std::max(workers_, abi.workers);
      has_actions_ |= abi.graph_action!=nullptr;
      run_lanes_.push_back(joined && !abi.graph_action && abi.run_lane_after_team_join
          ? abi.run_lane_after_team_join : abi.run_lane);
      // A control step has no payload. An offered grid acknowledges every
      // lane before the caller advances, so neither path invalidates a join
      // already established by an earlier compiled kernel.
      if (!abi.graph_action) joined=abi.ends_with_team_join;
    }
    if (has_actions_) {
      states_=std::make_unique<EffectState[]>(plans_.size());
      waits_.resize(plans_.size());
      tracked_.resize(plans_.size());
      counters_.resize(plans_.size());
      TORCH_CHECK(markers_.empty(),"shared-page calibration cannot annotate a graph-action island");
      std::unordered_map<int64_t,size_t> positions;
      for (size_t i=0;i<plans_.size();++i) {
        const auto ordinal=plans_[i]->effect().ordinal;
        TORCH_CHECK(ordinal>=0 && positions.emplace(ordinal,i).second,
                    "graph-action island lacks distinct compiled effect IDs");
      }
      for (size_t i=0;i<plans_.size();++i) {
        auto& waits=waits_[i];
        for (const auto predecessor:plans_[i]->effect().after) {
          const auto found=positions.find(predecessor);
          if (found==positions.end()) continue; // Earlier native island already joined.
          const size_t index=found->second;
          TORCH_CHECK(index<i,"graph action predecessor is not earlier than its consumer");
          // Each physical lane runs its ordinary kernels in order. The
          // latest all-lane receipt covers every earlier compute predecessor.
          // All action completions are similarly sequenced by the one caller.
          auto& latest=plans_[index]->abi().graph_action ? waits.action : waits.kernel;
          if (latest==Waits::absent || index>latest) latest=index;
        }
        if (waits.kernel!=Waits::absent) tracked_[waits.kernel]=true;
      }
    }
  }
  void call(torch::jit::Stack& stack) {
    RECORD_FUNCTION("vecops::native_island", c10::ArrayRef<c10::IValue>());
    TORCH_CHECK(stack.size() >= arguments_, "native sequence stack underflow");
    const auto base = stack.size() - arguments_;
    size_t offset = base, entered = 0;
    bool submitted = false;
    char message[1024]{}; VecopsError error{sizeof(VecopsError), 0, message, sizeof(message), 0};
    try {
      for (const auto& plan : plans_) {
        plan->bind(stack,offset);
        const auto& abi=plan->abi();
        if (is_crossed(entered)) {
          auto* scope=current_cross_actions;
          TORCH_CHECK(scope,"cross-island action lost its replay lifetime");
          scope->check(crossed_[entered].index);
          TORCH_CHECK(abi.enter(abi.context,&error)==VECOPS_STATUS_OK,"native sequence enter failed: ",message);
          scope->retain(crossed_[entered].index,stack,offset);
        } else {
          TORCH_CHECK(abi.enter(abi.context,&error)==VECOPS_STATUS_OK,"native sequence enter failed: ",message);
        }
        offset+=plan->arguments();
        ++entered;
      }
      const auto* pool = plans_.front()->abi().thread_pool;
      if (has_actions_) {
        TORCH_CHECK(!pool->in_parallel_region || !pool->in_parallel_region(pool->context),
                    "graph actions require an unnested resident team");
        for (size_t i=0;i<plans_.size();++i) states_[i].reset();
      }
      TeamRun team_run{*this,(progress_.poll || has_actions_) ? std::this_thread::get_id() : std::thread::id{}};
      RECORD_FUNCTION("vecops::resident_team", c10::ArrayRef<c10::IValue>());
      submitted = true;
      TORCH_CHECK(pool->team_executor->run(pool->context, workers_, &team_run,
          [](void* opaque, const VecopsTeamContextV1* team) {
            auto& invocation = *static_cast<TeamRun*>(opaque);
            auto& self = invocation.sequence;
            // Dense worker IDs are logical. Only the replay caller may drive
            // a caller-owned transport, regardless of its role in the team.
            const bool is_caller=std::this_thread::get_id()==invocation.progress_thread;
            const bool poll_here=self.progress_.poll && is_caller;
            if (is_caller) invocation.caller_participated=true;
            auto run = [&](size_t index) {
              char message[1024]{};
              VecopsError error{sizeof(VecopsError), 0, message, sizeof(message), 0};
              const auto& abi = self.plans_[index]->abi();
              if (self.lane_samples_.empty()) {
                TORCH_CHECK(self.run_lanes_[index](abi.context, team, &error) == VECOPS_STATUS_OK,
                            "native sequence worker failed: ", message);
                return;
              }
              TORCH_CHECK(team->worker_id < self.workers_,
                          "profiled team returned a lane outside the requested range");
              auto& sample = self.lane_samples_[index * self.workers_ + team->worker_id];
              ProfileBarrier barrier{team, &sample};
              auto instrumented = *team;
              instrumented.struct_size = sizeof(instrumented);
              instrumented.context = &barrier;
              if (team->barrier) instrumented.barrier = ProfileBarrier::wait;
              sample.start = monotonic_ns();
              auto status = self.run_lanes_[index](abi.context, &instrumented, &error);
              sample.elapsed = monotonic_ns() - sample.start;
              TORCH_CHECK(status == VECOPS_STATUS_OK, "native sequence worker failed: ", message);
            };
            if (self.has_actions_) {
              try {
                TORCH_CHECK(team->worker_count==self.workers_ && team->worker_id<self.workers_,
                            "resident graph-action team changed its placement");
                self.run_actions(invocation,is_caller,run);
              } catch (...) {
                invocation.cancelled.store(true,std::memory_order_release);
                throw;
              }
              return;
            }
            if (self.markers_.empty()) {
              if (poll_here) {
                for (size_t i = 0; i < self.plans_.size(); ++i) {
                  run(i);
                  self.progress_();
                }
              } else for (size_t i = 0; i < self.plans_.size(); ++i) run(i);
              return;
            }
            auto sync = [&] {
              if (team->worker_count == 1) return;
              char message[1024]{}; VecopsError error{sizeof(VecopsError), 0, message, sizeof(message), 0};
              TORCH_CHECK(team->barrier(team->context, &error) == VECOPS_STATUS_OK,
                          "shared-page calibration barrier failed: ", message);
            };
            for (size_t i = 0; i < self.plans_.size(); ++i) {
              const auto& [begin,end] = self.markers_[i];
              if (begin) {
                sync();
                if (team->worker_id == 0) begin->begin();
                sync();
              }
              run(i);
              if (poll_here) self.progress_();
              if (end) {
                sync();
                if (team->worker_id == 0)
                  end->finish();
              }
            }
          }, &error) == VECOPS_STATUS_OK, "native sequence execution failed: ", message);
      TORCH_CHECK(!has_actions_ || team_run.caller_participated,
                  "resident graph-action provider omitted its certified physical caller");
      if (!team_run.caller_participated) progress_();
    } catch (...) {
      leave_local(entered,false);
      if (submitted) for (const auto& [plan, offset] : version_plans_) plan->record_writes(stack, base + offset);
      throw;
    }
    leave_local(entered,true);
    for (const auto& stage:crossed_)
      if (stage.terminal) current_cross_actions->finish(stage);
    for (const auto& [plan, offset] : version_plans_) plan->record_writes(stack, base + offset);
    stack.resize(base);
  }
  using ActionRow=std::tuple<int64_t,std::string,std::string,int64_t,bool,std::vector<int64_t>,
      int64_t,int64_t,int64_t>;
  std::vector<ActionRow> action_rows() const {
    std::vector<ActionRow> rows;
    if (!has_actions_) return rows;
    for (size_t i=0;i<plans_.size();++i) {
      const auto& plan=*plans_[i];
      const auto* action=plan.abi().graph_action;
      if (!action) continue;
      const auto& e=plan.effect();
      const auto& count=counters_[i];
      rows.emplace_back(e.ordinal,e.action,e.phase,e.token,
          static_cast<bool>(action->flags&VECOPS_GRAPH_ACTION_CAN_RUN_GRID),e.after,
          count.steps,count.pending,count.grids);
    }
    return rows;
  }

 private:
  bool is_crossed(size_t index) const noexcept {
    return !crossed_.empty() && crossed_[index].index!=CrossActionSlot::absent;
  }
  void leave_local(size_t entered,bool successful) noexcept {
    while (entered) {
      const auto i=--entered;
      if (is_crossed(i)) continue;
      const auto& abi=plans_[i]->abi();
      abi.leave(abi.context,successful);
    }
  }
  struct EffectState {
    std::atomic<uint32_t> lanes{0}, wave{0};
    std::atomic<bool> complete{false};
    void reset() noexcept {
      lanes.store(0,std::memory_order_relaxed);
      wave.store(0,std::memory_order_relaxed);
      complete.store(false,std::memory_order_relaxed);
    }
  };
  struct ActionCounters { uint64_t steps=0,pending=0,grids=0; };
  struct TeamRun {
    PlanSequenceBinding& sequence;
    std::thread::id progress_thread;
    bool caller_participated=false;
    std::atomic<bool> cancelled{false};
  };

  static void relax() noexcept {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
  }

  void waiting(TeamRun& invocation,bool caller) {
    TORCH_CHECK(!invocation.cancelled.load(std::memory_order_acquire),
                "resident graph action cancelled");
    if (caller) progress_();
    relax();
  }

  template<class Run>
  void run_actions(TeamRun& invocation,bool caller,const Run& run) {
    for (size_t i=0;i<plans_.size();++i) {
      const auto& abi=plans_[i]->abi();
      const auto* action=abi.graph_action;
      const bool can_grid=action && (action->flags&VECOPS_GRAPH_ACTION_CAN_RUN_GRID);
      // A caller-only effect can coexist with an unrelated next data grid.
      if (action && !caller && !can_grid) continue;
      const auto& waits=waits_[i];
      if (waits.kernel!=Waits::absent) {
        const auto& state=states_[waits.kernel];
        while (state.lanes.load(std::memory_order_acquire)!=workers_) waiting(invocation,caller);
      }
      if (!caller && waits.action!=Waits::absent) {
        const auto& state=states_[waits.action];
        while (!state.complete.load(std::memory_order_acquire)) waiting(invocation,false);
      }
      auto& state=states_[i];
      if (!action) {
        run(i);
        if (tracked_[i]) state.lanes.fetch_add(1,std::memory_order_acq_rel);
        if (caller) progress_();
        continue;
      }
      if (!caller) {
        uint32_t consumed=0;
        for (;;) {
          const auto wave=state.wave.load(std::memory_order_acquire);
          if (wave!=consumed) {
            run(i);
            consumed=wave;
            state.lanes.fetch_add(1,std::memory_order_acq_rel);
          }
          if (state.complete.load(std::memory_order_acquire)) break;
          waiting(invocation,false);
        }
        continue;
      }
      auto& count=counters_[i];
      char message[1024];
      VecopsError error{sizeof(VecopsError),0,message,sizeof(message),0};
      for (;;) {
        message[0]='\0';
        error.code=0;
        error.message_required=0;
        uint32_t result=VECOPS_GRAPH_ACTION_PENDING;
        ++count.steps;
        TORCH_CHECK(action->step(abi.context,&result,&error)==VECOPS_STATUS_OK,
                    "resident graph action ",plans_[i]->effect().action," failed: ",message);
        if (result==VECOPS_GRAPH_ACTION_COMPLETE) {
          state.complete.store(true,std::memory_order_release);
          break;
        }
        if (result==VECOPS_GRAPH_ACTION_PENDING) {
          ++count.pending;
          waiting(invocation,true);
          continue;
        }
        TORCH_CHECK(result==VECOPS_GRAPH_ACTION_GRID && can_grid,
                    "resident graph action offered a grid outside its prepared contract");
        ++count.grids;
        state.lanes.store(0,std::memory_order_relaxed);
        state.wave.fetch_add(1,std::memory_order_release);
        run(i);
        state.lanes.fetch_add(1,std::memory_order_acq_rel);
        while (state.lanes.load(std::memory_order_acquire)!=workers_) waiting(invocation,true);
      }
    }
  }

  static int64_t monotonic_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        Timing::Clock::now().time_since_epoch()).count();
  }
  struct LaneSample {
    int64_t start = 0, elapsed = 0, barrier_ns = 0, barrier_calls = 0;
  };
  struct ProfileBarrier {
    const VecopsTeamContextV1* team;
    LaneSample* sample;
    static int32_t wait(void* context, VecopsError* error) {
      auto& trace = *static_cast<ProfileBarrier*>(context);
      const auto begin = monotonic_ns();
      auto status = trace.team->barrier(trace.team->context, error);
      trace.sample->barrier_ns += monotonic_ns() - begin;
      ++trace.sample->barrier_calls;
      return status;
    }
  };
  std::vector<LaneSample> lane_samples_;
  std::vector<std::string> operators_;
  std::vector<std::shared_ptr<PlanBinding>> plans_;
  std::vector<std::pair<const PlanBinding*, size_t>> version_plans_;
  std::vector<decltype(VecopsPreparedKernelV1::run_lane)> run_lanes_;
  std::vector<Markers> markers_;
  ProgressPoint progress_;
  struct Waits {
    static constexpr size_t absent=std::numeric_limits<size_t>::max();
    size_t kernel=absent,action=absent;
  };
  std::unique_ptr<EffectState[]> states_;
  std::vector<Waits> waits_;
  std::vector<bool> tracked_;
  std::vector<CrossActionSlot> crossed_;
  std::vector<ActionCounters> counters_;
  bool has_actions_ = false;
  size_t arguments_ = 0;
  uint32_t workers_ = 1;
};

// A graph-local JIT name binds an immutable, token-checked CPU KernelFunction.
// Dispatcher registration replacement must not redirect replay into Python.
// The SafeKernelFunction either retains the original native callable or rejects
// a registration invalidated by Torch. Owners are torn down after Code/Graph.
struct BoundOperators {
  std::vector<c10::FunctionSchema> schemas;
  ~BoundOperators() {
    for (const auto& schema : schemas) torch::jit::deregisterOperator(schema);
  }
};

// These views depend only on guarded input metadata and literal sizes/strides.
// Keep their ordinary per-submission binding, but construct them before any
// compute so they cannot split a resident team between two source kernels.
// No tensor data operation, allocation or mutation is moved by this pass.
int64_t move_input_views_to_prologue(const std::shared_ptr<torch::jit::Graph>& graph) {
  using Node = torch::jit::Node;
  std::vector<Node*> ordered(graph->nodes().begin(), graph->nodes().end());
  std::unordered_set<torch::jit::Value*> ready(graph->inputs().begin(), graph->inputs().end());
  std::unordered_set<Node*> selected;
  std::function<bool(torch::jit::Value*, std::unordered_set<Node*>&)> literals =
      [&](torch::jit::Value* value, std::unordered_set<Node*>& dependencies) {
        auto* node = value->node();
        if (node->kind() != torch::jit::prim::Constant && node->kind() != torch::jit::prim::ListConstruct)
          return false;
        for (auto* input : node->inputs())
          if (!literals(input, dependencies)) return false;
        dependencies.insert(node);
        return true;
      };
  int64_t count = 0;
  for (auto* node : ordered) {
    const std::string name = node->kind().toQualString();
    const bool relative_view = name.ends_with("::static_view");
    const bool bitcast_view = name.ends_with("::static_bitcast");
    if ((name != "aten::as_strided" && !relative_view && !bitcast_view) ||
        node->inputs().size() != (bitcast_view ? 5 : 4) ||
        node->outputs().size() != 1 || !ready.count(node->input(0))) continue;
    std::unordered_set<Node*> dependencies;
    bool fixed = true;
    for (size_t i = 1; i < node->inputs().size(); ++i)
      fixed &= literals(node->input(i), dependencies);
    if (!fixed) continue;
    selected.insert(dependencies.begin(), dependencies.end());
    selected.insert(node);
    ready.insert(node->output());
    ++count;
  }
  if (!ordered.empty()) {
    auto* anchor = ordered.front();
    for (auto* node : ordered) if (selected.count(node)) {
      if (node == anchor) anchor = node->next();
      else node->moveBefore(anchor);
    }
  }
  return count;
}

class Executor : public torch::CustomClassHolder {
 public:
  Executor(std::string ir, std::vector<at::Tensor> examples,
           int64_t progress_context, int64_t progress_poll,
           int64_t progress_enter, int64_t progress_leave, std::vector<int64_t> fixed_action_inputs,
           bool elides_empty, std::vector<std::vector<int64_t>> axes,
           std::vector<std::vector<int64_t>> plan_rows, std::vector<std::vector<int64_t>> handle_rows)
      : fixed_action_inputs_(std::move(fixed_action_inputs)),
        elides_empty_(elides_empty),
        progress_context_(reinterpret_cast<void*>(progress_context)),
        progress_enter_(reinterpret_cast<ProgressBoundary>(progress_enter)),
        progress_leave_(reinterpret_cast<ProgressBoundary>(progress_leave)) {
    TORCH_CHECK(bool(progress_context) == bool(progress_poll || progress_enter) &&
                bool(progress_enter) == bool(progress_leave) && !(progress_poll && progress_enter),
                "invalid graph progress hooks");
    const ProgressPoint progress{reinterpret_cast<void*>(progress_context),
                                 reinterpret_cast<void(*)(void*)>(progress_poll)};
    graph_ = std::make_shared<torch::jit::Graph>();
    torch::jit::parseIR(ir, graph_.get());
    TORCH_CHECK(graph_->inputs().size() == examples.size(), "graph input count mismatch");
    for (const auto& t : examples) {
      check_tensor_keys(t, guards_.size());
      TORCH_CHECK(t.defined() && t.device().is_cpu() && t.layout() == c10::kStrided,
                  "only CPU strided examples are supported");
      guards_.emplace_back(t);
    }
    // Each bound refers to its first occurrence, including self references.
    for (const auto& row : axes) {
      TORCH_CHECK(row.size() == 7, "invalid replay dimension record");
      const auto i = row[0], d = row[1], source = row[5];
      TORCH_CHECK(i >= 0 && size_t(i) < guards_.size() && d >= 0 && d < examples[i].dim() &&
                  source >= 0 && size_t(source) < guards_.size() &&
                  row[6] >= 0 && row[6] < examples[source].dim() && (AxisGuard{d, row[2], row[3], row[4], source, row[6]}.valid()) &&
                  guards_[i].sizes[d] >= 0, "invalid or duplicate replay axis");
      if (guards_[i].dynamic.empty())
        guards_[i].order = vecops::graph::dense_order(examples[i].sizes(), examples[i].strides());
      guards_[i].sizes[d] = -1;
      guards_[i].dynamic.push_back({d, row[2], row[3], row[4], source, row[6]});
    }
    for (size_t i = 0; i < examples.size(); ++i) guards_[i].check(examples[i], i, examples);
    aliases_ = aliases(examples);
    byte_aliases_ = byte_aliases(examples, guards_);
    TORCH_CHECK(std::all_of(fixed_action_inputs_.begin(),fixed_action_inputs_.end(),[&](int64_t i) {
      return i>=0 && static_cast<size_t>(i)<examples.size();
    }),"invalid resident action fixed-input index");
    checked_storages_.reserve(examples.size());
    for (const auto& tensor : examples) checked_storages_.push_back(storage_identity(tensor));
    prologue_views_ = move_input_views_to_prologue(graph_);
    // Only statically counted scan blocks enter native lowering. Indirect
    // calls and arbitrary control flow cannot bypass the operator checks.
    using Block = torch::jit::Block;
    using Value = torch::jit::Value;
    struct Region { Block* block; int64_t count; Value* index; };
    std::vector<Region> regions{{graph_->block(), 1, nullptr}};
    std::unordered_map<std::string, std::string> bound_names;
    std::unordered_map<std::string, std::shared_ptr<PlanBinding>> bound_plans;
    std::unordered_map<torch::jit::Node*, std::shared_ptr<PlanBinding>> recorded_nodes;
    const auto effect_id=c10::Symbol::attr("vecops_effect_id");
    vecops::graph::Relocations plans_by_site, handles_by_site;
    for (const auto& row : plan_rows) {
      TORCH_CHECK(row.size() >= 2 && row[1], "invalid replay plan binding");
      plans_by_site.add(row[0], {row[1], {row.begin() + 2, row.end()}});
    }
    for (const auto& row : handle_rows) {
      TORCH_CHECK(row.size() == 2, "invalid replay handle binding");
      handles_by_site.add(row[0], {row[1], {}});
    }
    const auto plan_symbol = c10::Symbol::attr("vecops_plan_slot");
    const auto handle_symbol = c10::Symbol::attr("vecops_handle_slot");
    const auto action_token=c10::Symbol::attr("vecops_action_token");
    const auto action_name=c10::Symbol::attr("vecops_action_name");
    const auto action_phase=c10::Symbol::attr("vecops_action_phase");
    const auto action_node=c10::Symbol::fromQualString("prim::VecopsAction");
    const auto action_operator=c10::Symbol::attr("vecops_action_operator");
    const auto action_overload=c10::Symbol::attr("vecops_action_overload");
    std::unordered_map<int64_t,std::vector<int64_t>> compiled_effects;
    struct TokenStage { const PlanBinding* plan; size_t island; const Block* repeated_region; };
    std::vector<TokenStage> token_stages;
    size_t island_number=0;
    std::unordered_map<torch::jit::Node*, std::string> recorded_names;
    const auto timing_begin = c10::Symbol::attr("vecops_shared_measure_begin");
    const auto timing_end = c10::Symbol::attr("vecops_shared_measure_end");
    static std::atomic<uint64_t> sequence{0};
    const std::string prefix = "vecops_bound_" +
        std::to_string(reinterpret_cast<uintptr_t>(this)) + "_" +
        std::to_string(sequence.fetch_add(1, std::memory_order_relaxed)) + "::op_";
    for (size_t region = 0; region < regions.size(); ++region) {
      auto [block, trips, index] = regions[region];
      std::vector<torch::jit::Node*> nodes(block->nodes().begin(), block->nodes().end());
      for (auto* node : nodes) {
      if (node->hasAttribute(handle_symbol)) {
        TORCH_CHECK(node->kind() == torch::jit::prim::Constant && node->i(c10::attr::value) == 0,
                    "invalid replay handle operand");
        node->i_(c10::attr::value, handles_by_site.take(node->i(handle_symbol)).value);
      }
      if (node->kind() == torch::jit::prim::Loop) {
        TORCH_CHECK(node->inputs().size() >= 2 && node->blocks().size() == 1, "invalid replay scan");
        const auto count = torch::jit::toIValue(node->input(0));
        const auto condition = torch::jit::toIValue(node->input(1));
        TORCH_CHECK(count && count->isInt() && count->toInt() > 0
                        && condition && condition->isBool() && condition->toBool(),
                    "invalid replay scan");
        auto* child = node->blocks().front();
        TORCH_CHECK(!child->inputs().empty() && !child->outputs().empty()
                        && torch::jit::toIValue(child->outputs().front()) == condition,
                    "replay scan must execute every iteration");
        regions.push_back({child, count->toInt(), child->inputs().front()});
        continue;
      }
      TORCH_CHECK(node->blocks().empty(), "replay IR only supports statically counted control flow");
      const bool captured_action = node->kind() == action_node;
      const std::string name = captured_action ? node->s(action_operator) : node->kind().toQualString();
      TORCH_CHECK(name.rfind("prim::", 0) != 0 || name == "prim::Constant" ||
                      name == "prim::ListConstruct" || name == "prim::TupleConstruct" ||
                      name == "prim::TupleUnpack" || name == "prim::ListUnpack" ||
                      name == "prim::NumToTensor" || name == "prim::unchecked_cast",
                  "unsupported interpreter primitive: ", name);
      if (name.rfind("prim::", 0) == 0) continue;
      // Shape arithmetic has a TorchScript primitive schema and no dispatcher kernel.
      if (!axes.empty() && name == "aten::Int" && node->schema().overload_name() == "bool") continue;
      if (!axes.empty() &&
          (name == "aten::mul" || name == "aten::add" || name == "aten::sub" ||
           name == "aten::floordiv" || name == "aten::remainder" ||
           name == "aten::eq" || name == "aten::ne" || name == "aten::ge" ||
           name == "aten::gt" || name == "aten::le" || name == "aten::lt") &&
          node->schema().overload_name() == "int") continue;
      if (index && name == "aten::sub" && node->inputs().size() == 2
          && node->input(1) == index && node->input(0)->type()->kind() == c10::TypeKind::IntType
          && torch::jit::toIValue(node->input(0))) {
        // Counted scan index arithmetic is a TorchScript scalar primitive,
        // with no Tensor dispatcher registration.
        continue;
      }
      if (index && name == "aten::__getitem__" && node->inputs().size() == 2
          && node->input(1)->type()->kind() == c10::TypeKind::IntType) {
        const auto list = node->input(0)->type()->cast<c10::ListType>();
        if (list) {
          const auto& element = list->getElementType();
          const auto kind = element->kind();
          if (kind == c10::TypeKind::TensorType || kind == c10::TypeKind::IntType
              || kind == c10::TypeKind::BoolType || kind == c10::TypeKind::FloatType
              || *element == *c10::ListType::ofTensors()) continue;
        }
      }
      auto handle = captured_action
          ? c10::Dispatcher::singleton().findSchemaOrThrow(name.c_str(),node->s(action_overload).c_str())
          : c10::Dispatcher::singleton().findSchemaOrThrow(
                node->schema().name().c_str(),node->schema().overload_name().c_str());
      const auto& original = handle.schema();
      if (original.name().size() >= 12 &&
          original.name().compare(original.name().size() - 12, 12, "::pool_begin") == 0)
        pool_region_capacity_ += trips;
      auto signature = c10::toString(original);
      const auto precision_symbol = c10::Symbol::attr("vecops_matmul_precision");
      const auto precision = node->hasAttribute(precision_symbol)
          ? node->s(precision_symbol) : "";
      TORCH_CHECK(precision.empty() || precision == "highest" || precision == "high" || precision == "medium",
                  "invalid captured matmul precision: ", precision);
      if (!precision.empty()) {
        TORCH_CHECK(matmul_precision_.empty() || matmul_precision_ == precision,
                    "graph uses multiple Torch FP32 matmul policies: ", matmul_precision_, " and ", precision);
        matmul_precision_ = precision;
      }
      auto binding = node->hasAttribute(plan_symbol) ? plans_by_site.take(node->i(plan_symbol))
                                                    : vecops::graph::Relocations::Binding{};
      const auto plan_address = binding.value;
      // A DSL dispatcher call rebinds the actual tensor descriptors on every
      // invocation. Frozen plans and captured actions contain concrete sizes.
      const bool runtime_shape = name.rfind("aten::", 0) == 0 ||
          name == "_c10d_functional::all_gather_into_tensor" ||
          name == "_c10d_functional::all_to_all_single" || name == "_c10d_functional::wait_tensor" ||
          (name.rfind("vecops_language::", 0) == 0 && node->outputs().empty() && original.is_mutable());
      TORCH_CHECK(axes.empty() || (!plan_address && !captured_action && runtime_shape),
                  "symbolic axes require a shape-aware dispatcher operation");
      EffectDependency effect;
      if (node->hasAttribute(effect_id)) {
        effect.ordinal=node->i(effect_id);
        TORCH_CHECK(plan_address && effect.ordinal>=0, "invalid compiled graph effect ID");
        TORCH_CHECK(effect.ordinal == node->i(plan_symbol), "mismatched graph effect site");
        effect.after = std::move(binding.predecessors);
      }
      if (node->hasAttribute(action_name)) {
        TORCH_CHECK(effect.ordinal>=0 && node->hasAttribute(action_phase), "graph actions need a compiled effect");
        effect.action=node->s(action_name);
        effect.phase=node->s(action_phase);
        if (node->hasAttribute(action_token)) effect.token=node->i(action_token);
        TORCH_CHECK(!effect.action.empty() && !effect.phase.empty(),
                    "invalid graph-action identity");
      }
      TORCH_CHECK(!captured_action || (!effect.action.empty() && effect.token >= 0 &&
                   (effect.phase=="submit" || effect.phase=="await") && node->outputs().empty()),
                  "invalid paired native action operand marker");
      std::vector<torch::jit::Value*> binding_inputs(node->inputs().begin(),node->inputs().end());
      const auto paths_symbol=c10::Symbol::attr("vecops_plan_argument_paths");
      const bool flattened=plan_address && node->hasAttribute(paths_symbol);
      if(flattened) {
        binding_inputs.clear();const auto text=node->s(paths_symbol);size_t begin=0;
        while(begin<text.size()) {
          const auto end=text.find(',',begin);
          const auto token=text.substr(begin,end==std::string::npos?end:end-begin);
          const auto split=token.find(':');const auto argument=std::stoull(token.substr(0,split));
          TORCH_CHECK(argument<node->inputs().size(),"prepared effect argument path out of range");
          auto* value=node->input(argument);
          if(split!=std::string::npos) {
            TORCH_CHECK(value->node()->kind()==torch::jit::prim::ListConstruct,"prepared effect requires a static TensorList");
            const auto element=std::stoull(token.substr(split+1));
            TORCH_CHECK(element<value->node()->inputs().size(),"prepared effect list path out of range");
            value=value->node()->input(element);
          }
          TORCH_CHECK(value->type()->isSubtypeOf(c10::TensorType::get()),"prepared effect binding is not a Tensor");
          binding_inputs.push_back(value);if(end==std::string::npos)break;begin=end+1;
        }
      }
      const auto version_targets_attr = c10::Symbol::attr("vecops_version_targets");
      const auto version_targets = node->hasAttribute(version_targets_attr) ? node->s(version_targets_attr) : "";
      const auto key = signature + "|precision=" + precision + "|plan=" + std::to_string(plan_address)
          + "|effect=" + std::to_string(effect.ordinal) + "|versions=" + version_targets;
      auto found = bound_names.find(key);
      std::string bound_name;
      if (found == bound_names.end()) {
        bound_name = prefix + std::to_string(bound_names.size());
        auto keys = c10::DispatchKeySet(c10::DispatchKey::CPU);
        // The generated ATen wrapper updates ordinary Tensor's version
        // counter and constructs proper view aliases even in InferenceMode.
        if (!plan_address && handle.hasKernelForDispatchKey(c10::DispatchKey::ADInplaceOrView))
          keys = keys.add(c10::DispatchKey::ADInplaceOrView);
        auto kernel = handle.getComputedKernelForDispatchKey(keys.highestPriorityTypeId());
        const auto& debug = kernel.debug();
        TORCH_CHECK(debug.find(".cpp:") != std::string::npos ||
                        debug.find(".cc:") != std::string::npos ||
                        debug.find(".cxx:") != std::string::npos,
                    "CPU kernel has no native C++ registration evidence: ", debug);
        auto bound = original.cloneWithName(bound_name, original.overload_name());
        if(flattened || captured_action) {
          std::vector<c10::Argument> flat_arguments;
          for(size_t i=0;i<binding_inputs.size();++i)
            flat_arguments.emplace_back("arg"+std::to_string(i),binding_inputs[i]->type());
          bound=c10::FunctionSchema(bound_name,"",std::move(flat_arguments),
                                    captured_action ? std::vector<c10::Argument>{} : original.returns());
        }
        const auto profile_name = original.name() +
            (original.overload_name().empty() ? "" : "." + original.overload_name());
        const auto arity = binding_inputs.size();
        std::shared_ptr<PlanBinding> plan;
        if (plan_address) {
          auto outputs = plan_indices(node->s(c10::Symbol::attr("vecops_plan_outputs")));
          TORCH_CHECK(outputs.size()==bound.returns().size(),"native plan return count differs from its schema");
          const auto flags = plan_indices(node->s(c10::Symbol::attr("vecops_plan_flags")));
          const auto dtypes = plan_indices(node->s(c10::Symbol::attr("vecops_plan_dtypes")));
          if (effect.ordinal>=0)
            TORCH_CHECK(compiled_effects.emplace(effect.ordinal,effect.after).second,
                        "duplicate compiled graph effect ID");
          plan = std::make_shared<PlanBinding>(
              plan_address, flags, dtypes, outputs, arity, std::move(effect), plan_indices(version_targets));
          bound_plans.emplace(bound_name, plan);
        }
        torch::jit::registerOperator(torch::jit::Operator(
            bound.name(), bound.overload_name(), bound.arguments(), bound.returns(),
            [kernel = std::move(kernel), handle = std::move(handle), keys, signature,
             plan = std::move(plan), profile_name, arity, progress](torch::jit::Stack& stack) {
              try {
                {
                  RECORD_FUNCTION(profile_name, c10::ArrayRef<c10::IValue>(stack).slice(stack.size() - arity));
                  if (plan) {
                    plan->call(stack);
                  } else {
                    kernel.callBoxed(handle, keys, &stack);
                  }
                }
                progress();
              } catch (c10::Error& error) {
                error.add_context("vecops replay operator: " + signature);
                throw;
              }
            }, (flattened || captured_action)?c10::AliasAnalysisKind::CONSERVATIVE:c10::AliasAnalysisKind::FROM_SCHEMA));
        bindings_.schemas.push_back(std::move(bound));
        bound_names.emplace(key, bound_name);
      } else {
        bound_name = found->second;
      }
      auto* replacement = graph_->create(c10::Symbol::fromQualString(bound_name),
                                         binding_inputs, node->outputs().size());
      replacement->insertBefore(node);
      for (auto marker : {timing_begin,timing_end})
        if (node->hasAttribute(marker)) replacement->i_(marker,node->i(marker));
      if (auto plan = bound_plans.find(bound_name); plan != bound_plans.end()) {
        recorded_nodes.emplace(replacement, plan->second);
        recorded_names.emplace(replacement, name);
      }
      for (size_t i = 0; i < node->outputs().size(); ++i) {
        replacement->output(i)->copyMetadata(node->output(i));
        node->output(i)->replaceAllUsesWith(replacement->output(i));
      }
      node->destroy();
      }
    }
    // Flattening only removes list packaging, never a mutable/void effect.
    // Eliminate now-unused list constructors before finding resident islands.
    for (auto [block, trips, index] : regions) {
    std::vector<torch::jit::Node*> nodes(block->nodes().begin(),block->nodes().end());
    for(auto it=nodes.rbegin();it!=nodes.rend();++it)
      if((*it)->kind()==torch::jit::prim::ListConstruct && !(*it)->hasUses())(*it)->destroy();
    // Pure Constant nodes may separate source calls. They can be evaluated
    // before the island; every other interpreter operation ends the island.
    std::vector<torch::jit::Node*> island;
    auto flush_island = [&] {
      const auto placement=island_number++;
      const bool has_action=std::any_of(island.begin(),island.end(),[&](auto* node) {
        return bool(recorded_nodes.at(node)->abi().graph_action);
      });
      if (island.size()<2 && !has_action) {
        TORCH_CHECK(island.empty() || (!island.front()->hasAttribute(timing_begin) &&
                                     !island.front()->hasAttribute(timing_end)),
                    "shared-page measurement requires a native sequence");
        if (!island.empty()) native_island_sizes_.push_back(1);
        island.clear();
        return;
      }
      std::vector<torch::jit::Value*> inputs;
      std::vector<c10::Argument> arguments;
      std::vector<PlanSequenceBinding::Markers> markers;
      std::vector<std::string> operators;
      std::vector<std::shared_ptr<PlanBinding>> plans;
      std::unordered_map<int64_t,std::shared_ptr<PlanSequenceBinding::Timing>> pending;
      for (auto* node : island) {
        const auto& plan = recorded_nodes.at(node);
        plans.push_back(plan);
        if (plan->abi().graph_action && plan->effect().token>=0)
          token_stages.push_back({plan.get(),placement,index ? block : nullptr});
        operators.push_back(recorded_names.at(node));
        PlanSequenceBinding::Markers pair;
        if (node->hasAttribute(timing_begin)) {
          auto id = node->i(timing_begin);
          pair.first = std::make_shared<PlanSequenceBinding::Timing>(id, shared_page_events_);
          TORCH_CHECK(pending.emplace(id,pair.first).second,"duplicate shared-page measurement");
        }
        if (node->hasAttribute(timing_end)) {
          auto id = node->i(timing_end);
          auto found = pending.find(id);
          TORCH_CHECK(found!=pending.end(),"shared-page measurement crosses a native island");
          pair.second = found->second;
          pending.erase(found);
        }
        if (!markers.empty() || pair.first || pair.second) {
          if (markers.empty()) markers.resize(operators.size()-1);
          markers.push_back(std::move(pair));
        }
        const auto arity = plan->arguments();
        for (size_t i = 0; i < arity; ++i) {
          auto* input = node->input(i);
          arguments.emplace_back("arg" + std::to_string(inputs.size()), input->type());
          inputs.push_back(input);
        }
      }
      const auto name = prefix + "island_" + std::to_string(bindings_.schemas.size());
      TORCH_CHECK(pending.empty(),"shared-page measurement crosses a native island");
      const auto count = plans.size();
      native_island_sizes_.push_back(count);
      auto sequence=std::make_shared<PlanSequenceBinding>(std::move(plans),markers,operators,progress);
      if (count>=2) sequences_.push_back(sequence);
      if (has_action) action_sequences_.push_back(sequence);
      c10::FunctionSchema schema(name, "", arguments, {});
      torch::jit::registerOperator(torch::jit::Operator(name, "", schema.arguments(), schema.returns(),
          [sequence = std::move(sequence)](torch::jit::Stack& stack) {
            sequence->call(stack);
          }, c10::AliasAnalysisKind::CONSERVATIVE));
      bindings_.schemas.push_back(std::move(schema));
      auto* replacement = graph_->create(c10::Symbol::fromQualString(name), inputs, 0);
      replacement->insertBefore(island.back());
      for (auto* node : island) node->destroy();
      ++native_islands_;
      island.clear();
    };
    nodes.assign(block->nodes().begin(), block->nodes().end());
    for (auto* node : nodes) {
      if (node->kind() == torch::jit::prim::Constant) continue;
      auto found = recorded_nodes.find(node);
      bool eligible = found != recorded_nodes.end() && node->outputs().empty();
      if (eligible) {
        const auto& abi = found->second->abi();
        const auto* pool = abi.thread_pool;
        eligible = pool && pool->struct_size >= sizeof(VecopsThreadPoolV1) && pool->team_executor &&
            pool->team_executor->struct_size >= sizeof(VecopsTeamExecutorV1) &&
            pool->team_executor->abi_major == 1 && pool->team_executor->run &&
            abi.enter && (abi.run_lane || abi.graph_action) && abi.leave;
        if (eligible && !island.empty() && recorded_nodes.at(island.front())->abi().thread_pool != pool)
          flush_island();
      }
      if (!eligible) {
        TORCH_CHECK(found==recorded_nodes.end() || !found->second->abi().graph_action,
                    "prepared graph action could not enter a native resident island");
        flush_island();
      } else island.push_back(node);
    }
    flush_island();
    }
    plans_by_site.finish();
    handles_by_site.finish();
    for (const auto& [id,predecessors]:compiled_effects)
      for (const auto predecessor:predecessors)
        TORCH_CHECK(predecessor<id && compiled_effects.contains(predecessor),
                    "compiled graph effect has a missing or late predecessor");
    std::sort(token_stages.begin(),token_stages.end(),[](const auto& a,const auto& b) {
      return a.plan->effect().ordinal<b.plan->effect().ordinal;
    });
    struct TokenLife {
      size_t first_island,last_island;
      std::string last;
      std::vector<const PlanBinding*> stages;
      const Block* repeated_region;
    };
    std::unordered_map<int64_t,TokenLife> action_tokens;
    for (const auto& stage:token_stages) {
      const auto& effect=stage.plan->effect();
      if (effect.phase=="submit") {
        TORCH_CHECK(action_tokens.emplace(effect.token,
            TokenLife{stage.island,stage.island,"submit",{stage.plan},stage.repeated_region}).second,
            "duplicate resident action submit token");
      } else {
        const auto found=action_tokens.find(effect.token);
        TORCH_CHECK(found!=action_tokens.end(),"resident action token has no submit");
        TORCH_CHECK(found->second.repeated_region==stage.repeated_region,
                    "resident action lifetime crosses a scan boundary");
        TORCH_CHECK((effect.phase=="await" && found->second.last=="submit") ||
                    (effect.phase=="retire" && found->second.last=="await"),
                    "resident action token has an invalid lifetime");
        found->second.last=effect.phase;
        found->second.last_island=stage.island;
        found->second.stages.push_back(stage.plan);
      }
    }
    std::unordered_map<const PlanBinding*,CrossActionSlot> crossed;
    for (const auto& [id,lifetime]:action_tokens) {
      TORCH_CHECK(lifetime.last!="submit","resident action submit has no paired await");
      if (lifetime.first_island==lifetime.last_island) continue;
      const auto first=cross_journal_.stages.size();
      for (const auto* plan:lifetime.stages) {
        const auto index=cross_journal_.add(*plan);
        crossed.emplace(plan,CrossActionSlot{index,first,plan==lifetime.stages.back()});
      }
    }
    if (!crossed.empty()) {
      for (const auto& sequence:action_sequences_) sequence->bind_cross_stages(crossed);
    }
    if (!action_sequences_.empty()) {
      private_inputs_.reserve(examples.size());
      for (const auto& tensor:examples) private_inputs_.push_back(private_cpu_storage(tensor));
    }
    code_ = torch::jit::Code(graph_, "vecops_static_replay");
    pool_exits_.reserve(pool_region_capacity_);
  }

  std::vector<PlanSequenceBinding::ActionRow> native_graph_actions() const {
    std::vector<PlanSequenceBinding::ActionRow> rows;
    for (const auto& sequence:action_sequences_) {
      auto part=sequence->action_rows();
      rows.insert(rows.end(),part.begin(),part.end());
    }
    std::sort(rows.begin(),rows.end(),[](const auto& a,const auto& b) {
      return std::get<0>(a)<std::get<0>(b);
    });
    return rows;
  }
  int64_t native_islands() const { return native_islands_; }
  int64_t prologue_views() const { return prologue_views_; }
  std::vector<int64_t> native_island_sizes() const { return native_island_sizes_; }
  std::vector<std::vector<std::string>> native_island_operators() const {
    std::vector<std::vector<std::string>> result;
    result.reserve(sequences_.size());
    for (const auto& sequence : sequences_) result.push_back(sequence->operators());
    return result;
  }
  PlanSequenceBinding::Timing::Events take_shared_page_events() {
    ActiveReplay lease(running_);
    return std::exchange(shared_page_events_, {});
  }
  std::vector<at::Tensor> run(std::vector<at::Tensor> tensors) {
    return run_impl(std::move(tensors), nullptr, -1);
  }

  std::tuple<std::vector<at::Tensor>, std::vector<PlanSequenceBinding::ProfileRow>>
  run_profiled(std::vector<at::Tensor> tensors, int64_t island) {
    std::vector<PlanSequenceBinding::ProfileRow> rows;
    auto outputs = run_impl(std::move(tensors), &rows, island);
    return {std::move(outputs), std::move(rows)};
  }

 private:
  class ActiveReplay {
   public:
    explicit ActiveReplay(std::atomic_flag& running) : running_(running) {
      TORCH_CHECK(!running_.test_and_set(std::memory_order_acquire),
                  "graph replay is not reentrant or concurrently callable");
    }
    ~ActiveReplay() { running_.clear(std::memory_order_release); }

   private:
    std::atomic_flag& running_;
  };

  std::vector<at::Tensor> run_impl(std::vector<at::Tensor> tensors,
                                 std::vector<PlanSequenceBinding::ProfileRow>* rows,
                                 int64_t island) {
    RECORD_FUNCTION("vecops::graph_replay", c10::ArrayRef<c10::IValue>());
    ActiveReplay lease(running_);
    const auto keys = c10::impl::tls_local_dispatch_key_set().included_;
    for (auto forbidden : {c10::DispatchKey::Python, c10::DispatchKey::PythonTLSSnapshot,
         c10::DispatchKey::PythonDispatcher, c10::DispatchKey::PreDispatch,
         c10::DispatchKey::Functionalize, c10::DispatchKey::FuncTorchDynamicLayerFrontMode,
         c10::DispatchKey::FuncTorchDynamicLayerBackMode, c10::DispatchKey::FuncTorchBatched,
         c10::DispatchKey::FuncTorchVmapMode, c10::DispatchKey::FuncTorchGradWrapper}) {
      TORCH_CHECK(!keys.has(forbidden),
                  "graph replay rejects an active Python/functional dispatch context: ", forbidden);
    }
    TORCH_CHECK(tensors.size() == guards_.size(), "graph replay input count mismatch");
    for (size_t i = 0; i < tensors.size(); ++i) guards_[i].check(tensors[i], i, tensors);
    // Most replays revisit the same graph-owned arena bindings. StorageImpl
    // equality alone is insufficient because a storage can be resized or
    // rebound. The physical interval must still match the checked signature.
    if (!std::equal(tensors.begin(), tensors.end(), checked_storages_.begin(),
                   [](const auto& t, const auto& s) { return storage_identity(t) == s; })) {
      TORCH_CHECK(aliases(tensors) == aliases_, "graph input storage-alias guard failed");
      TORCH_CHECK(byte_aliases(tensors, guards_) == byte_aliases_, "graph input byte-overlap alias guard failed");
      for (size_t i=0;i<private_inputs_.size();++i)
        TORCH_CHECK(!private_inputs_[i] || private_cpu_storage(tensors[i]),
                    "graph action input lost its private CPU storage contract");
      for (const auto index:fixed_action_inputs_)
        TORCH_CHECK(storage_identity(tensors[index])==checked_storages_[index],
                    "graph action input lost its certified mapped-storage binding");
      std::transform(tensors.begin(), tensors.end(), checked_storages_.begin(), storage_identity);
    }
    TORCH_CHECK(!at::autocast::is_autocast_enabled(at::kCPU),
                "graph replay rejects CPU autocast contexts");
    TORCH_CHECK(!elides_empty_ || !at::globalContext().deterministicAlgorithms() ||
                !at::globalContext().deterministicFillUninitializedMemory(),
                "graph replay needs preparation with deterministic uninitialized-memory filling enabled");
    if (!matmul_precision_.empty()) {
      const auto current = at::globalContext().float32MatmulPrecision();
      const auto* name = current == at::Float32MatmulPrecision::HIGHEST ? "highest" :
          current == at::Float32MatmulPrecision::HIGH ? "high" : "medium";
      TORCH_CHECK(matmul_precision_ == name, "graph requires Torch FP32 matmul precision ",
                  matmul_precision_, "; process uses ", name);
    }
    std::unique_lock<std::mutex> replay_lock(replay_mutex, std::try_to_lock);
    TORCH_CHECK(replay_lock.owns_lock(), "concurrent graph execution is unsupported");
    const ProgressReplayScope progress_scope(progress_context_, progress_enter_, progress_leave_);
    PoolRegions pool_regions(pool_exits_);
    c10::InferenceMode inference;
    torch::jit::Stack stack;
    stack.reserve(tensors.size());
    for (auto& t : tensors) stack.emplace_back(std::move(t));
    PlanSequenceBinding* profile = nullptr;
    if (rows) {
      TORCH_CHECK(island >= 0 && static_cast<size_t>(island) < sequences_.size(),
                  "native island index is out of range");
      profile = sequences_[island].get();
      profile->arm_profile();
    }
    struct ClearProfile {
      PlanSequenceBinding* target;
      ~ClearProfile() { if (target) target->clear_profile(); }
    } clear{profile};
    std::optional<CrossActionInvocation> cross_actions;
    if (!cross_journal_.stages.empty()) cross_actions.emplace(cross_journal_);
    torch::jit::InterpreterState(code_).run(stack);
    TORCH_CHECK(!cross_actions || cross_actions->empty(),
                "resident graph replay finished with a live action token");
    if (profile) *rows = profile->profile_rows();
    TORCH_CHECK(stack.size() == 1 && stack[0].isTuple(), "invalid replay return stack");
    std::vector<at::Tensor> result;
    for (const auto& value : stack[0].toTupleRef().elements()) result.push_back(value.toTensor());
    return result;
  }

 private:
  BoundOperators bindings_;
  std::shared_ptr<torch::jit::Graph> graph_;
  torch::jit::Code code_;
  std::vector<Guard> guards_;
  std::vector<int64_t> aliases_;
  std::vector<bool> private_inputs_;
  std::vector<int64_t> fixed_action_inputs_;
  std::vector<std::vector<uint64_t>> byte_aliases_;
  std::vector<StorageIdentity> checked_storages_;
  std::atomic_flag running_ = ATOMIC_FLAG_INIT;
  size_t pool_region_capacity_=0;
  CrossActionJournal cross_journal_;
  PlanSequenceBinding::Timing::Events shared_page_events_;
  std::vector<std::shared_ptr<PlanSequenceBinding>> sequences_, action_sequences_;
  int64_t native_islands_ = 0;
  std::vector<int64_t> native_island_sizes_;
  int64_t prologue_views_ = 0;
  std::vector<PoolEnd> pool_exits_;
  std::string matmul_precision_;
  bool elides_empty_;
  void* progress_context_;
  ProgressBoundary progress_enter_, progress_leave_;
};
} // namespace
} // namespace VECOPS_GRAPH_REPLAY_NAMESPACE

#define VECOPS_DEFINE_GRAPH_LIBRARY(NS) TORCH_LIBRARY(NS, m)
VECOPS_DEFINE_GRAPH_LIBRARY(VECOPS_GRAPH_REPLAY_NAMESPACE) {
  using namespace VECOPS_GRAPH_REPLAY_NAMESPACE;
  m.def("static_view(Tensor(a) input, int[] sizes, int[] strides, int relative_offset) -> Tensor(a)",
        [](const at::Tensor& input, at::IntArrayRef sizes, at::IntArrayRef strides, int64_t relative_offset) {
    return input.as_strided(sizes, strides, input.storage_offset() + relative_offset);
  });
  m.def("static_bitcast(Tensor(a) input, int[] sizes, int[] strides, int relative_bytes, int dtype) -> Tensor(a)",
        [](const at::Tensor& input, at::IntArrayRef sizes, at::IntArrayRef strides, int64_t relative_bytes,
           int64_t dtype) {
    const auto target = static_cast<at::ScalarType>(dtype);
    const int64_t source_width = input.element_size();
    const int64_t target_width = c10::elementSize(target);
    TORCH_CHECK(relative_bytes >= 0 && input.storage_offset() >= 0 &&
        input.storage_offset() <= (INT64_MAX - relative_bytes) / source_width,
        "static bitcast offset exceeds addressable storage");
    const auto first = input.storage_offset() * source_width + relative_bytes;
    TORCH_CHECK(first % target_width == 0, "static bitcast is misaligned for its dtype");
    // The empty view retains input storage and allows arbitrary captured
    // source rank/strides, including a scalar, without allocating payload.
    return input.as_strided({0}, {1}, 0).view(target).as_strided(sizes, strides, first / target_width);
  });
  // NumToTensor creates an ordinary zero-dimensional tensor, which can promote
  // a scalar float32 input to float64. Torch's Tensor-schema Python number
  // conversion instead uses this wrapped-number representation.
  m.def("wrapped_scalar(Scalar value) -> Tensor", [](const c10::Scalar& value) {
    return at::native::wrapped_scalar_tensor(value);
  });
  m.def("pool_begin(int begin_address, int end_address, int threads) -> ()",
        [](int64_t begin_address, int64_t end_address, int64_t threads) {
    TORCH_CHECK(begin_address && end_address && threads > 0 &&
                    static_cast<uint64_t>(threads) <= std::numeric_limits<uint32_t>::max(),
                "invalid native-pool activation binding");
    const auto begin = reinterpret_cast<PoolBegin>(static_cast<uintptr_t>(begin_address));
    const auto end = reinterpret_cast<PoolEnd>(static_cast<uintptr_t>(end_address));
    if (active_pool_regions) active_pool_regions->enter(begin, end, static_cast<uint32_t>(threads));
    else begin(static_cast<uint32_t>(threads));
  });
  m.def("pool_end(int end_address) -> ()", [](int64_t end_address) {
    TORCH_CHECK(end_address, "invalid native-pool exit binding");
    const auto end = reinterpret_cast<PoolEnd>(static_cast<uintptr_t>(end_address));
    if (active_pool_regions) active_pool_regions->leave(end);
    else end();
  });
  m.def("private_cpu_storage(Tensor tensor) -> bool",private_cpu_storage);
  m.class_<Executor>("Executor")
      .def(torch::init<std::string,std::vector<at::Tensor>,int64_t,int64_t,int64_t,int64_t,
                       std::vector<int64_t>,bool,std::vector<std::vector<int64_t>>,
                       std::vector<std::vector<int64_t>>,std::vector<std::vector<int64_t>>>())
      .def("run", &Executor::run)
      .def("run_profiled", &Executor::run_profiled)
      .def("native_islands", &Executor::native_islands)
      .def("prologue_views", &Executor::prologue_views)
      .def("take_shared_page_events", &Executor::take_shared_page_events)
      .def("native_island_sizes", &Executor::native_island_sizes)
      .def("native_island_operators", &Executor::native_island_operators)
      .def("native_graph_actions",&Executor::native_graph_actions);
  m.class_<CaptureLease>("CaptureLease")
      .def(torch::init<>())
      .def("release", &CaptureLease::release);
}
