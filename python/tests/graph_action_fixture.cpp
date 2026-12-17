// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "vecops/runtime/KernelPlanAbi.h"

#include <ATen/ops/empty.h>
#include <torch/library.h>
#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstring>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace {
constexpr unsigned width=3;
enum Phase {produce,submit,independent,awaiting,consume};
constexpr size_t rows=16;
struct Row {
  std::atomic<unsigned> produced{0},independent_lanes{0};
  bool token_live=false;
};
struct Session {
  std::thread::id caller;
  Row row[rows];
  std::atomic<unsigned> fast_lanes{0},waves{0},commits{0},teams{0},action_steps{0},abort_leaves{0};
  bool fail_grid=false,split=false,fail_boxed=false,fail_poll=false;
  unsigned cancelled_submit_order=0;
} session;

int failed(VecopsError* error,const char* message) {
  if (error && error->message) {
    const auto bytes=std::min(error->message_capacity-1,std::strlen(message));
    std::memcpy(error->message,message,bytes);
    error->message[bytes]=0;
  }
  return VECOPS_STATUS_EXECUTION_ERROR;
}

uint32_t participants(void*) {return width;}
uint32_t unnested(void*) {return 0;}
int32_t rendezvous(void* context,VecopsError*) {
  static_cast<std::barrier<>*>(context)->arrive_and_wait();
  return VECOPS_STATUS_OK;
}
int32_t run_team(void*,uint32_t workers,void* context,VecopsTeamBodyFn body,VecopsError* error) {
  ++session.teams;
  if (workers!=width) return failed(error,"fixture needs three workers");
  // Deliberately put the actual caller at lane 1.
  std::barrier grid(static_cast<ptrdiff_t>(workers));
  std::mutex mutex;
  std::exception_ptr exception;
  const auto run=[&](uint32_t lane) {
    const VecopsTeamContextV1 team{sizeof(VecopsTeamContextV1),lane,workers,&grid,rendezvous};
    try {body(context,&team);}
    catch (...) {
      std::lock_guard lock(mutex);
      if (!exception) exception=std::current_exception();
    }
  };
  std::jthread left([&] {run(0);}), right([&] {run(2);});
  run(1);
  left.join();right.join();
  if (exception) {
    try {std::rethrow_exception(exception);}
    catch (const std::exception& e) {return failed(error,e.what());}
  }
  return VECOPS_STATUS_OK;
}
const VecopsTeamExecutorV1 team{sizeof(VecopsTeamExecutorV1),1,run_team};
const VecopsThreadPoolV1 pool{sizeof(VecopsThreadPoolV1),1,1,8119,nullptr,participants,unnested,
    nullptr,nullptr,nullptr,VECOPS_THREAD_POOL_RESIDENT_CALLER,&team};
const VecopsThreadPoolV1 untrusted{sizeof(VecopsThreadPoolV1),1,1,8120,nullptr,participants,unnested,
    nullptr,nullptr,nullptr,0,&team};
struct Stage {
  Phase phase;
  size_t row;
  unsigned optional_grid;
  VecopsPreparedKernelV1 abi{};
  VecopsExecutionContext execution{};
  int32_t *first=nullptr,*second=nullptr;
  unsigned offered=0;
  std::chrono::steady_clock::time_point deadline;

  Stage(Phase role,const VecopsThreadPoolV1* binding,size_t row_number=0,unsigned offer=0)
      :phase(role),row(row_number),optional_grid(offer) {
    abi.struct_size=sizeof(abi);
    abi.abi_major=1;
    abi.context=this;
    abi.execution_context=&execution;
    abi.thread_pool=binding;
    abi.workers=width;
    abi.retain=[](void*){};
    abi.destroy=[](void*){};
    abi.bind_prevalidated=[](void* p,const VecopsCall* call,VecopsError*)->int32_t {
      auto& s=*static_cast<Stage*>(p);
      s.first=static_cast<int32_t*>(call->values[0].value.tensor.data);
      if (call->num_values>1)
        s.second=static_cast<int32_t*>(call->values[1].value.tensor.data);
      return VECOPS_STATUS_OK;
    };
    abi.enter=[](void* p,VecopsError*)->int32_t {
      auto& s=*static_cast<Stage*>(p);
      s.offered=0;
      s.deadline=std::chrono::steady_clock::now()+std::chrono::seconds(2);
      return VECOPS_STATUS_OK;
    };
    abi.leave=[](void* p,uint32_t successful) {
      if (!successful) ++session.abort_leaves;
      const auto& stage=*static_cast<Stage*>(p);
      if (stage.phase==submit) {
        if (!successful)
          session.cancelled_submit_order=(session.cancelled_submit_order<<8)|(stage.row+1);
        session.row[stage.row].token_live=false;
        session.row[stage.row].produced=0;
      }
    };
    abi.replay=[](void*,VecopsError* error)->int32_t {
      return failed(error,"fixture ran a boxed or standalone native plan");
    };
    abi.run_lane=run_lane;
    if (phase==produce) abi.ends_with_team_join=1;
    if (phase==independent) abi.run_lane_after_team_join=after_join;
    if (phase==submit || phase==awaiting) abi.graph_action=phase==submit && !optional_grid ? &start : &wait;
  }

  static int32_t after_join(void* pointer,const VecopsTeamContextV1*,VecopsError*) {
    ++session.fast_lanes;
    ++session.row[static_cast<Stage*>(pointer)->row].independent_lanes;
    return VECOPS_STATUS_OK;
  }
  static int32_t run_lane(void* pointer,const VecopsTeamContextV1* context,VecopsError* error) {
    auto& s=*static_cast<Stage*>(pointer);
    const auto lane=context->worker_id;
    if (s.phase==produce) {
      if (lane==2) std::this_thread::sleep_for(std::chrono::milliseconds(2));
      s.first[lane]=7;
      s.first[lane+width]=8;
      ++session.row[s.row].produced;
      return context->barrier(context->context,error);
    }
    if (s.phase==independent) return failed(error,"independent grid lost the preceding terminal join");
    if (s.phase==submit && s.optional_grid) {
      s.first[lane]=s.second[lane];
      return VECOPS_STATUS_OK;
    }
    if (s.phase==awaiting) {
      if (session.fail_grid && lane==2) return failed(error,"fixture lane failed");
      const auto offset=(s.offered-1)*width+lane;
      s.first[offset]=s.second[offset];
      return VECOPS_STATUS_OK;
    }
    s.first[lane]=s.second[lane];
    s.first[lane+width]=s.second[lane+width];
    return VECOPS_STATUS_OK;
  }
  static int32_t step(void* pointer,uint32_t* result,VecopsError* error) {
    auto& s=*static_cast<Stage*>(pointer);
    ++session.action_steps;
    if (std::this_thread::get_id()!=session.caller)
      return failed(error,"control action ran outside the replay caller");
    auto& row=session.row[s.row];
    if (s.phase==submit) {
      if (row.produced.load()!=width)
        return failed(error,"submit observed an incomplete predecessor grid");
      row.token_live=true;
      if (s.optional_grid) {
        *result=s.optional_grid==2 && !s.offered++ ?
            VECOPS_GRAPH_ACTION_GRID : VECOPS_GRAPH_ACTION_COMPLETE;
        return VECOPS_STATUS_OK;
      }
      if (!session.split && row.independent_lanes.load()<width-1) {
        if (std::chrono::steady_clock::now()>s.deadline)
          return failed(error,"independent grid could not overlap pending submit");
        *result=VECOPS_GRAPH_ACTION_PENDING;
      } else *result=VECOPS_GRAPH_ACTION_COMPLETE;
      return VECOPS_STATUS_OK;
    }
    if (!row.token_live) return failed(error,"submit lease was retired before await");
    if (session.fail_poll) {
      if (!s.offered++) {
        constexpr char message[]="pending iteration diagnostic";
        failed(error,message);
        error->code=VECOPS_STATUS_EXECUTION_ERROR;
        error->message_required=sizeof(message);
        *result=VECOPS_GRAPH_ACTION_PENDING;
        return VECOPS_STATUS_OK;
      }
      if (error->code || error->message_required)
        return failed(error,"poll retained stale error fields");
      return VECOPS_STATUS_EXECUTION_ERROR;
    }
    if (s.offered) ++session.commits;
    if (s.offered==2) *result=VECOPS_GRAPH_ACTION_COMPLETE;
    else {
      ++s.offered;
      ++session.waves;
      *result=VECOPS_GRAPH_ACTION_GRID;
    }
    return VECOPS_STATUS_OK;
  }
  inline static const VecopsPreparedGraphActionV1 start{sizeof(VecopsPreparedGraphActionV1),1,step,0};
  inline static const VecopsPreparedGraphActionV1 wait{sizeof(VecopsPreparedGraphActionV1),1,step,
      VECOPS_GRAPH_ACTION_CAN_RUN_GRID};
};
auto stages=[] {
  std::vector<Stage> result;
  result.reserve(2*rows*5);
  for(size_t slot=0;slot<2*rows;++slot)
    for(const auto phase:{produce,submit,independent,awaiting,consume})
      result.emplace_back(phase,&pool,slot%rows);
  return result;
}();
Stage rejected{submit,&untrusted};
Stage optional_submit[]{{submit,&pool,0,1},{submit,&pool,0,2}};

at::Tensor submit_ticket(at::Tensor,at::Tensor) {return at::empty({1},at::kByte);}
void await_ticket(at::Tensor,at::Tensor destination,at::Tensor source) {destination.copy_(source);}
void boxed_gap(at::Tensor) {
  TORCH_CHECK(!session.fail_boxed,"fixture boxed effect failed");
}
void grid(at::Tensor destination,at::Tensor source,int64_t phase) {
  if (phase==produce) {
    destination.slice(0,0,width).fill_(7);
    destination.slice(0,width).fill_(8);
  } else if (phase==consume) destination.copy_(source);
}
} // namespace

extern "C" const VecopsPreparedKernelV1* action_fixture_plan(int role,bool invalid_pool) {
  return invalid_pool ? &rejected.abi : &stages[role].abi;
}
extern "C" const VecopsPreparedKernelV1* action_fixture_optional_submit(bool offer) {
  return &optional_submit[offer].abi;
}
extern "C" void action_fixture_reset(bool fail,bool split,bool fail_boxed) {
  session.caller=std::this_thread::get_id();
  for (auto& row:session.row) {
    row.produced=0;row.independent_lanes=0;row.token_live=false;
  }
  session.fast_lanes=0;
  session.waves=0;session.commits=0;session.teams=0;session.action_steps=0;session.abort_leaves=0;
  session.fail_grid=fail;
  session.split=split;
  session.fail_boxed=fail_boxed;
  session.fail_poll=false;
  session.cancelled_submit_order=0;
}
extern "C" void action_fixture_fail_poll() {
  session.fail_poll=true;
}
extern "C" unsigned action_fixture_stat(unsigned field) {
  switch(field) {
  case 0:return session.teams;
  case 1:return session.fast_lanes;
  case 2:return session.waves;
  case 3:return session.commits;
  case 4:return session.abort_leaves;
  case 5:return session.row[0].token_live;
  case 7:return session.cancelled_submit_order;
  default:return session.action_steps;
  }
}
TORCH_LIBRARY(vecops_test_action, library) {
  library.def("submit(Tensor(a!) destination, Tensor source) -> Tensor");
  library.def("wait(Tensor ticket, Tensor(a!) destination, Tensor source) -> ()");
  library.def("grid(Tensor(a!) destination, Tensor source, int phase) -> ()");
  library.def("gap(Tensor independent) -> ()");
}
TORCH_LIBRARY_IMPL(vecops_test_action,CPU,library) {
  library.impl("submit",submit_ticket);
  library.impl("wait",await_ticket);
  library.impl("grid",grid);
  library.impl("gap",boxed_gap);
}
