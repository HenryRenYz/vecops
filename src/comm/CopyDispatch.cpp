// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "vecops/comm/Copy.h"
#include "vecops/ops/details/ByteTransferIsa.h"
#include "collective/CopyBatch.h"

namespace vecops::comm::detail {
class CpuAffineCopy {
public:
  collective::CopyShape shape;
  bool pack;
  CpuAffineCopy(const Layout& layout,const Options& options,bool packing) :shape(layout,options),pack(packing) {
    if(!pack && !shape.disjoint_rows())
      throw std::invalid_argument("overlapping point-to-point output view");
  }
};

std::shared_ptr<const CpuAffineCopy> prepare_cpu_affine_copy(const Layout& layout,const Options& options,bool pack) {
  return std::make_shared<const CpuAffineCopy>(layout,options,pack);
}

size_t cpu_affine_copy_bytes(const CpuAffineCopy& copy) noexcept { return copy.shape.bytes; }

void run_cpu_affine_copy(const CpuAffineCopy& copy,void* destination,const void* source,
                         const VecopsThreadPoolV1* executor,uint32_t max_lanes,const char* trace_site) {
  if(!copy.shape.bytes)return;
  const auto tasks=copy.shape.cpu_tasks;
  const collective::Job job{&copy.shape,static_cast<const char*>(source),
                            static_cast<char*>(destination),copy.pack,tasks};
  collective::Batch batch{std::span(&job,1),tasks,&copy_backend(),1,{},trace_site};
  const auto lanes=static_cast<uint32_t>(std::min<size_t>(max_lanes,tasks));
  if(!executor || lanes<2 || (executor->in_parallel_region && executor->in_parallel_region(executor->context))) {
    collective::Batch::work(&batch,0,1);
    return;
  }
  char message[256]{};
  VecopsError error{sizeof(VecopsError),0,message,sizeof(message),0};
  if(executor->parallel_for(executor->context,lanes,&batch,collective::Batch::work,&error))
    throw std::runtime_error(std::string("communication layout copy failed: ")+message);
}

namespace portable { const CopyBackend& backend() noexcept; }
#if defined(VECOPS_COMM_COPY_AVX512)
namespace avx512 { const CopyBackend& backend() noexcept; }
#endif
#if defined(VECOPS_COMM_COPY_AVX2)
namespace avx2 { const CopyBackend& backend() noexcept; }
#endif
#if defined(VECOPS_COMM_COPY_SVE)
namespace sve { const CopyBackend& backend() noexcept; }
#endif

const CopyBackend& copy_backend() noexcept {
  static const auto& selected = ops::byte_transfer_details::select_isa<CopyBackend>(
      portable::backend,
#if defined(VECOPS_COMM_COPY_AVX2)
      avx2::backend,
#else
      nullptr,
#endif
#if defined(VECOPS_COMM_COPY_AVX512)
      avx512::backend,
#else
      nullptr,
#endif
#if defined(VECOPS_COMM_COPY_SVE)
      sve::backend
#else
      nullptr
#endif
  );
  return selected;
}
}
