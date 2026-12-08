#!/bin/bash
# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
source ~/.bashrc
conda activate "$1" || exit 1
set -euo pipefail
umask 077
export CC="$(command -v clang)" CXX="$(command -v clang++)"
export VECOPS_TORCH_BRIDGE_CC="$CC" VECOPS_TORCH_BRIDGE_CXX="$CXX"
export VECOPS_GRAPH_REPLAY_CXX="$CXX" VECOPS_COMM_MPI_CXX="$(command -v mpicxx)"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export VECOPS_PLATFORM_PROFILE=lx2 VECOPS_TARGET_ARCH=Native VECOPS_FLUSH_SUBNORMALS=0
export VECOPS_THREAD_POOL="${VECOPS_THREAD_POOL:-native}"
export OMP_DYNAMIC=FALSE
export OMPI_MCA_pml="${OMPI_MCA_pml:-ucx}" UCX_TLS="${UCX_TLS:-self,sm,rc_v}"
export UCX_MAX_RNDV_RAILS="${UCX_MAX_RNDV_RAILS:-2}"
exec python3 -S benchmarks/comm/launch/lx2.py _run "$2"
