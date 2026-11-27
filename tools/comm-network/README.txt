SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
SPDX-License-Identifier: MIT

Two-node MPI and bounded SPSC dispatch probe

This is a standalone baseline tool, not a production vecops network backend.
It requires exactly 2 MPI ranks, one rank per host, and exactly 2 allowed CPUs
per rank. Payload MPI calls use the same physical CPU in both modes. The other
CPU deliberately busy-polls, so the result does not demonstrate compute overlap,
CPU sleep behavior, or cross-process agent overhead. There is no Torch MPI
speed comparison. AllGather/AllToAll include their library-local work.

From the vecops-neo checkout on the local machine:

  ssh 920f-lx 'bash -l -s' <<'REMOTE'
  source ~/.bashrc
  mkdir -p "$HOME/vecops-neo/build/multinode-probe-20261104"
  REMOTE
  rsync -az tools/comm-network/mpi_proxy_probe.cpp 920f-lx:vecops-neo/build/multinode-probe-20261104/
  ~/.local/bin/lx-run submit --mode mpi --nodes 2 --ranks-per-node 1 \
    --cpus-per-rank 2 --cpu-list '0-1' --mem-per-rank 2G --exclusive \
    --walltime 900 --cwd '~/vecops-neo' --env UCX_MAX_RNDV_RAILS=1 \
    --env UCX_LOG_LEVEL=info --script tools/comm-network/probe-lx.sh

Read the user's 920f-lx cluster guide first. Check queue/allocations/quota before
submitting. The login CPU is not a build/performance target. The helper sources
bashrc and activates af3 on compute; the script compiles with explicit clang++
and the installed MPI wrapper's include/link flags. Per-host binaries avoid a
shared build-marker race. Do not edit/replace the source while a job uses it.
Use a new task directory for concurrent campaigns.

After successful completion (replace JOB_ID and destination):

  ~/.local/bin/lx-run status JOB_ID
  ~/.local/bin/lx-run fetch JOB_ID build/comm-network-20261104/JOB_ID
  cp tools/comm-network/{mpi_proxy_probe.cpp,probe-lx.sh} build/comm-network-20261104/JOB_ID/
  python3 tools/comm-network/analyze_probe.py build/comm-network-20261104/JOB_ID \
    --output build/comm-network-20261104/JOB_ID/summary.json

Keep the source snapshot used by that job. The analyzer requires exitcode=0,
two distinct hosts, matching source hashes, matched payload MPI CPU, exactly
210 blocks, five complete rounds per operation/size/mode, and valid payloads.
Each block uses max(8,min(4096,2GiB/bytes)) iterations after three warmup calls.
Metrics are five-block medians of per-call block averages, not per-call p99.
For two ranks, remote_payload_GBps counts N remote bytes per direction per rank;
it excludes local self contributions and does not add the two directions.
Explicit 200Gbps port line rate is 25GB/s before overhead. Rail limits alone
are not a NIC-byte-counter proof; retain actual endpoint/device/linkage logs.

Earlier jobs2022774/2022825 are exploratory/intermediate, with changed payload
CPU or too-short 1B iteration counts. Do not mix their small-message results
into the corrected campaign. The large-message data were still useful for
finding that MPI collective performance can differ from SendRecv performance.

The design and complete limitations are in:
  docs/MultinodeCommunicationDesign-2026-11-04.html

Prepared MPI progress and cross-process shared buffer probe

MPI is detected by default. CMake warns and omits vecops::mpi when MPI cannot
be found. Set VECOPS_BUILD_MPI=OFF to skip detection. C++ SDK consumers can
request find_package(Vecops CONFIG REQUIRED COMPONENTS mpi) and link vecops::mpi.
Configure with VECOPS_BUILD_BENCHMARKS=ON and build vecops-mpi-progress-probe.
Run with two MPI ranks and assign two
distinct cores to each rank. The probe uses the same MPI caller CPU and payload
buffers for direct nonblocking MPI, an in-process submission queue, and a
separate producer process. The producer maps the memfd at a different virtual
address. It sleeps on completion and retires the shared slot after each round.
The probe also checks a gather with interleaved logical ranks on a 1+3 placement,
zero-length shards, all-to-all byte offsets, and progress before wait().

On 920f-lx sync the checkout with rsync and submit the progress script:

  ~/.local/bin/lx-run submit --mode mpi --nodes 2 --ranks-per-node 1 \
    --cpus-per-rank 2 --mem-per-rank 2G --exclusive --walltime 900 \
    --cwd '~/vecops-neo' --env UCX_MAX_RNDV_RAILS=1 \
    --env UCX_LOG_LEVEL=info --script tools/comm-network/probe-progress-lx.sh

Prefer a Donau allocation restricted to known available Flat nodes when the
site allocation command is used directly. Each allocated host must expose
nonzero MemTotal on all NUMA IDs 16–31. The script checks this before building
on either host and records per-port counters before and after the run.
Buffers are first-touched on the MPI CPU's default memory policy. HBM Flat
mode does not by itself imply resident HBM buffers. Use a separate qualified
placement experiment to compare HBM and NIC-local DDR.

For a registered shared region, the Torch bridge exposes MpiReplay start,
ready and retire operations. Pass the control and payload views as graph inputs
and retain its native_operators() in replay. Keep the last use of the receive
payload before retire. Clone any escaping receive view before retiring its slot.
Metadata capture records these operations without submitting the slot.
The Python client does not link MPI; an external MPI owner must register
the matching offsets before the graph starts.

Call MpiProgress::for_node_leaders() collectively before binding the topology.
It discovers hosts by Linux boot ID and exposes logical world rank to agent
membership. Each host selects its lowest world rank for transport. One host
uses the local path only. The HostTransfers overload of MpiSharedPlan binds
remote offsets directly to mapped rank buffers or the shared gather destination.
Use --node-topology HOST_COUNT on the progress probe to verify membership and
the leader-only gather, including launches with multiple ranks per host.
One shared slot per local rank lets the agent wait for local producers and
publish readiness independently to their readers. Bind each data region
to its original mapped buffer. The wave can reuse a shared receive buffer
once all of its readers have retired the previous wave.

On UCX, setting one rendezvous rail allows distinct rank processes to select
different devices. Set UCX_NET_DEVICES to the same device and port on every
host for a single-port qualification. To qualify more than one port, select
the allowed devices and set UCX_MAX_RNDV_RAILS to the number being tested.
