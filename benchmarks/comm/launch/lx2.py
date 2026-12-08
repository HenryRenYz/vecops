# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Submit a commbench run to the Donau LX2 partition and bind exact NUMA IDs."""

import argparse
from base64 import urlsafe_b64decode, urlsafe_b64encode
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import sysconfig
from tempfile import NamedTemporaryFile
from time import monotonic, sleep
import tomllib

ROOT = Path(__file__).resolve().parents[3]
BENCHMARK = ROOT / "benchmarks/comm"
DRUN = "/opt/batch/agent/tools/drun"
QUEUE = "q_buaa_yhl"
CPU_SYSFS = Path("/sys/devices/system/cpu")
NODE_SYSFS = Path("/sys/devices/system/node")
BOOT_ID = Path("/proc/sys/kernel/random/boot_id")
ADMISSION_TIMEOUT = 120
sys.path.insert(0, str(BENCHMARK))


def host_name(name):
    short = name.strip().split(".", 1)[0]
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", short):
        raise ValueError(f"invalid compute hostname {name!r}")
    return short


def load_json(path):
    return json.loads(path.read_text())


def dump(path, value, *, exclusive=False):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(json.dumps(value, indent=2) + "\n")
            stream.close()
            if exclusive:
                os.link(temporary, path)
            else:
                temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def cpu_ids(raw):
    cpus = set()
    for term in raw.strip().split(","):
        if term:
            start, sep, end = term.partition("-")
            cpus.update(range(int(start), int(end if sep else start) + 1))
    return cpus


def read_int(path):
    return int(path.read_text())


def probe(output, machine):
    host = host_name(socket.gethostname())
    model = tomllib.loads(machine.read_text())
    profile = model["require"]
    groups = model["groups"]
    sockets, dies = groups["socket"]["count"], groups["die"]["count"]
    numas_per_die = model["agents"]["cpu"]["count"]
    domains = sockets * dies * numas_per_die
    if profile["cpu_model"] != "LX2" or profile["hbm_mode"] != "flat" or domains != profile["cpu_groups"]:
        raise ValueError("LX2 launcher requires an LX2 Flat machine description")
    isolated = cpu_ids((CPU_SYSFS / "isolated").read_text()) & cpu_ids((CPU_SYSFS / "online").read_text())
    numas = {}
    for numa in range(domains):
        cpus = sorted(cpu_ids((NODE_SYSFS / f"node{numa}/cpulist").read_text()))
        if len(cpus) != profile["cores_per_group"]:
            raise ValueError(f"{host}: unexpected CPU count in NUMA {numa}")
        hbm = NODE_SYSFS / f"node{numa + domains}"
        info = (hbm / "meminfo").read_text()
        total = re.search(r"MemTotal:\s+([1-9]\d*)", info)
        free = re.search(r"MemFree:\s+(\d+)", info)
        if cpu_ids((hbm / "cpulist").read_text()) or not total or not free:
            raise ValueError(f"{host}: missing Flat HBM backing for NUMA {numa}")
        packages = {read_int(CPU_SYSFS / f"cpu{cpu}/topology/physical_package_id") for cpu in cpus}
        expected_socket, die = divmod(numa // numas_per_die, dies)
        if packages != {expected_socket}:
            raise ValueError(f"{host}: physical package does not match the LX2 Flat NUMA map")
        numas[str(numa)] = dict(socket=expected_socket, die=die, cpus=sorted(set(cpus) & isolated),
                                hbm_numa=numa + domains, hbm_total_kib=int(total[1]), hbm_free_kib=int(free[1]))
    boot = BOOT_ID.read_text().strip()
    if not boot:
        raise ValueError(f"{host}: missing boot identity")
    dump(output / f"host-{host}.json", dict(host=host, boot=boot, numas=numas))


def allocation_hosts(text, requested, width, cores):
    totals = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        host, cpus, ranks = line.split()[:3]
        host = host_name(host)
        if host in totals:
            raise ValueError(f"duplicate host in Donau allocation: {host}")
        totals[host] = int(cpus), int(ranks)
    if set(totals) != set(requested):
        raise ValueError(f"Donau allocated {list(totals)}, expected {requested}")
    if any(cpus < width * cores or ranks < width for cpus, ranks in totals.values()):
        raise ValueError(f"allocation {totals} does not cover {width} ranks of {cores} CPUs")
    return tuple(totals)


def run_step(args, hosts, ranks_per_node, *command, mpi=False):
    return subprocess.run([args["drun"], "-mpi", "pmix" if mpi else "none", "-nn", str(len(hosts)),
                           "-rpn", str(ranks_per_node), "-N", str(len(hosts) * ranks_per_node),
                           sys.executable, "-S", __file__, *map(str, command)], check=True)


def capacity_directory(state):
    identity = sha256(os.fsencode(state)).hexdigest()[:32]
    return Path("/dev/shm") / f"vecops-commbench-{os.geteuid()}-{identity}"


def run(args):
    from commbench.placement import parse_topology

    topology = parse_topology(args["topology"])
    directory = Path(args["output"])
    directory.mkdir(parents=True)
    temp = directory / "tmp"
    temp.mkdir()
    os.environ.update(TMPDIR=str(temp), OMPI_MCA_orte_tmpdir_base=str(temp))
    alloc = Path(os.environ["CCS_ALLOC_FILE"]).read_text()
    (directory / "allocation.txt").write_text(alloc)
    hosts = allocation_hosts(alloc, args["nodes"], len(topology.numas), args["compute_cores"] + args["comm_workers"])
    dump(directory / "request.json", args)
    run_step(args, hosts, 1, "_probe", directory, args["machine"])
    receipts = [load_json(directory / f"host-{host}.json") for host in hosts]
    if tuple(receipt["host"] for receipt in receipts) != hosts:
        raise ValueError("host probes do not match the Donau allocation")
    if len({r["boot"] for r in receipts}) != topology.nodes or not all(r["boot"] for r in receipts):
        raise ValueError("allocation does not have distinct physical boot identities")
    nodes = [dict(host=r["host"], numas={k: {a: v[a] for a in ("socket", "die")}
                                           for k, v in r["numas"].items()}) for r in receipts]
    dump(directory / "locality.json", dict(schema="commbench.locality/1", hosts={
        node["host"]: dict(boot_id=r["boot"], numa=node["numas"])
        for node, r in zip(nodes, receipts, strict=True)
    }))
    inventory = load_json(Path(args["node_inventory"])) if args["node_inventory"] else {}
    node_roles = {host: inventory.get(host) for host in hosts}
    dump(directory / "network-placement.json", node_roles)
    for role, sdk in args["sdk"].items():
        state = directory / role
        state.mkdir()
        (state / "tmp").mkdir()
        (state / "rank-admission").mkdir()
        print(f"{role}: launching {topology} on {','.join(hosts)}", flush=True)
        run_step(args, hosts, len(topology.numas), "_rank", directory, state, sdk, mpi=True)
        if args["adapter"] == "vecops":
            run_step(args, hosts, 1, "_clean", state)


def rank_id():
    for key in ("PMIX_RANK", "OMPI_COMM_WORLD_RANK", "PMI_RANK"):
        if key in os.environ:
            return int(os.environ[key])
    raise ValueError("MPI launcher did not provide a world rank")


def rank_cpu_receipt(directory, args, topology, rank):
    width = len(topology.numas)
    slot = rank % width
    host = host_name(socket.gethostname())
    if host not in args["nodes"]:
        raise ValueError(f"rank {rank}: actual host {host} is outside the allocation")
    probe = load_json(directory / f"host-{host}.json")
    boot = BOOT_ID.read_text().strip()
    if probe["host"] != host or not boot or boot != probe["boot"]:
        raise ValueError(f"rank {rank}: boot identity does not match the verified probe of {host}")
    local_ranks = {key: int(os.environ[key]) for key in (
        "PMIX_LOCAL_RANK", "OMPI_COMM_WORLD_LOCAL_RANK", "MPI_LOCALRANKID", "LOCAL_RANK",
    ) if key in os.environ}
    if any(local_rank != slot for local_rank in local_ranks.values()):
        raise ValueError(f"rank {rank}: local rank {local_ranks} differs from expected slot {slot}")
    numa = topology.numas[slot]
    cpus = probe["numas"][str(numa)]["cpus"]
    needed = args["compute_cores"] + args["comm_workers"]
    if len(cpus) < needed:
        raise ValueError(f"{host} NUMA {numa}: need {needed} isolated CPUs, have {cpus}")
    cpus = cpus[:needed]
    comm = cpus[0] if args["comm_workers"] else None
    compute = cpus[1:] if comm is not None else cpus
    os.sched_setaffinity(0, cpus)
    if os.sched_getaffinity(0) != set(cpus):
        raise ValueError(f"rank {rank} was not granted its complete CPU team")
    os.sched_setaffinity(0, compute)
    if os.sched_getaffinity(0) != set(compute):
        raise ValueError(f"rank {rank} was not granted its NUMA compute CPUs")
    return dict(status="ok", rank=rank, host=host, boot=boot, numa=numa,
                local_ranks=local_ranks, cpus=cpus, compute=compute, comm=comm)


def collect_rank_receipts(directory, world_size, deadline):
    receipts = [None] * world_size
    pending = set(range(world_size))
    while pending:
        for rank in sorted(pending):
            try:
                receipt = load_json(directory / f"rank-{rank}.json")
            except FileNotFoundError:
                continue
            if receipt["status"] != "ok":
                raise ValueError(f"rank {rank} failed admission: {receipt['reason']}")
            receipts[rank] = receipt
            pending.remove(rank)
        if pending:
            if monotonic() >= deadline:
                raise TimeoutError(f"timed out waiting for PMIx rank receipts: {sorted(pending)}")
            sleep(0.1)
    return receipts


def rank_roster(receipts, topology, probes):
    if len(receipts) != topology.world_size:
        raise ValueError(f"expected {topology.world_size} PMIx rank receipts, got {len(receipts)}")
    width = len(topology.numas)
    hosts = []
    for group in range(topology.nodes):
        first = group * width
        host = receipts[first]["host"]
        if host in hosts or host not in probes:
            raise ValueError(f"PMIx rank group {group} maps to duplicate or unallocated host {host}")
        hosts.append(host)
        for slot, numa in enumerate(topology.numas):
            rank = first + slot
            receipt = receipts[rank]
            if receipt["host"] != host:
                raise ValueError(f"PMIx rank group {group} spans hosts {host} and {receipt['host']}")
            if (receipt["rank"] != rank or receipt["numa"] != numa or receipt["boot"] != probes[host]["boot"]
                    or any(local != slot for local in receipt["local_ranks"].values())):
                raise ValueError(f"rank {rank}: receipt does not match the host, boot or NUMA slot")
    if set(hosts) != probes.keys():
        raise ValueError(f"PMIx roster {hosts} does not cover the allocated hosts {list(probes)}")
    return dict(schema="commbench.rank-roster/1", hosts=hosts, ranks=receipts)


def publish_rank_roster(directory, state, args, topology, deadline):
    """Publish the rank-ordered placement once, then match later SDK launches to it."""
    receipts = collect_rank_receipts(state / "rank-admission", topology.world_size, deadline)
    probes = {host: load_json(directory / f"host-{host}.json") for host in args["nodes"]}
    roster = rank_roster(receipts, topology, probes)
    path = directory / "rank-roster.json"
    if path.exists():
        preceding = load_json(path)
        keys = ("rank", "host", "boot", "numa", "cpus", "compute", "comm")
        if any(previous[key] != current[key]
               for previous, current in zip(preceding["ranks"], receipts, strict=True) for key in keys):
            raise ValueError(f"SDK role {state.name} PMIx placement differs from the first role "
                             f"(hosts {roster['hosts']} vs {preceding['hosts']})")
    else:
        nodes = [dict(host=host, numas={numa: {key: data[key] for key in ("socket", "die")}
                                        for numa, data in probes[host]["numas"].items()})
                 for host in roster["hosts"]]
        dump(directory / "placements.json", dict(schema="commbench.placements/1", nodes=nodes))
        dump(directory / "rank-hosts.json", [receipt["boot"] for receipt in receipts])
        dump(path, roster)
    return roster


def admit_rank(directory, state, args, topology, rank, timeout=ADMISSION_TIMEOUT):
    """Validate the PMIx launch before any measured worker imports its backend."""
    deadline = monotonic() + timeout
    try:
        receipt = rank_cpu_receipt(directory, args, topology, rank)
    except Exception as error:
        receipt = dict(status="failed", rank=rank, reason=str(error))
    dump(state / "rank-admission" / f"rank-{rank}.json", receipt, exclusive=True)
    result_path = state / "launch.json"
    if rank == 0:
        try:
            result = dict(status="ok", roster=publish_rank_roster(directory, state, args, topology, deadline))
        except Exception as error:
            result = dict(status="failed", reason=str(error))
        # Release workers only after the shared placement files are visible.
        dump(result_path, result)
    while True:
        try:
            result = load_json(result_path)
            break
        except FileNotFoundError:
            if monotonic() >= deadline:
                raise TimeoutError(f"rank {rank}: timed out waiting for the verified PMIx roster") from None
            sleep(0.1)
    if result["status"] != "ok":
        raise ValueError(result["reason"])
    if result["roster"]["ranks"][rank] != receipt:
        raise ValueError(f"rank {rank}: local receipt differs from the verified PMIx roster")
    return receipt


def rank_run(directory, state, sdk):
    from commbench.matrix import suite_openmp
    from commbench.openmp import configure_openmp
    from commbench.placement import parse_topology

    args = load_json(directory / "request.json")
    topology = parse_topology(args["topology"])
    rank = rank_id()
    if not 0 <= rank < topology.world_size:
        raise ValueError(f"unexpected MPI rank {rank}")
    slot = rank % len(topology.numas)
    receipt = admit_rank(directory, state, args, topology, rank)
    cpus, compute, comm = receipt["cpus"], receipt["compute"], receipt["comm"]
    affinity, wait_policy = suite_openmp(args["suite"], args["profile"])
    configure_openmp(affinity, compute, wait_policy=wait_policy)
    for name, number in (("RANK", rank), ("WORLD_SIZE", topology.world_size),
                         ("LOCAL_RANK", slot), ("LOCAL_WORLD_SIZE", len(topology.numas))):
        os.environ[name] = str(number)
    for fd, label in ((1, "stdout"), (2, "stderr")):
        with (state / f"rank-{rank}-{label}.log").open("xb", buffering=0) as stream:
            os.dup2(stream.fileno(), fd)
    os.environ.update(VECOPS_MEMORY_HARDWARE=args["machine"], VECOPS_COMM_JOB_ID=str(state),
                      VECOPS_COMM_RANK_HOSTS=str(directory / "rank-hosts.json"),
                      VECOPS_NUM_THREADS=str(len(compute)), TMPDIR=str(state / "tmp"),
                      VECOPS_BUILD_CPU_LIST=",".join(map(str, compute)),
                      VECOPS_THREAD_POOL_CPU_LIST=",".join(map(str, compute)),
                      OMP_NUM_THREADS=str(len(compute)), MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    for key, argument in (("VECOPS_COMM_CONFIG", "communication_policy"),
                          ("VECOPS_MEMORY_CALIBRATION", "calibration")):
        if args[argument]:
            os.environ[key] = args[argument]
    if comm is not None:
        os.environ["VECOPS_COMM_CPU"] = str(comm)
    else:
        os.environ.pop("VECOPS_COMM_CPU", None)
    if sdk:
        sys.path.insert(0, sdk)
    for key in ("purelib", "platlib"):
        location = sysconfig.get_path(key)
        if location not in sys.path:
            sys.path.append(location)
    if args["adapter"] == "vecops":
        capacity = capacity_directory(state)
        capacity.mkdir(mode=0o700, exist_ok=True)
        os.environ["VECOPS_MEMORY_CAPACITY_DIRECTORY"] = str(capacity)
        import vecops
        from vecops import memory

        origin = Path(vecops.__file__).resolve()
        if sdk and not origin.is_relative_to(Path(sdk).resolve()):
            raise ValueError(f"loaded {origin} instead of VecOps SDK {sdk}")
        print(f"VecOps from {origin}", flush=True)
    os.sched_setaffinity(0, cpus)
    if os.sched_getaffinity(0) != set(cpus):
        raise ValueError(f"rank {rank} was not granted its complete CPU team")
    from commbench.__main__ import main

    command = ["run", "--launcher", "mpi", "--adapter", args["adapter"], "--output", str(state / "measurements"),
               "--suite", args["suite"], "--profile", args["profile"], "--topology", str(topology),
               "--machine", args["machine"], "--placements", str(directory / "placements.json"),
               "--locality-map", str(directory / "locality.json"), "--verify-placement",
               "--compute-cores", str(args["compute_cores"]), "--comm-workers", str(args["comm_workers"])]
    if comm is not None:
        command.extend(("--comm-cpu", str(comm)))
    if args["payload_memory"]:
        command.extend(("--payload-memory", args["payload_memory"]))
    return main(command + args["benchmark"])


def submit(argv):
    from commbench.matrix import suite_openmp
    from commbench.placement import parse_topology

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topology", required=True)
    parser.add_argument("--nodes", required=True, help="comma-separated Donau node names")
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--machine", type=Path, required=True)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--communication-policy", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--node-inventory", type=Path, help="optional JSON mapping host to blade/frame information")
    parser.add_argument("--sdk", action="append", default=[], metavar="ROLE=PATH")
    parser.add_argument("--conda-env", default="af3", help="site toolchain environment")
    parser.add_argument("--adapter", default="vecops", choices=("vecops", "mpi"))
    parser.add_argument("--payload-memory", choices=("ddr",))
    parser.add_argument("--compute-cores", type=int, default=36)
    parser.add_argument("--comm-workers", type=int, choices=(0, 1), default=1)
    parser.add_argument("--walltime", type=int, default=3600)
    parser.add_argument("--mem-per-rank", default="24GB")
    parser.add_argument("--drun", default=DRUN)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("benchmark", nargs=argparse.REMAINDER, help="runner arguments after --")
    args = vars(parser.parse_args(argv))
    topology = parse_topology(args["topology"])
    nodes = [host_name(value) for value in args["nodes"].split(",")]
    if len(nodes) != topology.nodes or len(set(nodes)) != len(nodes):
        parser.error("specify one distinct Donau node per topology node")
    if args["compute_cores"] < 1 or args["walltime"] < 1:
        parser.error("compute-cores and walltime must be positive")
    if args["adapter"] == "mpi" and (args["comm_workers"] or args["payload_memory"] or args["sdk"]):
        parser.error("direct MPI uses the calling thread and no VecOps SDK or payload pool")
    roles = {}
    for entry in args["sdk"]:
        role, sep, path = entry.partition("=")
        if not sep or not path or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", role) or role in roles:
            parser.error("specify distinct SDKs as ROLE=PATH")
        roles[role] = str(Path(path).expanduser().resolve(strict=True))
    args["sdk"] = roles or {"default": ""}
    for field in ("suite", "machine", "node_inventory", "calibration", "communication_policy"):
        if args[field]:
            args[field] = str(args[field].resolve(strict=True))
    suite_openmp(args["suite"], args["profile"])
    args.update(topology=str(topology), nodes=nodes, output=str(args["output"].resolve()))
    if args["benchmark"][:1] == ["--"]:
        args["benchmark"].pop(0)
    dry_run = args.pop("dry_run")
    conda_env = args.pop("conda_env")
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+", conda_env):
        parser.error("conda-env must be an environment name")
    payload = urlsafe_b64encode(json.dumps(args).encode()).decode()
    limit = f"cpu={args['compute_cores'] + args['comm_workers']},mem={args['mem_per_rank']}"
    command = ["dsub", "-q", QUEUE, "-x", "job", "-nl", " ".join(nodes), "-nn", str(topology.nodes),
               "-o", args["output"] + ".scheduler.log",
               "-N", str(topology.world_size), "-rpn", str(len(topology.numas)), "-R", limit,
               "-T", str(args["walltime"]), "--mpi", "hmpi", "--cwd", str(ROOT),
               "bash", "benchmarks/comm/launch/lx2-job.sh", conda_env, payload]
    if dry_run:
        print(json.dumps(dict(request=args, submit_argv=command[:-1] + ["<encoded request>"]), indent=2))
        return 0
    return subprocess.run(command, check=True).returncode


if __name__ == "__main__":
    action, *arguments = sys.argv[1:]
    if action == "submit":
        raise SystemExit(submit(arguments))
    if action == "_run":
        run(json.loads(urlsafe_b64decode(arguments[0])))
    elif action == "_probe":
        probe(*(Path(value) for value in arguments))
    elif action == "_clean":
        path = capacity_directory(Path(arguments[0]))
        if path.exists():
            shutil.rmtree(path)
    elif action == "_rank":
        directory, state, sdk = arguments
        raise SystemExit(rank_run(Path(directory), Path(state), sdk))
    else:
        raise SystemExit(f"unknown action {action}")
