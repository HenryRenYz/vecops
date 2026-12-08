# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Command line interface for the communication benchmark."""

import argparse
import json
from pathlib import Path
import sys

from .cases import CASE_SCHEMA
from .matrix import configure_selection, selected_from_args


def _list(args):
    cases = selected_from_args(args)
    if args.json:
        print(json.dumps({"schema": CASE_SCHEMA, "cases": [case.to_dict() for case in cases]}, indent=2))
        return
    for case in cases:
        status = f"\tnot_applicable: {case.not_applicable}" if case.not_applicable else ""
        print(f"{case.id}\t{case.operation}\t{case.topology or str(case.world_size) + 'r'}"
              f"\t{case.mode}\t{case.dtype}\t{case.input_contiguity}/{case.output_contiguity}{status}")


def _nonnegative(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return number


def _bound(args):
    from .oracle import solve
    from .topology import load_topology

    topology = load_topology(args.machine, calibration=args.calibration)
    results = []
    for case in selected_from_args(args):
        reason = case.not_applicable
        if reason:
            results.append(dict(schema="commbench-bound/1", case=case.to_dict(),
                                status="not_applicable", reason=reason))
            continue
        if any(rank.socket is None or rank.die is None for rank in case.ranks):
            raise ValueError("bound needs verified physical socket/die coordinates from --placements or --manifest")
        results.append(solve(case, topology, rail_policy=args.rails, search_budget=args.search_budget,
                             producer_ns=args.producer_ns, independent_compute_ns=args.compute_ns,
                             consumer_ns=args.consumer_ns, ports_per_die=args.ports_per_die,
                             time_budget=args.time_budget, progress_owner=args.progress_owner))
    output = json.dumps(results, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        sys.stdout.write(output)
    else:
        args.output.write_text(output, encoding="utf-8")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    listing = commands.add_parser("list", help="list cases without loading a backend")
    configure_selection(listing)
    listing.add_argument("--json", action="store_true", help="emit a reusable case manifest")
    listing.set_defaults(handler=_list)

    run = commands.add_parser("run", help="run a case on the current rank allocation")
    compare = commands.add_parser("compare", help="compare existing benchmark receipts")
    if argv and argv[0] in {"run", "compare"}:
        from .runner import configure_compare, configure_run, compare_from_args, run_from_args

        configure_run(run)
        configure_compare(compare)
        run.set_defaults(handler=run_from_args)
        compare.set_defaults(handler=compare_from_args)

    bound = commands.add_parser("bound", help="solve from the case and physical topology only")
    configure_selection(bound)
    bound.add_argument("--machine", required=True, type=Path, help="machine configuration TOML")
    bound.add_argument("--calibration", type=Path, help="optional independent schedule calibration")
    bound.add_argument("--rails", choices=("all", "rank-die"), default="all")
    bound.add_argument("--ports-per-die", type=_nonnegative, metavar="PORTS",
                       help="restrict each die to its first PORTS hardware ports")
    bound.add_argument("--search-budget", type=_nonnegative, default=256, metavar="STATES")
    bound.add_argument("--time-budget", type=float, default=8.0, metavar="SECONDS",
                       help="per-case wall budget for modeled search, 0 for physical bounds only")
    bound.add_argument("--progress-owner", choices=("caller", "dedicated"), default="caller",
                       help="which model resource submits and progresses offload")
    bound.add_argument("--producer-ns", type=_nonnegative, default=0)
    bound.add_argument("--compute-ns", type=_nonnegative, default=0)
    bound.add_argument("--consumer-ns", type=_nonnegative, default=0)
    bound.add_argument("--output", type=Path)
    bound.set_defaults(handler=_bound)

    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
