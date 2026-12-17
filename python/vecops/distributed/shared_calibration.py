# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Build shared-page compiler profiles from checked, matched rank traces."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics


PROFILE_SCHEMA = 'vecops-shared-page/3'


def record_replay(path, graph, measurements, events):
  """Write a completed replay after matching each start to its end marker."""
  counts, pending, samples = Counter(), set(), []
  for ordinal, elapsed in events:
    if ordinal not in measurements:
      raise ValueError(f'unknown calibration site {ordinal} in {graph}')
    if elapsed is None:
      if ordinal in pending:
        raise ValueError(f'duplicate calibration start for site {ordinal} in {graph}')
      pending.add(ordinal)
      counts[ordinal] += 1
    else:
      if ordinal not in pending:
        raise ValueError(f'calibration end without start for site {ordinal} in {graph}')
      pending.remove(ordinal)
      samples.append((ordinal, elapsed))
  if pending:
    raise ValueError(f'missing calibration end for sites {sorted(pending)} in {graph}')
  frame = dict(graph=graph, sites=[
      (ordinal, case, route, rank, size, counts[ordinal])
      for ordinal, (case, route, rank, size) in sorted(measurements.items())
  ], samples=samples, complete=True)
  with open(path, 'a') as stream:
    stream.write(json.dumps(frame, allow_nan=False) + '\n')


def _decode_replay(line, path):
  frame = json.loads(line)
  if (not isinstance(frame, dict) or frame.get('complete') is not True
      or not isinstance(frame.get('graph'), str) or not isinstance(frame.get('sites'), list)
      or not frame['sites'] or not isinstance(frame.get('samples'), list)):
    raise ValueError(f'missing completed replay in {path}')
  sites = {}
  for row in frame['sites']:
    if not isinstance(row, list) or len(row) != 6:
      raise ValueError(f'invalid site contract in {path}')
    ordinal, case, route, rank, size, expected = row
    if (type(ordinal) is not int or ordinal < 0 or ordinal in sites or not isinstance(case, str)
        or route not in ('copy', 'source', 'destination') or type(rank) is not int or type(size) is not int
        or not 0 <= rank < size or type(expected) is not int or expected < 0):
      raise ValueError(f'invalid site contract in {path}')
    sites[ordinal] = (case, route, rank, size, expected, [])
  for sample in frame['samples']:
    if not isinstance(sample, list) or len(sample) != 2:
      raise ValueError(f'invalid timing in {path}')
    ordinal, elapsed = sample
    if (type(ordinal) is not int or ordinal not in sites or type(elapsed) not in (int, float)
        or not math.isfinite(elapsed) or elapsed <= 0):
      raise ValueError(f'invalid timing in {path}')
    sites[ordinal][-1].append(elapsed)
  for ordinal, (case, route, rank, size, expected, values) in sites.items():
    if len(values) != expected:
      raise ValueError(f'incomplete site {ordinal} in {path}: expected {expected}, got {len(values)}')
    yield case, route, rank, size, (frame['graph'], ordinal), values


def _read(directory, route, warmup):
  cases, sizes = defaultdict(dict), {}
  for path in sorted(Path(directory).glob('*.samples.*.jsonl')):
    per_process = defaultdict(lambda: defaultdict(list))
    for line in path.read_text().splitlines(keepends=True):
      if not line.endswith('\n'):
        raise ValueError(f'unterminated replay in {path}')
      for case, recorded, rank, size, site, values in _decode_replay(line, path):
        if recorded != route:
          continue
        if sizes.setdefault(case, size) != size:
          raise ValueError(f'inconsistent rank count for case {case}')
        per_process[case, rank][site].append(values)
    for (case, rank), sites in per_process.items():
      if rank in cases[case]:
        raise ValueError(f'multiple runs for rank {rank} in case {case}')
      cases[case][rank] = sites
  result = {}
  for case, ranks in cases.items():
    if len(ranks) != sizes[case]:
      continue
    signature = {site: tuple(map(len, replays)) for site, replays in ranks[0].items()}
    if any({site: tuple(map(len, replays)) for site, replays in sites.items()} != signature
           for sites in ranks.values()):
      continue
    values = []
    for site in sorted(signature):
      per_rank = ([elapsed for replay in sites[site] for elapsed in replay] for sites in ranks.values())
      values.extend(max(elapsed) for index, elapsed in enumerate(zip(*per_rank, strict=True)) if index >= warmup)
    if len(values) >= 3:
      result[case] = signature, values
  return result


def build_profile(copy, source=None, destination=None, *, warmup=1):
  """Compare only routes with the same completed replay counts at every site."""
  if type(warmup) is not int or warmup < 0:
    raise ValueError('warmup must be a nonnegative per-site count')
  timings = {'copy': _read(copy, 'copy', warmup)}
  for route, directory in (('source', source), ('destination', destination)):
    if directory is not None:
      timings[route] = _read(directory, route, warmup)
  cases = {}
  for case, (signature, base) in timings['copy'].items():
    matched = {route: candidates[case][1] for route, candidates in timings.items()
               if case in candidates and candidates[case][0] == signature}
    if len(matched) == 1:
      continue
    width, extra = divmod(len(base), 3)
    stops = [0, width + (extra > 0), 2 * width + extra, len(base)]
    cases[case] = {route: [statistics.mean(values[a:b]) for a, b in zip(stops, stops[1:])]
                   for route, values in matched.items()}
  return {'schema': PROFILE_SCHEMA, 'cases': cases}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--copy',type=Path,required=True)
  parser.add_argument('--source',type=Path)
  parser.add_argument('--destination',type=Path)
  parser.add_argument('--warmup',type=int,default=1,help='discard this many samples per site')
  parser.add_argument('--output',type=Path,required=True)
  args = parser.parse_args()
  if args.warmup < 0 or (args.source is None and args.destination is None):
    parser.error('provide a shared route and a nonnegative warmup count')
  profile = build_profile(args.copy,args.source,args.destination,warmup=args.warmup)
  if not profile['cases']:
    parser.error('no matched case with at least three complete rank samples per path')
  args.output.write_text(json.dumps(profile,indent=2,sort_keys=True)+'\n')


if __name__ == '__main__':
  main()
