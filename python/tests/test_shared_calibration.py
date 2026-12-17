# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
import json

import pytest

from vecops.distributed.shared_calibration import PROFILE_SCHEMA, build_profile, record_replay


def write_route(directory, route, counts_by_rank):
  directory.mkdir()
  for rank, counts in enumerate(counts_by_rank):
    path = directory / f'audit.samples.{rank}.jsonl'
    sites = {2: ('case', route, rank, len(counts_by_rank)), 7: ('case', route, rank, len(counts_by_rank))}
    for first, second in counts:
      events = [(site, value) for site, runs in ((2, first), (7, second))
                for _ in range(runs) for value in (None, 10.0 + rank)]
      record_replay(path, 'graph', sites, events)


@pytest.mark.parametrize('shared', (
  (((3, 0), (0, 0)), ((3, 0), (0, 0))),  # fewer executions on both ranks
  (((3, 0), (3, 0)), ((3, 0), (3, 0))),  # equal totals at the wrong site
  (((3, 1), (2, 0)), ((3, 1), (2, 0))),  # equal totals per site in different replays
  (((3, 1), (1, 1)), ((3, 1), (2, 0))),  # rank disagreement
))
def test_profile_rejects_unmatched_site_and_replay_counts(tmp_path, shared):
  copy, source = tmp_path / 'copy', tmp_path / 'source'
  write_route(copy, 'copy', (((3, 1), (1, 1)),) * 2)
  write_route(source, 'source', shared)
  assert build_profile(copy, source, warmup=0) == {'schema': PROFILE_SCHEMA, 'cases': {}}


def test_profile_uses_max_rank_and_all_matched_samples(tmp_path):
  copy, source = tmp_path / 'copy', tmp_path / 'source'
  counts = (((3, 1), (1, 2)),) * 2
  write_route(copy, 'copy', counts)
  write_route(source, 'source', counts)
  assert build_profile(copy, source, warmup=0)['cases'] == {
      'case': {'copy': [11.0] * 3, 'source': [11.0] * 3}}


@pytest.mark.parametrize('events, error', (
  ([(2, None)], 'missing calibration end'),
  ([(2, 1.)], 'end without start'),
  ([(2, None), (2, None)], 'duplicate calibration start'),
))
def test_unbalanced_native_markers_are_not_published(tmp_path, events, error):
  path = tmp_path / 'audit.samples.0.jsonl'
  with pytest.raises(ValueError, match=error):
    record_replay(path, 'graph', {2: ('case', 'copy', 0, 1)}, events)
  assert not path.exists()


@pytest.mark.parametrize('damage, error', (
  ('completion', 'missing completed replay'), ('samples', 'incomplete site'), ('tail', 'unterminated replay'),
))
def test_profile_rejects_incomplete_record(tmp_path, damage, error):
  path = tmp_path / 'audit.samples.0.jsonl'
  record_replay(path, 'graph', {2: ('case', 'copy', 0, 1)}, [(2, None), (2, 1.)])
  frame = json.loads(path.read_text())
  if damage == 'completion':
    del frame['complete']
  elif damage == 'samples':
    frame['samples'].clear()
  path.write_text(json.dumps(frame) + ('' if damage == 'tail' else '\n'))
  with pytest.raises(ValueError, match=error):
    build_profile(tmp_path, warmup=0)


def test_policy_resolves_both_profiles_without_recursive_calibration_key(tmp_path):
  from vecops.distributed import Policy
  from vecops.distributed._shared_lowering import profile_manifest
  config = tmp_path / 'network.toml'
  config.write_text('[communication]\n')
  empty = Policy.load(config)
  config.write_text('[communication]\nshared_page_profile="pages.json"\ncalibration="routes.json"\n')
  measured = Policy.load(config)
  assert measured.fingerprint == empty.fingerprint
  assert empty.profile_path('shared_page_profile') is None
  assert measured.profile_path('calibration') == tmp_path / 'routes.json'
  pages = measured.profile_path('shared_page_profile')
  assert pages == tmp_path / 'pages.json'
  pages.write_text(json.dumps(dict(schema=PROFILE_SCHEMA, cases={})))
  first, digest = profile_manifest(pages)
  pages.write_text(json.dumps(dict(schema=PROFILE_SCHEMA, cases={'case': {}})))
  assert not first and digest != profile_manifest(pages)[1]
  config.write_text('[communication]\nshared_page_profile=""\n')
  with pytest.raises(ValueError, match='shared_page_profile'):
    Policy.load(config)


@pytest.mark.parametrize(('local', 'widths', 'expected'), [
    (True, [36, 36], 36), (False, [36, 36], None), (True, [32, 36], None),
])
def test_collective_team_width_requires_uniform_local_group(monkeypatch, local, widths, expected):
  from types import SimpleNamespace
  import vecops.distributed as vd
  native = SimpleNamespace(is_local=local, tuning_context=json.dumps({'threads': widths}))
  monkeypatch.setattr(vd, 'backend', lambda group: native)
  assert vd.local_team_width() == expected


def test_profile_distinguishes_dsl_entries_in_same_image():
  from types import SimpleNamespace
  from vecops.distributed._shared_lowering import _kernel_identity
  def entry(name):
    return SimpleNamespace(kernel_def=SimpleNamespace(name=name))
  first = _kernel_identity('vecops_language::k_first', entry('pack'))
  assert first == _kernel_identity('vecops_language::k_second', entry('pack'))
  assert first != _kernel_identity('vecops_language::k_first', entry('unpack'))
  assert _kernel_identity('custom::k_first', entry('pack')) == 'custom::k_first'
