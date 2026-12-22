# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""A shape program must instantiate values, including its effects and guards."""
from contextlib import contextmanager
import weakref

import pytest
import torch

from vecops.graph._metadata_program import MetadataFamily, Unsupported, scoped, stage


def test_family_rebinds_state_sizes_views_and_staged_closures():
    owner = torch.nn.Module()
    owner.register_buffer('scale', torch.ones(2))
    family = MetadataFamily()
    owner.events = []

    @scoped
    @contextmanager
    def enter():
        owner.events.append('start')
        try:
            yield
        finally:
            owner.events.append('end')

    def run(x, flag=False):
        call = family.start(owner)

        def body():
            owner.events.append('record')
            n = x.size(0)
            with enter():
                if n % 2:
                    return x
                y = torch.empty((n // 2, 2, 2), dtype=x.dtype)
                stage(lambda t: t.copy_(x.reshape(t.shape)), y)
                return (y * owner.scale).view(-1, 2), x[:n // 2]

        result = call.run('entry', (x, flag), body)
        call.publish()
        return result

    run(torch.zeros(4, 2))
    owner.scale = torch.tensor([2., 3.])
    current = torch.arange(24.).reshape(12, 2)
    y, view = run(current)
    assert owner.events == ['record', 'start', 'end', 'start', 'end']
    torch.testing.assert_close(y, current * owner.scale)
    assert view.data_ptr() == current.data_ptr() and view.shape == (6, 2)
    with pytest.raises(Unsupported, match='predicate'):
        run(current[:3])
    assert owner.events[-1] == 'end'
    with pytest.raises(Unsupported, match='static'):
        run(current, True)


def test_escaped_integer_and_unpublished_candidate():
    owner = torch.nn.Module()
    family = MetadataFamily()
    x = torch.zeros(4)
    call = family.start(owner)
    call.run('test', (x,), lambda: x + int(x.shape[0]))
    assert not family.programs
    call.publish()
    with pytest.raises(Unsupported, match='predicate'):
        family.start(owner).run('test', (torch.zeros(6),), lambda: None)


def test_last_use_drops_temporary():
    owner = torch.nn.Module()
    family = MetadataFamily()
    owner.seen = []

    def see(t):
        owner.seen.append(weakref.ref(t))

    def check():
        assert owner.seen[-1]() is None

    for n in (2, 5):
        x = torch.zeros(n)
        call = family.start(owner)

        def body():
            stage(see, x + 1)
            stage(check)
            return x

        assert call.run('step', (x,), body) is x
        call.publish()
    assert len(owner.seen) == 2


def test_python_layout_predicate_and_owner_are_guarded():
    owner = torch.nn.Module()
    family = MetadataFamily()
    x = torch.arange(9).reshape(3, 3)
    call = family.start(owner)
    call.run('test', (x,), lambda: x if x.is_contiguous() else x.clone())
    call.publish()
    with pytest.raises(Unsupported, match='static result'):
        family.start(owner).run('test', (x.t(),), lambda: None)
    with pytest.raises(Unsupported, match='owner'):
        family.start(torch.nn.Module())


@pytest.mark.parametrize('veto', ['eligibility', 'peer', 'local', None])
def test_cohort_veto_replaces_the_entire_unpublished_observation(monkeypatch, veto):
    import vecops
    from vecops import _precompile, _schema_bridge
    owner = torch.nn.Module()
    family = MetadataFamily()
    call = family.start(owner)
    visits, votes = [], []

    class Observer:
        family = call

        def observe(self, registration, args):
            raise AssertionError('no native calls expected')

        def reset_observation(self):
            self.family = None

    observer = Observer()

    def model(x):
        visits.append(observer.family is not None)
        if observer.family is None:
            return x + 1
        value = call.run('body', (x,), lambda: x.neg())
        if veto == 'local':
            raise Unsupported('changed branch')
        return value

    def vote(phase, value):
        votes.append(phase)
        if phase == 'compile.metadata-eligible':
            return [value, veto != 'eligibility']
        assert phase == 'compile.metadata-program'
        assert (value is not None) == (veto == 'local')
        return [value, 'peer guard' if veto == 'peer' else None]

    monkeypatch.setattr(_schema_bridge, '_load_pending_torch_bridges', lambda **kwargs: ())
    monkeypatch.setattr(_precompile, '_prepare_distributed',
                        lambda *args, **kwargs: _precompile.PrecompileResult(0, 0, 1, 0.))
    result = vecops.precompile(model, torch.ones(2), capture_graph=True, prepare_rank=0,
                               prepare_exchange=vote, _torch_call_observer=observer.observe)
    assert votes[0] == 'compile.metadata-eligible'
    assert visits == ({None: [True], 'eligibility': [False]}.get(veto, [True, False]))
    assert bool(family.programs) == (veto is None)
    names = [event.name for event in result.graph.events if event.kind == 'operator']
    assert len(names) == 1
    assert ('neg' if veto is None else 'add') in names[0]


@pytest.mark.parametrize('convert', [str, repr, lambda n: f'{n:03d}'])
def test_formatted_extent_is_a_guarded_escape(convert):
    owner = torch.nn.Module()
    family = MetadataFamily()
    x = torch.zeros(4)
    first = family.start(owner)
    first.run('model', (x,), lambda: x + int(convert(x.size(0))))
    first.publish()
    with pytest.raises(Unsupported, match='predicate'):
        family.start(owner).run('model', (torch.zeros(8),), lambda: None)


def test_shape_blocks_keep_order_guards_and_signed_intermediates():
    from vecops.graph._shape_blocks import Block

    owner = torch.nn.Module()
    family = MetadataFamily()
    first = family.start(owner)
    x = torch.empty(4)
    def body():
        n = x.shape[0]
        z = ((n - 10) >> 1) | 2
        if n < 16:
            return z, n << n
        return n

    assert first.run('model', (x,), body) == (-1, 64)
    first.publish()
    assert any(type(step) is Block for _, step in family.programs['model'].steps)
    assert family.start(owner).run('model', (torch.empty(8),), None) == (-1, 2048)
    with pytest.raises(Unsupported, match='predicate'):
        family.start(owner).run('model', (torch.empty(64),), None)


def test_image_rebinds_current_model_and_discards_invalid_references(tmp_path):
    from vecops.graph._program_image import Catalog, attach
    from vecops.graph.template_cache import TemplateStore

    def model(value):
        module = torch.nn.Module()
        module.register_buffer('bias', torch.tensor([value]))
        return module

    owner = model(7)
    cache = TemplateStore(tmp_path)
    first = MetadataFamily().start(owner)
    attach(first, cache, 'same', ())
    x = torch.arange(4)
    first.run('model', (x,), lambda: x.reshape(x.size(0) // 2, 2) + owner.bias)
    first.publish()
    assert first.image_status == 'written'
    current = model(3)
    other = MetadataFamily().start(current)
    attach(other, cache, 'same', ())
    y = torch.arange(10)
    result = other.run('model', (y,), None)
    assert other.image_status == 'hit' and other.hits == ['model']
    assert torch.equal(result, y.reshape(5, 2) + 3)
    _, key, _ = other.image
    data = cache.load(key)
    data['model'][3][0][0] = ['slot', -1]
    with pytest.raises(ValueError, match='reference'):
        Catalog(current).load(data)
    cache.save(key, data)
    trial = MetadataFamily().start(current)
    attach(trial, cache, 'same', ())
    assert trial.run('model', (x,), lambda: x) is x
    assert trial.image_status.startswith('rejected')
    assert not trial.hits


def test_image_never_imports_a_callable_from_a_cache_entry():
    from vecops.graph._program_image import Catalog

    catalog = Catalog(torch.nn.Module())
    with pytest.raises(KeyError):
        catalog.decode(['symbol', 'os.system'])
    with pytest.raises(ValueError):
        catalog.encode(eval)


def test_shape_program_bit_operations_and_overflow():
    from vecops.graph import ShapeDomain
    from vecops import Dim
    program = ShapeDomain({'x': {0: Dim('n', min=0, alignment=4, max=64)}}).compile(
        lambda d: dict(offset=((d['n'] - 12) >> 2) | 1, power=1 << d['n']))
    assert program({'n': 4}) == dict(offset=-1, power=16)
    assert program({'n': 0}) == dict(offset=-3, power=1)
    with pytest.raises(OverflowError):
        program({'n': 64})
    with pytest.raises(ValueError):
        program({'n': 9})


@pytest.mark.parametrize('target,vl', [('sme', 64), ('amx', None)])
def test_panel_padding_stays_symbolic_across_tile_boundaries(target, vl):
    from vecops import language as T
    from vecops.packing import PackedBFormat, packed_b_layout

    owner = torch.nn.Module()
    fmt = PackedBFormat(target, T.bfloat16, vl)
    family = MetadataFamily()
    for n, k in [(31, 7), (33, 8), (64, 33), (0, 2)]:
        x = torch.empty(n, k)
        inv = family.start(owner)
        size = inv.run('pack', (x,), lambda: packed_b_layout(*x.shape, fmt).bytes)
        inv.publish()
        assert size == packed_b_layout(n, k, fmt).bytes
        assert bool(inv.hits) == (n != 31)
    with pytest.raises(ValueError):
        packed_b_layout(True, 8, fmt)
    with pytest.raises(OverflowError):
        packed_b_layout(2**62, 8, fmt)


def _projection(packed, scale):
    return packed.tensor + packed.layout.n * scale


def test_power_and_named_layout_rebind_without_sample_values():
    from vecops import language as T
    from vecops.packing import PackedBFormat, PackedBWeight, packed_b_layout
    from vecops.graph._metadata_program import primitive
    from vecops.graph._program_image import Catalog

    project = primitive(_projection)

    owner = torch.nn.Module()
    family = MetadataFamily()
    x = torch.zeros((2, 3))
    layout = packed_b_layout(32, 8, PackedBFormat('sme', T.bfloat16, 64))

    def body():
        return project(PackedBWeight(layout, x), x.size(0) ** 2)

    call = family.start(owner)
    call.run('model', (x,), body)
    call.publish()
    catalog = Catalog(owner, (project.__wrapped__,))
    packet = catalog.dump(family.programs)
    saved = catalog.load(packet)
    y = torch.zeros((5, 3))
    assert torch.equal(saved['model']((y,)), y + 32 * 25)


def test_device_constructor_and_value_are_distinct_slots():
    from vecops.graph._program_image import Catalog
    catalog = Catalog(torch.nn.Module())
    assert catalog.decode(catalog.encode(torch.device)) is torch.device
    assert catalog.decode(catalog.encode(torch.device('cpu'))) == torch.device('cpu')


@pytest.mark.parametrize('size', [0, 1, 2, 7, 64])
def test_effect_templates_relocate_views_and_mutations_like_independent_capture(size):
    from vecops.graph import GraphCapture
    from vecops.graph._metadata import metadata_mode
    from vecops.graph.metadata_regions import MetadataRegions

    owner = torch.nn.Module()
    family = MetadataFamily()

    def body(x):
        view = x[:, 1:].transpose(0, 1)
        output = view.clone()
        torch.add(view, view, out=output)
        return (view, output, output.reshape(-1), output.to(dtype=torch.float64),
                torch.empty_like(output, memory_format=torch.contiguous_format))

    def capture(n, reuse):
        regions = MetadataRegions()
        call = regions.family = family.start(owner) if reuse else None
        graph = GraphCapture('views')
        with torch.inference_mode(), regions.scope(), metadata_mode():
            x = torch.empty_strided((n, 4), (6, 1))
            def evaluate(t):
                return call.run('model', (t,), lambda: body(t)) if reuse else body(t)
            graph.capture_torch_metadata(evaluate, x)
        if reuse:
            call.publish()
        result = graph._torch_execution_graph.to_dict()
        for event in result['events']:
            event.get('attributes', {}).pop('source', None)
        return result, graph._torch_replay_tape.instructions, call

    capture(5, True)
    expected, instructions, _ = capture(size, False)
    actual, lowered, call = capture(size, True)
    assert call.hits == ['model'] and not call.candidates
    assert call.counts['geometry'] > 0
    assert expected == actual
    assert instructions == lowered


def test_symbolic_parser_never_cancels_an_explicit_index_escape():
    import operator
    owner = torch.nn.Module()
    family = MetadataFamily()
    x = torch.ones(3, 4)
    first = family.start(owner)

    def model(t):
        n = t.size(0)
        return torch.zeros((n, 2)), t[:n-1], t.reshape(n, -1)

    first.run('model', (x,), lambda: model(x))
    first.run('escaped', (x,), lambda: torch.empty((operator.index(x.size(0)), x.size(0))))
    first.publish()
    y = torch.ones(7, 4)
    inv = family.start(owner)
    assert all(torch.equal(a, b) for a, b in zip(inv.run('model', (y,), None), model(y), strict=True))
    with pytest.raises(Unsupported):
        inv.run('escaped', (y,), None)


def test_shared_instructions_have_typed_operands_and_no_mutable_or_live_state():
    from collections import Counter
    from vecops.graph._effect_program import EffectSlots
    from vecops.graph._replay import _Ref
    from vecops.graph.ir import AccessKind
    first = EffectSlots(None, Counter())
    f, x, y = torch.ops.aten.select.int, _Ref('t1'), _Ref('t2')
    row = first.instruction('e1', f, (x, 1, 2), y, '')
    use = first.use(x.id, AccessKind.read, 'self', 0, 0)
    first.instruction('e2', torch.ops.aten.view.default, (x, [2, 4]), y, '')
    old = first.commit()
    assert set(old[1]) == {'e1'}
    second = EffectSlots(old, Counter())
    assert second.use(x.id, AccessKind.read, 'self', 0, 0) is use
    assert second.use(x.id, AccessKind.read, 'self', 1, 1) is not use
    assert second.instruction('e1', f, (x, 1, 2), y, '') is row
    for function, args, dest, precision in [
        (f, (x, True, 2), y, ''), (f, (x, 1, 3), y, ''), (f, (x, 1, 2), x, ''),
        (f, (x, 1, 2), y, 'high'), (torch.ops.aten.transpose.int, (x, 1, 2), y, '')]:
        assert second.instruction('e1', function, args, dest, precision) is not row
    assert old[1]['e1'] is row


def test_unknown_carrier_does_not_publish_or_pin_its_input():
    import gc

    class Box:
        def __init__(self, x):
            self.live = x

    def read(box):
        return box.live

    owner = torch.nn.Module()
    family = MetadataFamily()
    call = family.start(owner)
    x = torch.ones(4)
    ref = weakref.ref(x)
    assert call.run('model', (x,), lambda: stage(read, Box(x))) is x
    call.publish()
    assert not family.programs and 'Box' in call.rejections['model']
    del x
    gc.collect()
    assert ref() is None


def test_guard_retry_preserves_siblings_and_keeps_bounded_specializations():
    from vecops.graph._metadata_program import discover_cohort
    from vecops.graph import ShapeDomain
    from vecops import Dim
    owner = torch.nn.Module()
    family = MetadataFamily(capacity=1)
    domain = ShapeDomain({'x': {0: Dim('n', min=1)}})
    visits = []

    def run(n):
        x = torch.arange(n)
        call = family.start(owner, signature=domain.family_key({'x': x}))
        output = []

        def reset(new):
            nonlocal call
            call = new
            output.clear()

        def body():
            visits.append(n)
            return x + 2 if n_from_shape(x) else x - 2

        def n_from_shape(t):
            return t.size(0) > 4

        def observe():
            call.run('sibling', (x,), lambda: x.neg())
            output.append(call.run('body', (x,), body))

        report = discover_cohort(call, observe, reset, None)
        assert torch.equal(output[0], x + (2 if n > 4 else -2))
        return report

    run(3)
    assert run(6)['retraced'] == ['body']
    assert run(6)['instantiated'] == ['sibling', 'body']
    assert run(3)['instantiated'] == ['sibling', 'body']
    assert run(9)['retraced'] == ['body']
    assert visits == [3, 6, 9]
    assert len(family.specializations) == 1


def test_internal_failure_is_voted_and_never_masked_by_specialization():
    from vecops.graph._metadata_program import discover_cohort
    owner = torch.nn.Module()
    votes = []

    def fail():
        raise RuntimeError('invalid implementation')

    def vote(key, record):
        votes.append(record)
        return [record, None]

    with pytest.raises(RuntimeError, match='invalid implementation'):
        discover_cohort(MetadataFamily().start(owner), fail, lambda _: pytest.fail('retry'), vote)
    assert votes[0]['fatal']


@pytest.mark.parametrize('kind', ['method', 'module', 'result'])
def test_staged_target_and_result_cannot_smuggle_live_input(kind):
    import gc

    class Carrier:
        def __init__(self, x):
            self.x = x

        def get(self):
            return self.x

    class Foreign(torch.nn.Module):
        def __init__(self, x):
            super().__init__()
            self.x = x

        def forward(self):
            return self.x

    family = MetadataFamily()
    owner = torch.nn.Module()

    def observe(x):
        call = family.start(owner)

        def body():
            if kind == 'result':
                return stage(Carrier, x).x
            if kind == 'module':
                return stage(Foreign(x))
            return stage(Carrier(x).get)

        assert call.run('model', (x,), body) is x
        call.publish()
        assert 'instruction' in call.rejections['model'] and not family.programs
        return weakref.ref(x)

    reference = observe(torch.ones(2))
    gc.collect()
    assert reference() is None


def test_portable_program_rejects_negative_or_duplicate_guard_positions():
    from vecops.graph._program_image import Catalog
    owner = torch.nn.Module()
    family = MetadataFamily()
    call = family.start(owner)
    call.run('model', (torch.ones(2), True), lambda: 2)
    call.publish()
    catalog = Catalog(owner)
    for guards in [[[-1, True]], [[1, True], [1, False]], [[1, ['slot', 0]]]]:
        packet = catalog.dump(family.programs)
        packet['model'][1] = guards
        with pytest.raises(ValueError, match='guard'):
            catalog.load(packet)
