# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from vecops import _C, _compiler, _installation, BuildSession, TensorAccess, TensorMeta
from vecops import language as T
from vecops._prepare_cache import _restore_definition
from vecops._prepare_exchange import _definition_key
from vecops._weight_pack import _pack_weight_b, packed_b_elements
from vecops._watch import content_hash
from vecops.language._compiler.backends.cpu.source import _build_definition


@pytest.mark.parametrize('after_rename', (False, True))
def test_interrupted_publication_keeps_the_referenced_generation(tmp_path, monkeypatch, after_rename):
    slot = tmp_path / 'policy'
    slot.mkdir()
    old = slot / 'generation-old'
    old.mkdir()
    pointer = slot / 'current.json'
    pointer.write_text(json.dumps({'directory': old.name, 'generation': 'old'}))
    replace = Path.replace

    def interrupt(path, target):
        if after_rename:
            replace(path, target)
        raise KeyboardInterrupt

    monkeypatch.setattr(Path, 'replace', interrupt)
    with pytest.raises(KeyboardInterrupt), _installation._unpublished_generation(slot) as (root, publish):
        (root / 'kernel.so').write_bytes(b'new')
        publish({'generation': 'next'})
    assert old.is_dir()
    assert root.is_dir() == after_rename
    assert _installation._published_root(slot)[0] == (root if after_rename else old)


def test_installation_lookup_is_independent_of_consumer_search_paths(tmp_path, monkeypatch):
    library = tmp_path / 'torch.so'
    library.touch()
    torch = SimpleNamespace(_C=SimpleNamespace(__file__=library), __file__=tmp_path / '__init__.py', __version__='test',
                            version=SimpleNamespace(git_version='test'), compiled_with_cxx11_abi=lambda: True)
    (tmp_path / 'lib').mkdir()
    for name in ('libtorch_cpu.so', 'libtorch_python.so', 'libc10.so'):
        (tmp_path / 'lib' / name).touch()
    prefix = tmp_path / 'prepared'
    (tmp_path / 'torch').mkdir()
    (tmp_path / 'torch' / 'runtime.json').touch()
    (tmp_path / 'torch' / 'libvecops_torch_rt.so').touch()
    monkeypatch.setattr(_installation, '_directory', lambda: prefix)
    monkeypatch.setitem(sys.modules, 'torch', torch)
    monkeypatch.setenv('VECOPS_TARGET_ARCH', 'Native')
    monkeypatch.setenv('CPATH', '/headers:')
    monkeypatch.setattr(_installation, 'get_vector_state', lambda: SimpleNamespace(env_token='vectors'))
    key = _installation._key(torch, 'vectors')
    slot = prefix / _installation._identifier(key)
    root = slot / 'generation-original'
    root.mkdir(parents=True)
    kernel = root / 'kernel.so'
    kernel.write_bytes(b'a prepared native artifact')
    receipt = dict(identity=key, required={'kernel.so': content_hash(kernel)}, kernels={},
                   implementation='implementation', build_policy={}, byte_copy_workers=[1],
                   communication=False, resident_pool=None, openmp=[],
                   runtime={f'torch/{name}': content_hash(tmp_path / 'torch' / name)
                            for name in ('runtime.json', 'libvecops_torch_rt.so')})
    receipt['generation'] = _installation._generation(receipt)

    # A consumer can start while the installer is still preparing artifacts.
    assert _installation.installed_preparation('vectors') is None
    (root / 'receipt.json').write_text(json.dumps(receipt))
    assert _installation.installed_preparation('vectors') is None
    pointer = slot / 'current.json'
    pointer.write_text(json.dumps({'directory': root.name, 'generation': receipt['generation']}))
    identity = _installation.runtime_cache_identity()
    assert identity[3] == receipt['generation']

    def unexpected_tool_lookup(*args, **kwargs):
        pytest.fail('installed kernel lookup discovered a compiler')

    monkeypatch.setattr(_compiler, '_tool', unexpected_tool_lookup)
    elsewhere = tmp_path / 'model'
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setenv('PATH', '')
    monkeypatch.setenv('CPATH', 'different:')
    held = _installation.installed_preparation('vectors')
    assert held.root == root and held.generation == receipt['generation']
    assert _installation.runtime_cache_identity() == identity
    assert _installation.installed_preparation('different-vectors') is None

    alternate = slot / 'generation-next'
    alternate.mkdir()
    replacement = alternate / 'kernel.so'
    replacement.write_bytes(b'next prepared native artifact')
    next_receipt = receipt | {'required': {'kernel.so': content_hash(replacement)}}
    next_receipt['generation'] = _installation._generation(next_receipt)
    (alternate / 'receipt.json').write_text(json.dumps(next_receipt))
    with BuildSession(concurrent=False):
        pinned = _installation.installed_preparation('vectors')
        pending = slot / 'current.pending'
        pending.write_text(json.dumps({'directory': alternate.name, 'generation': next_receipt['generation']}))
        pending.replace(pointer)
        assert _installation.installed_preparation('vectors') is pinned
    assert _installation.installed_preparation('vectors').root == alternate
    assert held.root == root and kernel.read_bytes() == b'a prepared native artifact'
    replacement.write_bytes(b'changed prepared native artifact')
    assert _installation.installed_preparation('vectors') is None
    replacement.unlink()
    assert _installation.installed_preparation('vectors') is None
    pointer.write_text(json.dumps({'directory': root.name, 'generation': receipt['generation']}))

    (tmp_path / 'lib' / 'libtorch_cpu.so').write_bytes(b'new torch ABI dependency')
    assert _installation.runtime_cache_identity() != identity
    torch.version.git_version = 'different'
    assert _installation.installed_preparation('vectors') is None


@pytest.mark.parametrize('packing,panel,k_tile', [('sme', 32, 2), ('amx', 16, 32)])
def test_weight_pack_manifest_retains_dynamic_output_geometry(packing, panel, k_tile):
    template = _pack_weight_b(T.float32, T.bfloat16, packing, panel, k_tile)
    definition, values, _ = _build_definition(template.ir, (1,), runtime_parallelism=True)
    serialized = json.loads(json.dumps(_definition_key(definition)))
    loaded = _restore_definition(serialized)
    size = packed_b_elements(17, 3, panel, k_tile)
    source = TensorMeta((2, 17, 3), strides=(111, 6, 1), dtype=T.float32)
    output = TensorMeta((2, size), dtype=T.bfloat16, access=TensorAccess.output)
    call = _C.KernelCall([source._native(), output._native()], values)
    assert _C.bind_kernel_call(loaded, call) == _C.bind_kernel_call(definition._native(), call)


def test_sme_weight_pack_plans_scratch_for_dynamic_column_tiles():
    from vecops._arm_vector_state import VectorState
    from vecops.language._compiler.backends.cpu.backend import CPUBackend

    template = _pack_weight_b(T.float32, T.bfloat16, 'sme', 32, 2)
    lowered = CPUBackend().lower(template.ir, (1,), target='sme',
                                 options={'_vector_state': VectorState(64, 64)})
    assert any(interval.dtype == T.bfloat16 for interval in lowered.backend_ir.storage.intervals)
