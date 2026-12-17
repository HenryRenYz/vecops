# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Bind installation-owned kernels through the normal native and Torch dispatch."""
from functools import lru_cache
import hashlib
import json
from threading import RLock
from types import SimpleNamespace
from weakref import WeakValueDictionary

from . import _C
from ._dtype import framework_dtype
from ._watch import content_hash


_lock = RLock()
_declarations = WeakValueDictionary()


def record_kernel(root, compiled, call, worker_counts):
    """Record the exact artifacts selected by the normal build provider."""
    from ._prepare_exchange import _definition_key

    core = compiled._core
    if not (set(core.specialization_values) == set(core.specialization_order) ==
            set(compiled.kernel_def._native().values)):
        raise ValueError('installed common kernels must have a fully bound specialization')
    libraries = {}
    for workers in worker_counts:
        artifact = compiled.operator.native._resolve_artifact(call, workers)
        path = artifact.artifact_path
        libraries[artifact.specialization_key] = [str(path.relative_to(root)), content_hash(path)]
    specializations = [(name, int(core.specialization_values[name])) for name in core.specialization_order]
    return dict(definition=_definition_key(compiled.kernel_def), libraries=libraries,
                specializations=specializations)


class InstalledKernel:
    """A runtime definition and a cache-only provider backed by installed DSOs."""

    def __init__(self, preparation, key, record, digest):
        from ._prepare_cache import _restore_definition

        root = preparation.root
        self.key = key
        self.installation = preparation.generation
        self.preparation = preparation
        self.digest = digest
        self.definition = _restore_definition(record['definition'])
        self.spec_order = tuple(name for name, _ in record['specializations'])
        self.spec_values = tuple(framework_dtype(_C.DType(value), 'torch')
                                 if self.definition.values[name] == _C.DTypeValue else value
                                 for name, value in record['specializations'])
        self.compiler = SimpleNamespace(cache_mode=_C.ArtifactCacheMode.cache_only, cache_dir=root)
        libraries = {}
        for specialization, (relative, checksum) in record['libraries'].items():
            path = (root / relative).resolve()
            if not path.is_relative_to(root.resolve()) or content_hash(path) != checksum:
                raise ImportError(f'installed VecOps kernel artifact is invalid: {relative}')
            libraries[specialization] = path
        self.operator = _C.Operator._from_installed(self.definition, libraries)
        _declarations[self.operator._handle] = self

    def register_torch(self, name, library='vecops_installed'):
        from ._schema_bridge import register_torch_operator

        return register_torch_operator(library, name, self.operator, self.definition, compiler=self.compiler,
                                       spec_order=self.spec_order)

    def _weight_pack_bridge(self):
        return self.register_torch('pack_' + self.digest[:24])

    def explicit_torch_function(self):
        """Return the explicit-output callable used by installed weight packs."""
        wrapper = self._weight_pack_bridge()

        def invoke(*arguments):
            return wrapper(*arguments, *self.spec_values)

        return invoke

    def explicit_torch_binding(self):
        from ._schema_bridge import _load_pending_torch_bridges

        wrapper = self._weight_pack_bridge()
        if not wrapper._vecops_ready[0]:
            _load_pending_torch_bridges()
        if not wrapper._vecops_ready[0]:
            raise RuntimeError('installed VecOps Torch bridge did not materialize')
        return wrapper._vecops_torch_op_holder[0], self.spec_values


def installed_declaration(operator):
    return _declarations.get(operator._handle)


@lru_cache(maxsize=32)
def _load(preparation, key, payload):
    return InstalledKernel(preparation, key, json.loads(payload), hashlib.sha256(payload.encode()).hexdigest())


def installed_kernel(key, vector_token=None, *, copy_workers=None):
    from ._installation import installed_preparation

    preparation = installed_preparation(vector_token)
    if preparation is None:
        return None
    if copy_workers is not None and copy_workers not in preparation.byte_copy_workers:
        return None
    payload = preparation.kernel(key)
    if payload is None:
        return None
    with _lock:
        return _load(preparation, key, payload)


@lru_cache(maxsize=64)
def _bound_kernel(key, vector_token, generation):
    return installed_kernel(key, vector_token)


def bound_installed_kernel(key):
    """Choose an installed provider once per binding generation and vector state."""
    from . import _build_session
    from ._arm_vector_state import get_vector_state
    from ._installation import preparing_root

    if preparing_root() is not None:
        return None
    return _bound_kernel(key, get_vector_state().env_token, _build_session.kernel_binding_scope())
