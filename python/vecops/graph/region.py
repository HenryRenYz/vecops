# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Region dispatch shared by eager, discovery, preparation and loaded calls."""
from functools import cached_property, wraps
from inspect import Parameter, signature


def _indices(function, names):
  if not names:
    return ()
  parameters = tuple(name for name, param in signature(function).parameters.items()
                     if param.kind in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD))
  if any(name not in parameters for name in names):
    raise TypeError('region indices must name positional parameters')
  return tuple(parameters.index(name) for name in names)


class Region:
  """An application boundary around a bound method, with named invariants."""

  def __init__(self, name, function, *, invariants=(), initializer=None,
               metadata_only=False, auto_cache=False, local=False, **policy):
    self.local = local
    self.name = name
    self.function = function
    self.invariants = invariants
    self.initializer = initializer
    self.auto_cache = auto_cache
    self.metadata_only = metadata_only
    self.policy = policy

  @cached_property
  def owner(self):
    # A pure function declares no parameters or buffers. Give it one stable
    # empty inventory across preparation and all subsequent invocations.
    import torch
    owner = getattr(self.function, '__self__', self.function)
    if isinstance(owner, torch.nn.Module):
      return owner
    return torch.nn.Module()

  def _options(self, metadata):
    initializer = self.initializer
    if callable(initializer):
      initializer = initializer(metadata)
    return dict(self.policy, initializer=initializer, auto_cache=metadata and self.auto_cache)

  def __call__(self, *args, fallback=None, **kwargs):
    from .metadata_regions import current_regions
    from .prepared import current_session
    from vecops import is_discovering_graph_artifacts
    if kwargs or self.invariants:
      # Use one positional layout across projection, capture and replay.
      # Named invariant indices must also address omitted default arguments.
      sig = signature(self.function)
      bound = sig.bind(*args, **kwargs)
      # Do not synthesize keyword-only parameters. Initializers supply their
      # own runtime keywords and metadata projections only store positions.
      for name, param in sig.parameters.items():
        if param.kind not in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD):
          break
        if name not in bound.arguments:
          bound.arguments[name] = param.default
      args, kwargs = bound.args, bound.kwargs
    indices = _indices(self.function, self.invariants)
    if self.local:
      from .local import local_call
      if kwargs:
        raise TypeError('local regions require positional tensors')
      return local_call(self.name, self.function, *args, owner=self.owner)
    session = current_session()
    regions = current_regions() if session is None else None
    if session is not None and (not self.metadata_only or session.preparation_mode == 'metadata'):
      options = self._options(session.preparation_mode == 'metadata')
      return session.call(self.name, self.owner, self.function, *args, **kwargs,
                          invariant_args=indices, **options)

    def discover():
      if self.policy.get('native_pointwise', True):
        from ._discovery import collect_region
        return collect_region(self.function, *args,
                                           borrow_outputs=self.policy.get('borrow_outputs', False), **kwargs)
      return self.function(*args, **kwargs)

    if regions is not None:
      if kwargs:
        raise TypeError('metadata regions require positional arguments')
      options = self._options(True)
      options.update(invariant_args=indices,
                     repeat_metadata=options['initializer'] is not None or options['auto_cache'])
      return regions.call(self.name, self.owner, self.function, discover, args, options)
    if not self.metadata_only and is_discovering_graph_artifacts():
      return discover()
    return fallback() if fallback is not None else self.function(*args, **kwargs)

  def bind(self, *args, varying):
    """Bind loop invariants by name on entry to a loaded scan."""
    from .prepared import current_session
    session = current_session()
    if session is None:
      raise RuntimeError('binding a region requires a loaded invocation')
    return session.bind_call(self.name, self.owner, self.function, *args,
                             dynamic_args=_indices(self.function, varying),
                             **self._options(session.preparation_mode == 'metadata'))


def region(function=None, *, name=None, **options):
  """Mark an inference function or method as a capture boundary."""
  def decorate(body):
    label = name or getattr(body, '__qualname__', type(body).__qualname__)
    standalone = Region(label, body, **options)
    @wraps(body)
    def dispatch(*args, **kwargs):
      if args and getattr(type(args[0]), getattr(body, '__name__', ''), None) is dispatch:
        return Region(label, body.__get__(args[0]), **options)(*args[1:], **kwargs)
      return standalone(*args, **kwargs)
    return dispatch
  return decorate if function is None else decorate(function)


def managed():
  """Whether the model invocation already owns its regions."""
  from .prepared import current_session
  return current_session() is not None


def is_projecting():
  """Executable projection must capture full loops during discovery."""
  from .metadata_regions import current_regions
  regions = current_regions()
  return regions is not None and regions.projecting


def is_replaying():
  from .prepared import current_session
  session = current_session()
  return session is not None and not (session.preparing or session.metadata_preparing)


def recording_transfer():
  from .capture import current_capture
  capture = current_capture()
  return capture is not None and capture.recording_torch and (managed() or is_projecting())


def next_seed():
  """Return the next captured seed tensor, or None for ordinary eager RNG."""
  from .prepared import current_session
  from .metadata_regions import current_regions
  recorder = current_session() or current_regions()
  if recorder is not None and recorder.recording_seed is not None:
    offset = recorder.recording_seed_count
    recorder.recording_seed_count += 1
    return recorder.recording_seed + offset
  return None


def region_stats():
  """Copy scalar diagnostics without exposing live programs or retaining their leases."""
  from .prepared import current_session
  from .local import _programs
  session = current_session()
  programs = {} if session is None else session.programs
  local = _programs.get()
  return dict(managed=session is not None,
              regions={name: dict(calls=p.calls, seed_counts=(p.initial_seed_count, p.steady_seed_count))
                       for name, p in programs.items()},
              local=dict(captures=local.captures if local else 0, replays=local.replays if local else 0,
                         modules=len({key[0] for key in local.programs if key[0] is not None}) if local else 0,
                         caches=int(local is not None),
                         capture_seconds=local.capture_seconds if local else 0.,
                         lowering_seconds=local.lowering_seconds if local else 0.,
                         cpp_plan_nodes=sum(p.allocator_policy.get('recorded_cpp_plan_nodes', 0)
                                            for p in local.programs.values()) if local else 0))
