# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Shared stopped preparation of storage and transport for linked graph calls."""


class GraphMemoryPreparation:
  """Plan, admit and bind one or more lowered graphs on a declared cohort.

  All cohort members enter the same stages, including members with no local
  graphs or demands. A provider's own participants take part in its calls.
  The returned PreparedProgram owns capacity and materialized roots.
  """

  def __init__(self, compiler, graphs, programs, calls, *, consumers=(), working_pools=None,
               providers=(), cohort=None, consensus=None, observe_placements=None):
    from ._replay import communication_providers

    self.compiler = compiler
    self.graphs = tuple(graphs)
    self.programs, self.calls = programs, tuple(calls)
    self.working_pools = working_pools
    self.observe_placements = observe_placements
    self.providers = tuple(providers)
    self.cohort = cohort
    self._capacity_stages = None
    self.plans = tuple(plan for _, plan in self.graphs)
    transport = communication_providers(self.plans, self.providers)
    self.has_transport = bool(transport)
    if consensus is None and cohort is not None:
      from ._preparation import GraphPreparation

      preparation = GraphPreparation(cohort, 'graph-memory-admission')
      consensus = lambda ok: preparation.agree('memory', ok)
    elif transport and consensus is None:
      if len(transport) != 1:
        raise ValueError('multiple transport providers require a shared graph preparation group')
      consensus = transport[0].preparation_consensus
    self.consensus = consensus
    self.workspaces = None
    if consensus is not None:
      from vecops.distributed._workspace import CollectiveWorkspaces
      self.workspaces = CollectiveWorkspaces(self.graphs, programs, self.calls, consensus,
                                             consumers=consumers, cohort=cohort)

  def _configure(self, program):
    references = tuple(plan.configure_communication_placements(
        program, memory_call=call, working_pools=self.working_pools)
        for call, plan in self.graphs)
    if self.observe_placements is not None:
      self.observe_placements(references)

  def _alternative(self, view, allocation_round, bindings, describe):
    for call, plan in self.graphs:
      plan.configure_capacity_alternative(bindings, describe, memory_call=call,
          runtime=self.compiler.queries, view=view, working_pools=self.working_pools,
          allocation_round=allocation_round)

  def _rewrites(self):
    return {key: value for plan in self.plans for key, value in plan.shared_rewrites.items()}

  def _capacity_failure(self, error):
    from ._preparation import GraphPreparation

    preparation = GraphPreparation(self.cohort, 'graph-memory-admission')
    return preparation.capacity_failure('model capacity admission', error)

  def _provision(self, *, allow_growth):
    from ._replay import communication_providers, provision_communication_capacity

    if self.cohort is None:
      changed = provision_communication_capacity(self.plans, providers=self.providers,
                                                 allow_growth=allow_growth)
    else:
      from vecops.distributed import backend
      from vecops.distributed._workspace import ProviderStages

      if self._capacity_stages is None:
        explicit = {provider.capacity_provider_id for provider in self.providers}
        # Even a member with no native calls can have pending transport needs
        # reported by another member of the declared preparation group.
        groups = {self.cohort: None}
        for provider in communication_providers(self.plans, self.providers):
          if provider.capacity_provider_id not in explicit:
            groups[provider.process_group] = None
        stages = [(group, group, ('capacity',)) for group in groups]
        self._capacity_stages = ProviderStages(stages, self.cohort, include_idle=True)

      def provision(group):
        result = backend(group).provision_capacity(allow_growth)
        if type(result) is not bool:
          raise TypeError('communication capacity provider must return bool')
        return result

      results = self._capacity_stages.run(('capacity', allow_growth), provision)
      changed = not self.consensus(not any(results))
    if not changed:
      for plan in self.plans:
        plan._communication_capacity_closed = True
        plan.finalize_communication_contract()
    return changed

  def admit(self, *, scoped_requirements=(), layout_cache=None):
    self.layouts = None
    if self.cohort is not None and not self.consensus(layout_cache is None):
      from vecops.distributed import backend
      from vecops.distributed._control import for_backend
      from vecops.planner._layout_trial import CohortLayouts
      control = for_backend(backend(self.cohort))
      layout_cache = self.layouts = CohortLayouts.open(layout_cache, control, self.compiler.participant)
      if self.layouts is not None:
        self.layouts.transport = self.has_transport
    return self.compiler.prepare_model(self.programs, self.calls, serialized=True,
        scoped_requirements=scoped_requirements, configure_resources=self._configure,
        probe_resources=lambda _: self._provision(allow_growth=False),
        finalize_resources=lambda _: self._provision(allow_growth=True),
        resource_requirements=self.workspaces.requirements if self.workspaces is not None else None,
        resource_rewrites=self._rewrites,
        configure_capacity_alternative=self._alternative if self.workspaces is not None else None,
        preparation_consensus=self.consensus,
        capacity_failure=self._capacity_failure if self.cohort is not None else None,
        layout_cache=layout_cache)

  def materialize(self, program, *, external=None):
    try:
      if self.workspaces is None:
        program.materialize(external=external)
      else:
        # The distributed transaction includes remote workspace bindings.
        with program.defer_layout_publication():
          self.workspaces.materialize(program, external=external)
        if self.layouts is not None:
          self.layouts.commit()
    except BaseException as failure:
      try:
        program.close()
      except Exception as cleanup_error:
        failure.add_note(f'graph memory cleanup failed: {cleanup_error}')
      raise


def bind_replay_memory(_lowered, _preparation, _rollback, *, runtime, view, memory_program, memory_call):
  """Admit standalone resources or borrow an existing prepared model call.

  Only resources acquired here enter the caller's rollback stack. Register
  ownership before materialization so partial acquisition cannot leak.
  """
  # All ranks vote before any optional local compiler or alias consensus.
  # Supplied bindings can participate after their model-level configuration
  # has agreed placement; an unconfigured program already owns its backing.
  _lowered._agree_mixed_producers(memory_program is None)
  owns_memory_program = memory_program is None and bool(
      _preparation is not None or _lowered.managed_requirements or _lowered.communication_providers())
  if owns_memory_program:
    from vecops import memory
    from vecops.planner.compiler import GraphMemoryCompiler, ProgramCall, _replace_requirement
    runtime = runtime or memory.current_runtime() or memory.default_runtime()
    native_runtime = getattr(runtime,'native',runtime)
    view = view or native_runtime.view(native_runtime.current_scope())
    cohort = None if _preparation is None else _preparation.group
    consensus = None if _preparation is None else lambda ok: _preparation.agree('memory', ok)
    consumers=tuple(agent.id for agent in view.graph.agents
        if agent.id in view.executable_agents and 'host_load_store' in agent.capabilities)
    requirements=tuple(_replace_requirement(req, consumers=consumers)
        if consumers and not req.consumers and req.placement is None else req
        for req in _lowered.managed_requirements)
    programs={'graph':requirements}
    calls=[ProgramCall('graph','graph',bindings={req.id:req.id for req in requirements})]
    compiler = GraphMemoryCompiler(native_runtime, view, native_runtime.snapshot(view),
                                   native_module=memory.native)
    preparation = GraphMemoryPreparation(compiler, (('graph', _lowered),), programs, calls,
                                         consumers=consumers, cohort=cohort, consensus=consensus)
    memory_program = preparation.admit()
    memory_call='graph'
    _rollback.callback(memory_program.close)
    preparation.materialize(memory_program)
  if memory_program is not None:
    from vecops.planner.compiler import PreparedProgram
    if not isinstance(memory_program, PreparedProgram):
      if runtime is None:
        from vecops import memory
        runtime = memory.current_runtime() or memory.default_runtime()
      native = getattr(runtime, 'native', runtime)
      if view is None:
        view = native.view(native.current_scope())
      memory_program = memory_program.prepare(native, view)
      _rollback.callback(memory_program.close)
      memory_program.materialize()
      owns_memory_program = True
  memory_bindings = {}
  if memory_call is not None:
    if memory_program is None or memory_call not in memory_program.program.call_bindings:
      raise ValueError('memory_call must name a linked call in the supplied memory program')
    memory_bindings = memory_program.program.call_bindings[memory_call]
  return runtime, view, memory_program, memory_bindings, owns_memory_program
