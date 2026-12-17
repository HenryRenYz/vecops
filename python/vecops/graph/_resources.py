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
        self.workspaces.materialize(program, external=external)
    except BaseException as failure:
      try:
        program.close()
      except Exception as cleanup_error:
        failure.add_note(f'graph memory cleanup failed: {cleanup_error}')
      raise
