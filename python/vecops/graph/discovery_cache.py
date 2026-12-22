# SPDX-FileCopyrightText: 2026 HenryRenYz and af3-torchneo contributors
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Reuse graph continuations independently of optional native bindings."""

from .template_cache import _digest


_RESTORE_ERRORS = (ValueError, TypeError, KeyError, AttributeError, RuntimeError, OSError, ImportError)


class DiscoveryCache:
  """Store a discovery packet under the application's validated identity."""

  def __init__(self, model, regions, cache, *, planning_summary=False,
               defer_planning_graph=False, reason=None):
    self.model, self.regions = model, regions
    self.cache = cache
    self.key = cache.identity if cache is not None else None
    self.reason = reason
    self.hit = False
    self.read_status = None
    self.native_manifest = None
    self.native_manifest_reason = None
    self._registrations = {}
    self.planning_summary = planning_summary
    self.defer_planning_graph = defer_planning_graph
    self.planning_graph = self.planning_graph_loader = self.graph_loader = None
    self._verification_group = None

  def set_verification_group(self, rank, exchange):
    self._verification_group = (rank, exchange)

  def _manifest_key(self, requests):
    return f'{self.key}-manifest-{_digest(requests)}'

  def _load_manifest(self, payload):
    from vecops._prepare_cache import load_native_manifest, share_native_verification
    from vecops._build_session import build_frontier

    manifest = None
    if isinstance(payload, dict) and 'requests' in payload and getattr(self.cache, 'runtime_installation', None):
      try:
        manifest = self.cache.load(self._manifest_key(payload['requests']))
      except _RESTORE_ERRORS as error:
        self.native_manifest_reason = str(error)
    shared_proofs = None
    if self._verification_group is not None:
      _, exchange = self._verification_group
      if not all(exchange('compile.discovery-native-present', manifest is not None)):
        if manifest is not None:
          self.native_manifest_reason = 'native manifest unavailable on another rank'
        return
      with build_frontier('native-manifest-verification-group', validate=False):
        shared_proofs = share_native_verification(manifest, *self._verification_group)
    if manifest is not None:
      try:
        with build_frontier('native-manifest-load', validate=False, requests=manifest['requests']):
          self.native_manifest = (load_native_manifest(
              payload['requests'], manifest, shared_proofs=shared_proofs), manifest['requests'])
      except _RESTORE_ERRORS as error:
        self.native_manifest_reason = str(error)
    if self._verification_group is not None:
      _, exchange = self._verification_group
      ready = exchange('compile.discovery-native-ready', self.native_manifest is not None)
      if not all(ready) and self.native_manifest is not None:
        self.native_manifest = None
        self.native_manifest_reason = 'native manifest unavailable on another rank'

  def load(self, collector):
    self.regions.resident_state_facts=None
    payload = self.cache.load(self.key) if self.key is not None else None
    self.read_status = self.cache.read_status if self.key is not None else None
    self._load_manifest(payload)
    if payload is None:return None
    try:
      from vecops._prepare_cache import restore_requests
      from vecops.graph import ExecutionGraph
      if payload['discovery_version'] != 6:
        raise ValueError('unsupported discovery cache version')
      if self.native_manifest is not None:
        self.regions.restore(payload['regions'], self.model, registrations=self.native_manifest[0])
      else:
        restore_requests(collector, payload['requests'], staged=self._registrations)
        registrations = {key: record[1] for key, record in self._registrations.items()}
        self.regions.restore(payload['regions'], self.model, registrations=registrations)
      if self.planning_summary:
        packet=payload['planning']
        resident = payload.get('resident_state')
        if isinstance(resident, dict) and resident.get('planning_digest') == packet['digest']:
          from ._resident_state import ResidentStateFacts
          try:
            self.regions.resident_state_facts = ResidentStateFacts.from_packet(resident['facts'])
          except (KeyError, TypeError, ValueError):
            # The planning graph is also the source of these derived facts.
            pass
        def load_summary():
          summary=ExecutionGraph.from_planning_packet(packet)
          if not summary.attributes.get('state_access_summary'):
            raise ValueError('expected state-only planning summary')
          return summary
        if self.defer_planning_graph:
          self.planning_graph_loader=load_summary
        else:
          self.planning_graph=load_summary()
        full_key=payload['full_graph_key']
        prefix = self.key + '-full-rows-'
        if not full_key.startswith(prefix):
          raise ValueError('full graph cache key mismatch')
        # The lazy result can outlive discovery and must not own the model
        # through a callback that references this DiscoveryCache.
        store = self.cache

        def load_full():
          from ._template_ir import load_graph

          full = store.load(full_key)
          if full is None:
            raise ValueError('full discovery graph cache unavailable')
          if full_key != prefix + store.loaded_entry[1]:
            raise ValueError('discovery graph generation mismatch')
          return load_graph(full['graph'])

        self.graph_loader=load_full
        graph=None
      else:
        graph=None
        if payload['graph'] is not None:
          # Dynamic factories need the complete IR, but planning never mutates
          # it. Decode directly into the immutable snapshot instead of first
          # building a full mutable graph and recursively freezing it again.
          snapshot=ExecutionGraph.from_dict(payload['graph'],frozen=True)
          self.planning_graph=snapshot
          self.graph_loader=lambda:ExecutionGraph.from_dict(snapshot.to_dict())
      self.hit=True
      return graph
    except _RESTORE_ERRORS as error:
      self.read_status='rejected'
      self.reason='discovery template rejected: '+str(error)
      self.discard(collector)
      return None

  def accept(self):
    from vecops._schema_bridge import publish_restored_registrations

    publish_restored_registrations(self._registrations)
    self._registrations.clear()

  def discard(self, collector):
    self.hit=False
    collector._requests.clear()
    collector._restored_declarations = []
    collector.graph_dependencies.clear()
    self._registrations.clear()
    self.regions.discard_restore()
    if self.key is not None and getattr(self.cache, 'runtime_installation', None):
      from ..language._binding_recipe import DiscoveryBindings
      from .._compiler import default_cache_dir
      from .template_cache import TemplateStore
      # DSL declarations are reusable across unrelated graph specifications.
      store = TemplateStore(default_cache_dir() / 'dsl-bindings', identity=self.key)
      store.runtime_installation = self.cache.runtime_installation
      store.read_only = self.cache.read_only
      collector.bindings = DiscoveryBindings(store)
    self.native_manifest = None
    self.planning_graph=self.graph_loader=self.planning_graph_loader=None

  def save(self, collector, graph):
    if self.key is None:return
    try:
      from vecops._prepare_cache import export_native_manifest, export_requests
      payload=dict(discovery_version=6,requests=export_requests(collector),
          regions=self.regions.export(self.model))
      if collector.bindings is not None:
        collector.bindings.publish(payload['requests'])
      if getattr(self.cache, 'runtime_installation', None):
        try:
          if manifest := export_native_manifest(collector, payload['requests']):
            self.cache.save(self._manifest_key(payload['requests']), manifest)
        except _RESTORE_ERRORS as error:
          self.native_manifest_reason = str(error)
      if self.planning_summary:
        from ._template_ir import pack_graph
        full_key = self.cache.save(self.key+'-full-rows', dict(graph=pack_graph(graph)), content_addressed=True)
        if full_key is None:
          raise ValueError('full discovery graph cache write failed')
        summary=graph.state_access_summary()
        packet=summary.planning_packet()
        payload.update(full_graph_key=full_key,planning=packet)
        from ._resident_state import ResidentStateFacts
        facts=ResidentStateFacts.from_graph(summary)
        self.regions.resident_state_facts=facts
        payload['resident_state']={'planning_digest':packet['digest'],'facts':facts.to_packet()}
        if self.defer_planning_graph:
          from vecops.graph import ExecutionGraph
          self.planning_graph_loader=lambda:ExecutionGraph.from_planning_packet(packet)
        else:
          self.planning_graph=summary.freeze()
          object.__setattr__(self.planning_graph,'_content_digest',packet['digest'])
      else:
        payload['graph']=None if graph is None else graph.to_dict()
      self.cache.save(self.key,payload)
    except (ValueError,TypeError,KeyError,AttributeError) as error:
      self.reason='discovery template bypassed: '+str(error)

  def stats(self):
    return dict(hit=self.hit,reason=self.reason,read_status=self.read_status,
                key=self.key, placement_identity=getattr(self.cache, 'placement_identity', None),
                native_manifest=self.native_manifest is not None, native_manifest_reason=self.native_manifest_reason,
                writes=0 if self.cache is None else self.cache.writes)
