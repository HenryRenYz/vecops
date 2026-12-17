# SPDX-FileCopyrightText: 2026 HenryRenYz and af3-torchneo contributors
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Reuse native compile requests and graph continuations as one cache entry."""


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
    self.planning_summary = planning_summary
    self.defer_planning_graph = defer_planning_graph
    self.planning_graph = self.planning_graph_loader = self.graph_loader = None
    self._verification_group = None

  def set_verification_group(self, rank, exchange):
    self._verification_group = (rank, exchange)

  def load(self, collector):
    self.regions.resident_state_facts=None
    payload = self.cache.load(self.key) if self.key is not None else None
    self.read_status = self.cache.read_status if self.key is not None else None
    manifest = payload.get('native_manifest') if isinstance(payload, dict) else None
    shared_proofs = None
    if self._verification_group is not None:
      from vecops._prepare_cache import share_native_verification
      from vecops._build_session import build_frontier

      with build_frontier('native-manifest-verification-group', validate=False):
        shared_proofs = share_native_verification(manifest, *self._verification_group)
    if payload is None:return None
    try:
      from vecops._prepare_cache import NativeManifestInUse, load_native_manifest, restore_requests
      from vecops.graph import ExecutionGraph
      if payload['discovery_version'] != 5:
        raise ValueError('unsupported discovery cache version')
      if manifest is not None and getattr(self.cache, 'runtime_installation', None):
        from vecops._build_session import build_frontier
        try:
          with build_frontier('native-manifest-load', validate=False, requests=manifest['requests']):
            self.native_manifest = (load_native_manifest(
                payload['requests'], manifest, shared_proofs=shared_proofs), manifest['requests'])
        except NativeManifestInUse as error:
          self.native_manifest_reason = str(error)
      if self.native_manifest is not None:
        self.regions.restore(payload['regions'], self.model, registrations=self.native_manifest[0])
      else:
        restore_requests(collector,payload['requests'])
        self.regions.restore(payload['regions'],self.model)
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
        if not full_key.startswith(self.key+'-full-rows-'):raise ValueError('full graph cache key mismatch')
        def load_full():
          from ._template_ir import load_graph
          full=self.cache.load(full_key)
          if full is None:raise ValueError('full discovery graph cache unavailable')
          if full_key != self.key+'-full-rows-'+self.cache.loaded_entry[1]:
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
    except (ValueError,TypeError,KeyError,AttributeError,RuntimeError,OSError,ImportError) as error:
      self.read_status='rejected'
      self.reason='discovery template rejected: '+str(error)
      self.discard(collector)
      return None

  def discard(self, collector):
    self.hit=False
    collector._requests.clear()
    collector.graph_dependencies.clear()
    self.regions.discard_restore()
    self.native_manifest = None
    self.planning_graph=self.graph_loader=self.planning_graph_loader=None

  def save(self, collector, graph):
    if self.key is None:return
    try:
      from vecops._prepare_cache import export_native_manifest, export_requests
      payload=dict(discovery_version=5,requests=export_requests(collector),
          regions=self.regions.export(self.model))
      if getattr(self.cache, 'runtime_installation', None):
        try:
          payload['native_manifest'] = export_native_manifest(collector, payload['requests'])
        except (ValueError, TypeError, KeyError, AttributeError, RuntimeError, OSError, ImportError) as error:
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
                native_manifest=self.native_manifest is not None, native_manifest_reason=self.native_manifest_reason,
                writes=0 if self.cache is None else self.cache.writes)
