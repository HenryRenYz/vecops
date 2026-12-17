# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Address-free, job-wide inputs to the native transfer planner."""
from functools import lru_cache
import json
import os
from pathlib import Path
import re


def _enum(value):
  return value[-1] if isinstance(value, list) else value


def _text(path):
  try:
    return path.read_text().strip()
  except OSError:
    return ''


def _number(path):
  try:
    return int(_text(path))
  except ValueError:
    return -1


def _cpus(text):
  for group in filter(None, text.split(',')):
    first, _, last = group.partition('-')
    yield from range(int(first), int(last or first) + 1)


def transfer_inventory(bindings):
  """Encode verified CPU locations and configured per-port line rates."""
  cpus, ports = [], []
  for binding in bindings:
    labels = binding.labels
    package = int(labels.get('topology_package', labels.get('physical_package', -1)))
    die = int(labels.get('topology_die', labels.get('physical_die', -1)))
    if binding.backend == 'linux_cpu':
      cpus.append((int(labels['os_numa']), package, die, tuple(_cpus(labels['cpus']))))
    elif binding.backend == 'linux_network_template':
      ports.append((package, die, float(labels.get('tx', 'inf')), float(labels.get('rx', 'inf'))))
  return tuple(sorted(cpus)), tuple(sorted(ports))


def _line_limits(network, location):
  candidates = [(tx, rx) for package, die, tx, rx in network if (package, die) == tuple(location[:2])]
  if not candidates:
    return float('inf'), float('inf')
  return min(tx for tx, _ in candidates), min(rx for _, rx in candidates)


def _physical_topology(sysfs, inventory, *, include_network=True):
  """Match observed active RoCE ports to the runtime's verified CPU locations."""
  cpus, templates = inventory
  locations = {numa: (package, die, numa) for numa, package, die, _ in cpus}
  cpus_by_node = {numa: cores for numa, _, _, cores in cpus}

  if not include_network:
    return locations, cpus_by_node, []

  ports = {}
  for rdma in sorted((sysfs / 'class/infiniband').glob('*')):
    device = (rdma / 'device').resolve()
    if not re.fullmatch(r'[\da-fA-F]{4}:[\da-fA-F]{2}:[\da-fA-F]{2}\.[0-7]', device.name):
      continue
    numa = _number(device / 'numa_node')
    location = locations.get(numa, (-1, -1, -1))
    for port in sorted((rdma / 'ports').glob('[0-9]*')):
      if (_text(port / 'link_layer') != 'Ethernet' or
          not _text(port / 'state').startswith('4:')):
        continue
      rate = re.match(r'([0-9]+(?:\.[0-9]+)?) Gb/sec', _text(port / 'rate'))
      if not rate:
        continue
      observed = float(rate[1]) * 1e9 / 8 / (1 << 30)
      tx_rate, rx_rate = _line_limits(templates, location)
      key = f'{device.name}/{port.name}'
      binding = ports.setdefault(key, {
          'id': key, 'location': location, 'net_devices': [],
          'tx': min(observed, tx_rate), 'rx': min(observed, rx_rate)})
      netdevs = {_text(path) for path in (port / 'gid_attrs/ndevs').glob('*')}
      binding['net_devices'].extend(sorted({f'{rdma.name}:{port.name}', rdma.name} | (netdevs - {''})))
  if templates:
    # An unresolved NUMA association or incomplete port count cannot certify
    # a configured network topology. Keep measured bandwidth below line limits.
    expected, discovered = {}, {}
    for package, die, _, _ in templates:
      expected[package, die] = expected.get((package, die), 0) + 1
    for port in ports.values():
      location = port['location'][:2]
      discovered[location] = discovered.get(location, 0) + 1
    if discovered != expected:
      ports = {}
  return locations, cpus_by_node, list(ports.values())


@lru_cache(maxsize=4)
def _roce_plan(path, boot_id):
  document = json.loads(Path(path).read_text())
  if document['version'] != 1:
    raise ValueError('unsupported VecOps RoCE placement record')
  matches = [host for host in document['hosts'].values() if host['boot_id'] == boot_id]
  if len(matches) != 1 or not matches[0]['ports']:
    raise ValueError('VecOps RoCE placement record does not cover this host')
  return matches[0]


def _planned_ports(path, locations, rank_facts):
  host = _roce_plan(path, Path('/proc/sys/kernel/random/boot_id').read_text().strip())
  for name, expected in host['env'].items():
    if os.environ.get(name) != expected:
      raise ValueError(f'Effective {name} does not match the verified job RoCE policy')
  _, templates = rank_facts.get('topology', ((), ())) if rank_facts else ((), ())
  ports = []
  for port in host['ports']:
    location = locations.get(port['numa'], (-1, -1, -1))
    tx, rx = _line_limits(templates, location)
    rate = port['gbps'] * 1e9 / 8 / (1 << 30)
    ports.append({'id': f"{port['pci']}/{port['device'].split(':')[-1]}",
                  'location': location, 'net_devices': [port['device']],
                  'tx': min(rate, tx), 'rx': min(rate, rx)})
  return ports


def local_transfer_facts(comm_cpu, rank_facts=None, *, sysfs=Path('/sys'), inventory=None):
  # Direct Runtime.open(hardware=...) configurations need not export the
  # filename. The graph is the identity receipt in either case.
  plan = os.environ.get('VECOPS_COMM_ROCE_PLAN')
  if inventory is None:
    topology = rank_facts.get('topology', ((), ())) if rank_facts else ((), ())
    inventory = _physical_topology(sysfs, topology, include_network=not plan)
  locations, cpus_by_node, ports = inventory
  allowed = os.sched_getaffinity(0)
  candidates = [locations[numa] for numa, cpus in cpus_by_node.items()
                if allowed.intersection(cpus)]
  if comm_cpu >= 0:
    assigned = [locations[numa] for numa, cpus in cpus_by_node.items() if comm_cpu in cpus]
  else:
    assigned = candidates
  location = assigned[0] if len(assigned) == 1 else (-1, -1, -1)
  workers = set(rank_facts.get('compute_cpus', ())) if rank_facts else set()
  packages = {locations[node][0] for node, cpus in cpus_by_node.items() if workers.intersection(cpus)}
  covered = set().union(*(workers.intersection(cpus) for cpus in cpus_by_node.values()))
  compute_socket = next(iter(packages)) if covered == workers and len(packages) == 1 else -1
  payload_cpu = rank_facts.get('payload_cpu_numa', -1) if rank_facts else -1
  snapshot_socket = locations.get(payload_cpu, (-1, -1, -1))[0]
  if plan:
    ports = _planned_ports(plan, locations, rank_facts)
  else:
    # A manual TCP or mixed-transport launch cannot certify a RoCE path.
    transports = set(os.environ.get('UCX_TLS', '').split(','))
    if 'tcp' in transports or os.environ.get('OMPI_MCA_pml', 'ucx') != 'ucx':
      ports = []
    selector = os.environ.get('UCX_NET_DEVICES', 'all')
    if selector != 'all':
      names = set(selector.split(','))
      selected = [port for port in ports if names.intersection(port['net_devices'])]
      ports = selected if set().union(*(set(port['net_devices']) for port in selected)) >= names else []
  return {'location': location, 'ports': ports, 'compute_socket': compute_socket,
          'snapshot_socket': snapshot_socket}


def transfer_model_inputs(members):
  """Build one deterministic resource projection; never select a physical rail."""
  hosts, locations, resources, paths = {}, [], {}, []
  for member in members:
    host = hosts.setdefault(member['host'], len(hosts))
    facts = member['transfer']
    locations.append((host, *facts['location'], facts.get('snapshot_socket', -1),
                      facts.get('compute_socket', -1), member['resources']['payload_pool']))
    for resource in member['resources']['graph']['resources']:
      if _enum(resource.get('kind')) != 'bandwidth' or '/roce_port[' in resource['id']:
        continue
      key = f"{host}/{resource['id']}"
      fact = (key, resource.get('bandwidth'), resource.get('read'), resource.get('write'),
              _enum(resource['sharing']))
      if resources.setdefault(key, fact) != fact:
        raise ValueError(f'inconsistent communication resource {key}')
  pools = [{pool['id']: pool for pool in member['resources']['graph']['pools']}
           for member in members]
  access = [_access_by_pool(member['resources']) for member in members]
  physical_ports = {}
  for rank, (host, *_) in enumerate(locations):
    inventory = physical_ports.setdefault(host, {})
    for port in members[rank]['transfer']['ports']:
      previous = inventory.setdefault(port['id'], port)
      if (previous['location'], previous['tx'], previous['rx']) != (
          port['location'], port['tx'], port['rx']):
        raise ValueError(f'inconsistent communication NIC {host}/{port["id"]}')
  port_costs = _network_costs(members, locations, physical_ports, resources)
  for source, member in enumerate(members):
    source_pool = member['resources']['payload_pool']
    for target, receiver in enumerate(members):
      dest_pool = receiver['resources']['payload_pool']
      same_host = locations[source][0] == locations[target][0]
      sender = target if same_host else source
      read = _memory_cost(locations[sender][0], access[sender].get(source_pool),
                          pools[source].get(source_pool), 'read', resources, cpu=same_host)
      write = _memory_cost(locations[target][0], access[target].get(dest_pool),
                           pools[target].get(dest_pool), 'write', resources, cpu=same_host)
      demands = [*read, *write]
      if not same_host:
        tx, rx = port_costs[source, 'tx'], port_costs[target, 'rx']
        if not tx or not rx:
          continue
        demands.extend((*tx, *rx))
        demands.extend(_mandatory_nic_fabric(source, source_pool, 'read', members, locations, access))
        demands.extend(_mandatory_nic_fabric(target, dest_pool, 'write', members, locations, access))
      if read and write:
        if same_host:
          local_read = _memory_cost(locations[target][0], access[target].get(dest_pool),
                                    pools[target].get(dest_pool), 'read', resources, cpu=True)
          paths.append((source, target, 0.0, demands, source_pool, dest_pool, read, local_read))
        else:
          paths.append((source, target, 0.0, demands, '', '', [], []))
  return locations, list(resources.values()), paths


def _network_costs(members, locations, physical_ports, resources):
  port_sets = [frozenset(port['id'] for port in member['transfer']['ports']) for member in members]
  hosts = [location[0] for location in locations]
  budgets, result = {}, {}
  for host, ports in physical_ports.items():
    scopes = {port_sets[rank] for rank, location in enumerate(hosts)
              if location == host and port_sets[rank]}
    if not scopes:
      continue
    # This is a capacity envelope, not a claim that MPI stripes by rate.
    # Every flow with a feasible set contained by a scope charges that same
    # budget. All scopes share the whole-host envelope. Include overlapping
    # scopes' unions to constrain shared-port oversubscription.
    shared = {left | right for left in scopes for right in scopes if left & right}
    for scope in sorted(scopes | shared | {frozenset(ports)}, key=lambda scope: sorted(scope)):
      for direction in ('tx', 'rx'):
        if scope == ports.keys():
          key = f'{host}/nic-envelope/{direction}'
        elif len(scope) == 1:
          key = f'{host}/nic/{next(iter(scope))}/{direction}'
        else:
          key = f'{host}/nic-scope/{";".join(sorted(scope))}/{direction}'
        capacity = sum(ports[port][direction] for port in sorted(scope))
        resources[key] = (key, capacity, None, None, 'shared')
        budgets.setdefault((host, direction), []).append((scope, key))
  for rank, host in enumerate(hosts):
    for direction in ('tx', 'rx'):
      result[rank, direction] = [(key, 'traffic', 1.0)
          for scope, key in budgets.get((host, direction), ()) if port_sets[rank] and port_sets[rank] <= scope]
  return result


def _mandatory_nic_fabric(rank, pool, service, members, locations, access):
  ports = members[rank]['transfer']['ports']
  host = locations[rank][0]
  fabrics = []
  for port in ports:
    attachment = tuple(port['location'])
    # Use only topology incidence, not the CPU core bandwidth of the proxy
    # access edge. If any selectable port has an unknown path then there is
    # no proved common path constraint from this projection.
    anchors = [candidate for candidate, location in enumerate(locations)
               if location[0] == host and location[1:3] == attachment[:2]
               and min(attachment[:2]) >= 0 and pool in access[candidate]]
    if not anchors:
      return []
    anchor = min(anchors, key=lambda i: (locations[i][3] != attachment[2], i))
    fabrics.append(set(access[anchor][pool][f'{service}_fabric']))
  return [(f'{host}/{key}', 'traffic', 1.0) for key in sorted(set.intersection(*fabrics))]


def _access_by_pool(facts):
  if len(facts['agents']) != 1:
    return {}
  return {edge['pool']: edge for edge in facts['graph']['access']
          if edge['agent'] == facts['agents'][0] and edge['pool'] in facts['accessible_pools']}


def _memory_cost(host, edge, pool, service, resources, *, cpu):
  if not edge or not pool or service not in [_enum(mode) for mode in edge['access']]:
    return []
  result = []
  if budget := edge.get(f'{service}_service') or pool.get(f'{service}_service'):
    result.append((f'{host}/{budget}', service, 1.0))
  if cpu:
    result.extend((f'{host}/{key}', 'traffic', 1.0) for key in edge[f'{service}_fabric'])
    if rate := (edge.get('bandwidth') or {}).get(service):
      key = f"{host}/path/{edge['id']}/{service}"
      resources[key] = (key, rate, None, None, 'shared')
      result.append((key, 'traffic', 1.0))
  return result
