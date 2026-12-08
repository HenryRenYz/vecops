# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Address-free, job-wide inputs to the native transfer planner."""
from functools import lru_cache
import os
from pathlib import Path
import re
import tomllib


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


def _network_template(graph):
  """Read line rates and group counts from the instantiated MemoryRuntime."""
  per_die = {}
  for pool in graph.get('pools', ()):
    match = re.fullmatch(r'(.+/socket\[\d+\]/die\[\d+\])/cpu\[(\d+)\]/[^/]+', pool['id'])
    if match:
      per_die.setdefault(match[1], set()).add(int(match[2]))
  ports = {}
  rates = {'tx': [], 'rx': []}
  for resource in graph.get('resources', ()):
    match = re.fullmatch(r'(.+/socket\[\d+\]/die\[\d+\])/roce_port\[(\d+)\]/roce_(tx|rx)', resource['id'])
    if match:
      ports.setdefault(match[1], set()).add(int(match[2]))
      if resource.get('bandwidth'):
        rates[match[3]].append(resource['bandwidth'])
  package_counts = {}
  for die in per_die:
    package = die.rsplit('/', 1)[0]
    package_counts[package] = package_counts.get(package, 0) + 1
  return (min(map(len, per_die.values()), default=0),
          min(package_counts.values(), default=0),
          min(map(len, ports.values()), default=0),
          min(rates['tx'], default=float('inf')), min(rates['rx'], default=float('inf')))


@lru_cache(maxsize=4)
def _physical_topology(sysfs, hardware_file, template):
  """Observe CPU NUMA/die and active RoCE ports; keep PCI identity opaque."""
  hardware = {}
  if hardware_file:
    with Path(hardware_file).open('rb') as stream:
      hardware = tomllib.load(stream)
  system = sysfs / 'devices/system'
  locations, cpus_by_node = {}, {}
  for path in sorted((system / 'node').glob('node[0-9]*')):
    numa = int(path.name[4:])
    cpus = tuple(_cpus(_text(path / 'cpulist')))
    if not cpus:
      continue
    path = system / 'cpu' / f'cpu{cpus[0]}' / 'topology'
    package = _number(path / 'physical_package_id')
    die = _number(path / 'die_id')
    locations[numa], cpus_by_node[numa] = (package, die, numa), cpus

  # The flat template orders CPU groups by first CPU within each die. Use
  # that verified incidence if sysfs describes only packages on this host.
  per_die, dies_per_package, port_count, tx_rate, rx_rate = template
  group = hardware.get('agents', {}).get('cpu', {})
  if group.get('per') == 'die':
    per_die = group.get('count', per_die)
  dies_per_package = hardware.get('groups', {}).get('die', {}).get('count', dies_per_package)
  if per_die and dies_per_package:
    packages = {location[0] for location in locations.values()}
    for package in sorted(packages - {-1}):
      nodes = sorted((node for node in locations if locations[node][0] == package),
                     key=lambda node: cpus_by_node[node][0])
      dies = {locations[node][1] for node in nodes} - {-1}
      if len(nodes) == per_die * dies_per_package and len(dies) < dies_per_package:
        for index, node in enumerate(nodes):
          locations[node] = (package, index // per_die, node)

  port_template = hardware.get('groups', {}).get('roce_port', {})
  resource_template = hardware.get('resources', {})
  tx_rate = resource_template.get('roce_tx', {}).get('bandwidth', tx_rate)
  rx_rate = resource_template.get('roce_rx', {}).get('bandwidth', rx_rate)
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
      key = f'{device.name}/{port.name}'
      binding = ports.setdefault(key, {
          'id': key, 'location': location, 'net_devices': [],
          'tx': min(observed, tx_rate), 'rx': min(observed, rx_rate)})
      netdevs = {_text(path) for path in (port / 'gid_attrs/ndevs').glob('*')}
      binding['net_devices'].extend(sorted({f'{rdma.name}:{port.name}', rdma.name} | (netdevs - {''})))
  count = port_template.get('count') if port_template.get('per') == 'die' else port_count
  if count:
    # Do not treat a partial discovery, rail renumbering or missing NUMA
    # binding as confirming the machine-template port placement.
    host_dies = {location[:2] for location in locations.values() if min(location[:2]) >= 0}
    discovered = [port['location'][:2] for port in ports.values()]
    if set(discovered) != host_dies or any(discovered.count(die) != count for die in host_dies):
      ports = {}
  return locations, cpus_by_node, list(ports.values())


def local_transfer_facts(comm_cpu, rank_facts=None, *, sysfs=Path('/sys')):
  # Direct Runtime.open(hardware=...) configurations need not export the
  # filename. The graph is the identity receipt in either case.
  template = _network_template(rank_facts['graph'] if rank_facts else {})
  locations, cpus_by_node, ports = _physical_topology(
      sysfs, os.environ.get('VECOPS_MEMORY_HARDWARE') if not rank_facts else None, template)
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
  selector = os.environ.get('UCX_NET_DEVICES', 'all')
  if selector != 'all':
    names = set(selector.split(','))
    selected = [port for port in ports if names.intersection(port['net_devices'])]
    if set().union(*(set(port['net_devices']) for port in selected)) >= names:
      ports = selected
    else:
      # A selector containing an unrecognized device cannot certify a RoCE
      # port scope. In particular, a netdev for management is not a RoCE rail.
      ports = []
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
