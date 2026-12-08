# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT

from vecops.distributed._transfer_topology import local_transfer_facts, transfer_model_inputs


def _write(path, value):
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(value)


def _roce_port(sysfs, device, numa, pci, rate='200'):
  device_path = sysfs / f'bus/pci/devices/{pci}'
  _write(device_path / 'numa_node', str(numa))
  port = sysfs / f'class/infiniband/{device}/ports/1'
  _write(port / 'link_layer', 'Ethernet')
  _write(port / 'state', '4: ACTIVE')
  _write(port / 'rate', f'{rate} Gb/sec (4X HDR)')
  (port.parent.parent / 'device').symlink_to(device_path)


def test_pci_identity_is_observed_without_device_order(tmp_path, monkeypatch):
  sysfs = tmp_path / 'sys'
  for numa, cpu in ((3, 11), (7, 93)):
    _write(sysfs / f'devices/system/node/node{numa}/cpulist', str(cpu))
    _write(sysfs / f'devices/system/cpu/cpu{cpu}/topology/physical_package_id', str(numa))
    _write(sysfs / f'devices/system/cpu/cpu{cpu}/topology/die_id', '0')
  for device, numa, pci in (('roceroh0', 7, '0040:71:00.0'),
                            ('roceroh3', 3, '0040:91:00.0')):
    _roce_port(sysfs, device, numa, pci)
  monkeypatch.delenv('VECOPS_MEMORY_HARDWARE', raising=False)
  monkeypatch.setenv('UCX_NET_DEVICES', 'roceroh3:1')
  facts = local_transfer_facts(11, sysfs=sysfs)
  assert facts['location'] == (3, 0, 3)
  assert facts['compute_socket'] == facts['snapshot_socket'] == -1
  worker_facts = {'graph': {}, 'payload_cpu_numa': 7, 'compute_cpus': [11, 93]}
  worker_placement = local_transfer_facts(11, worker_facts, sysfs=sysfs)
  assert worker_placement['snapshot_socket'] == 7
  assert worker_placement['compute_socket'] == -1
  worker_facts['compute_cpus'] = [93]
  assert local_transfer_facts(11, worker_facts, sysfs=sysfs)['compute_socket'] == 7
  assert [(port['id'], port['location'], port['tx']) for port in facts['ports']] == [
      ('0040:91:00.0/1', (3, 0, 3), 25e9 / (1 << 30))]
  monkeypatch.setenv('UCX_NET_DEVICES', 'unverified_netdev')
  assert local_transfer_facts(11, sysfs=sysfs)['ports'] == []


def test_flat_instance_ports_use_observed_affinity_and_hardware_line_rate(tmp_path, monkeypatch):
  sysfs = tmp_path / 'sys'
  graph = {'pools': [], 'resources': []}
  rate = 25e9 / (1 << 30)
  for numa in range(16):
    socket, die, group = numa // 8, numa % 8 // 4, numa % 4
    cpu = numa * 38
    _write(sysfs / f'devices/system/node/node{numa}/cpulist', f'{cpu}-{cpu+37}')
    _write(sysfs / f'devices/system/cpu/cpu{cpu}/topology/physical_package_id', str(socket))
    prefix = f'node[0]/socket[{socket}]/die[{die}]'
    graph['pools'].append({'id': f'{prefix}/cpu[{group}]/hbm[0]'})
    # No sysfs die_id: the instantiated template verifies the group counts.
    if group < 2:
      for kind in ('tx', 'rx'):
        graph['resources'].append({'id': f'{prefix}/roce_port[{group}]/roce_{kind}',
                                   'bandwidth': rate})
      device = f'roceroh{7-(numa//4*2+group)}'
      _roce_port(sysfs, device, numa, f'0040:{numa:02x}:00.0', '400')
  monkeypatch.setenv('UCX_NET_DEVICES', 'all')
  observed = local_transfer_facts(38 * 4, {'graph': graph}, sysfs=sysfs)
  assert observed['location'] == (0, 1, 4)
  assert sum(port['tx'] for port in observed['ports']) == 8 * rate
  assert all(port['tx'] == rate and port['rx'] == rate for port in observed['ports'])
  monkeypatch.setenv('UCX_NET_DEVICES', 'roceroh7:1,roceroh6:1,roceroh5:1,roceroh4:1')
  scoped = local_transfer_facts(38 * 4, {'graph': graph}, sysfs=sysfs)
  assert {port['location'][0] for port in scoped['ports']} == {0}
  assert sum(port['tx'] for port in scoped['ports']) == 4 * rate


def _member(host, socket, active):
  ports = [
      {'id': str(slot), 'location': (slot, 0, slot), 'tx': 20.0, 'rx': 20.0}
      for slot in active]
  return {
      'host': host,
      'transfer': {'location': (socket, 0, socket), 'ports': ports,
                   'snapshot_socket': 1 - socket, 'compute_socket': socket},
      'resources': {'agents': [f'cpu{socket}'], 'accessible_pools': ['p0', 'p1'],
                    'payload_pool': f'p{socket}', 'graph': {
                        'resources': [
                            {'id': 'mem', 'read': 100.0, 'write': 100.0,
                             'sharing': 'read_write', 'kind': 'bandwidth'},
                            {'id': 'socket', 'bandwidth': 32.0,
                             'sharing': 'shared', 'kind': 'bandwidth'}],
                        'pools': [{'id': f'p{i}', 'read_service': 'mem', 'write_service': 'mem'}
                                  for i in (0, 1)],
                        'access': [{'id': f'cpu{socket}->p{i}', 'agent': f'cpu{socket}',
                                    'pool': f'p{i}', 'access': ['read', 'write'],
                                    'read_fabric': [] if i == socket else ['socket'],
                                    'write_fabric': [] if i == socket else ['socket']}
                                   for i in (0, 1)]}}}


def test_opaque_and_scoped_flows_share_port_and_numa_budgets():
  members = [_member('node0', 0, [0, 1]), _member('node1', 0, [0]),
             _member('node0', 1, [0]), _member('node1', 1, [0, 1])]
  locations, resources, paths = transfer_model_inputs(members)
  assert locations == [(0, 0, 0, 0, 1, 0, 'p0'), (1, 0, 0, 0, 1, 0, 'p0'),
                       (0, 1, 0, 1, 0, 1, 'p1'), (1, 1, 0, 1, 0, 1, 'p1')]
  rates = {resource[0]: resource[1] for resource in resources}
  demands = {(src, dst): set(demands) for src, dst, _, demands, *_ in paths}
  assert rates['0/nic-envelope/tx'] == 40
  assert rates['0/nic/0/tx'] == 20
  assert ('0/nic-envelope/tx', 'traffic', 1.0) in demands[0, 1] & demands[2, 1]
  assert ('0/nic/0/tx', 'traffic', 1.0) in demands[2, 1]
  assert ('0/nic/0/tx', 'traffic', 1.0) not in demands[0, 1]
  assert ('0/socket', 'traffic', 1.0) in demands[2, 1]
  assert ('0/socket', 'traffic', 1.0) not in demands[0, 1]
  assert all('/nic' not in resource for resource, *rest in demands[0, 2])
