#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Paired coherent SHM replay on the CPUs actually granted to this process."""
import argparse
from contextlib import suppress
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import subprocess
import tomllib


def cpus(text):
    result = set()
    for item in text.strip().split(','):
        if item:
            a, _, b = item.partition('-')
            result.update(range(int(a), int(b or a) + 1))
    return result


def placements(workers, ranks, view):
    allowed = os.sched_getaffinity(0)
    nodes = []
    for p in sorted(Path('/sys/devices/system/node').glob('node[0-9]*'), key=lambda p: int(p.name[4:])):
        node = int(p.name[4:])
        eligible = []
        siblings = set()
        for cpu in sorted(allowed & cpus((p/'cpulist').read_text())):
            leader = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list').read_text()
            if leader not in siblings:
                eligible.append(cpu)
                siblings.add(leader)
        if len(eligible) >= workers:
            fallback = Path(f'/sys/devices/system/cpu/cpu{eligible[0]}/topology')
            package = int((fallback/'physical_package_id').read_text())
            die = int((fallback/'die_id').read_text()) if (fallback/'die_id').is_file() else -1
            nodes.append((node, eligible, view.get(node, (package,die,node))))
    nodes.sort(key=lambda row: row[2])
    if len(nodes) >= ranks:
        return [(node, cpus[:workers], path) for node,cpus,path in nodes[:ranks]]
    if len(nodes)==1 and len(nodes[0][1])>=ranks*workers:
        node, eligible, path=nodes[0]
        return [(node,eligible[i*workers:(i+1)*workers],path) for i in range(ranks)]
    raise ValueError(f'cannot bind {ranks} ranks of {workers} physical cores')


def partitions(pin):
    result = []
    for depth in range(1,max(len(p[2]) for p in pin)+1):
        ids = {}
        level = [ids.setdefault(path[:depth],len(ids)) for _,_,path in pin]
        if len(ids)>1 and (not result or result[-1]!=level):
            result.append(level)
    return result or [[0]*len(pin)]


def percentile(values, q):
    values=sorted(values)
    return values[round((len(values)-1)*q)]


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def execute(binary,out,route,size,events,pin,policy,compute,threshold,environment,timeout):
    out.mkdir()
    placement = out/'placement.txt'
    placement.write_text(''.join(f'{node} {",".join(map(str,eligible))}\n' for node,eligible,_ in pin))
    layout=out/'layout.txt'
    levels=partitions(pin)
    fields=('partition','min_remote_peers','min_lane_pressure','push_min_bytes','push_max_bytes',
            'push_wave_peers','pull_min_bytes','pull_lane_numerator','pull_lane_denominator')
    with layout.open('w') as f:
        print(len(levels),file=f)
        for level in levels:
            print(*level,file=f)
        if policy:
            print(*(policy.get(key, 0) for key in fields),
                  json.dumps(policy.get('fabric_rule', '')), int(policy.get('staged', False)),
                  json.dumps(policy.get('payload_service_rule', '')),file=f)
    timeline=out/'timeline.txt'
    with timeline.open('w') as f:
        for r in range(len(pin)):
            for event in events[:3]+events:
                arrival,begin,end=event['windows'][r%len(event['windows'])]
                print(arrival,begin if compute else 0,end if compute else 0,file=f)
    with (out/'run.log').open('w') as log:
        command=[binary,route,str(size),str(len(events)),placement,timeline,layout,out]
        with subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,
                              start_new_session=True,env=environment) as process:
            try:
                status=process.wait(timeout=timeout)
            except (subprocess.TimeoutExpired,KeyboardInterrupt):
                with suppress(ProcessLookupError):
                    os.killpg(process.pid,signal.SIGKILL)
                raise
            if status:
                raise subprocess.CalledProcessError(status,command)
    samples=[rows(out/f'rank-{r}.csv') for r in range(len(pin))]
    receipt=[rows(out/f'route-{r}.csv')[0] for r in range(len(pin))]
    expected=0 if route in ('barrier','p2p') else len(pin)**2*size*(len(events)+3)*(2 if route=='staged' else 1)
    if sum(int(r['copy_bytes']) for r in receipt)!=expected:
        raise ValueError(f'wrong copy volume in {out}')
    if route=='p2p' and any(sum(int(r[key]) for r in receipt)!=size*(len(events)+3)
                            for key in ('p2p_send_bytes','p2p_receive_bytes')):
        raise ValueError(f'wrong point-to-point wire volume in {out}')
    records=[]
    for event,participants in zip(events,zip(*samples,strict=True),strict=True):
        endpoints=participants[:2] if route=='p2p' else participants
        first=min(int(r['enter_ns']) for r in endpoints)
        last=max(int(r['enter_ns']) for r in endpoints)
        finish=max(int(r['end_ns']) for r in endpoints)
        overlap_start,overlap_end=(last,finish) if route=='p2p' else (first,last)
        overlap=max(max(0,min(overlap_end,int(r['work_end']))-max(overlap_start,int(r['work_begin'])))
                    for r in participants)
        records.append(dict(id=event['id'],skew_us=(last-first)/1000,after_last_us=(finish-last)/1000,
                            end_to_end_us=(finish-first)/1000,compute_overlap_us=overlap/1000))
    with (out/'rounds.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    result={key:{str(q):percentile([row[key] for row in records],q) for q in (.5,.95)}
            for key in ('skew_us','after_last_us','end_to_end_us')}
    result.update(slow=sum(r['after_last_us']>=threshold for r in records),
                  overlaps=sum(r['compute_overlap_us']>0 for r in records),
                  threshold_us=threshold,samples=len(records),copy_lanes=[int(r['copy_lanes']) for r in receipt],
                  waves=max(int(r['waves']) for r in receipt))
    return result


def cases(trace, mode):
    grid,t12,t25=trace['evoformer']
    if mode=='diffusion':
        for row in trace['diffusion']:
            yield row['case'],'p2p',row['bytes'],row['events'],True,20_000
        return
    if mode=='smoke':
        yield 'small','push',65536,None,False,20_000
        yield 'small','pull',65536,None,False,20_000
        yield 'small','staged',65536,None,False,20_000
        yield 'sync','barrier',1,None,False,20_000
        return
    yield 'sync','barrier',1,None,False,20_000
    yield 'small','push',1179648,None,False,20_000
    yield 'small','pull',1179648,None,False,20_000
    yield 'grid','push',grid['bytes'],None,False,20_000
    yield 'grid','push',grid['bytes'],grid['events'],True,20_000
    yield 't12','pull',t12['bytes'],None,False,40_000
    yield 't12','pull',t12['bytes'],t12['events'],True,40_000
    yield 't25','pull',t25['bytes'],None,False,80_000
    if mode=='full':
        yield 'grid','pull',grid['bytes'],grid['events'],True,20_000
        yield 't25','pull',t25['bytes'],t25['events'],True,80_000
        yield 't12','staged',t12['bytes'],t12['events'],True,40_000


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline',type=lambda s: Path(s).resolve())
    p.add_argument('candidate',type=lambda s: Path(s).resolve())
    p.add_argument('out',type=Path)
    p.add_argument('--trace',type=Path,required=True)
    p.add_argument('--ranks',nargs='+',type=int,required=True)
    p.add_argument('--workers',type=int,required=True)
    p.add_argument('--topology-tool',type=lambda s: Path(s).resolve())
    p.add_argument('--topology-profile',default='-')
    p.add_argument('--calibration',type=Path)
    p.add_argument('--hardware',type=lambda s: Path(s).resolve())
    p.add_argument('--linux-backend',choices=('lx2_flat',))
    p.add_argument('--mode',choices=('smoke','primary','full','diffusion'),default='primary')
    p.add_argument('--case',action='append',help='run only matching case:route labels')
    p.add_argument('--blocks',type=int,default=3)
    p.add_argument('--rounds',type=int,default=39)
    p.add_argument('--timeout',type=int,default=180,help='maximum seconds per launch')
    p.add_argument('--attempts',type=int,default=1,help='maximum launches per arm after process failures')
    a=p.parse_args()
    if min(a.blocks,a.workers,a.timeout,a.attempts,*a.ranks)<1 or a.rounds<3:
        p.error('positive widths, blocks and ranks and at least three rounds are required')
    if a.linux_backend and not a.hardware:
        p.error('--linux-backend requires --hardware')
    view={}
    if a.topology_tool:
        topo=subprocess.check_output([a.topology_tool,a.topology_profile],text=True)
        for line in topo.splitlines():
            node,*path=map(int,line.split())
            view[node]=tuple(path)
    with a.trace.open() as f:
        trace=json.load(f)
    policy=None
    if a.calibration:
        with a.calibration.open('rb') as f:
            data=tomllib.load(f)
            policy=data.get('communication',data)['all_to_all']
    environment=os.environ.copy()
    if a.hardware:
        environment['VECOPS_BENCH_HARDWARE']=str(a.hardware)
    if a.linux_backend:
        environment['VECOPS_BENCH_LINUX_BACKEND']=a.linux_backend
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'inputs.sha256').write_text(''.join(f'{sha256(f.read_bytes()).hexdigest()}  {f}\n'
        for f in (a.baseline,a.candidate,a.trace,a.calibration,a.topology_tool,a.hardware) if f is not None))
    with (a.out/'matrix.jsonl').open('w') as log:
        for ranks in a.ranks:
            pin=placements(a.workers,ranks,view)
            for name,route,size,timeline,compute,threshold in cases(trace,a.mode):
                if a.case and f'{name}:{route}' not in a.case:
                    continue
                case_pin=pin
                if route=='p2p':
                    ordered=next(row['numa'] for row in trace['diffusion'] if row['case']==name)
                    by_node={row[0]:row for row in pin}
                    if len(ordered)==len(by_node)==len(pin) and set(ordered)==set(by_node):
                        case_pin=[by_node[node] for node in ordered]
                events=timeline or [dict(id=i,windows=[[0,0,0]]) for i in range(a.rounds)]
                for block in range(a.blocks):
                    arms=[('baseline',a.baseline,None),('candidate',a.candidate,policy)]
                    for variant,binary,tuning in arms[::(-1 if block%2 else 1)]:
                        key=f'r{ranks}-{name}-{route}-compute{int(compute)}-{block}-{variant}'
                        for attempt in range(a.attempts):
                            run=key if not attempt else f'{key}-retry{attempt}'
                            print(run,flush=True)
                            try:
                                result=execute(binary,a.out/run,route,size,events,case_pin,tuning,
                                               compute,threshold,environment,a.timeout)
                            except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as error:
                                with (a.out/'failed-launches.log').open('a') as failures:
                                    print(run, type(error).__name__, str(error),file=failures)
                                if attempt+1==a.attempts:
                                    raise
                            else:
                                break
                        print(json.dumps(dict(path=run,ranks=ranks,workers=a.workers,block=block,
                            case=name,route=route,bytes=size,compute=compute,variant=variant,**result)),
                            file=log,flush=True)


if __name__=='__main__':
    main()
