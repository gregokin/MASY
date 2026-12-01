"""Read completed diagnostic-frame metadata to measure wind block wall times.

Does not inspect or alter simulation arrays, processes, forcing or clocks.
The first block of each period includes executor startup, which is labelled.
"""
from pathlib import Path
import hashlib
import json
import os
import signal
import time

T=Path(__file__).resolve().parent
R=T/'full_wind_01_LOCAL_ONLY'
H=R/'model/surface_history_LOCAL_ONLY'
OUT=T/'wind_block_timings_LOCAL_ONLY.json'
stop=False


def halt(sig,frame):
    global stop
    stop=True


for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):signal.signal(sig,halt)
own_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
last_count=-1
state=None
try:
    while not stop:
        if hashlib.sha256(Path(__file__).read_bytes()).hexdigest()!=own_sha:
            raise RuntimeError('timing monitor source changed')
        ended=(R/'exit.json').exists()
        index=H/'index.jsonl'
        rows=[]
        if index.exists():
            raw=index.read_bytes()
            # A writer may be appending the last line; accept complete lines only.
            for line in raw.split(b'\n')[:-1]:
                if line:rows.append(json.loads(line))
        periods={};boundary=None;timings=[]
        for row in rows:
            path=H/row['file']
            if (row['file']!=f"frame_{row['index']:06d}.npz" or path.is_symlink()):
                raise RuntimeError('unexpected diagnostic frame path')
            wall_ns=path.stat().st_mtime_ns
            if row['phase'] in ('initial','boundary'):
                boundary=(float(row['physical_time_s']),wall_ns)
                if row['phase']=='initial':
                    # Initial boundary inspection/source checks precede transport.
                    f=R/'model/boundary_initial_LOCAL_ONLY.npz'
                    if f.exists():boundary=(boundary[0],f.stat().st_mtime_ns)
            if row['phase']!='wind_block':continue
            event=row['event_id'];old=periods.get(event,boundary)
            if old is None:raise RuntimeError('wind frame has no preceding accepted boundary')
            start,then=old;end=float(row['physical_time_s'])
            if end<=start or wall_ns<=then:raise RuntimeError('nonpositive wind interval')
            first=event not in periods
            dt=(wall_ns-then)/1e9
            timing=dict(event_id=event,block_index=sum(t['event_id']==event for t in timings),
                native_start_s=start,native_end_s=end,native_duration_s=end-start,wall_s=dt,
                wall_s_per_native_s=dt/(end-start),startup_inclusive=first,
                completion_wall_ns=wall_ns)
            timings.append(timing);periods[event]=(end,wall_ns)
        state=dict(schema='masy.wind_block_wall_timings.v1',pid=os.getpid(),
            source_sha256=own_sha,measured_completed_blocks=len(timings),timings=timings,
            observation='Frame-file modification times after complete native blocks; first block includes startup; no within-block clock is inferred.',
            worker_exit_record_present=ended,monitor_running=not(stop or ended))
        if len(timings)>=2:
            state['latest_block_speedup_vs_first']=timings[0]['wall_s_per_native_s']/timings[-1]['wall_s_per_native_s']
        tmp=OUT.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(OUT)
        if len(timings)!=last_count:
            print(json.dumps(dict(completed_blocks=len(timings),latest=None if not timings else timings[-1])),flush=True)
            last_count=len(timings)
        if ended:break
        time.sleep(5)

finally:
    if state is not None:
        state['monitor_running']=False
        tmp=OUT.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(OUT)
