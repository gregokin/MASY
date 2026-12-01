"""Finish this bounded pair in series after the already supervised wind run.

Owns only children launched here. The existing wind controller retains its own
ownership/limits; this coordinator only observes its immutable exit receipt.
"""
from pathlib import Path
import datetime
import hashlib
import json
import os
import signal
import subprocess
import time

T=Path(__file__).resolve().parent
ROOT=T.parents[2]
W=T/'full_wind_01_LOCAL_ONLY'
N=T/'full_null_01_LOCAL_ONLY'
STATE=T/'pair_pipeline_LOCAL_ONLY.json'
CODE=[T/n for n in ('owned_gpu.py','launch_locked_pair.py','render_pair.py','compare_pair.py',
                   'full_null_command_02.json','pair_inputs_02.json','runtime_01/prepared.json')]
CODE.append(Path(__file__).resolve())
CODE.extend([T/'preprocessing_imports.py',T/'baseline.json'])
_active_lock=json.loads(Path(json.loads((T/'runtime_01/prepared.json').read_text())['lock']['path']).read_text())
CODE.append(Path(_active_lock['objects']['masy']['path'])/'source/src/masy/sequential_movies.py')
hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in CODE}
stop_signal=None
child=None


def stop(sig,frame):
    global stop_signal
    if stop_signal is None:stop_signal=sig


for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):signal.signal(sig,stop)


def publish(stage,**extra):
    stat=Path(f'/proc/{os.getpid()}/stat').read_text().rsplit(')',1)[1].split()
    rec=dict(stage=stage,complete=False,pid=os.getpid(),start_ticks=stat[19],
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_sha256=hashes,
        wind_run=str(W),null_run=str(N),selected_gpu='GPU-b02858c1-29c3-9ea9-33b1-831c33f8cf75',**extra)
    tmp=STATE.with_suffix('.tmp');tmp.write_text(json.dumps(rec,indent=2)+'\n');tmp.replace(STATE)
    print(json.dumps(dict(stage=stage,**extra)),flush=True)


def check():
    if stop_signal is not None:raise RuntimeError('coordinator_'+signal.Signals(stop_signal).name)
    for f,sha in hashes.items():
        if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=sha:raise RuntimeError('coordinator source changed: '+f)


def complete(directory):
    exit_record=json.loads((directory/'exit.json').read_text())
    if exit_record['exit_code']!=0 or not exit_record['reaped'] or exit_record['termination_reason'] is not None:
        raise RuntimeError('scenario controller did not complete: '+str(directory))
    result=json.loads((directory/'model/result.json').read_text())
    if not(result['complete'] and result['physical_complete'] and result['movie_history_complete']):
        raise RuntimeError('scenario result is incomplete: '+str(directory))


def worker_alive(receipt):
    """Only the nested controller's recorded worker; never another reused PID."""
    pid=receipt['pid']
    if type(pid) is not int or pid<=1:raise RuntimeError('invalid worker PID')
    try:fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
    except FileNotFoundError:return False
    if fields[19]!=receipt['start_ticks']:return False
    return fields[0]!='Z'


def stop_nested_controller(proc):
    os.killpg(proc.pid,signal.SIGTERM)
    try:proc.wait(timeout=30);return
    except subprocess.TimeoutExpired:pass
    # Its model is a separate group. Authenticate and stop that worker before
    # any forced controller exit; retain the controller if cleanup is pending.
    receipt=json.loads((N/'launch.json').read_text())
    pid=receipt['pid']
    if worker_alive(receipt):
        fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        if (fields[19]!=receipt['start_ticks'] or int(fields[1])!=proc.pid
                or os.getpgid(pid)!=pid):
            raise RuntimeError('cannot authenticate nested model ownership; controller retained')
        os.killpg(pid,signal.SIGTERM)
        until=time.monotonic()+5
        while worker_alive(receipt) and time.monotonic()<until:time.sleep(.1)
        if worker_alive(receipt):os.killpg(pid,signal.SIGKILL)
        until=time.monotonic()+5
        while worker_alive(receipt) and time.monotonic()<until:time.sleep(.1)
    if worker_alive(receipt):
        publish('controller_cleanup_pending',controller_pid=proc.pid,worker_pid=pid)
        # Do not orphan an uninterruptible model by killing its supervisor.
        # The existing controller keeps ownership and its stop request.
        while proc.poll() is None:time.sleep(1)
    if proc.poll() is None:os.killpg(proc.pid,signal.SIGKILL)
    proc.wait()


def run(cmd,label,limit,environment=None):
    global child
    check();started=time.monotonic()
    with (T/(label+'_LOCAL_ONLY.stdout')).open('xb') as o,(T/(label+'_LOCAL_ONLY.stderr')).open('xb') as e:
        child=subprocess.Popen(cmd,cwd=ROOT,env=environment,stdout=o,stderr=e,start_new_session=True)
        try:
            while child.poll() is None:
                check()
                if time.monotonic()-started>limit:raise RuntimeError(label+' exceeded its finite wall cap')
                try:child.wait(timeout=1)
                except subprocess.TimeoutExpired:pass
            if child.returncode!=0:raise RuntimeError(label+' exited '+str(child.returncode))
        finally:
            if child.poll() is None:
                if label=='null_controller':stop_nested_controller(child)
                else:
                    os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=5)
                    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL)
            child.wait();child=None


try:
    publish('waiting_for_wind',external_wind_controller_owned=False)
    launch=json.loads((W/'launch.json').read_text())
    deadline=datetime.datetime.fromisoformat(launch['utc_start']).timestamp()+launch['limits']['wall_s']+120
    while True:
        check()
        if time.time()>deadline:raise RuntimeError('wind controller exit receipt missing after its declared finite limit')
        try:
            # The existing controller publishes this one receipt just before
            # exiting. A read can overlap its short write; retry a partial JSON.
            json.loads((W/'exit.json').read_text())
            break
        except (FileNotFoundError,json.JSONDecodeError):pass
        time.sleep(2)
    complete(W);check()
    publish('running_null')
    run(['/home/okin/MAPLE/.venv/bin/python','-B',str(T/'owned_gpu.py'),'full_null_01',
        '--command-file',str(T/'full_null_command_02.json'),'--wall-s','144000'],
        'null_controller',144120)
    complete(N);check()
    publish('comparing_exports')
    run(['/home/okin/MAPLE/.venv/bin/python','-B',str(T/'compare_pair.py'),
        str(W/'model/result.json'),str(N/'model/result.json'),
        '--output',str(T/'paired_comparison_01_LOCAL_ONLY')],'comparison',120)
    publish('rendering_movies')
    env={**os.environ,'MPLCONFIGDIR':str(T/'paired_render_cache_LOCAL_ONLY')}
    run(['/home/okin/MAPLE/.venv/bin/python','-B',str(T/'render_pair.py'),
        str(W/'model/surface_history_LOCAL_ONLY'),str(N/'model/surface_history_LOCAL_ONLY'),
        '--output',str(T/'paired_movies_01_LOCAL_ONLY')],'movies',1800,env)
    publish('outputs_ready_for_root_verification',outputs_ready=True,
            comparison=str(T/'paired_comparison_01_LOCAL_ONLY'),movies=str(T/'paired_movies_01_LOCAL_ONLY'))
except BaseException as exc:
    publish('stopped',error_type=type(exc).__name__,error_detail=str(exc)[:1500],outputs_ready=False)
    raise
