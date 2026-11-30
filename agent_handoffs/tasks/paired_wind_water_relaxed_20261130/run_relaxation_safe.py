"""Bounded CPU controller with signal-safe ownership and truthful exit receipts."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import resource
import signal
import subprocess
import time

T=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('attempt');p.add_argument('--signal-self-test',action='store_true');a=p.parse_args()
R=T/('full_relaxation_'+a.attempt+'_LOCAL_ONLY');R.mkdir()
for x in ('tmp','cache'):(R/x).mkdir()
cmd=['/home/okin/MAPLE/.venv/bin/python','-I','-B',str(T/'relax_full_worker.py'),str(R)]
if a.signal_self_test:cmd=['/home/okin/MAPLE/.venv/bin/python','-I','-B','-c','import time;time.sleep(20)']
env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
    'TMPDIR':str(R/'tmp'),'XDG_CACHE_HOME':str(R/'cache'),'MPLCONFIGDIR':str(R/'cache')}
def limits():
    resource.setrlimit(resource.RLIMIT_CPU,(3600,3610));resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    resource.setrlimit(resource.RLIMIT_FSIZE,(512<<20,512<<20))
stop_signal=None
def stop(signum,frame):
    global stop_signal
    if stop_signal is None:stop_signal=signum
for sig in (signal.SIGTERM,signal.SIGHUP,signal.SIGINT):signal.signal(sig,stop)
rec=dict(command=cmd,utc_start=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    scope='CPU native avalanche preprocessing only; no GPU or coupled simulation',
    source_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in
        (Path(__file__).resolve(),T/'relax_full_worker.py',T/'accepted_source/avalanche_initialization.py')},
    limits=dict(cpu_s=3600,wall_s=3660,rss_bytes_polled=3<<30,rss_poll_interval_s=1,file_bytes=512<<20),
    signal_self_test=a.signal_self_test)
shutil_source=Path(__file__).read_bytes();(R/'controller_source.py').write_bytes(shutil_source)
start=time.monotonic();reason=None;peak=0;child=None;code=None
try:
    with (R/'stdout_LOCAL_ONLY.log').open('xb') as out,(R/'stderr_LOCAL_ONLY.log').open('xb') as err:
        # The try owns the entire spawn, metadata publication, supervision and cleanup.
        # Handlers only set a flag, so they cannot interrupt assignment after a successful fork.
        child=subprocess.Popen(cmd,cwd=R,env=env,stdout=out,stderr=err,start_new_session=True,preexec_fn=limits)
        rec.update(pid=child.pid,start_ticks=Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19])
        (R/'launch.json').write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps(rec),flush=True)
        if a.signal_self_test:os.kill(os.getpid(),signal.SIGTERM)
        while child.poll() is None:
            if stop_signal is not None:reason='controller_'+signal.Signals(stop_signal).name;break
            if time.monotonic()-start>3660:reason='wall_limit';break
            try:
                lines=Path(f'/proc/{child.pid}/status').read_text().splitlines()
                rss=int(next(x for x in lines if x.startswith('VmRSS:')).split()[1])*1024;peak=max(peak,rss)
                if rss>3<<30:reason='polled_rss_limit';break
            except (FileNotFoundError,StopIteration):pass
            if max((R/'stdout_LOCAL_ONLY.log').stat().st_size,(R/'stderr_LOCAL_ONLY.log').stat().st_size)>4<<20:
                reason='log_limit';break
            try:child.wait(timeout=1)
            except subprocess.TimeoutExpired:pass
except BaseException as exc:
    reason='controller_exception:'+type(exc).__name__+':'+str(exc)[:200]
finally:
    if child is not None:
        if child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=5)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL)
        code=child.wait()
if reason is None and code is not None and code<0:reason='child_'+signal.Signals(-code).name
if reason is None and stop_signal is not None:reason='controller_'+signal.Signals(stop_signal).name
rec.update(exit_code=code,reaped=child is not None,termination_reason=reason,elapsed_s=time.monotonic()-start,
    peak_rss_bytes=peak,utc_end=datetime.datetime.now(datetime.timezone.utc).isoformat())
(R/'exit.json').write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps(rec),flush=True)
if a.signal_self_test:
    assert rec['reaped'] and reason=='controller_SIGTERM' and code==-signal.SIGTERM
    assert not Path(f'/proc/{child.pid}').exists()
    raise SystemExit(0)
raise SystemExit(code if code else (2 if reason else 0))
