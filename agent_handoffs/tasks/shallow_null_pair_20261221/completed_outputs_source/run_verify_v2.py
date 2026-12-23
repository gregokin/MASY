"""Finite original-parent execution of host-only output verification."""
from pathlib import Path
import datetime
import hashlib
import json
import os
import resource
import subprocess
import time

HERE=Path(__file__).resolve().parent


def main():
    selected=json.loads((HERE/'verifier_command02_LOCAL_ONLY.json').read_text())
    if hashlib.sha256((HERE/'verify_completion_v2.py').read_bytes()).hexdigest()!=selected['source_sha256']:
        raise ValueError('verifier source changed')
    command=selected['command'];cache=HERE/'verification_cache02_LOCAL_ONLY';cache.mkdir()
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
        'PYTHONDONTWRITEBYTECODE':'1','NUMBA_CACHE_DIR':str(cache),'MPLCONFIGDIR':str(cache)}
    rec=dict(command=command,physical_model_actions=0,source_sha256=selected['source_sha256'],
        utc_start=datetime.datetime.now(datetime.timezone.utc).isoformat())
    def limits():
        resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(120,130))
    start=time.monotonic()
    with (HERE/'verify02_stdout_LOCAL_ONLY.log').open('x') as out,(HERE/'verify02_stderr_LOCAL_ONLY.log').open('x') as err:
        child=subprocess.Popen(command,cwd=HERE,env=env,stdout=out,stderr=err,stdin=subprocess.DEVNULL,preexec_fn=limits)
        rec.update(pid=child.pid,start_ticks=Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19],reaped=False)
        (HERE/'verify02_launch_LOCAL_ONLY.json').write_text(json.dumps(rec,indent=2)+'\n')
        print(json.dumps(dict(pid=child.pid,status='verifying native outputs; no model/GPU actions')),flush=True)
        timeout=False
        while child.poll() is None:
            if time.monotonic()-start>150:timeout=True;break
            try:child.wait(timeout=1)
            except subprocess.TimeoutExpired:pass
        if child.poll() is None:
            child.terminate()
            try:child.wait(timeout=5)
            except subprocess.TimeoutExpired:child.kill()
        code=child.wait();rec.update(exit_code=code,reaped=True,timed_out=timeout,wall_s=time.monotonic()-start,
            utc_end=datetime.datetime.now(datetime.timezone.utc).isoformat())
        (HERE/'verify02_exit_LOCAL_ONLY.json').write_text(json.dumps(rec,indent=2)+'\n')
        print(json.dumps(dict(exit_code=code,reaped=True,timed_out=timeout)),flush=True)
    return code if not timeout else 124


if __name__=='__main__':raise SystemExit(main())
