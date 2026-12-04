"""Supervise only this CPU rendering child; never touch a physical model."""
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

T = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def limits():
    os.nice(10)
    resource.setrlimit(resource.RLIMIT_CPU,(900,910))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    resource.setrlimit(resource.RLIMIT_FSIZE,(2 << 30,2 << 30))
    resource.setrlimit(resource.RLIMIT_NOFILE,(2048,2048))


def main():
    ap=argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument('--acceptance-sha256',required=True)
    args=ap.parse_args()
    acceptance=T/'accepted_render.json'
    if digest(acceptance)!=args.acceptance_sha256:
        raise ValueError('external render acceptance differs')
    a=json.loads(acceptance.read_text())
    if a['accepted'] is not True or a['unresolved_blocking_findings']!=[]:
        raise ValueError('independent acceptance required')
    for ref in a['references']:
        if digest(ref['path'])!=ref['sha256']:
            raise ValueError('accepted render control/review changed')
    cmd=a['command']
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
        'MPLBACKEND':'Agg','MPLCONFIGDIR':str(T/'matplotlib_cache_LOCAL_ONLY')}
    started=time.monotonic();code=None;child=None;reason=None
    stopped=[]
    for sig in (signal.SIGTERM,signal.SIGINT):
        signal.signal(sig,lambda n,f:stopped.append(n))
    out_path,err_path=T/'render.stdout_LOCAL_ONLY.log',T/'render.stderr_LOCAL_ONLY.log'
    with out_path.open('x') as out,err_path.open('x') as err:
        try:
            child=subprocess.Popen(cmd,cwd=T,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=err,
                start_new_session=True,preexec_fn=limits)
            start_ticks=Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19]
            receipt=dict(command=cmd,pid=child.pid,start_ticks=start_ticks,cpu_only=True,
                wall_limit_s=1200,cpu_limit_s=900,ffmpeg_threads=1,
                actual_child_niceness=os.getpriority(os.PRIO_PROCESS,child.pid),
                utc_start=datetime.datetime.now(datetime.timezone.utc).isoformat())
            with (T/'render_launch_LOCAL_ONLY.json').open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')
            print(json.dumps(receipt),flush=True)
            while child.poll() is None:
                if stopped:reason='render_cancelled'
                if time.monotonic()-started>1200:reason='render_wall_limit'
                if max(out_path.stat().st_size,err_path.stat().st_size)>4 << 20:reason='render_output_limit'
                if reason:break
                try:child.wait(timeout=1)
                except subprocess.TimeoutExpired:pass
        finally:
            if child is not None:
                # This group belongs only to our own diagnostic renderer/ffmpeg.
                if child.poll() is None:
                    os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=5)
                    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL)
                code=child.wait()
                result=dict(exit_code=code,reaped=True,termination_reason=reason,
                    wall_s=time.monotonic()-started,utc_end=datetime.datetime.now(datetime.timezone.utc).isoformat())
                (T/'render_exit_LOCAL_ONLY.json').write_text(json.dumps(result,indent=2)+'\n')
                print(json.dumps(result),flush=True)
    return code if reason is None else 2


if __name__=='__main__':raise SystemExit(main())
