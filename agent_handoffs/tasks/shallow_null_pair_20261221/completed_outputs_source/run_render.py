"""Bounded original-parent supervision of CPU diagnostic rendering only."""
from pathlib import Path
import json
import os
import resource
import signal
import subprocess
import time
import datetime

HERE=Path(__file__).resolve().parent


def limits():
    os.nice(10)
    resource.setrlimit(resource.RLIMIT_CPU,(1200,1210))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    resource.setrlimit(resource.RLIMIT_FSIZE,(2<<30,2<<30))
    resource.setrlimit(resource.RLIMIT_NOFILE,(2048,2048))


def main():
    import hashlib
    acceptance=json.loads((HERE/'accepted_render_LOCAL_ONLY.json').read_text())
    if acceptance['accepted'] is not True or acceptance['unresolved_blocking_findings']!=[]:
        raise ValueError('independent source acceptance required')
    for item in acceptance['source_references']:
        if hashlib.sha256(Path(item['path']).read_bytes()).hexdigest()!=item['sha256']:
            raise ValueError('accepted rendering source changed')
    command=acceptance['command'];cache=HERE/'render_cache_LOCAL_ONLY';cache.mkdir()
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
        'PYTHONDONTWRITEBYTECODE':'1','MPLBACKEND':'Agg','MPLCONFIGDIR':str(cache)}
    start=time.monotonic();reason=None;child=None;record=dict(command=command,cpu_only=True,
        physical_model_actions=0,wall_limit_s=1500,cpu_limit_s=1200,ffmpeg_threads=1,utc_start=datetime.datetime.now(datetime.timezone.utc).isoformat())
    outpath,errpath=HERE/'render_stdout_LOCAL_ONLY.log',HERE/'render_stderr_LOCAL_ONLY.log'
    with outpath.open('x') as out,errpath.open('x') as err:
        try:
            child=subprocess.Popen(command,cwd=HERE,env=env,stdout=out,stderr=err,stdin=subprocess.DEVNULL,start_new_session=True,preexec_fn=limits)
            record.update(pid=child.pid,start_ticks=Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19],reaped=False)
            (HERE/'render_launch_LOCAL_ONLY.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record),flush=True)
            while child.poll() is None:
                if time.monotonic()-start>1500:reason='CPU_render_wall_limit'
                if max(outpath.stat().st_size,errpath.stat().st_size)>4<<20:reason='render_log_limit'
                if reason:break
                try:child.wait(timeout=1)
                except subprocess.TimeoutExpired:pass
        finally:
            if child is not None:
                # Only the newly created renderer/ffmpeg group, never a model.
                alive=child.poll() is None
                if alive:
                    # The unreaped owned child reserves this group identity.
                    # After it has been reaped, never signal a possibly reused
                    # group number. ffmpeg gets EOF if its renderer exits.
                    try:os.killpg(child.pid,signal.SIGTERM)
                    except ProcessLookupError:pass
                    try:child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        try:os.killpg(child.pid,signal.SIGKILL)
                        except ProcessLookupError:pass
                code=child.wait();record.update(exit_code=code,reaped=True,termination_reason=reason,
                    wall_s=time.monotonic()-start,utc_end=datetime.datetime.now(datetime.timezone.utc).isoformat())
                (HERE/'render_exit_LOCAL_ONLY.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record),flush=True)
    return code if reason is None else 2


if __name__=='__main__':raise SystemExit(main())
