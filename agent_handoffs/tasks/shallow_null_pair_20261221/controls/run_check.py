"""Bounded, parent-owned genuine cold checks. Never a production launcher."""
from pathlib import Path
import argparse
import datetime
import json
import os
import resource
import signal
import subprocess
import time
from contract import TASK,CONTROL,UUID,ENTRY,ENVIRONMENT,read,sha,publish,recheck,stage_spec,need


def main():
    p=argparse.ArgumentParser(allow_abbrev=False);p.add_argument('--spec',required=True);p.add_argument('--spec-sha256',required=True)
    args=p.parse_args();raw=read(args.spec,args.spec_sha256);ref=raw['plan']
    plan=recheck(ref['path'],ref['sha256']);spec=stage_spec(args.spec,args.spec_sha256,plan)
    need(spec['purpose']!='production','finite checks cannot dispatch production')
    smi='/usr/lib/wsl/lib/nvidia-smi'
    rows=subprocess.check_output([smi,'--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=10)
    selected=[r.split(',') for r in rows.splitlines() if r.split(',')[0].strip()==UUID]
    need(len(selected)==1 and int(selected[0][1])<=1 and int(selected[0][2])==0,'GPU0 is not idle')
    run=Path(spec['run_dir']);run.mkdir(exist_ok=False)
    command=['/home/okin/MAPLE/.venv/bin/python','-B',str(CONTROL/'launch_case.py'),
        '--entrypoint',ENTRY,'--spec',args.spec,'--spec-sha256',args.spec_sha256,'--run-dir',str(run)]
    rec=dict(command=command,environment=ENVIRONMENT,utc_start=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        spec=dict(path=args.spec,sha256=args.spec_sha256),wall_limit_s=1200,physical_uuid=UUID,gpu_idle_row=selected)
    def limits():
        resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(1200,1210))
        resource.setrlimit(resource.RLIMIT_FSIZE,(2 << 30,2 << 30))
    def write():
        tmp=run/'launch.tmp';tmp.write_text(json.dumps(rec,indent=2)+'\n');tmp.replace(run/'launch_LOCAL_ONLY.json')
    signals=[]
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):signal.signal(sig,lambda number,frame:signals.append(number))
    start=time.monotonic();reason=None
    with (run/'stdout_LOCAL_ONLY.log').open('x') as out,(run/'stderr_LOCAL_ONLY.log').open('x') as err:
        child=subprocess.Popen(command,cwd=TASK,env=ENVIRONMENT,stdout=out,stderr=err,start_new_session=True,preexec_fn=limits)
        rec.update(pid=child.pid,start_ticks=Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19],reaped=False);write()
        print(json.dumps({'pid':child.pid,'run':str(run)}),flush=True)
        try:
            while child.poll() is None:
                if signals:reason='check_interrupted';break
                if time.monotonic()-start>1200:reason='check_wall_limit';break
                try:child.wait(timeout=1)
                except subprocess.TimeoutExpired:pass
        finally:
            if child.poll() is None:
                os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=5)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL)
            code=child.wait()
            rec.update(exit_code=code,reaped=True,timed_out=reason=='check_wall_limit',termination_reason=reason,
                wall_s=time.monotonic()-start,utc_end=datetime.datetime.now(datetime.timezone.utc).isoformat());write()
    print(json.dumps({'exit_code':code,'reason':reason,'wall_s':rec['wall_s']}),flush=True)
    return code if reason is None else 2


if __name__=='__main__':raise SystemExit(main())
