"""Genuine guard parent and read-only watch launcher; no automatic solver successor."""
from pathlib import Path
import argparse
import datetime
import fcntl
import json
import os
import subprocess
import time
from contract import TASK,CONTROL,EVENTS,UUID,LOCK_SHA,read,sha,need,publish


def birth(pid):
    fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
    return dict(pid=pid,start_ticks=fields[19]),int(fields[1]),fields[0]


def state(value):
    p=TASK/'owner_state_LOCAL_ONLY.json';tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(p)


def launch_watch(guard,cfg,ref):
    s=read(TASK/'guard_state_LOCAL_ONLY.json')
    need(all(s['supervisor'][k]==guard[k] for k in guard),'guard state birth changed')
    model={k:s['model'][k] for k in ('pid','start_ticks')}
    actual,ppid,status=birth(model['pid'])
    need(actual==model and ppid==guard['pid'] and status not in ('Z','X'),'actual live model/guard parent required')
    output=TASK/'observer_LOCAL_ONLY';output.mkdir(mode=0o700,exist_ok=False)
    spec=read(TASK/'production_spec_LOCAL_ONLY.json',cfg['expected_sha256'][str(TASK/'production_spec_LOCAL_ONLY.json')])
    config=dict(schema='masy.shallow_null_pair.watch.v1',case_id='shallow_5cm_null1080',task_dir=str(output),
        run_dir=cfg['run_dir'],guard_state=cfg['state_path'],guard_exit=cfg['exit_path'],guard=guard,model=model,
        guard_config_sha256=ref['sha256'],gpu_uuid=UUID,lock_sha256=LOCK_SHA,
        inputs_sha256=spec['inputs']['sha256'],profile='masy.paired_transport_balance_wtww_runner.cuda.v1',
        event_ids=EVENTS,thread_id='01a1cd67-0f97-7563-a20d-3c46c2168527',
        codex='/home/okin/.codex/packages/standalone/releases/0.170.0-x86_64-unknown-linux-musl/bin/codex')
    p=output/'watch_config_LOCAL_ONLY.json';publish(p,config)
    command=['/home/okin/MAPLE/.venv/bin/python','-B',str(CONTROL/'watch.py'),'--config',str(p),'--config-sha256',sha(p)]
    with (output/'stdout_LOCAL_ONLY.log').open('x') as out,(output/'stderr_LOCAL_ONLY.log').open('x') as err:
        watch=subprocess.Popen(command,cwd=TASK,stdout=out,stderr=err,stdin=subprocess.DEVNULL,start_new_session=True)
    identity,_,_=birth(watch.pid)
    publish(output/'watch_launch_LOCAL_ONLY.json',dict(command=command,watcher=identity,config_sha256=sha(p),
        guard=guard,model=model,model_actions=0,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    return watch,identity


def main():
    p=argparse.ArgumentParser(allow_abbrev=False);p.add_argument('--config',required=True);p.add_argument('--config-sha256',required=True)
    args=p.parse_args();path=Path(args.config);need(path==TASK/'guard_config_LOCAL_ONLY.json','wrong owner scope')
    cfg=read(path,args.config_sha256)
    for source,digest in cfg['expected_sha256'].items():need(sha(source)==digest,'changed prelaunch pin: '+source)
    need(cfg['run_dir']==str(TASK/'run_01_LOCAL_ONLY') and cfg['gpu_uuid']==UUID and cfg['event_ids']==EVENTS,'wrong model scope')
    lock=(TASK/'owner.lock_LOCAL_ONLY').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    need(not (TASK/'guard_launch_LOCAL_ONLY.json').exists(),'guard launch already claimed')
    owner,_,_=birth(os.getpid());ref=dict(path=str(path),sha256=args.config_sha256)
    command=['/home/okin/MAPLE/.venv/bin/python','-B',str(CONTROL/'spawn_guard.py'),
        '--config',str(path),'--config-sha256',args.config_sha256]
    guard=None;identity=None;watch=None;watch_id=None;watch_attempted=False
    with (TASK/'guard_stdout_LOCAL_ONLY.log').open('x') as out,(TASK/'guard_stderr_LOCAL_ONLY.log').open('x') as err:
        guard=subprocess.Popen(command,cwd=TASK,stdout=out,stderr=err,stdin=subprocess.DEVNULL,start_new_session=True)
        identity,_,_=birth(guard.pid)
        publish(TASK/'guard_launch_LOCAL_ONLY.json',dict(command=command,guard=identity,owner=owner,config=ref,
            utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),reaped=False))
        print(json.dumps(dict(owner=owner,guard=identity)),flush=True)
        # Retain Popen ownership through receipt/monitoring errors. The guard is
        # the sole model owner; this parent never signals or restarts it.
        while guard.poll() is None:
            try:
                if not watch_attempted and (TASK/'guard_state_LOCAL_ONLY.json').is_file():
                    s=read(TASK/'guard_state_LOCAL_ONLY.json')
                    if s.get('model',{}).get('pid'):
                        watch_attempted=True;watch,watch_id=launch_watch(identity,cfg,ref)
                state(dict(status='guard_owned',owner=owner,guard=identity,watcher=watch_id,
                    model_actions=0,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
                if watch is not None and watch.poll() is not None and not (TASK/'watch_parent_wait_LOCAL_ONLY.json').exists():
                    code=watch.wait();publish(TASK/'watch_parent_wait_LOCAL_ONLY.json',dict(watcher=watch_id,exit_code=code,reaped=True))
            except BaseException as exc:
                try:state(dict(status='owner_observation_error_guard_retained',error=str(exc),owner=owner,guard=identity))
                except Exception:pass
            time.sleep(5)
        code=guard.wait()
        publish(TASK/'guard_parent_wait_LOCAL_ONLY.json',dict(owner=owner,guard=identity,exit_code=code,reaped=True,
            method='original_owner_popen_wait',utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
        state(dict(status='guard_reaped',owner=owner,guard=identity,exit_code=code))
        if watch is not None:
            while watch.poll() is None:
                try:watch.wait(timeout=5)
                except subprocess.TimeoutExpired:pass
            if not (TASK/'watch_parent_wait_LOCAL_ONLY.json').exists():
                publish(TASK/'watch_parent_wait_LOCAL_ONLY.json',dict(watcher=watch_id,exit_code=watch.wait(),reaped=True))
    return code


if __name__=='__main__':raise SystemExit(main())
