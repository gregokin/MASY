"""Birth-bound, read-only notification watch; no model/guard actions."""
from pathlib import Path
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import time

TASK=Path(__file__).resolve().parent


def birth(pid):
    row=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
    return dict(pid=pid,start_ticks=row[19]),int(row[1])


def main():
    body=(TASK/'guard_config_LOCAL_ONLY.json').read_bytes()
    config=json.loads(body);digest=hashlib.sha256(body).hexdigest()
    source=TASK/'observer/watch.py'
    if hashlib.sha256(source.read_bytes()).hexdigest() != config['expected_sha256'][str(source)]:
        raise RuntimeError('watch source differs from the guard pin')
    until=time.monotonic()+120
    while True:
        try:
            state=json.loads((TASK/'guard_state_LOCAL_ONLY.json').read_text())
            guard=state['supervisor'];model=state['model']
            if (guard['config_sha256']==digest and type(model['pid']) is int and model['pid']>1
                    and type(model['start_ticks']) is str and model['start_ticks'].isdigit()):
                break
        except (FileNotFoundError,KeyError,TypeError,json.JSONDecodeError):
            pass
        if time.monotonic()>until:raise RuntimeError('real guard/model owner state not published; no watch dispatched')
        time.sleep(1)
    gb,_=birth(guard['pid']);mb,ppid=birth(model['pid'])
    if (gb['start_ticks'] != guard['start_ticks'] or mb['start_ticks'] != model['start_ticks']
            or ppid != gb['pid']):
        raise RuntimeError('exact live guard/model births and genuine parent relation required')
    lock=json.loads((TASK/'runtime_01_LOCAL_ONLY/prepared.json').read_text())['lock']
    inputs=json.loads((TASK/'full_input_ref_LOCAL_ONLY.json').read_text())
    executable=shutil.which('codex')
    if executable is None:raise RuntimeError('notification executable unavailable')
    executable=str(Path(executable).resolve(strict=True))
    out=TASK/'observer'
    data=dict(schema='masy.wind_erosion_water_loss_watch.v1',case_id='5cm_net_erosion_water_loss',
        task_dir=str(out),run_dir=config['run_dir'],guard_state=config['state_path'],guard_exit=config['exit_path'],
        guard=gb,model=mb,guard_config_sha256=digest,gpu_uuid=config['gpu_uuid'],
        lock_sha256=lock['sha256'],inputs_sha256=inputs['sha256'],
        profile='masy.paired_shallow_wind_loss_wtw_runner.cuda.v1',event_ids=config['event_ids'],
        thread_id='01a1cd67-0f97-7563-a20d-3c46c2168527',codex=executable)
    path=out/'watch_config_LOCAL_ONLY.json'
    raw=(json.dumps(data,indent=2)+'\n').encode()
    with path.open('xb') as stream:stream.write(raw)
    command=['/home/okin/MAPLE/.venv/bin/python','-B',str(source),
             '--config',str(path),'--config-sha256',hashlib.sha256(raw).hexdigest()]
    with (out/'watch_stdout_LOCAL_ONLY.log').open('x') as stdout,(out/'watch_stderr_LOCAL_ONLY.log').open('x') as stderr:
        child=subprocess.Popen(command,cwd=TASK,env=os.environ.copy(),stdin=subprocess.DEVNULL,
            stdout=stdout,stderr=stderr,start_new_session=True)
    identity,_=birth(child.pid)
    record=dict(command=command,watcher=identity,guard=gb,model=mb,
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),model_actions=0,
        callbacks_request_independent_verification=True,queue_is_not_delivery=True)
    with (out/'watch_launch_LOCAL_ONLY.json').open('x') as stream:json.dump(record,stream,indent=2)
    print(json.dumps(record),flush=True)


if __name__=='__main__':main()
