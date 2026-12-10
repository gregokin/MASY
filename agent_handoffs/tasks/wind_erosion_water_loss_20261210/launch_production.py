"""Dispatch only the independently qualified, user-authorized GPU0 rerun.

The detached guard owns the actual model Popen and eventual wait. This launcher
never signals or rebinds an existing model, nor touches GPU1.
"""
from pathlib import Path
import datetime
import hashlib
import json
import os
import subprocess
import time

TASK = Path(__file__).resolve().parent
UUID = 'GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871'


def read_pinned(path, digest):
    body = Path(path).read_bytes()
    if hashlib.sha256(body).hexdigest() != digest:
        raise RuntimeError('required pinned evidence changed: '+str(path))
    return json.loads(body)


def qualification(pins, sources):
    """Require successful evidence bound to the exact new committed run."""
    spec_path = TASK/'scenario_spec_LOCAL_ONLY.json'
    spec = read_pinned(spec_path, pins[str(spec_path)])
    full_path = TASK/'full_preflight_verification_LOCAL_ONLY.json'
    short_path = TASK/'short_restart_verification_LOCAL_ONLY.json'
    if (spec['preflight_proof']['path'] != str(full_path)
            or spec['preflight_proof']['sha256'] != pins[str(full_path)]
            or pins.get(spec['lock']['path']) != spec['lock']['sha256']):
        raise RuntimeError('production specification is not bound to the pinned proof/source lock')
    full = read_pinned(full_path,pins[str(full_path)])
    short = read_pinned(short_path,pins[str(short_path)])
    if (full.get('verified') is not True or short.get('verified') is not True
            or full.get('source_lock_sha256') != spec['lock']['sha256']
            or short.get('source_lock_sha256') != spec['lock']['sha256']
            or full.get('input_manifest_sha256') != spec['inputs']['sha256']
            or full.get('initial_checkpoint') != spec['initial_checkpoint']):
        raise RuntimeError('native short/restart/full preflight success and exact run binding required')
    lock = read_pinned(spec['lock']['path'],spec['lock']['sha256'])
    native = lock['qualification']['sources']
    if (native['masy']['commit'] != sources['masy_commit']
            or native['syrup']['commit'] != sources['native_commit']):
        raise RuntimeError('production lock does not contain the independently accepted source commits')


def main():
    path = TASK/'guard_config_LOCAL_ONLY.json'
    body = path.read_bytes()
    config = json.loads(body)
    pins = config['expected_sha256']
    for source, digest in pins.items():
        if hashlib.sha256(Path(source).read_bytes()).hexdigest() != digest:
            raise RuntimeError('source or qualification changed: '+source)
    acceptance = read_pinned(TASK/'control_acceptance.json', pins[str(TASK/'control_acceptance.json')])
    sources = read_pinned(TASK/'source_acceptance.json', pins[str(TASK/'source_acceptance.json')])
    if acceptance.get('accepted') is not True or sources.get('accepted') is not True:
        raise RuntimeError('independent source and control acceptance required')
    qualification(pins,sources)
    if (TASK/'guard_state_LOCAL_ONLY.json').exists() or (TASK/'full_wtw_01_LOCAL_ONLY').exists():
        raise RuntimeError('refuse existing guard state/run; no restart or automatic retry')
    raw = subprocess.check_output(['/usr/lib/wsl/lib/nvidia-smi',
        '--query-gpu=uuid,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True, timeout=10)
    rows = [line.split(',') for line in raw.splitlines() if line.split(',')[0].strip() == UUID]
    if len(rows) != 1 or int(rows[0][1]) > 1 or int(rows[0][2]) != 0:
        raise RuntimeError('authorized GPU0 not idle; nothing dispatched')
    command = ['/home/okin/MAPLE/.venv/bin/python', '-B', str(TASK/'control/spawn_guard.py'),
        '--config', str(path), '--config-sha256', hashlib.sha256(body).hexdigest()]
    stamp = lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()
    record = dict(command=command, utc_start=stamp(), user_authorized=True, gpu_uuid=UUID,
        gpu_idle_row=rows[0], model_actions_on_existing_jobs=0,
        scope='new net-erosion water-loss 5cm WTW; every old source lock and GPU1 preserved',
        owner='detached guard owns model Popen and wait; launcher is not the model parent')
    with (TASK/'production_dispatch_claim_LOCAL_ONLY.json').open('x') as stream:
        json.dump(record,stream,indent=2)
    with (TASK/'guard_stdout_LOCAL_ONLY.log').open('x') as out, (TASK/'guard_stderr_LOCAL_ONLY.log').open('x') as err:
        child = subprocess.Popen(command, cwd=TASK, env=os.environ.copy(), stdin=subprocess.DEVNULL,
            stdout=out, stderr=err, start_new_session=True)
    record.update(pid=child.pid, start_ticks=Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19])
    time.sleep(.2)
    code = child.poll()
    record.update(status='dispatched' if code is None else 'guard_exited_before_confirmation', exit_code=code,
        reaped_by_launcher=code is not None, utc=stamp(), completion_claimed=False)
    with (TASK/'production_guard_launch_LOCAL_ONLY.json').open('x') as stream:
        json.dump(record,stream,indent=2)
    print(json.dumps(record),flush=True)
    return 0 if code is None else 1


if __name__ == '__main__':
    raise SystemExit(main())
