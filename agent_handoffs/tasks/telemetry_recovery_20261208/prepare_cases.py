"""Read-only process/source checks and fresh, versioned recovery configurations.

Does not signal, launch, resume or modify either model or its existing controls.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os

TASK = Path(__file__).resolve().parent
OLD = {
    'gpu0': Path('/home/okin/MASY/agent_handoffs/tasks/thin_soil_numerics_20261208/production_control_01_LOCAL_ONLY'),
    'gpu1': Path('/home/okin/MASY/agent_handoffs/tasks/gpu1_manual_resume_20261208/attempt02_LOCAL_ONLY'),
}
TARGETS = {
    'gpu0': (3784006, '157665405', 3783996, '157665351', 3783996, '157665351'),
    'gpu1': (3018145, '147550021', 3018142, '147549979', 3758163, '157462283'),
}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def proc(pid, birth):
    fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
    assert fields[19] == birth and fields[0] not in ('Z','X')
    assert os.stat(f'/proc/{pid}').st_uid == os.geteuid()
    return fields

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--label', required=True, choices=('prepare01_LOCAL_ONLY','prepare02_LOCAL_ONLY','prepare03_LOCAL_ONLY'))
    args = ap.parse_args()
    selected = {}
    for case in ('gpu0','gpu1'):
        directory = TASK / 'cases' / case
        if (directory / 'guard_state_LOCAL_ONLY.json').exists() or (directory / 'arm_LOCAL_ONLY.json').exists():
            raise RuntimeError('cannot replace a prepared/active supervisor')
        dest = directory / args.label
        dest.mkdir(exist_ok=False)
        cfgpath = OLD[case] / ('guard_config_LOCAL_ONLY.json' if case == 'gpu0' else 'attach_config_LOCAL_ONLY.json')
        cfg = json.loads(cfgpath.read_bytes())
        statepath = OLD[case] / 'guard_state_LOCAL_ONLY.json'
        raw = statepath.read_bytes()
        state = json.loads(raw)
        model, mb, reaper, rb, holder, hb = TARGETS[case]
        mf, rf, hf = proc(model, mb), proc(reaper, rb), proc(holder, hb)
        assert mf[0] == 'T' and int(mf[1]) == reaper and int(mf[2]) == model and int(mf[3]) == model
        assert hf[0] in ('R','S','D')
        if holder != reaper:
            assert rf[0] == 'T'
        assert state['status'] == 'paused:device_monitor_unavailable' and not state['errors'] and not state['hold_error']
        assert [v['reason'] for v in state['violations']] == ['device_monitor_unavailable']
        assert not Path(cfg['run_dir'], 'model/failure.json').exists()
        assert not Path(cfg['run_dir'], 'exit.json').exists()
        for name, digest in cfg['expected_sha256'].items():
            assert sha(name) == digest, name
        frozen = dest / 'previous_holder_state_LOCAL_ONLY.json'
        frozen.write_bytes(raw)
        requestpath = dest / 'request_LOCAL_ONLY.json'
        request = dict(schema='masy.telemetry_recovery.v1', case_id=case,
            user_instruction='loosen the policy and allow it to proceed.',
            allow_initial_resume=True, allow_telemetry_recovery=True,
            request_path=str(requestpath), holder=dict(pid=holder,start_ticks=hb),
            holder_state_path=str(statepath), holder_config_path=str(cfgpath), holder_config_sha256=sha(cfgpath),
            holder_cmdline_sha256=sha(f'/proc/{holder}/cmdline'), pause_utc=state['pause']['utc'],
            original_holder_snapshot=dict(path=str(frozen),sha256=sha(frozen)),
            utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        requestpath.write_text(json.dumps(request,indent=2)+'\n')
        cfg = {k:v for k,v in cfg.items() if k not in ('command','environment')}
        cfg.update(mode='attach',model_pid=model,model_start_ticks=mb,
            old_parent_pid=reaper,old_parent_start_ticks=rb,
            state_path=str(directory/'guard_state_LOCAL_ONLY.json'),
            exit_path=str(directory/'guard_exit_LOCAL_ONLY.json'),arm_path=str(directory/'arm_LOCAL_ONLY.json'))
        expected = dict(cfg['expected_sha256'])
        for path in (cfgpath,frozen,requestpath,TASK/'control/recovery_guard.py'):
            expected[str(path)] = sha(path)
        cfg['expected_sha256'] = expected
        target = dest / 'config_LOCAL_ONLY.json'
        target.write_text(json.dumps(cfg,indent=2)+'\n')
        for f in (frozen,requestpath,target):
            f.chmod(0o444)
        selected[case] = dict(config=str(target),config_sha256=sha(target),request=str(requestpath),
            request_sha256=sha(requestpath),model=dict(pid=model,start_ticks=mb),
            real_reaper=dict(pid=reaper,start_ticks=rb),previous_holder=dict(pid=holder,start_ticks=hb))
    (TASK/(args.label+'_refs.json')).write_text(json.dumps(selected,indent=2)+'\n')
    print(json.dumps(selected,indent=2))

if __name__ == '__main__':
    main()
