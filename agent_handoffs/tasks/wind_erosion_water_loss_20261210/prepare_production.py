"""Prepare exact guard/spec pins only after every physical check is verified."""
from pathlib import Path
import datetime
import hashlib
import importlib.util
import json

TASK=Path(__file__).resolve().parent


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda:stream.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def write(path,data):
    with path.open('x') as stream:
        json.dump(data,stream,indent=2,allow_nan=False);stream.write('\n')


def main():
    proofs={name:json.loads((TASK/name).read_text()) for name in (
        'short_restart_verification_LOCAL_ONLY.json','full_preflight_verification_LOCAL_ONLY.json',
        'preserve_parity_verification_LOCAL_ONLY.json')}
    if any(d.get('verified') is not True for d in proofs.values()):
        raise RuntimeError('all actual short/restart/full-domain/preserve checks must be independently verified')
    lock=json.loads((TASK/'runtime_01_LOCAL_ONLY/prepared.json').read_text())['lock']
    if sha(lock['path']) != lock['sha256']:raise RuntimeError('runtime lock changed')
    full=proofs['full_preflight_verification_LOCAL_ONLY.json']
    short=proofs['short_restart_verification_LOCAL_ONLY.json']
    parity=proofs['preserve_parity_verification_LOCAL_ONLY.json']
    inputs=json.loads((TASK/'full_input_ref_LOCAL_ONLY.json').read_text())
    if (full['source_lock_sha256'] != lock['sha256'] or short['source_lock_sha256'] != lock['sha256']
            or parity['new_source_lock_sha256'] != lock['sha256']
            or full['input_manifest_sha256'] != inputs['sha256']):
        raise RuntimeError('physical evidence belongs to another source or input')
    path=TASK/'scenario_spec_LOCAL_ONLY.json'
    proofpath=TASK/'full_preflight_verification_LOCAL_ONLY.json'
    entry='masy.paired_shallow_wind_loss_wtw_runner:main'
    document=dict(schema='masy.shallow_wind_loss_wtw_production_spec.v1',entrypoint=entry,
        gpu_uuid='GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871',run_dir=str(TASK/'full_wtw_01_LOCAL_ONLY'),
        lock=lock,inputs=inputs,initial_checkpoint=full['initial_checkpoint'],
        preflight_proof=dict(path=str(proofpath),sha256=sha(proofpath)))
    write(path,document)
    code=['control/spawn_guard.py','observer/watch.py','launch_bound_case.py','launch_production.py',
          'launch_native_check.py','verify_short.py','verify_preflight.py','verify_preserve.py']
    accept=dict(accepted=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        scope='reviewed task-only controls and genuine qualification; not production completion',
        source_lock_sha256=lock['sha256'],sources={str(TASK/n):sha(TASK/n) for n in code},
        independent_review='peer_control_review.md',claude_review='ACCEPT SOURCE ONLY',
        physical_proofs={name:dict(path=str(TASK/name),sha256=sha(TASK/name)) for name in proofs},
        physical_uuid=document['gpu_uuid'],event_ids=['wind_1','water_1','wind_2'],event_wall_s=144000,
        telemetry_policy='three actual failed queries or30s outage; two spaced healthy readings plus fresh guards',
        user_authorized=True,preserve_GPU1=True,source_upgrades_or_migrations=False)
    write(TASK/'control_acceptance.json',accept)
    spec=importlib.util.spec_from_file_location('production_guard_config_source',TASK/'control/spawn_guard.py')
    g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
    pinned={str(TASK/n):sha(TASK/n) for n in code}
    for p in (g.BASE,g.v.RECOVERY,g.v.r.BASE,TASK/'source_acceptance.json',
              TASK/'control_acceptance.json',path,Path(lock['path']),
              Path(inputs['path'])/'input_manifest.json',Path(full['initial_checkpoint']['path']),
              TASK/'peer_control_review.md',*(TASK/name for name in proofs)):
        pinned[str(p)]=sha(p)
    config=dict(schema=g.s.SCHEMA_CONFIG,mode='spawn',run_dir=document['run_dir'],
        event_ids=list(g.EVENTS),**g.POLICY,gpu_uuid=g.UUID,expected_sha256=pinned,
        expected_model_entry=entry,state_path=str(TASK/'guard_state_LOCAL_ONLY.json'),
        exit_path=str(TASK/'guard_exit_LOCAL_ONLY.json'),environment=g.ENVIRONMENT,
        command=['/home/okin/MAPLE/.venv/bin/python','-B',str(TASK/'launch_bound_case.py'),
            '--spec',str(path),'--spec-sha256',sha(path),'--run-dir','{run}','--entrypoint',entry])
    cpath=TASK/'guard_config_LOCAL_ONLY.json'
    write(cpath,config)
    g.validate_config(config,cpath,sha(cpath))  # validation only; no model spawn
    print(json.dumps(dict(prepared=True,production_started=False,config_sha256=sha(cpath),
        spec_sha256=sha(path),source_lock_sha256=lock['sha256'])))


if __name__=='__main__':main()
