"""Fresh four-event supervision using the accepted telemetry-recovery guard."""
from pathlib import Path
import argparse
import sys
import types

CONTROL = Path(__file__).resolve().parent
TASK = CONTROL.parent
cp = CONTROL/'contract.py'
c = types.ModuleType('_null_pair_guard_contract');c.__file__=str(cp)
sys.modules[c.__name__]=c;exec(compile(cp.read_bytes(),str(cp),'exec'),c.__dict__)
BASE = TASK.parent/'null_successor_telemetry_20261209/control/spawn_guard.py'
BASE_SHA = '9ef3561a77d07ae6b0a8df9f167377732452188f78940911e21fa984d8425765'
v = c.module(BASE,BASE_SHA,'_null_pair_fresh_guard_vendor');s=v.s
s.PRODUCTION_POLICY = c.POLICY


def validate(doc,path,digest):
    cfg = s.build_config(doc,'spawn',config_path=str(path),config_sha256=digest)
    for name,expected in cfg.expected_sha256.items():
        c.need(c.sha(name) == expected,'guard pin changed: '+name)
    sp = TASK/'production_spec_LOCAL_ONLY.json'
    pref = c.read(sp,cfg.expected_sha256[str(sp)])['plan']
    pp = Path(pref['path'])
    c.need(cfg.expected_sha256[str(pp)] == pref['sha256'],'guard/spec plan differs')
    plan = c.recheck(pp,cfg.expected_sha256[str(pp)])
    spec = c.stage_spec(sp,cfg.expected_sha256[str(sp)],plan)
    command = ['/home/okin/MAPLE/.venv/bin/python','-B',str(CONTROL/'launch_case.py'),
        '--entrypoint',c.ENTRY,'--spec',str(sp),'--spec-sha256',cfg.expected_sha256[str(sp)],'--run-dir','{run}']
    c.need(cfg.run_dir == spec['run_dir'] == str(TASK/'run_01_LOCAL_ONLY')
        and cfg.state_path == str(TASK/'guard_state_LOCAL_ONLY.json')
        and cfg.exit_path == str(TASK/'guard_exit_LOCAL_ONLY.json')
        and cfg.command == command and cfg.entry == c.ENTRY and cfg.environment == c.ENVIRONMENT
        and cfg.gpu_uuid == c.UUID and cfg.event_ids == tuple(c.EVENTS),
        'guard outside the approved fresh four-event control')
    required = [*plan['control_sources'],str(c.LOCK),str(pp),str(sp),
        str(TASK/'dispatch_acceptance_LOCAL_ONLY.json'),
        str(TASK/'preflight_verification_LOCAL_ONLY.json'),
        str(TASK/'short_verification_LOCAL_ONLY.json'),str(TASK/'source_acceptance_LOCAL_ONLY.json'),
        str(BASE),str(v.RECOVERY),str(v.r.BASE)]
    c.need(all(name in cfg.expected_sha256 for name in required),'guard proof/source pins missing')
    return cfg


def main():
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--config',required=True);p.add_argument('--config-sha256',required=True)
    args=p.parse_args();path=Path(args.config)
    c.need(path == TASK/'guard_config_LOCAL_ONLY.json','wrong null-pair guard path')
    cfg=validate(c.read(path,args.config_sha256),path,args.config_sha256)
    return v.SpawnSupervisor(cfg,install_signal_handlers=True).run()


if __name__=='__main__':raise SystemExit(main())
