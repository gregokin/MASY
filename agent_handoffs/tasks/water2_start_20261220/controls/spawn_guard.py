"""The accepted fresh Popen owner/telemetry policy, scoped to appended water2 only."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import types

CONTROL = Path(__file__).resolve().parent
TASK = CONTROL.parent
BASE = TASK.parent / 'null_successor_telemetry_20261209/control/spawn_guard.py'
BASE_SHA = '9ef3561a77d07ae6b0a8df9f167377732452188f78940911e21fa984d8425765'


def local(name):
    path = CONTROL / (name + '.py')
    m = types.ModuleType('_water2_guard_' + name);m.__file__ = str(path)
    sys.modules[m.__name__] = m;exec(compile(path.read_bytes(),str(path),'exec'),m.__dict__)
    return m


c = local('contract')
v = c.module(BASE,BASE_SHA,'_appended_water2_fresh_guard_vendor')
s = v.s
original_parse = s.parse_progress


def append_progress(raw,event_ids):
    document = v.r.strict_json(raw)
    rows = document.get('accepted_events') if type(document) is dict else None
    if type(rows) is not list or any(type(row) is not dict for row in rows):
        raise s.MetadataError('invalid full native prefix')
    ids = [row.get('event_id') for row in rows]
    if ids not in ([],c.PREFIX,c.EVENTS):
        raise s.MetadataError('append progress cannot replay or omit a prefix event')
    projected = {**document,'accepted_events':rows[3:] if rows else []}
    return original_parse(json.dumps(projected,allow_nan=False).encode(),event_ids)


s.PRODUCTION_POLICY = c.POLICY
s.EVENT_IDS = ('water_2',)
s.parse_progress = append_progress


class Supervisor(v.SpawnSupervisor):
    def _view(self):
        result = super()._view()
        result['supervisor'].update(adapter_source=str(Path(__file__).resolve()),
            adapter_source_sha256=self.cfg.expected_sha256[str(Path(__file__).resolve())],
            imported_source_prefix=c.PREFIX,full_native_sequence=c.EVENTS,
            guard_remaining_event_ids=['water_2'],completion_policy='200um_maximum_unchanged_mean')
        return result


def validate(doc,path,digest):
    cfg = s.build_config(doc,'spawn',config_path=str(path),config_sha256=digest)
    for name,expected in cfg.expected_sha256.items():
        c.need(c.sha(name) == expected,'guard evidence/control pin changed: ' + name)
    plan_path = TASK / 'controller_plan_LOCAL_ONLY.json'
    plan = c.recheck(plan_path,cfg.expected_sha256[str(plan_path)])
    spec_path = TASK / 'run_spec_LOCAL_ONLY.json'
    spec = c.stage_spec(spec_path,cfg.expected_sha256[str(spec_path)],plan,'run')
    acceptance = c.read(TASK / 'dispatch_acceptance_LOCAL_ONLY.json')
    c.need(acceptance.get('accepted') is True and acceptance.get('unresolved_blocking_findings') == []
           and acceptance['native_transition_verified'] is True and acceptance['ordinary_cold_restore_verified'] is True
           and acceptance['checkpoint'] == spec['restart_checkpoint'],'accepted exact append boundary required')
    predecessor_path = CONTROL / 'predecessor.py'
    p = c.module(predecessor_path,plan['control_sources'][str(predecessor_path)],'_water2_guard_predecessor')
    p.verify_complete()
    required = [Path(__file__).resolve(),CONTROL/'contract.py',CONTROL/'worker.py',CONTROL/'launch_case.py',
        CONTROL/'completion_policy.py',CONTROL/'verify_cold.py',CONTROL/'predecessor.py',BASE,v.RECOVERY,v.r.BASE,
        plan_path,spec_path,TASK/'dispatch_acceptance_LOCAL_ONLY.json',
        TASK/'migration_verification_LOCAL_ONLY.json',TASK/'preflight_verification_LOCAL_ONLY.json',
        TASK/'predecessor_verification_LOCAL_ONLY.json',TASK/'source_acceptance_LOCAL_ONLY.json']
    c.need(all(str(p) in cfg.expected_sha256 for p in required),'required append source/proof pins missing')
    command = ['/home/okin/MAPLE/.venv/bin/python','-B',str(CONTROL/'launch_case.py'),
        '--entrypoint',c.ENTRY,'--stage','run','--spec',str(spec_path),
        '--spec-sha256',cfg.expected_sha256[str(spec_path)],'--run-dir','{run}']
    c.need(cfg.run_dir == str(TASK/'run_01_LOCAL_ONLY')
           and cfg.state_path == str(TASK/'guard_state_LOCAL_ONLY.json')
           and cfg.exit_path == str(TASK/'guard_exit_LOCAL_ONLY.json')
           and cfg.command == command and cfg.entry == c.ENTRY and cfg.environment == c.ENVIRONMENT
           and cfg.gpu_uuid == c.UUID and cfg.event_ids == ('water_2',),
           'configuration differs from the authorized single appended event')
    return cfg


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument('--config',required=True);ap.add_argument('--config-sha256',required=True)
    args = ap.parse_args();path = Path(args.config)
    c.need(path == TASK/'guard_config_LOCAL_ONLY.json','wrong append guard config path')
    doc = c.read(path,args.config_sha256)
    cfg = validate(doc,path,args.config_sha256)
    return Supervisor(cfg,install_signal_handlers=True).run()


if __name__ == '__main__':
    raise SystemExit(main())
