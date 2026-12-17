"""Own only the authorized migrated continuation: water_1 then wind_2.

The imported wind_1 prefix is authenticated separately and is excluded solely
from the new guard's wall clocks, never from native accounting or progress.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import types

BASE = Path('/home/okin/MASY/agent_handoffs/tasks/null_successor_telemetry_20261209/control/spawn_guard.py')
BASE_SHA = '9ef3561a77d07ae6b0a8df9f167377732452188f78940911e21fa984d8425765'
raw = BASE.read_bytes()
if hashlib.sha256(raw).hexdigest() != BASE_SHA:
    raise RuntimeError('accepted fresh-spawn guard source changed')
v = types.ModuleType('transport_balance_owned_remaining_event_guard')
v.__file__ = str(BASE)
sys.modules[v.__name__] = v
exec(compile(raw, str(BASE), 'exec'), v.__dict__)
s = v.s
CONTROL = Path(__file__).resolve().parent
TASK = CONTROL.parent
FULL = ('wind_1', 'water_1', 'wind_2')
REMAINING = FULL[1:]
UUID = 'GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871'
PREVIOUS = Path('/home/okin/MASY/agent_handoffs/tasks/reboot_handoff_20261215')
ENTRY = 'masy.paired_transport_balance_wtw_runner:main'
BASE_POLICY = dict(event_wall_s=144000, aggregate_cpu_soft_s=576000, aggregate_cpu_hard_s=576010,
              rss_limit_bytes=6 << 30, driver_device_limit_mib=11136, per_log_limit_bytes=4 << 20)
ENVIRONMENT = dict(PATH='/home/okin/MAPLE/.venv-cupy/bin:/usr/lib/wsl/lib:/usr/bin:/bin',
    LC_ALL='C.UTF-8', CUDA_VISIBLE_DEVICES=UUID, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
    PYTHONUNBUFFERED='1', PYTHONFAULTHANDLER='1', PYTHONDONTWRITEBYTECODE='1')
POLICY = {**BASE_POLICY, 'event_wall_s':720000, 'aggregate_cpu_soft_s':2880000, 'aggregate_cpu_hard_s':2880010}
if s.EVENT_IDS != ('wind_1','water_1','wind_2','water_2') or s.PRODUCTION_POLICY != BASE_POLICY:
    raise RuntimeError('unchanged accepted production guard required')
original_parse_progress = s.parse_progress


def continuation_progress(raw, event_ids):
    """Refuse bad native prefixes before projecting the already completed wind."""
    document = v.r.strict_json(raw)
    rows = document.get('accepted_events') if type(document) is dict else None
    if type(rows) is not list or any(type(row) is not dict or type(row.get('event_id')) is not str for row in rows):
        raise s.MetadataError('invalid native accepted prefix')
    ids = tuple(row['event_id'] for row in rows)
    if ids != FULL[:len(ids)] or len(ids) > len(FULL):
        raise s.MetadataError('native prefix is not the original three-event sequence')
    # Before native restore, bootstrap may publish an empty progress document.
    # Once restored, wind_1 is an imported accepted boundary, not a new event.
    projected = {**document, 'accepted_events': rows[1:] if rows else []}
    return original_parse_progress(json.dumps(projected, allow_nan=False).encode(), event_ids)


s.PRODUCTION_POLICY = POLICY
s.EVENT_IDS = REMAINING
s.parse_progress = continuation_progress


class Supervisor(v.SpawnSupervisor):
    def _view(self):
        result = super()._view()
        result['supervisor'].update(adapter_source=str(Path(__file__).resolve()),
            adapter_source_sha256=self.cfg.expected_sha256.get(str(Path(__file__).resolve())),
            fresh_spawn_source_sha256=BASE_SHA, imported_source_prefix=['wind_1'],
            full_native_sequence=list(FULL), guard_remaining_event_ids=list(REMAINING))
        return result


def require_previous_exit(raw):
    """Require the genuine original parent's failed-child wait, not an observer claim."""
    report = v.r.strict_json(raw)
    if (report.get('complete') is not True or report.get('genuine_original_parent_reaping') is not True
            or report.get('restoration_errors') != [] or report.get('model_restart_or_dispatch') != 0
            or report.get('old_checkpoint_sha256') != '05a1a863f39d5c460d3450a95889c25b904fadb63b3fb82c1388ab94410ebb5d'):
        raise s.Refusal('verified cleanup of only the failed GPU0 handler required')
    final = v.r.strict_json(s.read_bounded(str(PREVIOUS/'guard_exit_LOCAL_ONLY.json'),s.MAX_SMALL_JSON_BYTES))
    model = final.get('model',{}); reaping = final.get('reaping',{})
    if (model.get('pid') != 7336 or str(model.get('start_ticks')) != '106044'
            or final.get('model_exit_code') != 1 or reaping.get('verified') is not True
            or reaping.get('method') != 'supervisor_popen_wait'):
        raise s.Refusal('original guard did not genuinely reap the exact failed child')
    for pid,ticks in [(7333,'106020'),(7336,'106044')]:
        try:
            actual = Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()[19]
        except FileNotFoundError:
            continue
        if actual == ticks:
            raise s.Refusal('previous GPU0 owner birth still exists')


def validate_config(doc, path, digest):
    config = s.build_config(doc, 'spawn', config_path=str(path), config_sha256=digest)
    expected = config.expected_sha256
    spec = TASK/'scenario_spec_LOCAL_ONLY.json'
    required = (Path(__file__).resolve(), BASE, v.RECOVERY, v.r.BASE,
                CONTROL/'launch_bound_case.py', TASK/'source_acceptance.json',
                TASK/'control_acceptance.json', TASK/'production_migration_verification_LOCAL_ONLY.json',
                TASK/'qualification_verification_LOCAL_ONLY.json', TASK/'publication_source_LOCAL_ONLY.json',
                TASK/'failed_case_finish_01_LOCAL_ONLY/result_LOCAL_ONLY.json', CONTROL/'budget_worker.py',
                TASK/'execution_plan_LOCAL_ONLY.json', spec)
    for item in required:
        if str(item) not in expected or s.sha256_file(str(item)) != expected[str(item)]:
            raise s.Refusal('required accepted source/proof changed: '+str(item))
    require_previous_exit(s.read_bounded(
        str(TASK/'failed_case_finish_01_LOCAL_ONLY/result_LOCAL_ONLY.json'), s.MAX_SMALL_JSON_BYTES))
    command = ['/home/okin/MAPLE/.venv/bin/python','-B',str(CONTROL/'launch_bound_case.py'),
               '--spec',str(spec),'--spec-sha256',expected[str(spec)],'--run-dir','{run}',
               '--entrypoint',ENTRY]
    if (config.run_dir != str(TASK/'full_restart_01_LOCAL_ONLY') or config.gpu_uuid != UUID or
            config.state_path != str(TASK/'guard_state_LOCAL_ONLY.json') or
            config.exit_path != str(TASK/'guard_exit_LOCAL_ONLY.json') or config.entry != ENTRY or
            config.command != command or config.environment != ENVIRONMENT or
            config.event_ids != REMAINING or any(doc.get(key) != value for key,value in POLICY.items())):
        raise s.Refusal('configuration outside the authorized migrated GPU0 continuation')
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--config',required=True)
    parser.add_argument('--config-sha256',required=True)
    args = parser.parse_args(argv)
    path = Path(args.config)
    if path != TASK/'guard_config_LOCAL_ONLY.json':
        raise s.Refusal('wrong continuation guard configuration path')
    raw = s.read_bounded(str(path),s.MAX_SMALL_JSON_BYTES)
    if hashlib.sha256(raw).hexdigest() != args.config_sha256:
        raise s.Refusal('continuation configuration SHA mismatch')
    config = validate_config(v.r.strict_json(raw),path,args.config_sha256)
    return Supervisor(config, install_signal_handlers=True).run()


if __name__ == '__main__':
    raise SystemExit(main())
