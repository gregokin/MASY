"""Read-only, birth-bound evidence watch for the corrected transport-balance 5 cm continuation.

The accepted observer supplies bounded reads, strict JSON, singleton ownership,
and one-shot notification/error handling. This adapter changes only exact case
scope, fresh-spawn reaping evidence and the requested completion notification.
No model/GPU/guard actions or successor dispatch exist here.
"""
from pathlib import Path
import argparse
import hashlib
import os
import re
import stat
import sys
import types

BASE = Path('/home/okin/MASY/agent_handoffs/tasks/telemetry_recovery_20261208/observer/watch.py')
BASE_SHA = '52fd749362fc3ecc04fa90155e2276965d5b18400d3033b1fac394b8aff34535'
fd = os.open(BASE, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
with os.fdopen(fd, 'rb') as handle:
    before = os.fstat(handle.fileno())
    if not stat.S_ISREG(before.st_mode) or before.st_size > 64 << 10:
        raise RuntimeError('bounded accepted observer source required')
    raw = handle.read((64 << 10) + 1)
    after = os.fstat(handle.fileno())
stamp = lambda x: (x.st_dev, x.st_ino, x.st_size, x.st_mtime_ns, x.st_ctime_ns)
if (stamp(before) != stamp(after) or len(raw) != before.st_size
        or hashlib.sha256(raw).hexdigest() != BASE_SHA):
    raise RuntimeError('unchanged accepted observer source required')
v = types.ModuleType('transport_balance_evidence_watch_vendor')
v.__file__ = str(BASE)
sys.modules[v.__name__] = v
# Only the read-only watch's own expiry is extended. Native/guard code is untouched.
old_expiry = b'time.monotonic() - start > 168 * 3600'
if raw.count(old_expiry) != 1:
    raise RuntimeError('unknown accepted observer expiry')
raw = raw.replace(old_expiry,b'time.monotonic() - start > 504 * 3600')
exec(compile(raw, str(BASE), 'exec'), v.__dict__)
v.LIMITS = {**v.LIMITS, 'event_wall_s':720000,
            'aggregate_cpu_soft_s':2880000, 'aggregate_cpu_hard_s':2880010}

CONTROL = Path(__file__).resolve().parent
TASK = CONTROL.parent
SOURCE_TASK = Path('/home/okin/MASY/agent_handoffs/tasks/pond_transport_balance_20261211')
OUTPUT_DIR = CONTROL
# The explicit 504-hour watch covers two 200-hour event budgets plus margin.
WATCH_CAP_S = 504 * 3600
SCHEMA = 'masy.transport_balance_continuation_watch.v1'
CASE_ID = '5cm_100um_maximum_mean_completion_restart'
RUN = str(TASK/'full_restart_01_LOCAL_ONLY')
UUID = 'GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871'
LOCK = None  # bound to the explicit prepared production runtime before main
PLAN_SHA = None
INPUTS = 'df15badeb7bc39b4ca87c36d7cf8cb50ab395c1626682ad06fc79e5431e74798'
PROFILE = 'masy.paired_transport_balance_wtw_runner.cuda.v1'
EVENTS = ['water_1', 'wind_2']
NATIVE_EVENTS = ['wind_1', 'water_1', 'wind_2']


def validate_config(config):
    keys = {'schema', 'case_id', 'task_dir', 'run_dir', 'guard_state', 'guard_exit', 'guard', 'model',
            'guard_config_sha256', 'gpu_uuid', 'lock_sha256', 'inputs_sha256', 'profile', 'event_ids',
            'thread_id', 'codex'}
    expected = dict(schema=SCHEMA, case_id=CASE_ID, task_dir=str(OUTPUT_DIR), run_dir=RUN,
        guard_state=str(TASK / 'guard_state_LOCAL_ONLY.json'), guard_exit=str(TASK / 'guard_exit_LOCAL_ONLY.json'),
        gpu_uuid=UUID, inputs_sha256=INPUTS, profile=PROFILE, event_ids=EVENTS,
        thread_id=v.THREAD)
    if type(config) is not dict or set(config) != keys or any(config.get(k) != x for k, x in expected.items()):
        raise ValueError('exact authorized corrected 5 cm watch scope required')
    for key in ('guard', 'model'):
        birth = config[key]
        if (type(birth) is not dict or set(birth) != {'pid', 'start_ticks'}
                or type(birth['pid']) is not int or birth['pid'] <= 1
                or type(birth['start_ticks']) is not str or re.fullmatch(r'[0-9]+', birth['start_ticks']) is None):
            raise ValueError('exact PID and birth required: ' + key)
    if config['guard']['pid'] == config['model']['pid']:
        raise ValueError('model and guard births must differ')
    if type(config['guard_config_sha256']) is not str or re.fullmatch(r'[0-9a-f]{64}', config['guard_config_sha256']) is None:
        raise ValueError('guard configuration SHA256 required')
    for key in ('task_dir', 'run_dir', 'guard_state', 'guard_exit', 'codex'):
        path = Path(config[key])
        if not path.is_absolute() or path.resolve() != path:
            raise ValueError('canonical watch path required: ' + key)
    if type(config['lock_sha256']) is not str or re.fullmatch(r'[0-9a-f]{64}', config['lock_sha256']) is None:
        raise ValueError('exact production source lock SHA256 required')
    bind_identity(config)
    v._own_directory(OUTPUT_DIR)
    v._own_directory(TASK)
    if not Path(config['codex']).is_file() or not os.access(config['codex'], os.X_OK):
        raise ValueError('notification executable unavailable')
    if any((OUTPUT_DIR / name).exists() or (OUTPUT_DIR / name).is_symlink() for name in v.OUTPUTS):
        raise ValueError('existing watch/output; no automatic replacement or duplicate callback')


def terminal(config, *, recheck_missing=True):
    run = Path(config['run_dir'])
    failure = v.read_json(run / 'model/failure.json')
    if failure is not None:
        if type(failure) is not dict:
            raise ValueError('native failure metadata must be an object')
        return 'native_failure', dict(evidence=str(run / 'model/failure.json'),
            error_type=failure.get('error_type'), error_code=failure.get('error_code'),
            error_detail=failure.get('error_detail'))
    guard, exited = v.read_json(config['guard_state']), v.read_json(config['guard_exit'])
    if guard is not None and not v.guard_matches(guard, config):
        return 'guard_evidence_mismatch', dict(evidence=config['guard_state'])
    if guard is not None and not v.policy_matches(guard, config):
        return 'guard_policy_mismatch', dict(evidence=config['guard_state'])
    recovering = guard is not None and v.recoverable_pause(guard)
    if guard is not None and not recovering and (guard.get('pause') is not None
            or guard.get('hold_error') or guard.get('violations') or guard.get('errors')):
        return 'guard_hold', dict(evidence=config['guard_state'], pause=guard.get('pause'),
            violations=guard.get('violations'), errors=guard.get('errors'))
    if exited is not None:
        native = v._object(v.read_json(run / 'model/result.json'))
        reaping = v._object(v._object(exited).get('reaping'))
        rows = native.get('accepted_events', [])
        ids = [row.get('event_id') for row in rows] if type(rows) is list and all(type(row) is dict for row in rows) else []
        good_guard = (v.guard_matches(exited, config) and v.policy_matches(exited, config)
            and exited.get('schema') == 'masy.per_event_supervision.exit.v1'
            and exited.get('success') is True and exited.get('sources_unchanged_at_exit') is True
            and reaping.get('verified') is True and reaping.get('method') == 'supervisor_popen_wait'
            and type(reaping.get('exit_code')) is int and reaping['exit_code'] == 0
            and reaping.get('model_process_absent_after') is True
            and type(exited.get('model_exit_code')) is int and exited['model_exit_code'] == 0
            and not exited.get('violations') and not exited.get('errors')
            and not exited.get('hold_error') and exited.get('pause') is None
            and v._object(exited.get('event_clock')).get('accepted_prefix') == EVENTS)
        good_native = (native.get('complete') is True and native.get('physical_complete') is True
            and native.get('movie_history_complete') is True and ids == NATIVE_EVENTS
            and native.get('profile') == PROFILE
            and v._object(native.get('source_lock')).get('lock_sha256') == LOCK
            and native.get('input_manifest_sha256') == INPUTS
            and v._object(native.get('completion_policy_revision')).get('max_excess_depth_m') == 1e-4
            and v._object(native.get('completion_policy_revision')).get('mean_excess_depth_m') == 1e-4/300
            and v._object(native.get('completion_policy_revision')).get('controller_plan_sha256') == PLAN_SHA)
        if good_guard and good_native:
            if v.process_state(config['model']) is not None or v.process_state(config['guard']) is not None:
                return None, None
            return 'completion_evidence', dict(guard_exit=config['guard_exit'],
                native_result=str(run / 'model/result.json'), accepted_event_ids=ids,
                model_and_guard_absent=True)
        return 'terminal_evidence_needs_diagnosis', dict(guard_exit=config['guard_exit'],
            native_result=str(run / 'model/result.json'), guard_success=v._object(exited).get('success'),
            accepted_event_ids=ids)
    if v.process_state(config['guard']) in (None, 'Z', 'X'):
        if recheck_missing:
            return terminal(config, recheck_missing=False)
        return 'supervisor_missing', dict(evidence=config['guard_state'], model_state=v.process_state(config['model']))
    if guard is None:
        raise ValueError('guard state missing while its bound birth remains live')
    return None, dict(recoverable_pause=guard['pause'], evidence=config['guard_state']) if recovering else None


def callback_message(config, kind, alert, storage_error=None):
    location = 'Read ' + str(alert) if storage_error is None else 'Watch persistence error: ' + storage_error[:800]
    message = ('Authorized revised-completion 5 cm handoff continuation GPU0 watch: ' + kind + '. ' + location
        + '. Independently verify actual native/guard evidence, exact source migration/prefix, budgets, '
        + 'source/input/device identities and genuine original Popen reaping. The imported wind1 ran on '
        + 'its original source; only water1/wind2 are new. A watch alert is not physical completion or failure. '
        + 'Acknowledge in ' + str(OUTPUT_DIR/'watch_notification_ack_LOCAL_ONLY.json') + '. ')
    if kind == 'completion_evidence':
        message += ('After independently verifying all three native events complete, prepare full scenario '
            'movies from original wind1 plus the new water1/wind2 history exactly once (skip metadata-only migration/preflight directories), and report native '
            'water sediment export and separately accounted wind_erosion_loss_m3. Preserve source-version '
            'qualifications, old failed jobs/locks and all other GPU jobs. Do not dispatch another model.')
    else:
        message += ('Diagnose and report the concrete native, guard or monitoring cause. Do not resume, '
            'restart, alter controls or affect another GPU because of this alert.')
    return message


def _no_informational_notice(_pause):
    """One terminal callback only; recoverable pauses keep the watch running."""
    return 0.0


# Only this fresh private module instance is adapted. The accepted observer file,
# its active users and all model/native/guard sources remain unchanged.
v.SCHEMA = SCHEMA
v.validate_config = validate_config
v.terminal = terminal
v.callback_message = callback_message
v._pause_duration = _no_informational_notice


def bind_identity(config):
    global LOCK, PLAN_SHA
    guard_raw = v.read_bytes(TASK/'guard_config_LOCAL_ONLY.json')
    if hashlib.sha256(guard_raw).hexdigest() != config['guard_config_sha256']:
        raise ValueError('watch does not match the external guard configuration SHA')
    guard = v.strict_json(guard_raw)
    if (guard.get('run_dir') != RUN or guard.get('state_path') != config['guard_state']
            or guard.get('exit_path') != config['guard_exit'] or guard.get('gpu_uuid') != UUID
            or guard.get('event_ids') != EVENTS):
        raise ValueError('watch does not match the actual continuation guard scope')
    pins = guard.get('expected_sha256', {})
    for source in (CONTROL/'watch.py', CONTROL/'launch_watch.py'):
        if hashlib.sha256(v.read_bytes(source, limit=64 << 10)).hexdigest() != pins.get(str(source)):
            raise ValueError('watch control source differs from the bound guard pin')
    spec_path = TASK/'run_spec_LOCAL_ONLY.json'
    spec_raw = v.read_bytes(spec_path)
    if hashlib.sha256(spec_raw).hexdigest() != pins.get(str(spec_path)):
        raise ValueError('watch continuation specification changed')
    spec = v.strict_json(spec_raw)
    plan_ref = spec['plan']
    plan_path = Path(plan_ref['path'])
    plan_raw = v.read_bytes(plan_path)
    if (plan_path != TASK/'controller_plan_runtime02_LOCAL_ONLY.json'
            or hashlib.sha256(plan_raw).hexdigest() != plan_ref['sha256']
            or pins.get(str(plan_path)) != plan_ref['sha256']):
        raise ValueError('watch controller-plan binding differs')
    plan = v.strict_json(plan_raw)
    ref = plan['lock']
    path = Path(ref['path'])
    if (spec.get('schema') != 'masy.recession_restart_stage.v1' or spec.get('stage') != 'run'
            or path != TASK/'runtime_02_LOCAL_ONLY/triplet_lock.json'
            or ref.get('sha256') != config['lock_sha256'] or pins.get(str(path)) != ref['sha256']
            or plan['inputs']['sha256'] != INPUTS or plan['gpu_uuid'] != UUID
            or plan['max_excess_depth_m'] != 1e-4 or plan['mean_excess_depth_m'] != 1e-4/300
            or spec['run_dir'] != RUN or spec['entrypoint'] != 'masy.paired_transport_balance_wtw_runner:main'):
        raise ValueError('watch does not match the revised-completion continuation')
    if hashlib.sha256(v.read_bytes(path)).hexdigest() != ref['sha256']:
        raise ValueError('original production source lock changed')
    LOCK = ref['sha256']
    PLAN_SHA = plan_ref['sha256']


def main(argv=None):
    return v.main(argv)


if __name__ == '__main__':
    raise SystemExit(main())
