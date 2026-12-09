"""Read-only, birth-bound evidence watch for the authorized null1080 successor.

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
v = types.ModuleType('null1080_evidence_watch_vendor')
v.__file__ = str(BASE)
sys.modules[v.__name__] = v
exec(compile(raw, str(BASE), 'exec'), v.__dict__)

TASK = Path(__file__).resolve().parent.parent
OUTPUT_DIR = TASK / 'observer'
SCHEMA = 'masy.null_successor_watch.v1'
CASE_ID = 'null_1080'
RUN = '/home/okin/MASY/agent_handoffs/tasks/tripled_rain_pair_20261207/null_1080/full_01_LOCAL_ONLY'
UUID = 'GPU-b02858c1-29c3-9ea9-33b1-831c33f8cf75'
LOCK = '47fc50b75dee91e479dee6cbaf6f0051876ca05fb817c409a8608b6a4f16d2c1'
INPUTS = '73474c490e48bdb2ea96ab370c6a90717f1e7c467972651c66c000f424f5badf'
PROFILE = 'masy.paired_terrain_runner.current_20261203.cuda.v1'
EVENTS = ['wind_1', 'water_1', 'wind_2', 'water_2']


def validate_config(config):
    keys = {'schema', 'case_id', 'task_dir', 'run_dir', 'guard_state', 'guard_exit', 'guard', 'model',
            'guard_config_sha256', 'gpu_uuid', 'lock_sha256', 'inputs_sha256', 'profile', 'event_ids',
            'thread_id', 'codex'}
    expected = dict(schema=SCHEMA, case_id=CASE_ID, task_dir=str(OUTPUT_DIR), run_dir=RUN,
        guard_state=str(TASK / 'guard_state_LOCAL_ONLY.json'), guard_exit=str(TASK / 'guard_exit_LOCAL_ONLY.json'),
        gpu_uuid=UUID, lock_sha256=LOCK, inputs_sha256=INPUTS, profile=PROFILE, event_ids=EVENTS,
        thread_id=v.THREAD)
    if type(config) is not dict or set(config) != keys or any(config.get(k) != x for k, x in expected.items()):
        raise ValueError('exact authorized null1080 watch scope required')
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
            and native.get('movie_history_complete') is True and ids == EVENTS
            and native.get('profile') == PROFILE
            and v._object(native.get('source_lock')).get('lock_sha256') == LOCK
            and native.get('input_manifest_sha256') == INPUTS)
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
    location = 'Read ' + str(alert) if storage_error is None else 'Watch evidence could not be persisted: ' + storage_error[:800]
    message = ('Authorized serial null1080 watch: ' + kind + '. ' + location
        + '. Independently verify native/guard evidence, births, budgets, source identities and genuine Popen reaping. '
        + 'This alert is not a physical completion or native failure claim. Acknowledge in '
        + str(OUTPUT_DIR / 'watch_notification_ack_LOCAL_ONLY.json') + '. ')
    if kind == 'completion_evidence':
        message += ('Only after independently verifying full physical completion, compare authenticated water sediment '
            'export from the completed wind1080 and null1080 scenarios and prepare the requested movies. '
            'Retain source-version qualifications and count each event exactly once. Do not rerun either scenario '
            'or dispatch another model because of this alert.')
    else:
        message += ('Diagnose and report the concrete native error, guard or monitoring cause. Do not resume, '
            'restart, change controls or dispatch another scenario because of this alert.')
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


def main(argv=None):
    return v.main(argv)


if __name__ == '__main__':
    raise SystemExit(main())
