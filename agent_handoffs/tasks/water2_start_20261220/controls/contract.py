"""Sealed append-only orchestration; no physical updates or process signals."""
from pathlib import Path
import hashlib
import json
import os
import sys
import types

TASK = Path(__file__).resolve().parent.parent
CONTROL = TASK / 'controls'
OLD = TASK.parent / 'recession_restart_20261218'
UUID = 'GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871'
OLD_LOCK = 'b591ebe97cacb30785a00f9e95a597376b388b815051bc985e98d622f0cb9ca5'
OLD_INPUT = 'df15badeb7bc39b4ca87c36d7cf8cb50ab395c1626682ad06fc79e5431e74798'
OLD_PLAN = '7de84852e2a98aa652c6b4a6ab342c64f795ae1b57745012ccc9b6f08ea54d78'
OLD_PROFILE = 'masy.paired_transport_balance_wtw_runner.cuda.v1'
PROFILE = 'masy.paired_transport_balance_wtww_runner.cuda.v1'
ENTRY = 'masy.paired_transport_balance_wtww_runner:main'
PREFIX = ['wind_1', 'water_1', 'wind_2']
EVENTS = [*PREFIX, 'water_2']
MAXIMUM = 2e-4
MEAN = 1e-4 / 300
ENVIRONMENT = dict(PATH='/home/okin/MAPLE/.venv-cupy/bin:/usr/lib/wsl/lib:/usr/bin:/bin',
    LC_ALL='C.UTF-8', CUDA_VISIBLE_DEVICES=UUID, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
    PYTHONUNBUFFERED='1', PYTHONFAULTHANDLER='1', PYTHONDONTWRITEBYTECODE='1')
POLICY = dict(event_wall_s=720000, aggregate_cpu_soft_s=2880000,
    aggregate_cpu_hard_s=2880010, rss_limit_bytes=6 << 30,
    driver_device_limit_mib=11136, per_log_limit_bytes=4 << 20)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def raw(path, limit=8 << 20):
    import stat
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as stream:
        a = os.fstat(stream.fileno())
        need(stat.S_ISREG(a.st_mode) and a.st_size <= limit, 'bounded regular metadata required')
        value = stream.read(limit + 1)
        b = os.fstat(stream.fileno())
    stamp = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    need(stamp(a) == stamp(b) and len(value) == a.st_size and len(value) <= limit, 'metadata changed while read')
    return value


def sha(path):
    return hashlib.sha256(raw(path)).hexdigest()


def read(path, expected=None):
    import math
    value = raw(path)
    need(expected is None or hashlib.sha256(value).hexdigest() == expected, 'external SHA256 differs: ' + str(path))
    def reject(s):
        raise ValueError('nonfinite JSON: ' + s)
    def finite(s):
        v = float(s)
        need(math.isfinite(v), 'finite JSON metadata required')
        return v
    return json.loads(value, parse_constant=reject, parse_float=finite)


def publish(path, value):
    """Exclusive local publication; no replacement of an old attempt."""
    target = Path(path)
    need(target.parent.resolve(strict=True) == target.parent and not target.is_symlink(), 'canonical task path required')
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    import uuid
    temp = target.parent / ('.' + target.name + '.' + uuid.uuid4().hex)
    with temp.open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.link(temp, target, follow_symlinks=False)
    temp.unlink()
    return dict(path=str(target), sha256=hashlib.sha256(data).hexdigest())


def module(path, digest, name):
    source = raw(path)
    need(hashlib.sha256(source).hexdigest() == digest, 'controller source differs: ' + str(path))
    result = types.ModuleType(name)
    result.__file__ = str(path)
    sys.modules[name] = result
    exec(compile(source, str(path), 'exec'), result.__dict__)
    return result


def recheck(path, digest):
    plan = read(path, digest)
    need(Path(path) == TASK / 'controller_plan_LOCAL_ONLY.json'
         and plan['schema'] == 'masy.append_water2_plan.v1'
         and plan['parent_lock']['sha256'] == OLD_LOCK
         and plan['parent_inputs']['sha256'] == OLD_INPUT
         and plan['gpu_uuid'] == UUID and plan['prefix_event_ids'] == PREFIX
         and plan['remaining_event_ids'] == ['water_2']
         and plan['water_duration_s'] == 600. and plan['water_intensity_mm_h'] == 1080.
         and plan['max_excess_depth_m'] == MAXIMUM and plan['mean_excess_depth_m'] == MEAN
         and plan['max_event_calls'] == 72000 and plan['resource_policy'] == POLICY,
         'outside the approved append-only policy/source/budget scope')
    for name, expected in plan['control_sources'].items():
        need(sha(name) == expected, 'accepted controller changed: ' + name)
    for name in ('parent_lock', 'lock'):
        read(plan[name]['path'], plan[name]['sha256'])
    for name in ('parent_inputs', 'inputs'):
        read(Path(plan[name]['path']) / 'input_manifest.json', plan[name]['sha256'])
    proof = read(**{'path':plan['predecessor_verification']['path'], 'expected':plan['predecessor_verification']['sha256']})
    need(proof['completion_verified'] is True and proof['original_parent_reaping_verified'] is True
         and proof['checkpoint'] == plan['parent_checkpoint'] and proof['imported_prefix'] == PREFIX,
         'exact completed predecessor and original-parent wait required')
    return plan


def stage_spec(path, digest, plan, stage):
    spec = read(path, digest)
    need(set(spec) == {'schema','stage','entrypoint','run_dir','plan','restart_checkpoint','transition_proof','cold_proof'}
         and spec['schema'] == 'masy.append_water2_stage.v1' and spec['stage'] == stage
         and spec['entrypoint'] == ENTRY
         and spec['run_dir'] == str(TASK / (stage + '_01_LOCAL_ONLY')),
         'closed append-only stage required')
    need(spec['plan'] == dict(path=str(TASK / 'controller_plan_LOCAL_ONLY.json'), sha256=sha(TASK / 'controller_plan_LOCAL_ONLY.json')),
         'stage is bound to a different plan')
    from_record = read(spec['restart_checkpoint']['path'], spec['restart_checkpoint']['sha256'])
    need(from_record['next_event_index'] == 3
         and [r['event_id'] for r in from_record['state']['accepted']] == PREFIX
         and from_record['head']['role'] == 'boundary'
         and from_record['head']['time_s_hex'] == plan['parent_time_s_hex']
         and from_record['epoch'] == dict(kind='original', prefix_accounting_complete=True),
         'the genuine accepted full wind2 prefix is required')
    identity = from_record['identity']
    if stage == 'migration':
        need(spec['restart_checkpoint'] == plan['parent_checkpoint']
             and spec['transition_proof'] is None and spec['cold_proof'] is None
             and identity['source_lock_sha256'] == OLD_LOCK and identity['profile'] == OLD_PROFILE
             and identity['input_manifest_sha256'] == OLD_INPUT,
             'migration must load the original three-event identity')
    else:
        proof = read(spec['transition_proof']['path'], spec['transition_proof']['sha256'])
        need(proof.get('verified') is True and proof['new_checkpoint'] == spec['restart_checkpoint']
             and proof['parent_checkpoint'] == plan['parent_checkpoint']
             and proof['bitwise_equal_native_arrays'] == 49 and proof['equal_native_metadata_groups'] == 8
             and proof['physical_events_executed'] is False
             and identity['profile'] == PROFILE and identity['source_lock_sha256'] == plan['lock']['sha256']
             and identity['input_manifest_sha256'] == plan['inputs']['sha256'],
             'independent all-array boundary-conversion proof required')
        if stage == 'run':
            cold = read(spec['cold_proof']['path'], spec['cold_proof']['sha256'])
            need(cold['verified'] is True and cold['stage'] == 'preflight'
                 and cold['source_checkpoint'] == spec['restart_checkpoint']
                 and cold['controller_plan'] == spec['plan']
                 and cold['bitwise_equal_native_arrays'] == 49
                 and cold['equal_native_metadata_groups'] == 8
                 and cold['wrong_identity_refusals_verified'] is True,
                 'genuine ordinary cold restore and wrong-identity refusals required')
    return spec


def native_args(spec, plan):
    inputs = plan['parent_inputs'] if spec['stage'] == 'migration' else plan['inputs']
    ref = spec['restart_checkpoint']
    args = ['--inputs', inputs['path'], '--inputs-sha256', inputs['sha256'],
        '--output', str(Path(spec['run_dir']) / 'model'), '--run-dir', spec['run_dir'],
        '--restart-from', ref['path'], '--restart-sha256', ref['sha256'],
        '--failure-diagnostics', '--detailed-water-diagnostics']
    if spec['stage'] != 'run':
        args.append('--checkpoint-only')
    return args
