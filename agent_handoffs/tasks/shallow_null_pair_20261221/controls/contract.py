"""Task-scoped, hash-bound fresh control; never changes an existing run."""
from pathlib import Path
import hashlib
import json
import sys
import types

CONTROL = Path(__file__).resolve().parent
TASK = CONTROL.parent
UUID = 'GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871'
ENTRY = 'masy.paired_transport_balance_wtww_runner:main'
LOCK = TASK.parent / 'water2_append_20261219/runtime_01_LOCAL_ONLY/triplet_lock.json'
LOCK_SHA = '7393d8c2c00a43f014cacacf4e2c6b242838a9da9bcf1102e0f019678d54bb5d'
EVENTS = ['wind_1', 'water_1', 'wind_2', 'water_2']
POLICY = dict(event_wall_s=720000, aggregate_cpu_soft_s=2880000,
    aggregate_cpu_hard_s=2880010, rss_limit_bytes=6 << 30,
    driver_device_limit_mib=11136, per_log_limit_bytes=4 << 20)
ENVIRONMENT = dict(CUDA_VISIBLE_DEVICES=UUID, LC_ALL='C.UTF-8',
    OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
    PATH='/home/okin/MAPLE/.venv-cupy/bin:/usr/lib/wsl/lib:/usr/bin:/bin',
    PYTHONDONTWRITEBYTECODE='1', PYTHONFAULTHANDLER='1', PYTHONUNBUFFERED='1')


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    p = Path(path)
    need(p.is_file() and not p.is_symlink(), 'regular file required: ' + str(p))
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(path, expected=None):
    p = Path(path)
    need(p.is_file() and not p.is_symlink() and p.stat().st_size <= 8 << 20, 'bounded regular JSON required')
    raw = p.read_bytes()
    need(expected is None or hashlib.sha256(raw).hexdigest() == expected, 'JSON digest differs: ' + str(p))
    return json.loads(raw)


def publish(path, value):
    p = Path(path)
    with p.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def module(path, expected, name):
    need(sha(path) == expected, 'control source digest differs: ' + str(path))
    m = types.ModuleType(name)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(Path(path).read_bytes(), str(path), 'exec'), m.__dict__)
    return m


def recheck(path, expected):
    plan = read(path, expected)
    need(plan['schema'] == 'masy.shallow_null_pair.plan.v1'
        and plan['lock'] == dict(path=str(LOCK), sha256=LOCK_SHA)
        and plan['gpu_uuid'] == UUID and plan['event_ids'] == EVENTS
        and plan['resource_policy'] == POLICY
        and plan['completion_maximum_m'] == {'water_1':1e-4, 'water_2':2e-4}
        and plan['completion_mean_m'] == 1e-4 / 300,
        'plan outside the approved matched comparison')
    for name, digest in plan['control_sources'].items():
        need(sha(name) == digest, 'changed controller source: ' + name)
    need(sha(LOCK) == LOCK_SHA, 'source lock changed')
    return plan


def native_args(spec):
    argv = ['--inputs', spec['inputs']['path'], '--inputs-sha256', spec['inputs']['sha256'],
        '--output', str(Path(spec['run_dir']) / 'model'), '--run-dir', spec['run_dir'],
        '--failure-diagnostics', '--detailed-water-diagnostics']
    if spec.get('checkpoint_only'):
        argv += ['--checkpoint-only']
    if spec.get('restart_checkpoint') is not None:
        ref = spec['restart_checkpoint']
        argv += ['--restart-from', ref['path'], '--restart-sha256', ref['sha256']]
    return argv


def stage_spec(path, digest, plan):
    spec = read(path, digest)
    need(spec['schema'] == 'masy.shallow_null_pair.spec.v1'
         and spec['inputs'] in plan['input_refs'].values()
         and spec['entrypoint'] == ENTRY and spec['gpu_uuid'] == UUID,
         'stage spec outside sealed inputs/entry/device')
    run = Path(spec['run_dir'])
    need(run.is_absolute() and run.parent == TASK and run.resolve() == run,
         'fresh run output must be a canonical task child')
    need(spec['purpose'] in ('short', 'preflight', 'production'), 'unknown stage purpose')
    need((spec['purpose'] == 'short') == (spec['inputs'] == plan['input_refs']['short']), 'wrong stage inputs')
    need(type(spec['checkpoint_only']) is bool, 'explicit checkpoint-only flag required')
    need(sha(Path(spec['inputs']['path']) / 'input_manifest.json') == spec['inputs']['sha256'], 'input manifest changed')
    if spec.get('restart_checkpoint') is not None:
        ref = spec['restart_checkpoint']
        need(sha(ref['path']) == ref['sha256'], 'restart checkpoint changed')
    if spec['purpose'] == 'preflight':
        need(spec['checkpoint_only'], 'full preflight cannot execute events')
    if spec['purpose'] == 'production':
        need(not spec['checkpoint_only'] and spec['restart_checkpoint'] is not None,
             'production must restore the qualified initial boundary')
        accepted = read(TASK / 'dispatch_acceptance_LOCAL_ONLY.json')
        need(accepted['accepted'] is True and accepted['unresolved_blocking_findings'] == []
            and accepted['initial_checkpoint'] == spec['restart_checkpoint']
            and accepted['plan_sha256'] == spec['plan']['sha256'], 'accepted exact preflight required')
    return spec
