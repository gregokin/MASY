"""Read-only authentication of the completed, preserved GPU1 predecessor.

The effective attach guard and the original Popen parent's receipt are separate
authorities. Historical failed/held guard receipts are never relabelled.
"""
from pathlib import Path
from fractions import Fraction
import hashlib
import json
import math
import sys
import types

ROOT = Path('/home/okin/MASY/agent_handoffs/tasks')
RUN = ROOT / 'tripled_rain_pair_20261207/wind_1080/full_01_LOCAL_ONLY'
CASE = ROOT / 'telemetry_recovery_20261208/cases/gpu1'
UUID = 'GPU-b02858c1-29c3-9ea9-33b1-831c33f8cf75'
LOCK_SHA = '47fc50b75dee91e479dee6cbaf6f0051876ca05fb817c409a8608b6a4f16d2c1'
INPUT_SHA = 'c50db994282b9b85d8e22384e455cbc2308cffac1768ba0f39c547a68a262707'
GUARD_SHA = 'e0ff1f3988cd15e72321aece29f44f4476834b7cd8530a0596895d5552a0bb9c'
HOLDER_SHA = 'e95e4c2acdb5885ca6a0f04cf39b223eff51747dc5e1ca3fd0b4962ff83de552'
EVENTS = ['wind_1', 'water_1', 'wind_2', 'water_2']
GUARD = (3925745, '161209967')
MODEL = (3018145, '147550021')
PARENT = (3018142, '147549979')
LIMITS = dict(event_wall_s=144000, aggregate_cpu_soft_s=576000,
    aggregate_cpu_hard_s=576010, rss_limit_bytes=6442450944,
    driver_device_limit_mib=11136, per_log_limit_bytes=4194304)
POLICY = dict(consecutive_failures=3, outage_s=30, healthy_reads=2,
    healthy_spacing_s=1, auto_resume=True)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(path, cap=64 << 20):
    path = Path(path)
    require(not path.is_symlink() and path.is_file() and path.stat().st_size <= cap,
            'bounded regular evidence required: ' + str(path))
    raw = path.read_bytes()
    require(len(raw) <= cap, 'evidence grew beyond read cap')
    return raw


def sha(path):
    return hashlib.sha256(read(path)).hexdigest()


def document(path):
    def reject(v):
        raise ValueError('nonfinite JSON: ' + v)
    def number(v):
        n = float(v)
        require(math.isfinite(n), 'nonfinite JSON number')
        return n
    return json.loads(read(path), parse_constant=reject, parse_float=number)


def pinned(path, digest, name):
    raw = read(path)
    require(hashlib.sha256(raw).hexdigest() == digest, 'source hash changed: ' + str(path))
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(raw, str(path), 'exec'), module.__dict__)
    return module


def present(birth):
    try:
        fields = Path('/proc', str(birth[0]), 'stat').read_text().rsplit(')', 1)[1].split()
    except FileNotFoundError:
        return False
    return fields[19] == birth[1]  # zombies still require a genuine wait


def verify():
    vendor = pinned(ROOT / 'tripled_rain_pair_20261207/reference/serial_controller.py',
        '6765413ec82b583ccd904a823702409d82865ea5ae9118c97e1df3595e2f80a6', 'null_predecessor_vendor')
    g = document(CASE / 'guard_exit_LOCAL_ONLY.json')
    n = document(RUN / 'model/result.json')
    launch, original = document(RUN / 'launch.json'), document(RUN / 'exit.json')
    problems = vendor.guard_receipt_problems(g, guard=GUARD, model=MODEL, run_dir=str(RUN),
        guard_event_ids=EVENTS, gpu_uuid=UUID, mode='attach', policy=LIMITS,
        guard_config_sha256=GUARD_SHA)
    problems += vendor.native_result_problems(n, lock_sha256=LOCK_SHA, input_sha256=INPUT_SHA,
        covers_full_prefix=True, profile='masy.paired_terrain_runner.current_20261203.cuda.v1',
        scenario_kind='wind', holder_digest=HOLDER_SHA, full_history=True)
    require(not problems, '; '.join(problems))
    require(not (RUN / 'model/failure.json').exists() and g['errors'] == [], 'native/guard error')
    require(g['policy']['telemetry_recovery'] == POLICY, 'effective monitoring policy changed')
    require(sha(CASE / 'prepare01_LOCAL_ONLY/config_LOCAL_ONLY.json') == GUARD_SHA,
            'effective guard configuration changed')
    for path, digest in document(CASE / 'prepare01_LOCAL_ONLY/config_LOCAL_ONLY.json')['expected_sha256'].items():
        require(sha(path) == digest, 'guard-pinned source changed: ' + path)
    r = g['reaping']
    require(r['method'] == 'original_parent_wait' and r['original_popen_verified'] is True
        and r['original_reaped'] is True and r['model_process_absent_after'] is True
        and type(r['original_exit_code']) is int and r['original_exit_code'] == 0
        and (r['real_parent_pid'], r['real_parent_start_ticks']) == PARENT,
        'genuine original-parent wait was not verified')
    require(sha(RUN / 'exit.json') == r['original_exit_receipt_sha256'], 'original wait receipt changed')
    require((original['pid'], str(original['start_ticks'])) == MODEL
        and original['reaped'] is True and type(original['exit_code']) is int and original['exit_code'] == 0,
        'original Popen parent did not reap this model with exit 0')
    require((launch['pid'], str(launch['start_ticks'])) == MODEL
        and launch['physical_uuid'] == UUID
        and launch['config_sha256'] == '9f7bd3673f97d6b52b833637ba7d2c730022450dc71ddd44fa5db8df56b54650',
        'original launch birth/device/configuration changed')
    require(sha(RUN/'launch.json') == g['old_source_receipt']['launch_sha256'],
            'original launch changed after the effective guard authenticated it')
    require(not any(present(b) for b in (GUARD, MODEL, PARENT)),
            'predecessor process remains present, including a possible zombie')
    clock = g['event_clock']
    require(clock['accepted_prefix'] == EVENTS and clock['resolved'] is True
        and clock['expired'] is False and clock['paused'] is False and not clock['flags']
        and clock['frozen_at_process_exit'] is True
        and clock['finalization_charged_to_last_event'] is True
        and 0 <= clock['elapsed_active_s'] <= LIMITS['event_wall_s'], 'invalid final guard clock')
    require([e['event_id'] for e in clock['completed']] == EVENTS
        and all(0 <= e['active_wall_s'] <= LIMITS['event_wall_s'] for e in clock['completed']),
        'completed event exceeded its unchanged allowance')
    resources = g['resources']
    require(resources['peak_rss_bytes'] <= LIMITS['rss_limit_bytes']
        and resources['peak_driver_device_bytes'] <= LIMITS['driver_device_limit_mib'] * (1 << 20)
        and resources['cpu']['used_s'] <= LIMITS['aggregate_cpu_soft_s']
        and max(resources['logs'].values()) <= LIMITS['per_log_limit_bytes'], 'resource bound exceeded')
    previous = 0.0
    for event in n['accepted_events']:
        c = event['clocks']
        start, end = float.fromhex(c['start_s_hex']), float.fromhex(c['end_s_hex'])
        require(start.hex() == previous.hex() and end >= start
            and Fraction(c['realized_elapsed_s']) == Fraction(end) - Fraction(start), 'native clock gap/replay')
        previous = end
    occurrences = n['water']['occurrences']
    require([o['event_id'] for o in occurrences] == ['water_1', 'water_2'], 'water occurrence duplication')
    totals = None
    for o in occurrences:
        a = o['native_audit']; w, s = a['water'], a['sediment']
        require(o['kind'] == 'storm' and o['role_after'] == 'boundary' and a['quiet']['ready'] is True,
                'native water did not finish at a quiet boundary')
        require(float.fromhex(o['rain_end_s_hex']) - float.fromhex(o['clocks']['start_s_hex']) == 600.0
            and float.fromhex(o['clocks']['end_s_hex']) >= float.fromhex(o['rain_end_s_hex']), 'rain truncated')
        require(w['closes'] is True and abs(w['global_residual_m3']) <= w['global_bound_m3']
            and w['max_cell_residual_m3'] <= w['cell_bound_m3'], 'native water budget outside native bound')
        require(s['closes'] is True
            and all(abs(v) <= s['class_closure_bound_kg'] for v in s['class_closure_residual_kg'])
            and all(v == 0 for v in s['mobile_kg']), 'native sediment unsettled or outside native bound')
        values = [Fraction(v) for v in o['sediment_export_by_class_kg']]
        totals = values if totals is None else [a + b for a, b in zip(totals, values)]
    cumulative = n['water']['cumulative']
    require(totals == [Fraction(v) for v in cumulative['sediment_export_by_class_kg_exact']]
        and [float(v) for v in totals] == cumulative['sediment_export_by_class_kg'], 'export counted twice or omitted')
    ledger = n['water']['native_lifecycle_ledger']
    require(abs(ledger['residual_m3']) <= ledger['residual_bound_m3'] and n['water_reset'] is False,
            'native lifecycle water budget/reset mismatch')
    return dict(completion_verified=True, run_dir=str(RUN), guard=dict(zip(('pid','start_ticks'), GUARD)),
        model=dict(zip(('pid','start_ticks'), MODEL)), genuine_original_parent_wait=True,
        receipts={str(p):sha(p) for p in (CASE/'guard_exit_LOCAL_ONLY.json', RUN/'model/result.json',
            RUN/'launch.json', RUN/'exit.json')}, sediment_export_by_class_kg=[float(v) for v in totals],
        total_water_sediment_export_kg=float(sum(totals)),
        event_active_wall_s={e['event_id']:e['active_wall_s'] for e in clock['completed']},
        final_native_time_s=previous, lock_sha256=LOCK_SHA, inputs_sha256=INPUT_SHA,
        initial_holder_digest_sha256=HOLDER_SHA,
        superseded_nonowning_holder_present=present((3758163, '157462283')))
