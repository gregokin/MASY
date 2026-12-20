"""Read-only authentication of the exact three-event 100 um predecessor.

This module never signals, launches or changes a model/guard. A result file or
monitor alert alone cannot satisfy this gate: the original Popen wait, native
budgets, clock/prefix, sources and the genuine accepted wind2 checkpoint must
all agree before a successor can be prepared.
"""
from pathlib import Path
from fractions import Fraction
import hashlib
import json
import math
import os
import re
import stat
import sys
import types

TASK = Path(__file__).resolve().parent.parent
OLD = TASK.parent / 'recession_restart_20261218'
RUN = OLD / 'full_restart_01_LOCAL_ONLY'
GUARD = (881295, '26351942')
MODEL = (881298, '26351993')
UUID = 'GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871'
LOCK_SHA = 'b591ebe97cacb30785a00f9e95a597376b388b815051bc985e98d622f0cb9ca5'
INPUT_SHA = 'df15badeb7bc39b4ca87c36d7cf8cb50ab395c1626682ad06fc79e5431e74798'
GUARD_SHA = '0f59e2eb232e14a2c0b15a94256180d98da6272807602c949de331dd1e02de30'
PLAN_SHA = '7de84852e2a98aa652c6b4a6ab342c64f795ae1b57745012ccc9b6f08ea54d78'
EVENTS = ['wind_1', 'water_1', 'wind_2']
PROFILE = 'masy.paired_transport_balance_wtw_runner.cuda.v1'
LIMITS = dict(event_wall_s=720000, aggregate_cpu_soft_s=2880000,
    aggregate_cpu_hard_s=2880010, rss_limit_bytes=6 << 30,
    driver_device_limit_mib=11136, per_log_limit_bytes=4 << 20)
VENDOR_SHA = '6765413ec82b583ccd904a823702409d82865ea5ae9118c97e1df3595e2f80a6'


def need(ok, message):
    if not ok:
        raise ValueError(message)


def raw(path, cap=8 << 20):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as stream:
        before = os.fstat(stream.fileno())
        need(stat.S_ISREG(before.st_mode) and before.st_size <= cap, 'bounded regular evidence required')
        value = stream.read(cap + 1)
        after = os.fstat(stream.fileno())
    stamp = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    need(stamp(before) == stamp(after) and len(value) == before.st_size and len(value) <= cap,
         'evidence changed while read')
    return value


def sha(path):
    return hashlib.sha256(raw(path)).hexdigest()


def document(path):
    def reject(value):
        raise ValueError('nonfinite JSON: ' + value)
    def finite(value):
        result = float(value)
        need(math.isfinite(result), 'finite metadata required')
        return result
    return json.loads(raw(path), parse_constant=reject, parse_float=finite)


def present(identity):
    try:
        fields = Path('/proc', str(identity[0]), 'stat').read_text().rsplit(')', 1)[1].split()
    except FileNotFoundError:
        return False
    return fields[19] == identity[1]


def vendor():
    path = TASK / 'reference/serial_controller.py'
    source = raw(path)
    need(hashlib.sha256(source).hexdigest() == VENDOR_SHA, 'accepted metadata verifier source differs')
    module = types.ModuleType('_append_water2_metadata_vendor')
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(source, str(path), 'exec'), module.__dict__)
    # Only a fresh private metadata-validator namespace. The old accepted file
    # and every running guard/controller remain unchanged.
    module.EVENT_IDS = tuple(EVENTS)
    module.EVENT_TYPES = ('wind', 'water', 'wind')
    return module


def completion_problems(guard, native, waited):
    v = vendor()
    problems = v.guard_receipt_problems(guard, guard=GUARD, model=MODEL,
        run_dir=str(RUN), guard_event_ids=['water_1', 'wind_2'], gpu_uuid=UUID,
        mode='spawn', policy=LIMITS, guard_config_sha256=GUARD_SHA)
    problems += v.native_result_problems(native, lock_sha256=LOCK_SHA,
        input_sha256=INPUT_SHA, covers_full_prefix=True, profile=PROFILE,
        scenario_kind='wind', full_history=True)
    if guard.get('errors') != []:
        problems.append('original guard has recorded errors')
    reaping = guard.get('reaping', {})
    if (reaping.get('method') != 'supervisor_popen_wait'
            or reaping.get('model_process_absent_after') is not True
            or type(reaping.get('exit_code')) is not int or reaping['exit_code'] != 0):
        problems.append('original owning Popen wait is not a verified success')
    if (waited.get('pid') != MODEL[0] or str(waited.get('start_ticks')) != MODEL[1]
            or waited.get('reaped') is not True or type(waited.get('exit_code')) is not int
            or waited['exit_code'] != 0):
        problems.append('original child wait receipt differs')
    revision = native.get('completion_policy_revision', {})
    if (revision.get('max_excess_depth_m') != 1e-4
            or revision.get('mean_excess_depth_m') != 1e-4/300
            or revision.get('controller_plan_sha256') != PLAN_SHA):
        problems.append('predecessor water1 policy differs from its accepted 100 um plan')
    return problems


def verify_occurrence_chain(occurrences, start_s_hex, end_s_hex):
    """Accept pending recession only with its actual completed continuation.

    This validates lifecycle metadata, not physical completion by itself.
    The caller still checks every native quiet/water/sediment audit, exact
    export sum, accepted checkpoint, source identity and original Popen wait.
    """
    need(type(occurrences) is list and bool(occurrences), 'water1 occurrence chain is missing')
    previous = float.fromhex(start_s_hex)
    for index, occurrence in enumerate(occurrences):
        need(occurrence['event_id'] == 'water_1'
             and occurrence['kind'] == ('storm' if index == 0 else 'recession'),
             'water1 storm/recession order or event identity differs')
        clocks = occurrence['clocks']
        left, right = float.fromhex(clocks['start_s_hex']), float.fromhex(clocks['end_s_hex'])
        need(left.hex() == previous.hex() and right >= left
             and Fraction(clocks['realized_elapsed_s']) == Fraction(right) - Fraction(left),
             'water1 occurrence clock gap, overlap or elapsed mismatch')
        expected_role = 'boundary' if index == len(occurrences) - 1 else 'pending_recession'
        need(occurrence['role_after'] == expected_role,
             'water1 occurrence lacks its genuine final recession boundary')
        previous = right
    need(previous.hex() == float.fromhex(end_s_hex).hex(),
         'water1 occurrence chain does not reach its accepted event boundary')


def verify_complete():
    need(not (RUN / 'model/failure.json').exists(), 'predecessor has native failure evidence')
    guard = document(OLD / 'guard_exit_LOCAL_ONLY.json')
    native = document(RUN / 'model/result.json')
    waited = document(RUN / 'exit.json')
    problems = completion_problems(guard, native, waited)
    need(not problems, '; '.join(problems))
    need(not present(GUARD) and not present(MODEL), 'original predecessor owner/model remains present')
    need(sha(OLD / 'guard_config_LOCAL_ONLY.json') == GUARD_SHA, 'original guard configuration changed')
    for path, digest in document(OLD / 'guard_config_LOCAL_ONLY.json')['expected_sha256'].items():
        need(sha(path) == digest, 'original guard-pinned source/evidence changed: ' + path)
    clock = guard['event_clock']
    need(clock['accepted_prefix'] == ['water_1', 'wind_2'] and clock['resolved'] is True
         and clock['expired'] is False and clock['paused'] is False and not clock['flags']
         and clock['frozen_at_process_exit'] is True, 'predecessor guard final clock is not accepted')
    need([row['event_id'] for row in clock['completed']] == ['water_1', 'wind_2']
         and all(0 <= row['active_wall_s'] <= LIMITS['event_wall_s'] for row in clock['completed']),
         'predecessor event wall budget exceeded')
    resources = guard['resources']
    need(resources['peak_rss_bytes'] <= LIMITS['rss_limit_bytes']
         and resources['peak_driver_device_bytes'] <= LIMITS['driver_device_limit_mib'] << 20
         and resources['cpu']['used_s'] <= LIMITS['aggregate_cpu_soft_s']
         and max(resources['logs'].values()) <= LIMITS['per_log_limit_bytes'], 'predecessor resource budget exceeded')
    previous = 0.
    for event in native['accepted_events']:
        clocks = event['clocks']
        start, end = float.fromhex(clocks['start_s_hex']), float.fromhex(clocks['end_s_hex'])
        need(start.hex() == previous.hex() and end >= start
             and Fraction(clocks['realized_elapsed_s']) == Fraction(end) - Fraction(start), 'prefix clock gap or replay')
        previous = end
    water_clocks = native['accepted_events'][1]['clocks']
    verify_occurrence_chain(native['water']['occurrences'],
                            water_clocks['start_s_hex'], water_clocks['end_s_hex'])
    totals = None
    storms = []
    for occurrence in native['water']['occurrences']:
        need(occurrence['event_id'] != 'water_2', 'water2 was already executed in predecessor')
        audit = occurrence['native_audit']
        water, sediment = audit['water'], audit['sediment']
        need(audit['quiet']['ready'] is True, 'native occurrence is not quiet')
        need(water['closes'] is True and abs(water['global_residual_m3']) <= water['global_bound_m3']
             and water['max_cell_residual_m3'] <= water['cell_bound_m3'], 'native water budget does not close')
        need(sediment['closes'] is True
             and all(abs(v) <= sediment['class_closure_bound_kg'] for v in sediment['class_closure_residual_kg'])
             and all(v == 0 for v in sediment['mobile_kg']), 'native sediment budget/load incomplete')
        values = [Fraction(v) for v in occurrence['sediment_export_by_class_kg']]
        totals = values if totals is None else [a+b for a,b in zip(totals, values)]
        if occurrence['event_id'] == 'water_1' and occurrence['kind'] == 'storm':
            storms.append(occurrence)
            need(float.fromhex(occurrence['rain_end_s_hex'])
                 - float.fromhex(occurrence['clocks']['start_s_hex']) == 600., 'original water1 rainfall truncated')
    need(len(storms) == 1, 'water1 storm missing or duplicated')
    cumulative = native['water']['cumulative']
    need(totals == [Fraction(v) for v in cumulative['sediment_export_by_class_kg_exact']], 'prefix export counted twice or omitted')
    ledger = native['water']['native_lifecycle_ledger']
    need(abs(ledger['residual_m3']) <= ledger['residual_bound_m3'] and native['water_reset'] is False,
         'native lifecycle water budget/reset mismatch')
    reference = native['last_checkpoint']
    path = RUN / 'model/restart/after_03_wind_2.json'
    need(reference['path'] == str(path) and sha(path) == reference['sha256'], 'exact accepted terminal wind2 checkpoint required')
    envelope = document(path)
    need(envelope['next_event_index'] == 3 and [r['event_id'] for r in envelope['state']['accepted']] == EVENTS
         and envelope['head']['role'] == 'boundary' and envelope['head']['time_s_hex'] == previous.hex()
         and envelope['epoch'] == dict(kind='original', prefix_accounting_complete=True), 'accepted terminal prefix differs')
    need(envelope['identity']['source_lock_sha256'] == LOCK_SHA
         and envelope['identity']['input_manifest_sha256'] == INPUT_SHA, 'terminal checkpoint source/input differs')
    return dict(completion_verified=True, original_parent_reaping_verified=True,
        imported_prefix=EVENTS, checkpoint=dict(path=str(path),sha256=reference['sha256']),
        source_lock_sha256=LOCK_SHA, input_manifest_sha256=INPUT_SHA, final_native_time_s_hex=previous.hex(),
        budget_checks_passed=True, predecessor_model_actions=0)


def observe():
    if (RUN / 'model/failure.json').exists():
        return 'native_failure', document(RUN / 'model/failure.json')
    if (OLD / 'guard_exit_LOCAL_ONLY.json').exists():
        if present(GUARD) or present(MODEL):
            return 'exiting', dict(reason='exit receipt published; waiting for original processes to be reaped',
                predecessor_model_actions=0)
        try:
            return 'complete_verified', verify_complete()
        except (ValueError, KeyError, TypeError) as exc:
            return 'completion_refused', dict(reason=str(exc),predecessor_model_actions=0)
    guard = document(OLD / 'guard_state_LOCAL_ONLY.json')
    need(guard.get('supervisor', {}).get('pid') == GUARD[0]
         and guard['supervisor'].get('start_ticks') == GUARD[1]
         and guard.get('model', {}).get('pid') == MODEL[0]
         and guard['model'].get('start_ticks') == MODEL[1], 'predecessor owner/model birth metadata differs')
    if not present(GUARD):
        # The atomic exit receipt can appear between the first exists/read and
        # the process check. Re-enter the final gate on the next observation.
        if (OLD / 'guard_exit_LOCAL_ONLY.json').exists():
            return 'exiting', dict(reason='owner exited during status read; final receipt now present',
                predecessor_model_actions=0)
        raise ValueError('predecessor owning supervisor missing without its exit receipt')
    pause = guard.get('pause')
    problems = guard.get('hold_error') or guard.get('violations') or guard.get('errors')
    if pause and pause.get('auto_resume') is True and not pause.get('additional_reasons') and not problems:
        return 'recoverable_pause', dict(reason=pause.get('reason'),utc=guard['utc'],predecessor_model_actions=0)
    if pause or problems:
        return 'guard_hold', dict(pause=guard.get('pause'),errors=guard.get('errors'),violations=guard.get('violations'))
    return 'running', dict(active_event=guard['event_clock']['current_event_id'],utc=guard['utc'],predecessor_model_actions=0)


if __name__ == '__main__':
    status, facts = observe()
    print(json.dumps(dict(status=status,facts=facts),indent=2))
