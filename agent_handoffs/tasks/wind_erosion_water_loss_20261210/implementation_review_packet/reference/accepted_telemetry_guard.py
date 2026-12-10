"""Source-pinned operational recovery; no model/restart/physics changes.

The unchanged vendor retains resource checks, model identity, clocks and genuine
Popen reaping. This adapter distinguishes its predecessor holder from the model's
real parent, and recovers only NVIDIA-monitoring pauses under explicit authority.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time
import types

BASE = Path('/home/okin/MASY/agent_handoffs/tasks/per_event_supervision_20261201/controls/supervisor.py')
BASE_SHA = 'aeed998fc663970adae5629cc4c4a684fef9042998bd523e998307cbd23903fa'
raw = BASE.read_bytes()
if hashlib.sha256(raw).hexdigest() != BASE_SHA:
    raise RuntimeError('unchanged vendor source required')
s = types.ModuleType('telemetry_recovery_vendor')
s.__file__ = str(BASE)
sys.modules[s.__name__] = s
exec(compile(raw, str(BASE), 'exec'), s.__dict__)

POLICY = dict(consecutive_failures=3, outage_s=30, healthy_reads=2,
              healthy_spacing_s=1, auto_resume=True)
MAX_PAUSES = 1024
TASK = Path(__file__).resolve().parent.parent
TARGETS = {
    'gpu0': dict(model_pid=3784006, model_start='157665405', parent_pid=3783996,
        parent_start='157665351', holder_pid=3783996, holder_start='157665351',
        gpu_uuid='GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871',
        run_dir='/home/okin/MASY/agent_handoffs/tasks/thin_soil_numerics_20261208/full_wtw_01_LOCAL_ONLY',
        entry='masy.paired_shallow_wtw_runner:main'),
    'gpu1': dict(model_pid=3018145, model_start='147550021', parent_pid=3018142,
        parent_start='147549979', holder_pid=3758163, holder_start='157462283',
        gpu_uuid='GPU-b02858c1-29c3-9ea9-33b1-831c33f8cf75',
        run_dir='/home/okin/MASY/agent_handoffs/tasks/tripled_rain_pair_20261207/wind_1080/full_01_LOCAL_ONLY',
        entry='masy.paired_current_runner:main'),
}


def strict_json(raw):
    def constant(value):
        raise ValueError('nonfinite JSON: ' + value)
    def number(value):
        n = float(value)
        if not math.isfinite(n):
            raise ValueError('nonfinite JSON number')
        return n
    return json.loads(raw, parse_constant=constant, parse_float=number)


class Telemetry:
    """Only non-cached probe attempts count; readiness needs actual good reads."""
    def __init__(self):
        self.failures = self.good_reads = self.samples = self.total_failures = 0
        self.bad_since = self.good_since = self.last_at = None
        self.last_ok = False

    def observe(self, good, started, ended):
        self.samples += 1
        self.last_at, self.last_ok = ended, bool(good)
        if good:
            self.failures = 0
            self.bad_since = None
            self.good_reads += 1
            if self.good_since is None:
                self.good_since = ended
        else:
            self.failures += 1
            self.total_failures += 1
            self.good_reads = 0
            self.good_since = None
            if self.bad_since is None:
                self.bad_since = started

    def unavailable(self, now):
        return self.bad_since is not None and (self.failures >= POLICY['consecutive_failures']
            or now - self.bad_since >= POLICY['outage_s'])

    def ready(self, now):
        return (self.last_ok and self.good_reads >= POLICY['healthy_reads']
            and self.last_at - self.good_since >= POLICY['healthy_spacing_s']
            and 0 <= now - self.last_at <= 10)

    def view(self, now):
        return dict(samples=self.samples, consecutive_failures=self.failures,
            consecutive_healthy_reads=self.good_reads, total_failed_queries=self.total_failures,
            last_sample_ok=self.last_ok, last_sample_age_s=None if self.last_at is None else max(0., now-self.last_at),
            outage_s=0. if self.bad_since is None else max(0., now-self.bad_since),
            ready_to_resume=self.ready(now))


class CarriedClock(s.EventClock):
    """Preserve the preceding guard's authoritative elapsed export, conservatively.

    All real pause epochs remain represented. The signed carry reconciles wall
    epochs with the original monotonic measurement; it never resets allowance.
    """
    adjustment = 0.
    carried_index = None
    prior_completed = None

    def elapsed(self, now):
        return super().elapsed(now) + (self.adjustment if self.index == self.carried_index else 0.)

    def snapshot(self, wall, mono):
        out = super().snapshot(wall, mono)
        for item in out['completed']:
            eid = item['event_id']
            if self.prior_completed and eid in self.prior_completed:
                item['active_wall_s'] = self.prior_completed[eid]
                item['active_time_source'] = 'preceding_guard_export'
            elif self.carried_index is not None and eid == self.event_ids[self.carried_index]:
                item['active_wall_s'] = round(item['active_wall_s'] + self.adjustment, 3)
                item['monotonic_carry_adjustment_s'] = self.adjustment
        out['pauses'] = [dict(reason=p['reason'], event_id=p['event_id'],
            start_utc=s.iso_from_epoch(p['start_wall']),
            end_utc=None if p['end_wall'] is None else s.iso_from_epoch(p['end_wall']),
            duration_s=round((wall if p['end_wall'] is None else p['end_wall'])-p['start_wall'], 3))
            for p in self.pauses]
        out['monotonic_carry_adjustment_s'] = self.adjustment
        out['prior_export_precision_s'] = .001
        return out


def restore_clock(clock, prior, wall, mono):
    pauses = prior.get('pauses', [])
    if not (prior.get('resolved') is True and prior.get('paused') is True and not prior.get('expired')
            and not prior.get('flags') and prior.get('pause_count') == len(pauses)
            and 0 < len(pauses) < MAX_PAUSES and prior.get('event_ids') == list(clock.event_ids)
            and prior.get('accepted_prefix') == list(clock.event_ids[:clock.accepted])
            and prior.get('current_event_id') == clock.current_event_id):
        raise s.Refusal('complete unchanged event/pause journal required')
    elapsed = prior.get('elapsed_active_s')
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or not 0 <= elapsed <= clock.wall_s:
        raise s.Refusal('invalid prior active allowance')
    staged, previous_end = [], None
    for i, item in enumerate(pauses):
        a = s.epoch_from_iso(item['start_utc'])
        b = None if item['end_utc'] is None else s.epoch_from_iso(item['end_utc'])
        if (item['event_id'] not in clock.event_ids or not isinstance(item['reason'], str)
                or not math.isfinite(a) or a > wall + 1 or (previous_end is not None and a < previous_end)
                or (b is None) != (i == len(pauses)-1)
                or (b is not None and (not math.isfinite(b) or b < a))):
            raise s.Refusal('invalid pause epochs')
        staged.append(dict(reason=item['reason'], event_id=item['event_id'], start_wall=a, end_wall=b,
            start_mono=mono+(a-wall), end_mono=None if b is None else mono+(b-wall)))
        previous_end = b
    completed_rows = prior.get('completed', [])
    if [r.get('event_id') for r in completed_rows] != prior['accepted_prefix']:
        raise s.Refusal('completed event journal differs from the accepted prefix')
    completed = {r['event_id']: r['active_wall_s'] for r in completed_rows}
    if any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= clock.wall_s
           for v in completed.values()):
        raise s.Refusal('a preceding completed event exceeded its allowance')
    clock.pauses = staged
    clock.adjustment = 0.
    clock.carried_index = clock.index
    # Upper endpoint of the preceding rounded-millisecond observation. This is
    # a conservative charge, including any preceding supervisor's earlier carry.
    clock.adjustment = float(elapsed) + .0005 - s.EventClock.elapsed(clock, mono)
    clock.prior_completed = completed


class RecoverySupervisor(s.Supervisor):
    def __init__(self, config, request, **kwargs):
        self.request = request
        self.holder_pid = request['holder']['pid']
        self.holder_start = request['holder']['start_ticks']
        self.telemetry = Telemetry()
        self.inherited = None
        self.initial_installed = False
        self.resume_count = 0
        self.holder_retirement = None
        super().__init__(config, **kwargs)
        if (type(self.holder_pid) is not int or self.holder_pid <= 1
                or self.holder_pid in (self.model_pid, self.own_pid)
                or type(self.holder_start) is not str or not self.holder_start.isdecimal()):
            raise s.Refusal('distinct, explicit holder PID and birth required')

    def _journal(self, entry):
        if (entry.get('kind') == 'pause' and entry.get('reason') == 'device_monitor_unavailable'
                and entry.get('auto_resume') is True):
            entry = dict(entry, resume_policy='two actual healthy samples and all fresh checks; monitoring-only recovery')
        return super()._journal(entry)

    def _holder(self, *, wanted=None):
        st = s.read_proc_stat(self.holder_pid)
        if st is None or st.start_ticks != self.holder_start or st.state in ('Z','X','t'):
            raise s.Refusal('current holder birth is not live')
        if wanted is not None and st.state != wanted:
            raise s.Refusal('current holder has unexpected state: ' + st.state)
        if os.stat(f'/proc/{self.holder_pid}').st_uid != os.geteuid():
            raise s.Refusal('foreign holder owner')
        raw = s.read_bounded(f'/proc/{self.holder_pid}/cmdline', 1 << 20)
        if hashlib.sha256(raw).hexdigest() != self.request['holder_cmdline_sha256']:
            raise s.Refusal('holder command identity changed')
        return st

    def _prior(self):
        d = strict_json(s.read_bounded(self.request['holder_state_path'], 1 << 20))
        c, p = self.cfg, d.get('pause') or {}
        if (d.get('status') != 'paused:device_monitor_unavailable' or d.get('hold_error')
                or d.get('errors') or d.get('stop_signal') is not None
                or [v.get('reason') for v in d.get('violations', [])] != ['device_monitor_unavailable']
                or p.get('additional_reasons') or p.get('stop_confirmed') is not True
                or p.get('utc') != self.request['pause_utc']
                or d.get('run_dir') != c.run_dir or d.get('gpu_uuid') != c.gpu_uuid
                or (d.get('supervisor', {}).get('pid'), d.get('supervisor', {}).get('start_ticks'))
                    != (self.holder_pid, self.holder_start)
                or d['supervisor'].get('config_sha256') != self.request['holder_config_sha256']
                or (d.get('model', {}).get('pid'), d.get('model', {}).get('start_ticks'))
                    != (self.model_pid, self.model_start)):
            raise s.Refusal('only the named unchanged telemetry-only hold may be recovered')
        for key, value in dict(event_wall_s=c.event_wall_s, aggregate_cpu_soft_s=c.cpu_soft_s,
                aggregate_cpu_hard_s=c.cpu_hard_s, rss_limit_bytes=c.rss_limit_bytes,
                driver_device_limit_mib=c.device_limit_mib, per_log_limit_bytes=c.log_limit_bytes).items():
            if d.get('policy', {}).get(key) != value:
                raise s.Refusal('actual resource policy changed: ' + key)
        return d

    def _startup_attach(self):
        super()._startup_attach()
        holder = self._holder()
        if holder.state == 'T':
            raise s.Refusal('holder already stopped; another takeover may exist')
        st = s.read_proc_stat(self.model_pid)
        if st is None or st.state != 'T':
            raise s.Refusal('model must still be stopped')
        if self.holder_pid != self.parent_pid:
            parent = s.read_proc_stat(self.parent_pid)
            if parent is None or parent.state != 'T':
                raise s.Refusal('distinct real reaper must remain stopped')
        self.clock = CarriedClock(self.cfg.event_ids, self.cfg.event_wall_s, self.launch_epoch)
        self._g_clock([])
        self.inherited = self._prior()
        restore_clock(self.clock, self.inherited['event_clock'], time.time(), time.monotonic())

    def _arm_template(self):
        return dict(super()._arm_template(), holder_pid=self.holder_pid,
            holder_start_ticks=self.holder_start, holder_config_sha256=self.request['holder_config_sha256'],
            request_sha256=self.cfg.expected_sha256.get(self.request.get('request_path', '')))

    def _stop_holder(self):
        if self._holder().state == 'T':
            raise s.Refusal('holder already stopped before this handoff')
        os.kill(self.holder_pid, signal.SIGSTOP)
        self.signal_count += 1
        entry = dict(kind='signal', utc=s.utc_now(), target='superseded_holder', pid=self.holder_pid,
            signal='SIGSTOP', purpose='user_authorized_guard_policy_handoff')
        self.signal_journal.append(entry)
        self._journal(entry)

    def _shadow(self):
        if self.stop_signal is not None:
            return self._finalize('shadow_stopped_by_signal_original_supervisor_still_owner')
        st = s.read_proc_stat(self.model_pid)
        problems = self._attach_mismatches(st)
        if problems or st is None or st.state != 'T':
            raise s.Refusal('stopped model identity changed: ' + str(problems))
        if self._holder().state == 'T':
            raise s.Refusal('holder already stopped before this handoff')
        self._prior()
        triggers = self._evaluate(st)
        blockers = [reason+': '+detail for reason, detail in triggers]
        if self.errors or self.violations or self.hold_error:
            blockers.append('supervisor has an unresolved error or violation')
        if not self.clock.resolved:
            blockers.append('event clock unresolved')
        if not self.telemetry.ready(time.monotonic()):
            blockers.append('two actual healthy GPU samples required')
        if Path(self.cfg.run_dir, 'model/failure.json').exists():
            blockers.append('native failure record exists')
        observed = dict(fsize=s._rlimit(resource.prlimit(self.model_pid, resource.RLIMIT_FSIZE)),
            nofile=s._rlimit(resource.prlimit(self.model_pid, resource.RLIMIT_NOFILE)),
            core=s._rlimit(resource.prlimit(self.model_pid, resource.RLIMIT_CORE)))
        self.resources['observed_rlimits'] = observed
        if observed != dict(fsize=[s.FILE_LIMIT_BYTES]*2, nofile=[s.NOFILE_LIMIT]*2, core=[s.CORE_LIMIT]*2):
            blockers.append('retained kernel limits differ')
        parent = s.read_proc_stat(self.parent_pid)
        if self.holder_pid != self.parent_pid and (parent is None or parent.state != 'T'):
            blockers.append('real reaper is no longer stopped')
        if os.path.lexists(Path(self.cfg.run_dir, 'exit.json')):
            blockers.append('original exit receipt already exists')
        self.blockers, self.ready = blockers[:16], not blockers
        self.arm_problems = []
        try:
            raw = s.read_bounded(self.cfg.arm_path, 65536)
            self.arm_problems = s.validate_arm(strict_json(raw), self._arm_template())
        except FileNotFoundError:
            self.arm_problems = ['arm file absent']
        except (OSError, ValueError) as exc:
            self.arm_problems = ['arm file incomplete or unreadable: ' + str(exc)[:150]]
        if not self.ready or self.arm_problems:
            return
        st = s.read_proc_stat(self.model_pid)
        if self._attach_mismatches(st) or st.state != 'T':
            raise s.Refusal('identity changed before holder handoff')
        if self._holder().state == 'T':
            raise s.Refusal('holder changed before the single handoff stop')
        self._stop_holder()
        self.phase = 'handoff_pending'
        self.handoff = dict(requested_utc=s.utc_now(), arm_sha256=hashlib.sha256(raw).hexdigest(),
            holder_pid=self.holder_pid, holder_start_ticks=self.holder_start,
            real_reaper_pid=self.parent_pid, real_reaper_start_ticks=self.parent_start,
            model_signalled_during_handoff=False)

    def _tick_attach(self):
        if self.phase == 'shadow':
            self._shadow()
            if self.phase != 'handoff_pending':
                return
        if self.phase == 'handoff_pending':
            try:
                holder = self._holder()
            except Exception as exc:
                self.phase = 'owner'
                self._hold_error('holder_lost_during_handoff', str(exc))
                return self._owner_attach()  # preserve vendor orphan/parent-loss handling
            if holder.state != 'T':
                return
            parent = s.read_proc_stat(self.parent_pid)
            if parent is None or parent.start_ticks != self.parent_start or parent.state != 'T':
                self.phase = 'owner'
                self._hold_error('reaper_changed_during_handoff', 'real original reaper is not stopped')
                self._pause_model('supervisor_chain_error', 'reaper changed during handoff', auto_resume=False)
                return self._owner_attach()
            self.phase = 'owner'
            self.handoff['holder_stop_confirmed_utc'] = s.utc_now()
            self._journal(dict(kind='handoff', **self.handoff))
        if self.phase == 'owner':
            self._owner_attach()
        elif self.phase == 'finishing':
            self._finishing_attach()

    def _owner_attach(self):
        st = s.read_proc_stat(self.model_pid)
        if self._model_status(st) == 'alive':
            chain_ok = True
            try:
                self._holder(wanted='T')
            except Exception as exc:
                chain_ok = False
                self._pause_model('supervisor_chain_error', str(exc), auto_resume=False)
                self._hold_error('superseded_holder_not_stopped', str(exc))
                # Always reach the vendor's parent-loss handling and guards.
                # In particular a lost Popen parent reparents the model, and
                # only its require_parent=False path can safely stop that group.
            if (chain_ok and not self.initial_installed and self.pause is None
                    and not self.errors and not self.violations and not self.hold_error):
                prior = self._prior()  # frozen only AFTER the actual holder stop
                self._g_clock([])
                restore_clock(self.clock, prior['event_clock'], time.time(), time.monotonic())
                self.inherited = prior
                self.pause = dict(prior['pause'], auto_resume=True, additional_reasons=[],
                    resume_policy='two actual healthy samples and all fresh guards; monitoring-only recovery',
                    inherited_telemetry_hold=True)
                self.initial_installed = True
                self._journal(dict(kind='inherited_telemetry_hold_acknowledged',
                    prior_violations=prior['violations'], real_reaper_pid=self.parent_pid,
                    current_holder_pid=self.holder_pid))
        return super()._owner_attach()

    def _g_gpu(self, triggers, force=False):
        start = time.monotonic()
        if not force and self.gpu_last is not None and start-self.gpu_last < self.cfg.gpu_interval_s:
            return
        self.gpu_last = start
        try:
            reading = self.gpu_probe(self.cfg.gpu_uuid)
            if (type(reading) is not s.GpuReading or reading.uuid != self.cfg.gpu_uuid
                    or type(reading.memory_used_mib) is not int or reading.memory_used_mib < 0):
                raise RuntimeError('probe did not return a valid selected-device reading')
        except Exception as exc:
            now = time.monotonic()
            self.telemetry.observe(False, start, now)
            self.resources['gpu'] = dict(ok=False, utc=s.utc_now(), error=f'{type(exc).__name__}: {exc}'[:300])
            if self.telemetry.unavailable(now):
                triggers.append(('device_monitor_unavailable', self.resources['gpu']['error']))
            return
        ended = time.monotonic()
        crossed_deadline = (self.telemetry.bad_since is not None
            and ended-self.telemetry.bad_since >= POLICY['outage_s'])
        outage_duration = 0. if self.telemetry.bad_since is None else ended-self.telemetry.bad_since
        self.telemetry.observe(True, start, ended)
        self.resources['gpu'] = dict(ok=True, utc=s.utc_now(), uuid=reading.uuid,
            memory_used_mib=reading.memory_used_mib, utilization_pct=reading.utilization_pct)
        self.resources['peak_driver_device_bytes'] = max(self.resources['peak_driver_device_bytes'], reading.memory_used_mib*(1<<20))
        if reading.memory_used_mib > self.cfg.device_limit_mib:
            triggers.append(('driver_device_limit', f'{reading.memory_used_mib} MiB'))
        if crossed_deadline:
            triggers.append(('device_monitor_unavailable',
                f'query recovered after {outage_duration:.3f}s outage; a second healthy sample is required'))

    def _pause_model(self, reason, detail='', *, auto_resume=False, require_parent=True):
        if self._model_status(s.read_proc_stat(self.model_pid)) != 'alive':
            if reason != 'device_monitor_unavailable':
                self._violation(reason, detail)
            return False  # no false signal-auth failure after a natural exit
        if reason == 'device_monitor_unavailable':
            if self.pause is None and len(self.clock.pauses) >= MAX_PAUSES-1:
                reason, detail, auto_resume = 'monitor_pause_history_capacity', 'bounded control history exhausted', False
            else:
                auto_resume = True
        before = self.signal_count
        held = super()._pause_model(reason, detail, auto_resume=auto_resume, require_parent=require_parent)
        if self.phase == 'handoff_pending' and self.handoff is not None and self.signal_count > before:
            self.handoff['model_signalled_during_handoff'] = True
        if held and self.pause and self.pause['reason'] == 'device_monitor_unavailable' and self.pause['auto_resume']:
            self.pause['resume_policy'] = 'automatic after two actual healthy samples and all fresh checks'
        return held

    def _owner_guards(self, st):
        super()._owner_guards(st)  # retains urgent CPU check BEFORE fallible probes
        p = self.pause
        if not (p and p['reason'] == 'device_monitor_unavailable' and p['auto_resume']
                and not p['additional_reasons'] and not self.violations and not self.errors
                and not self.hold_error and self.stop_signal is None and not self.parent_lost
                and self.clock.resolved and self.telemetry.ready(time.monotonic())):
            return
        triggers = []
        self._g_cpu(triggers, s.read_proc_stat(self.model_pid))
        if not triggers:
            triggers.extend(self._evaluate(s.read_proc_stat(self.model_pid)))
            self._g_source(triggers, force=True)
            self._g_gpu(triggers, force=True)
        if Path(self.cfg.run_dir, 'model/failure.json').exists():
            triggers.append(('native_failure_record_present', 'native error must not be resumed'))
        for reason, detail in triggers:
            self._pause_model(reason, detail, auto_resume=False)
        if (triggers or not self.telemetry.ready(time.monotonic()) or not self.resources['gpu'].get('ok')
                or self.stop_signal is not None or self.hold_error or self.errors or self.violations
                or p['additional_reasons']):
            return
        problems = self._attach_mismatches(s.read_proc_stat(self.model_pid))
        parent = s.read_proc_stat(self.parent_pid)
        self._holder(wanted='T')
        st = s.read_proc_stat(self.model_pid)
        if problems or parent is None or parent.state != 'T' or st is None or st.state != 'T':
            self._pause_model('recovery_identity_error', str(problems), auto_resume=False)
            return
        self._journal(dict(kind='monitor_recovery_ready', telemetry=self.telemetry.view(time.monotonic()),
            current_active_event_s=self.clock.elapsed(time.monotonic())))
        if self.errors:
            self._pause_model('recovery_audit_error', 'could not journal recovery', auto_resume=False)
            return
        self.clock.resume(time.time(), time.monotonic())  # charge before CONT
        try:
            self._signal('model_group', signal.SIGCONT, 'authorized_healthy_monitor_recovery')
        except Exception:
            self.pause = None
            self._pause_model('recovery_signal_failed', 'SIGCONT failed', auto_resume=False)
            raise
        done = dict(p, resumed_utc=s.utc_now(), actual_health=self.telemetry.view(time.monotonic()))
        if len(self.pause_history) < 64:
            self.pause_history.append(done)
        self.pause = None
        self.resume_count += 1
        self._journal(dict(kind='monitor_recovery', **done))

    def _finishing_attach(self):
        if self.holder_pid != self.parent_pid and self.holder_retirement is None:
            if self._model_status(s.read_proc_stat(self.model_pid)) == 'alive':
                raise RuntimeError('cannot release historical holder while model lives')
            try:
                self._holder(wanted='T')
                os.kill(self.holder_pid, signal.SIGCONT)
                self.signal_count += 1
                self.holder_retirement = dict(pid=self.holder_pid, start_ticks=self.holder_start,
                    continued_utc=s.utc_now(), only_after_model_exit=True,
                    purpose='close superseded historical supervision; not the model Popen reaper')
            except Exception as exc:
                self.holder_retirement = dict(pid=self.holder_pid, start_ticks=self.holder_start,
                    failed=True, detail=str(exc)[:200], only_after_model_exit=True)
                self._hold_error('historical_holder_retirement_failed', str(exc))
            self._journal(dict(kind='historical_holder_retirement', **self.holder_retirement))
        return super()._finishing_attach()

    def _finalize(self, outcome, *, exit_code=None):
        if self.reaping is not None:
            self.reaping['original_popen_verified'] = bool(self.reaping.get('verified')
                and self.reaping.get('method') == 'original_parent_wait'
                and self.reaping.get('original_reaped') is True
                and self.reaping.get('original_exit_code') == 0
                and self.reaping.get('model_process_absent_after') is True)
            self.reaping['real_parent_pid'] = self.parent_pid
            self.reaping['real_parent_start_ticks'] = self.parent_start
        return super()._finalize(outcome, exit_code=exit_code)

    def _view(self):
        d = super()._view()
        adapter = str(Path(__file__).resolve())
        d['supervisor'].update(adapter_source=adapter,
            adapter_source_sha256=self.cfg.expected_sha256.get(adapter))
        d['policy']['telemetry_recovery'] = dict(POLICY)
        d['policy']['automatic_resume'] = 'CPU-limit adjustment or authorized monitoring-only recovery; never other violations'
        d['telemetry_status'] = self.telemetry.view(time.monotonic())
        d['telemetry_recoveries'] = self.resume_count
        d['prior_telemetry_hold'] = None if self.inherited is None else dict(
            violations=self.inherited['violations'], pause=self.inherited['pause'],
            original_active_event_s=self.inherited['event_clock']['elapsed_active_s'])
        d['superseded_holder'] = dict(pid=self.holder_pid, start_ticks=self.holder_start,
            distinct_from_real_reaper=self.holder_pid != self.parent_pid, retirement=self.holder_retirement)
        return d


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--config', required=True)
    p.add_argument('--request', required=True)
    args = p.parse_args()
    request_path = str(Path(args.request).resolve())
    request = strict_json(s.read_bounded(request_path, 1 << 20))
    if (request.get('schema') != 'masy.telemetry_recovery.v1'
            or request.get('allow_initial_resume') is not True or request.get('allow_telemetry_recovery') is not True
            or request.get('case_id') not in ('gpu0','gpu1')):
        raise s.Refusal('explicit user-authorized recovery scope required')
    s.EVENT_IDS = ('wind_1','water_1','wind_2') if request['case_id'] == 'gpu0' else ('wind_1','water_1','wind_2','water_2')
    cfg = s.load_config(args.config, 'attach')
    target = TARGETS[request['case_id']]
    for name in ('model_pid','model_start','parent_pid','parent_start','gpu_uuid','run_dir','entry'):
        if getattr(cfg, name) != target[name]:
            raise s.Refusal('only the explicitly authorized preserved case may be controlled: ' + name)
    if request['holder'] != dict(pid=target['holder_pid'], start_ticks=target['holder_start']):
        raise s.Refusal('only the named current holder may be stopped')
    case_dir = TASK / 'cases' / request['case_id']
    for name, filename in (('state_path','guard_state_LOCAL_ONLY.json'),
                           ('exit_path','guard_exit_LOCAL_ONLY.json'),('arm_path','arm_LOCAL_ONLY.json')):
        if getattr(cfg, name) != str(case_dir / filename):
            raise s.Refusal('one canonical supervisor output set per authorized case')
    for path in (request_path, str(Path(__file__).resolve())):
        if cfg.expected_sha256.get(path) != s.sha256_file(path):
            raise s.Refusal('recovery source and request must be pinned')
    if request.get('request_path') != request_path:
        raise s.Refusal('request path identity differs')
    if cfg.expected_sha256.get(request['holder_config_path']) != request['holder_config_sha256']:
        raise s.Refusal('original holder configuration must remain pinned')
    return RecoverySupervisor(cfg, request, install_signal_handlers=True).run()


if __name__ == '__main__':
    raise SystemExit(main())
