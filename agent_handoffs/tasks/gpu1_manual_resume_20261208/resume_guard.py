"""One explicitly authorized resume of an existing telemetry-held process.

Loads the unchanged, reviewed per-event supervisor. Its attach protocol retains
the original parent as the genuine reaper. No model/config/source/limit change.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import signal
import time

BASE = Path('/home/okin/MASY/agent_handoffs/tasks/per_event_supervision_20261201/controls/supervisor.py')
BASE_SHA = 'aeed998fc663970adae5629cc4c4a684fef9042998bd523e998307cbd23903fa'
if hashlib.sha256(BASE.read_bytes()).hexdigest() != BASE_SHA:
    raise RuntimeError('unchanged supervisor baseline required')
spec = importlib.util.spec_from_file_location('manual_resume_base', BASE)
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)


def validate_prior(prior, request, config):
    """Only the named, unchanged telemetry hold is authorized for recovery."""
    if prior.get('status') != 'paused:device_monitor_unavailable':
        raise s.Refusal('prior supervisor is not in the named telemetry hold')
    if prior.get('hold_error') or prior.get('errors') or prior.get('stop_signal') is not None:
        raise s.Refusal('prior supervisor has another error or stop request')
    if [v.get('reason') for v in prior.get('violations', [])] != ['device_monitor_unavailable']:
        raise s.Refusal('only the explicitly acknowledged telemetry violation is recoverable')
    p = prior.get('pause', {})
    if (p.get('reason') != 'device_monitor_unavailable' or p.get('additional_reasons')
            or p.get('stop_confirmed') is not True or p.get('utc') != request['pause_utc']):
        raise s.Refusal('pause identity or reason changed')
    model, parent = prior.get('model', {}), prior.get('supervisor', {})
    if ((model.get('pid'), model.get('start_ticks'), parent.get('pid'), parent.get('start_ticks'))
            != (config.model_pid, config.model_start, config.parent_pid, config.parent_start)):
        raise s.Refusal('prior process birth identities differ')
    if prior.get('gpu_uuid') != config.gpu_uuid or prior.get('run_dir') != config.run_dir:
        raise s.Refusal('prior GPU or run differs')
    if parent.get('config_sha256') != request['original_config_sha256']:
        raise s.Refusal('original configuration differs')
    ec = prior.get('event_clock', {})
    if (ec.get('expired') or ec.get('flags') or ec.get('resolved') is not True
            or ec.get('paused') is not True or ec.get('pause_count') != 1
            or len(ec.get('pauses', [])) != 1 or ec['pauses'][0].get('end_utc') is not None
            or ec.get('event_ids') != list(config.event_ids)):
        raise s.Refusal('prior event/pause clock cannot be preserved exactly by this narrow adapter')
    for key, value in (('event_wall_s', config.event_wall_s),
                       ('aggregate_cpu_soft_s', config.cpu_soft_s),
                       ('aggregate_cpu_hard_s', config.cpu_hard_s),
                       ('rss_limit_bytes', config.rss_limit_bytes),
                       ('driver_device_limit_mib', config.device_limit_mib),
                       ('per_log_limit_bytes', config.log_limit_bytes)):
        if prior.get('policy', {}).get(key) != value:
            raise s.Refusal('original limit differs: ' + key)
    return ec


def seed_clock(clock, prior_clock, now_wall, now_mono):
    """Use original wall epochs, mapped to this process's monotonic anchor."""
    if list(clock.event_ids[:clock.accepted]) != prior_clock['accepted_prefix']:
        raise s.Refusal('native accepted prefix differs from prior guard')
    if clock.current_event_id != prior_clock['current_event_id']:
        raise s.Refusal('current event differs from prior guard')
    clock.pauses = []
    clock.carry_active_s = 0.0
    for item in prior_clock['pauses']:
        a = s.epoch_from_iso(item['start_utc'])
        b = None if item['end_utc'] is None else s.epoch_from_iso(item['end_utc'])
        clock.pauses.append(dict(reason=item['reason'], event_id=item['event_id'],
            start_wall=a, end_wall=b, start_mono=now_mono + a - now_wall,
            end_mono=None if b is None else now_mono + b - now_wall))
    # Serialized elapsed values have millisecond precision. Refuse any larger
    # disagreement; do not reset the event allowance at attachment.
    if abs(clock.elapsed(now_mono) - prior_clock['elapsed_active_s']) > 0.003:
        raise s.Refusal('reconstructed active event time differs from the retained guard')
    clock.carry_active_s = max(0.0, prior_clock['elapsed_active_s'] + 0.0005 - clock.elapsed(now_mono))
    clock.carried_index = clock.index


class CarriedEventClock(s.EventClock):
    """Conservatively charge the prior export's <=0.5ms rounding uncertainty."""
    carry_active_s = 0.0
    carried_index = None

    def elapsed(self, now_mono):
        return super().elapsed(now_mono) + (self.carry_active_s if self.index == self.carried_index else 0.0)


class ResumeSupervisor(s.Supervisor):
    def __init__(self, config, request, **kwargs):
        self.request = request
        self.resume_attempted = self.resume_done = False
        self.prior_snapshot = None
        self.manual_resume = None
        super().__init__(config, **kwargs)

    def _prior(self):
        prior = json.loads(s.read_bounded(self.request['original_state_path'], s.MAX_SMALL_JSON_BYTES))
        validate_prior(prior, self.request, self.cfg)
        return prior

    def _startup_attach(self):
        super()._startup_attach()
        self.clock = CarriedEventClock(self.cfg.event_ids, self.cfg.event_wall_s, self.launch_epoch)
        prior = self._prior()
        st = s.read_proc_stat(self.model_pid)
        if st is None or st.state != 'T':
            raise s.Refusal('the named model must still be stopped')
        self._g_clock([])
        now_wall, now_mono = time.time(), time.monotonic()
        seed_clock(self.clock, prior['event_clock'], now_wall, now_mono)
        self.prior_snapshot = prior
        self.manual_resume = dict(authorized=True, prior_hold=prior['pause'],
            prior_violations=prior['violations'], resumed=False,
            prior_elapsed_active_s=prior['event_clock']['elapsed_active_s'],
            guard_time_precision='millisecond prior export; pause epochs reconstructed; conservative rounding charge',
            conservative_charge_s=self.clock.carry_active_s)

    def _shadow(self):
        # Recheck the original sticky reason before permitting parent handoff.
        self._prior()
        st = s.read_proc_stat(self.model_pid)
        if self._attach_mismatches(st) or st is None or st.state != 'T':
            raise s.Refusal('model must still be authentically stopped before parent handoff')
        return super()._shadow()

    def _owner_attach(self):
        if self.phase == 'owner' and not self.resume_attempted:
            self.resume_attempted = True
            prior = self._prior()
            st, parent = s.read_proc_stat(self.model_pid), s.read_proc_stat(self.parent_pid)
            problems = self._attach_mismatches(st)
            if problems or st is None or st.state != 'T' or parent is None or parent.state != 'T':
                raise RuntimeError('stopped parent/model identities required before manual resume: ' + str(problems))
            self._g_clock([])
            seed_clock(self.clock, prior['event_clock'], time.time(), time.monotonic())
            self.manual_resume['conservative_charge_s'] = self.clock.carry_active_s
            urgent = []
            self._g_cpu(urgent, st)
            if urgent:
                for reason, detail in urgent:
                    self._pause_model(reason, detail, auto_resume=False)
                return super()._owner_attach()
            triggers = self._evaluate(st)
            self._g_gpu(triggers, force=True)
            self._g_source(triggers, force=True)
            if self.stop_signal is not None:
                triggers.append(('manual_resume_cancelled', 'supervisor stop request'))
            if triggers or not self.clock.resolved or self.hold_error:
                for reason, detail in triggers or [('manual_resume_refused', 'unresolved guard state')]:
                    self._pause_model(reason, detail, auto_resume=False)
                return super()._owner_attach()
            # Authenticate again after fallible probes, immediately before the
            # sole model SIGCONT. The old parent must stay stopped until exit.
            st, parent = s.read_proc_stat(self.model_pid), s.read_proc_stat(self.parent_pid)
            if self._attach_mismatches(st) or st.state != 'T' or parent.state != 'T':
                raise RuntimeError('process identity changed during resume checks')
            self._journal(dict(kind='authorized_manual_resume_attempt',
                original_hold=prior['pause'], original_violations=prior['violations']))
            # Charge time starting BEFORE SIGCONT, conservatively including the
            # signal/journal gap rather than granting uncharged execution time.
            self.clock.resume(time.time(), time.monotonic())
            self._signal('model_group', signal.SIGCONT, 'user_authorized_resume_after_telemetry_recovery')
            self.resume_done = True
            self.manual_resume.update(resumed=True, resumed_utc=s.utc_now(),
                retained_model_pid=self.model_pid, retained_model_start_ticks=self.model_start,
                original_parent_receipt_policy='retain original telemetry-violation receipt; effective resumed supervision is recorded separately')
            self._journal(dict(kind='authorized_manual_resume', **self.manual_resume))
        elif self.resume_done and self.pause is None:
            st = s.read_proc_stat(self.model_pid)
            if st is not None and st.start_ticks == self.model_start and st.state == 'T':
                self._pause_model('unexpected_model_stop_after_resume',
                    'model stopped outside this supervisor; explicit instruction required', auto_resume=False)
        return super()._owner_attach()

    def _view(self):
        view = super()._view()
        view['authorized_manual_resume'] = self.manual_resume
        return view


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--request', required=True)
    args = parser.parse_args()
    config = s.load_config(args.config, 'attach')
    self_path = str(Path(__file__).resolve())
    if config.expected_sha256.get(self_path) != s.sha256_file(self_path):
        raise s.Refusal('resume wrapper must be source-pinned')
    path = str(Path(args.request).resolve())
    if path not in config.expected_sha256 or s.sha256_file(path) != config.expected_sha256[path]:
        raise s.Refusal('explicit resume request must be source-pinned')
    request = json.loads(s.read_bounded(path, s.MAX_SMALL_JSON_BYTES))
    if request.get('user_instruction') != 'resume gpu1' or request.get('allow_resume') is not True:
        raise s.Refusal('exact user authorization required')
    return ResumeSupervisor(config, request, install_signal_handlers=True).run()


if __name__ == '__main__':
    raise SystemExit(main())
