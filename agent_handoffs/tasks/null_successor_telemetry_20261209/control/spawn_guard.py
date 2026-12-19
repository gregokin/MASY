"""Fresh Popen-owned supervision with the accepted telemetry retry policy.

No attach, holder takeover, native model changes or source-lock migration.
The original vendor owns spawning, resources, event clocks and genuine wait.
"""
from pathlib import Path
import argparse
import hashlib
import signal
import sys
import time
import types

RECOVERY = Path('/home/okin/MASY/agent_handoffs/tasks/telemetry_recovery_20261208/control/recovery_guard.py')
RECOVERY_SHA = 'b144700857bdda248bc1ea162e63a9994c8b80fd263b6b97ae608d00a1e9a2af'
raw = RECOVERY.read_bytes()
if hashlib.sha256(raw).hexdigest() != RECOVERY_SHA:
    raise RuntimeError('accepted telemetry source changed')
r = types.ModuleType('null_spawn_accepted_recovery')
r.__file__ = str(RECOVERY)
sys.modules[r.__name__] = r
exec(compile(raw, str(RECOVERY), 'exec'), r.__dict__)
s = r.s
TASK = Path(__file__).resolve().parent.parent
RUN = Path('/home/okin/MASY/agent_handoffs/tasks/tripled_rain_pair_20261207/null_1080/full_01_LOCAL_ONLY')
UUID = 'GPU-b02858c1-29c3-9ea9-33b1-831c33f8cf75'


class SpawnSupervisor(s.Supervisor):
    def __init__(self, config, **kwargs):
        if config.mode != 'spawn':
            raise s.Refusal('fresh spawn only; no attach or takeover')
        self.telemetry = r.Telemetry()
        self.resume_count = 0
        super().__init__(config, **kwargs)

    # Byte-identical actual-query counting, outage crossing and device-limit gate.
    _g_gpu = r.RecoverySupervisor._g_gpu

    def _journal(self, entry):
        if entry.get('kind') == 'pause' and entry.get('reason') == 'device_monitor_unavailable':
            entry = dict(entry, resume_policy='two actual healthy reads and all fresh guards; telemetry only')
        return super()._journal(entry)

    def _pause_model(self, reason, detail='', *, auto_resume=False, require_parent=True):
        if self._model_status(s.read_proc_stat(self.model_pid)) != 'alive':
            if reason != 'device_monitor_unavailable':
                self._violation(reason, detail)
            return False
        if reason == 'device_monitor_unavailable':
            if self.pause is None and len(self.clock.pauses) >= r.MAX_PAUSES - 1:
                reason, detail, auto_resume = 'monitor_pause_history_capacity', 'bounded history exhausted', False
            else:
                auto_resume = True
        held = super()._pause_model(reason, detail, auto_resume=auto_resume, require_parent=require_parent)
        if held and self.pause and self.pause['reason'] == 'device_monitor_unavailable':
            self.pause['resume_policy'] = 'two actual healthy readings and all fresh guards; telemetry only'
        return held

    def _fresh_resume_ready(self):
        p = self.pause
        if not (p and p['auto_resume'] and not p['additional_reasons'] and not self.violations
                and not self.errors and not self.hold_error and self.stop_signal is None
                and not self.parent_lost and self.clock.resolved and self.telemetry.ready(time.monotonic())):
            return False
        triggers = []
        self._g_cpu(triggers, s.read_proc_stat(self.model_pid))
        if not triggers:
            triggers += self._evaluate(s.read_proc_stat(self.model_pid))
            self._g_source(triggers, force=True)
            self._g_gpu(triggers, force=True)
        if (Path(self.cfg.run_dir) / 'model/failure.json').exists():
            triggers.append(('native_failure_record_present', 'never resume a native error'))
        for reason, detail in triggers:
            self._pause_model(reason, detail, auto_resume=False)
        if (triggers or not self.telemetry.ready(time.monotonic()) or not self.resources['gpu'].get('ok')
                or self.errors or self.violations or self.hold_error or self.stop_signal is not None
                or p['additional_reasons']):
            return False
        problems = self._signal_auth()
        st = s.read_proc_stat(self.model_pid)
        if problems or st is None or st.state != 'T':
            self._pause_model('recovery_identity_error', '; '.join(problems), auto_resume=False)
            return False
        self._journal(dict(kind='recovery_ready', reason=p['reason'],
            telemetry=self.telemetry.view(time.monotonic())))
        if self.errors:
            self._pause_model('recovery_audit_error', 'could not journal fresh checks')
            return False
        return True

    def _continue_owned(self, purpose):
        p = self.pause
        self.clock.resume(time.time(), time.monotonic())  # charge before continuing
        try:
            self._signal('model_group', signal.SIGCONT, purpose)
        except Exception:
            self.pause = None
            self._pause_model('recovery_signal_failed', 'SIGCONT failed')
            raise
        done = dict(p, resumed_utc=s.utc_now(), actual_health=self.telemetry.view(time.monotonic()))
        if len(self.pause_history) < 64:
            self.pause_history.append(done)
        self.pause = None
        if p['reason'] == 'device_monitor_unavailable':
            self.resume_count += 1
        self._journal(dict(kind='recovery', **done))

    def _resume_cpu_pause(self):
        # A tolerated bad GPU sample must not make vendor CPU_PENDING auto-CONT.
        if self._fresh_resume_ready():
            self._continue_owned('fresh_checked_cpu_limit_adjustment')

    def _owner_guards(self, st):
        super()._owner_guards(st)
        if (Path(self.cfg.run_dir) / 'model/failure.json').exists():
            self._pause_model('native_failure_record_present', 'native failure recorded; retain diagnostics')
        if (self.pause and self.pause['reason'] == 'device_monitor_unavailable'
                and self.pause['auto_resume'] and self.telemetry.ready(time.monotonic())
                and (self.errors or not self.clock.resolved)):
            self._pause_model('monitor_recovery_blocked',
                'supervisor errors or initial accepted event clock unresolved; explicit non-auto hold')
        if (self.pause and self.pause['reason'] == 'device_monitor_unavailable'
                and self._fresh_resume_ready()):
            self._continue_owned('authorized_healthy_monitor_recovery')

    def _finalize(self, outcome, *, exit_code=None):
        if (Path(self.cfg.run_dir) / 'model/failure.json').exists():
            self._violation('native_failure_record_present', 'native failure present at process exit')
        return super()._finalize(outcome, exit_code=exit_code)

    def _view(self):
        d = super()._view()
        path = str(Path(__file__).resolve())
        d['supervisor'].update(adapter_source=path,
            adapter_source_sha256=self.cfg.expected_sha256.get(path),
            telemetry_source_sha256=RECOVERY_SHA)
        d['policy']['telemetry_recovery'] = dict(r.POLICY)
        d['policy']['automatic_resume'] = 'fresh checked CPU adjustment or telemetry-only recovery'
        d['telemetry_status'] = self.telemetry.view(time.monotonic())
        d['telemetry_recoveries'] = self.resume_count
        return d


def main(argv=None):
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--config', required=True)
    p.add_argument('--config-sha256', required=True)
    args = p.parse_args(argv)
    path = Path(args.config)
    if path != TASK / 'guard_config_LOCAL_ONLY.json':
        raise s.Refusal('only the authorized new null-successor configuration')
    raw = s.read_bounded(str(path), s.MAX_SMALL_JSON_BYTES)
    if hashlib.sha256(raw).hexdigest() != args.config_sha256:
        raise s.Refusal('configuration SHA256 mismatch')
    doc = r.strict_json(raw)
    c = s.build_config(doc, 'spawn', config_path=str(path), config_sha256=args.config_sha256)
    command = ['/home/okin/MAPLE/.venv/bin/python', '-B', str(TASK/'control/case_adapter.py'),
        '--mode', 'production', '--spec',
        '/home/okin/MASY/agent_handoffs/tasks/tripled_rain_pair_20261207/null_1080/spec_LOCAL_ONLY.json',
        '--spec-sha256', '7b42f225dc58594daeb534a588a23357da0e11e7f2860756b28953a621743367',
        '--run', '{run}']
    if (c.run_dir != str(RUN) or c.gpu_uuid != UUID
            or c.state_path != str(TASK / 'guard_state_LOCAL_ONLY.json')
            or c.exit_path != str(TASK / 'guard_exit_LOCAL_ONLY.json')
            or c.entry != 'case_adapter.py'
            or c.command != command or c.environment != {}
            or c.event_ids != ('wind_1', 'water_1', 'wind_2', 'water_2')):
        raise s.Refusal('configuration outside authorized successor')
    for source in (str(Path(__file__).resolve()), str(RECOVERY), str(r.BASE),
                   str(TASK / 'control/case_adapter.py'), str(TASK / 'control/predecessor.py')):
        if source not in c.expected_sha256 or s.sha256_file(source) != c.expected_sha256[source]:
            raise s.Refusal('required source pin missing or changed: ' + source)
    return SpawnSupervisor(c, install_signal_handlers=True).run()


if __name__ == '__main__':
    raise SystemExit(main())
