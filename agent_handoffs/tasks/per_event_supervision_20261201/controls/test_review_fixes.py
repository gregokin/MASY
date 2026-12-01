"""CPU-only regression evidence for independently confirmed guard defects."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import subprocess
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

path = Path(__file__).with_name('supervisor.py')
spec = importlib.util.spec_from_file_location('reviewed_guard', path)
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)


class FixTests(unittest.TestCase):
    def test_accepted_boundary_cannot_waive_completed_overrun(self):
        guard = object.__new__(s.Supervisor)
        guard.cfg = SimpleNamespace(event_wall_s=10)
        guard.clock = s.EventClock(s.EVENT_IDS, 10, 0)
        guard.meta = SimpleNamespace(poll=lambda: (['wind_1'], {'wind_1': 15}, []))
        triggers = []
        with patch.object(s.time, 'time', return_value=16), \
                patch.object(s.time, 'monotonic', return_value=16):
            guard._g_clock(triggers)
        self.assertEqual(guard.clock.current_event_id, 'water_1')
        self.assertEqual(guard.clock.elapsed(16), 1)
        self.assertIn(('event_wall_limit', 'wind_1'), triggers)

    def test_cpu_pause_happens_before_any_blocking_evaluation(self):
        guard = object.__new__(s.Supervisor)
        guard.pause = None
        guard.stop_signal = None
        guard.stop_handled = False
        calls = []

        def cpu(triggers, stat):
            calls.append('cpu_read')
            triggers.append((s.CPU_PENDING, 'illustrative near cap'))

        guard._g_cpu = cpu
        guard._pause_model = lambda *args, **kwargs: calls.append('pause')
        guard._evaluate = lambda stat: calls.append('possibly_blocking_gpu') or []
        guard._owner_guards(None)
        self.assertEqual(calls[:3], ['cpu_read', 'pause', 'possibly_blocking_gpu'])

    def test_aggregate_ceiling_never_auto_resumes_cpu_hold(self):
        view = s.cpu_decision(95, 100, 110, 100, 110, 10)
        self.assertTrue(view['kernel_limits_meet_request'])
        self.assertEqual(view['action'], s.CPU_AGGREGATE)
        self.assertLessEqual(view['remaining_s'], 10)

    def test_real_probe_timeout_reaps_only_its_harmless_helper(self):
        captured = []
        original = subprocess.Popen

        def launch(*args, **kwargs):
            child = original(*args, **kwargs)
            captured.append(child)
            return child

        started = time.monotonic()
        with patch.object(s.subprocess, 'Popen', side_effect=launch):
            with self.assertRaisesRegex(RuntimeError, 'bounded cleanup'):
                s.bounded_probe_output([os.sys.executable, '-I', '-B', '-c',
                                        'import time;time.sleep(30)'], .05, .2)
        self.assertLess(time.monotonic() - started, 2)
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0].returncode, -9)
        self.assertFalse(s._PENDING_PROBES)

    def test_unkillable_probe_has_no_untimed_wait_or_repeated_spawn(self):
        class IllustrativeBlockedHelper:
            pid = 'illustrative-only-not-a-real-pid'
            returncode = None
            stdout = stderr = None
            killed = False

            def communicate(self, timeout):
                self.timeouts = getattr(self, 'timeouts', []) + [timeout]
                raise subprocess.TimeoutExpired('illustrative', timeout)

            def kill(self):
                self.killed = True  # no OS signal in this synthetic stand-in

            def poll(self):
                return None

            def wait(self, *args, **kwargs):
                raise AssertionError('an unbounded wait must never be called')

        fake = IllustrativeBlockedHelper()
        try:
            with patch.object(s.subprocess, 'Popen', return_value=fake) as launch:
                with self.assertRaisesRegex(RuntimeError, 'bounded cleanup'):
                    s.bounded_probe_output(['illustrative'], .05, .02)
                self.assertTrue(fake.killed)
                self.assertEqual(fake.timeouts, [.05, .02])
                with self.assertRaisesRegex(RuntimeError, 'no new query launched'):
                    s.bounded_probe_output(['illustrative'], .05, .02)
                self.assertEqual(launch.call_count, 1)
        finally:
            s._PENDING_PROBES.clear()  # only the fake object above

    def final_fixture(self, root):
        run = root / 'run'
        run.mkdir()
        control = root / 'illustrative_control.txt'
        control.write_text('original')
        expected = {str(path): hashlib.sha256(path.read_bytes()).hexdigest(),
                    str(control): hashlib.sha256(control.read_bytes()).hexdigest()}
        overrides = s.FixtureOverrides(event_wall_s=10, aggregate_cpu_soft_s=100,
            aggregate_cpu_hard_s=110, cpu_margin_s=10, interpreters=[os.sys.executable])
        doc = dict(schema=s.SCHEMA_CONFIG, mode='attach', run_dir=str(run),
            event_ids=list(s.EVENT_IDS), **overrides.policy, gpu_uuid='FIXTURE-source-check',
            expected_sha256=expected, expected_model_entry='illustrative-unused',
            state_path=str(root / 'state.json'), exit_path=str(root / 'exit.json'),
            arm_path=str(root / 'arm.json'), model_pid=999999999, model_start_ticks='1',
            old_parent_pid=999999998, old_parent_start_ticks='1')
        guard = s.Supervisor(s.build_config(doc, 'attach', fixture=overrides),
            gpu_probe=lambda uuid: s.GpuReading(uuid, 0, 0, 'fixture'))
        guard.phase = 'finishing'
        guard.reaping = dict(verified=True)
        guard._native_result = lambda: dict(present=True, complete=True,
            physical_complete=True, movie_history_complete=True)
        now = time.time()
        guard.clock = s.EventClock(s.EVENT_IDS, 10, now - 5)
        guard.meta = SimpleNamespace(poll=lambda: (list(s.EVENT_IDS),
            {event: now - 4 + i for i, event in enumerate(s.EVENT_IDS)}, []), index_facts={}, native=None)
        return guard, control

    def test_unchanged_resolved_final_metadata_can_succeed(self):
        with tempfile.TemporaryDirectory(prefix='masy_guard_final_fixture_') as temp:
            guard, _ = self.final_fixture(Path(temp))
            guard._finalize('model_exited', exit_code=0)
            self.assertTrue(json.loads((Path(temp) / 'exit.json').read_text())['success'])

    def test_final_source_change_prevents_success_receipt(self):
        with tempfile.TemporaryDirectory(prefix='masy_guard_source_fixture_') as temp:
            root = Path(temp)
            guard, control = self.final_fixture(root)
            control.write_text('changed')
            guard._finalize('model_exited', exit_code=0)
            receipt = json.loads((root / 'exit.json').read_text())
            self.assertFalse(receipt['success'])
            self.assertFalse(receipt['sources_unchanged_at_exit'])
            self.assertIn('source_changed', [v['reason'] for v in receipt['violations']])
            self.assertEqual(guard.exit_code, 2)

    def test_final_natural_exit_checks_completed_and_finalization_budgets(self):
        with tempfile.TemporaryDirectory(prefix='masy_guard_final_budget_') as temp:
            guard, _ = self.final_fixture(Path(temp))
            now = time.time()
            guard.clock = s.EventClock(s.EVENT_IDS, 10, now - 50)
            guard.meta = SimpleNamespace(poll=lambda: (list(s.EVENT_IDS),
                dict(zip(s.EVENT_IDS, [now - 35, now - 25, now - 15, now - 5])), []), index_facts={}, native=None)
            guard._finalize('model_exited', exit_code=0)
            receipt = json.loads((Path(temp) / 'exit.json').read_text())
            self.assertFalse(receipt['success'])
            self.assertTrue(any(v['reason'] == 'event_wall_limit' for v in receipt['violations']))
            self.assertEqual(receipt['event_clock']['accepted_prefix'], list(s.EVENT_IDS))

    def test_final_unreadable_prefix_cannot_claim_completion(self):
        with tempfile.TemporaryDirectory(prefix='masy_guard_final_unresolved_') as temp:
            guard, _ = self.final_fixture(Path(temp))
            guard.meta = SimpleNamespace(poll=lambda: (None, {}, ['partial JSON']), index_facts={}, native=None)
            guard._finalize('model_exited', exit_code=0)
            receipt = json.loads((Path(temp) / 'exit.json').read_text())
            self.assertFalse(receipt['success'])
            self.assertIn('final_event_clock_unresolved', [v['reason'] for v in receipt['violations']])


if __name__ == '__main__':
    unittest.main()
