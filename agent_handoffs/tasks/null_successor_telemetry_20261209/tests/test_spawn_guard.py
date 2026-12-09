"""Bounded CPU-only spawn qualification; no model/GPU/production processes.

The only real signals target birth-authenticated dummy children created here.
Synthetic metadata is explicitly a fixture, never a native model checkpoint.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import signal
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

CONTROL = Path(__file__).resolve().parents[1] / "control/spawn_guard.py"
SPEC = importlib.util.spec_from_file_location("null_spawn_cpu_tests", CONTROL)
gmod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gmod)
s = gmod.s
UUID = "FIXTURE-NULL-SPAWN-CPU-ONLY"
ENTRY = "fixture.null_spawn_dummy:main"

DUMMY = r'''
import argparse,json,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--entry');p.add_argument('--run-dir');a=p.parse_args()
root=Path(a.run_dir);model=root/'model';history=model/'surface_history_LOCAL_ONLY';history.mkdir(parents=True)
events=['wind_1','water_1','wind_2','water_2'];accepted=[];count=0
def publish():
 tmp=model/'progress.json.tmp';tmp.write_text(json.dumps(dict(accepted_events=[dict(event_id=x) for x in accepted],
  counters=dict(evolve_calls=count),stage='CPU_FIXTURE_ONLY',active_event=events[-1])));tmp.replace(model/'progress.json')
def boundary(event):
 name='CPU_FIXTURE_'+event+'.frame';(history/name).write_text('CPU FIXTURE ONLY; NOT AN ARRAY\n')
 with (history/'index.jsonl').open('a') as out:out.write(json.dumps(dict(file=name,metadata=dict(phase='boundary',event_id=event)))+'\n')
for event in events[:-1]:boundary(event);accepted.append(event);publish();time.sleep(.005)
while not (root/'finish_fixture').exists():count+=1;publish();time.sleep(.02)
boundary(events[-1]);accepted.append(events[-1]);publish()
(model/'result.json').write_text(json.dumps(dict(complete=True,physical_complete=True,movie_history_complete=True,fixture=True)))
'''


def read_json(path):
    try:
        return json.loads(Path(path).read_bytes())
    except (FileNotFoundError, ValueError):
        return None


def wait_for(fn, label, seconds=8):
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        value = fn()
        if value:
            return value
        time.sleep(.02)
    raise AssertionError("timed out: " + label)


def config(root):
    ctl = root / "control"
    ctl.mkdir(mode=0o700)
    model = root / "dummy.py"
    model.write_text(DUMMY)
    fx = s.FixtureOverrides(event_wall_s=30, aggregate_cpu_soft_s=60,
        aggregate_cpu_hard_s=70, cpu_margin_s=2, interpreters=(sys.executable,),
        poll_s=.025, gpu_interval_s=.025, source_interval_s=.05, exit_wait_s=2)
    doc = dict(schema=s.SCHEMA_CONFIG, mode="spawn", run_dir=str(root / "run"),
        event_ids=list(s.EVENT_IDS), **fx.policy, gpu_uuid=UUID,
        expected_sha256={str(gmod.r.BASE): gmod.r.BASE_SHA,
            str(CONTROL): hashlib.sha256(CONTROL.read_bytes()).hexdigest()},
        expected_model_entry=ENTRY, state_path=str(ctl / "state.json"),
        exit_path=str(ctl / "exit.json"), environment={},
        command=[sys.executable, "-I", "-B", str(model), "--entry", ENTRY,
                 "--run-dir", "{run}"])
    return s.build_config(doc, "spawn", fixture=fx)


class ActualPrivateSpawnTests(unittest.TestCase):
    def test_two_monitor_holds_resume_same_child_then_real_popen_wait(self):
        with tempfile.TemporaryDirectory(prefix="null_spawn_cpu_fixture_") as temp:
            c = config(Path(temp).resolve())
            mode = {"value": "bad", "calls": 0}

            def probe(uuid):
                mode["calls"] += 1
                # Actual vendor idle-admission call must be healthy.
                progress = read_json(Path(c.run_dir) / 'model/progress.json')
                if (mode["calls"] > 1 and mode["value"] == "bad" and progress is not None
                        and len(progress.get('accepted_events', [])) == 3):
                    raise OSError("CPU fixture transient driver query")
                return s.GpuReading(uuid, 0, 0, "CPU FIXTURE ONLY")

            guard = gmod.SpawnSupervisor(c, gpu_probe=probe)
            outcome = []

            def run():
                try:
                    outcome.append(guard.run())
                except BaseException as exc:
                    outcome.append(exc)

            thread = threading.Thread(target=run, daemon=True)
            thread.start()
            birth = pid = None
            try:
                wait_for(lambda: guard.pause and guard.pause["stop_confirmed"], "first monitor hold")
                pid, birth = guard.model_pid, guard.model_start
                original_child = guard.child
                st = s.read_proc_stat(pid)
                self.assertEqual((st.start_ticks, st.ppid, st.state), (birth, os.getpid(), "T"))
                wait_for(lambda: guard.clock.resolved, "synthetic accepted prefix resolved")
                for cycle in (1, 2):
                    if cycle == 2:
                        mode["value"] = "bad"
                        wait_for(lambda: guard.pause and guard.pause["stop_confirmed"], "second monitor hold")
                    before = read_json(Path(c.run_dir) / "model/progress.json")["counters"]["evolve_calls"]
                    active = guard.clock.elapsed(time.monotonic())
                    time.sleep(.08)
                    self.assertAlmostEqual(guard.clock.elapsed(time.monotonic()), active, places=4)
                    self.assertEqual(read_json(Path(c.run_dir) / "model/progress.json")["counters"]["evolve_calls"], before)
                    mode["value"] = "healthy"
                    wait_for(lambda: guard.resume_count == cycle and guard.pause is None, "healthy telemetry recovery")
                    self.assertEqual((guard.model_pid, guard.model_start), (pid, birth))
                    self.assertIs(guard.child, original_child)
                    st = s.read_proc_stat(pid)
                    self.assertEqual((st.start_ticks, st.ppid), (birth, os.getpid()))
                    wait_for(lambda: read_json(Path(c.run_dir) / "model/progress.json")["counters"]["evolve_calls"] > before,
                             "same child heartbeat advanced")
                    self.assertIsNone(guard.child.returncode)
                    self.assertFalse((Path(c.run_dir) / "exit.json").exists())
                (Path(c.run_dir) / "finish_fixture").touch()
                thread.join(timeout=5)
                self.assertFalse(thread.is_alive())
                self.assertEqual(outcome, [0])
                self.assertEqual(guard.child.returncode, 0)
                self.assertIsNone(s.read_proc_stat(pid), "direct child must be genuinely reaped")
                old_exit, effective = read_json(Path(c.run_dir) / "exit.json"), read_json(c.exit_path)
                self.assertTrue(old_exit["reaped"])
                self.assertEqual((old_exit["pid"], old_exit["start_ticks"]), (pid, birth))
                self.assertTrue(effective["success"])
                self.assertEqual(effective["reaping"]["method"], "supervisor_popen_wait")
                self.assertTrue(effective["reaping"]["verified"])
                self.assertEqual(effective["telemetry_recoveries"], 2)
                self.assertEqual(effective["event_clock"]["pause_count"], 2)
                self.assertEqual([x["signal"] for x in guard.signal_journal],
                                 ["SIGSTOP", "SIGCONT", "SIGSTOP", "SIGCONT"])
                self.assertEqual(guard.errors, [])
                self.assertEqual(guard.violations, [])
            finally:
                guard.request_stop(signal.SIGTERM)
                if pid is None:
                    pid, birth = guard.model_pid, guard.model_start
                st = None if pid is None else s.read_proc_stat(pid)
                # Only a privately created, exact-birth direct child is eligible.
                if st and st.start_ticks == birth and st.ppid == os.getpid() and st.pgrp == pid:
                    try:
                        os.killpg(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                thread.join(timeout=4)
                if guard.child is not None:
                    guard.child.wait(timeout=3)
                self.assertFalse(thread.is_alive(), "private fixture guard leaked")

    def test_idle_admission_failure_or_occupancy_never_spawns(self):
        for kind in ("unavailable", "occupied"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory(prefix="null_spawn_refusal_") as temp:
                c = config(Path(temp).resolve())

                def probe(uuid):
                    if kind == "unavailable":
                        raise OSError("CPU fixture no admission telemetry")
                    return s.GpuReading(uuid, s.GPU_IDLE_MAX_MIB, 0, "CPU FIXTURE ONLY")

                guard = gmod.SpawnSupervisor(c, gpu_probe=probe)
                self.assertEqual(guard.run(), 3)
                self.assertIsNone(guard.child)
                self.assertEqual(guard.signal_count, 0)


class RecoveryGateTests(unittest.TestCase):
    def guard(self, root, reason="device_monitor_unavailable"):
        g = object.__new__(gmod.SpawnSupervisor)
        g.cfg = SimpleNamespace(run_dir=str(root))
        g.model_pid = 101
        g.pause = dict(reason=reason, auto_resume=True, additional_reasons=[])
        g.violations, g.errors, g.pause_history = [], [], []
        g.hold_error = g.parent_lost = False
        g.stop_signal = None
        g.resume_count = 0
        g.clock = SimpleNamespace(resolved=True, resume=Mock())
        g.telemetry = gmod.r.Telemetry()
        now = time.monotonic()
        g.telemetry.observe(True, now - 2, now - 2)
        g.telemetry.observe(True, now, now)
        g.resources = dict(gpu=dict(ok=True))
        g._g_cpu, g._g_source, g._g_gpu = Mock(), Mock(), Mock()
        g._evaluate = Mock(return_value=[])
        g._signal_auth = Mock(return_value=[])
        g._pause_model, g._signal, g._journal = Mock(), Mock(), Mock()
        return g

    def test_failed_actual_final_probe_blocks_telemetry_and_cpu_pending_cont(self):
        for reason in ("device_monitor_unavailable", s.CPU_PENDING):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as temp:
                g = self.guard(Path(temp), reason)

                def bad(triggers, force=False):
                    self.assertTrue(force)
                    now = time.monotonic()
                    g.telemetry.observe(False, now, now)
                    g.resources["gpu"]["ok"] = False

                g._g_gpu.side_effect = bad
                with patch.object(s, "read_proc_stat", return_value=SimpleNamespace(state="T")):
                    if reason == s.CPU_PENDING:
                        g._resume_cpu_pause()
                    else:
                        self.assertFalse(g._fresh_resume_ready())
                g._signal.assert_not_called()
                g.clock.resume.assert_not_called()
                self.assertEqual(g.telemetry.failures, 1, "empty triggers on one bad query cannot authorize CONT")

    def test_sticky_resource_source_and_user_holds_never_recover(self):
        for condition in ("source_changed", "aggregate_cpu_limit", "driver_device_limit", "polled_rss_limit",
                          "log_limit", "event_wall_limit", "error", "hold_error", "cancel", "additional_reason"):
            with self.subTest(condition=condition), tempfile.TemporaryDirectory() as temp:
                g = self.guard(Path(temp))
                if condition == "error":
                    g.errors.append({"kind": "fixture"})
                elif condition == "hold_error":
                    g.hold_error = True
                elif condition == "cancel":
                    g.stop_signal = signal.SIGTERM
                elif condition == "additional_reason":
                    g.pause["additional_reasons"].append("fixture_sticky")
                else:
                    g._evaluate.return_value = [(condition, "CPU fixture")]
                with patch.object(s, "read_proc_stat", return_value=SimpleNamespace(state="T")):
                    self.assertFalse(g._fresh_resume_ready())
                g._signal.assert_not_called()
                g.clock.resume.assert_not_called()

    def test_native_failure_and_non_stopped_or_unauthenticated_child_block(self):
        for kind in ("native", "running", "identity"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                g = self.guard(root)
                if kind == "native":
                    (root / "model").mkdir()
                    (root / "model/failure.json").write_text('{"fixture":true}')
                if kind == "identity":
                    g._signal_auth.return_value = ["wrong private child birth"]
                with patch.object(s, "read_proc_stat", return_value=SimpleNamespace(state="S" if kind == "running" else "T")):
                    self.assertFalse(g._fresh_resume_ready())
                g._signal.assert_not_called()
                g.clock.resume.assert_not_called()

    def test_no_recovery_from_cached_healthy_or_one_actual_healthy_read(self):
        for good in (0, 1):
            with self.subTest(actual_good=good), tempfile.TemporaryDirectory() as temp:
                g = self.guard(Path(temp))
                g.telemetry = gmod.r.Telemetry()
                if good:
                    now = time.monotonic()
                    g.telemetry.observe(True, now, now)
                for _ in range(4):
                    self.assertFalse(g._fresh_resume_ready())
                self.assertEqual(g.telemetry.samples, good)
                g._g_gpu.assert_not_called()
                g._signal.assert_not_called()

    def test_continue_charges_clock_before_signal_and_preserves_pause_audit(self):
        with tempfile.TemporaryDirectory() as temp:
            g = self.guard(Path(temp))
            order = []
            g.clock.resume.side_effect = lambda *a: order.append("clock")
            g._signal.side_effect = lambda *a: order.append("CONT")
            g._continue_owned("CPU_FIXTURE_ONLY")
            self.assertEqual(order, ["clock", "CONT"])
            self.assertIsNone(g.pause)
            self.assertEqual(g.resume_count, 1)
            self.assertEqual(g.pause_history[0]["reason"], "device_monitor_unavailable")


if __name__ == "__main__":
    unittest.main()
