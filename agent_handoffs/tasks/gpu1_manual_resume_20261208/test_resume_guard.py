"""Bounded CPU-only tests: private dummy processes, never a model or GPU.

The real-process test uses the actual vendor guard as the dummy's Popen parent.
Only its own birth-authenticated dummy process group may be signalled in cleanup.
"""
from pathlib import Path
import copy
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("resume_guard_cpu_test", HERE / "resume_guard.py")
resume = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(resume)
s = resume.s
UUID = "FIXTURE-MANUAL-RESUME-CPU-ONLY"
ENTRY = "fixture.manual_resume_dummy:main"

DUMMY = r'''
import argparse, json, os, time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--entry');p.add_argument('--run-dir');a=p.parse_args()
r=Path(a.run_dir);m=r/'model';h=m/'surface_history_LOCAL_ONLY';h.mkdir(parents=True)
events=['wind_1','water_1','wind_2','water_2'];accepted=[];count=0
def progress():
 q=m/'progress.json.tmp'
 q.write_text(json.dumps(dict(accepted_events=[dict(event_id=x) for x in accepted],
     counters=dict(evolve_calls=count),stage='fixture',active_event='water_2')))
 os.replace(q,m/'progress.json')
def boundary(event):
 name='fixture_'+event+'.frame';(h/name).write_text('CPU FIXTURE ONLY; NOT MODEL DATA\n')
 with (h/'index.jsonl').open('a') as out:out.write(json.dumps(dict(file=name,metadata=dict(phase='boundary',event_id=event)))+'\n')
for event in events[:3]:
 boundary(event);accepted.append(event);progress();time.sleep(.005)
while not (r/'finish_fixture').exists():
 count+=1;progress();time.sleep(.02)
boundary('water_2');accepted.append('water_2');progress()
(m/'result.json').write_text(json.dumps(dict(complete=True,physical_complete=True,movie_history_complete=True,fixture=True)))
'''

PARENT = r'''
import hashlib,importlib.util,json,sys
from pathlib import Path
base,config_path=sys.argv[1:]
spec=importlib.util.spec_from_file_location('fixture_vendor_parent',base)
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
raw=Path(config_path).read_bytes();doc=json.loads(raw)
fx=s.FixtureOverrides(event_wall_s=30,aggregate_cpu_soft_s=120,aggregate_cpu_hard_s=130,
 cpu_margin_s=2,interpreters=(sys.executable,),poll_s=.03,gpu_interval_s=.03,source_interval_s=.05,exit_wait_s=4)
c=s.build_config(doc,'spawn',fixture=fx,config_path=config_path,config_sha256=hashlib.sha256(raw).hexdigest())
def probe(uuid):
 try:
  p=json.loads((Path(c.run_dir)/'model/progress.json').read_bytes())
  if p['counters']['evolve_calls']>=3:raise OSError('CPU fixture telemetry outage')
 except (FileNotFoundError,ValueError,KeyError):pass
 return s.GpuReading(uuid,0,0,'CPU FIXTURE ONLY')
raise SystemExit(s.Supervisor(c,gpu_probe=probe,install_signal_handlers=True).run())
'''


def wait_for(fn, description, seconds=8):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        value = fn()
        if value:
            return value
        time.sleep(.03)
    raise AssertionError("timed out: " + description)


def read_json(path):
    try:
        return json.loads(Path(path).read_bytes())
    except (FileNotFoundError, ValueError):
        return None


def fake_probe(uuid):
    return s.GpuReading(uuid, 0, 0, "CPU FIXTURE ONLY")


class ClockTests(unittest.TestCase):
    def clock(self, now_wall=200000.0, now_mono=100.0):
        clock = resume.CarriedEventClock(s.EVENT_IDS, 144000, 1000.0)
        clock.observe(s.EVENT_IDS[:3], dict(wind_1=1010.0, water_1=1020.0, wind_2=1030.0), now_wall, now_mono)
        prior = dict(accepted_prefix=list(s.EVENT_IDS[:3]), current_event_id="water_2", elapsed_active_s=270.0,
                     pauses=[dict(reason="device_monitor_unavailable", event_id="water_2",
                                  start_utc=s.iso_from_epoch(1300.0), end_utc=None)])
        return clock, prior

    def test_long_hold_excluded_and_prior_budget_conservatively_retained(self):
        clock, prior = self.clock()
        resume.seed_clock(clock, prior, 200000.0, 100.0)
        self.assertGreaterEqual(clock.elapsed(100.0), prior["elapsed_active_s"] + .0005 - 1e-9)
        self.assertLess(clock.elapsed(100.0), 270.001)
        self.assertAlmostEqual(clock.elapsed(150.0), clock.elapsed(100.0), places=7)
        clock.resume(200050.0, 150.0)
        self.assertAlmostEqual(clock.elapsed(155.0), 275.0005, places=6)
        self.assertEqual(clock.starts[3], 1030.0)
        self.assertEqual(clock.current_event_id, "water_2")

    def test_prefix_clock_disagreement_and_expiry_are_refused(self):
        clock, prior = self.clock()
        wrong = copy.deepcopy(prior); wrong["elapsed_active_s"] -= 1.0
        with self.assertRaises(s.Refusal):
            resume.seed_clock(clock, wrong, 200000.0, 100.0)
        clock, prior = self.clock()
        prior["accepted_prefix"] = ["wind_1"]
        with self.assertRaises(s.Refusal):
            resume.seed_clock(clock, prior, 200000.0, 100.0)
        clock, prior = self.clock(); resume.seed_clock(clock, prior, 200000.0, 100.0)
        clock.resume(200000.0, 100.0)
        self.assertTrue(clock.expired(100.0 + 144000.0))


class FreshGuardRefusals(unittest.TestCase):
    def candidate(self):
        guard = object.__new__(resume.ResumeSupervisor)
        guard.phase = "owner"; guard.resume_attempted = guard.resume_done = False
        guard.model_pid, guard.parent_pid = 10001, 10002
        guard.stop_signal = None; guard.hold_error = False
        guard.clock = SimpleNamespace(resolved=True, carry_active_s=0.0, resume=Mock())
        guard.manual_resume = {}
        guard._prior = Mock(return_value=dict(event_clock={}, pause={}, violations=[]))
        guard._attach_mismatches = Mock(return_value=[])
        guard._g_clock = Mock(); guard._g_cpu = Mock(); guard._g_gpu = Mock(); guard._g_source = Mock()
        guard._evaluate = Mock(return_value=[])
        guard._pause_model = Mock(); guard._signal = Mock(); guard._journal = Mock()
        return guard

    def test_fresh_monitor_failure_and_cancellation_never_continue_a_child(self):
        for kind in ("source_changed", "device_monitor_unavailable", "cpu", "unresolved", "cancelled"):
            with self.subTest(kind=kind):
                guard = self.candidate()
                def trigger(rows, **kwargs): rows.append((kind, "labelled CPU fixture"))
                if kind == "source_changed": guard._g_source.side_effect = trigger
                elif kind == "device_monitor_unavailable": guard._g_gpu.side_effect = trigger
                elif kind == "cpu": guard._g_cpu.side_effect = lambda rows, st: trigger(rows)
                elif kind == "unresolved": guard.clock.resolved = False
                else: guard.stop_signal = signal.SIGTERM
                with patch.object(s, "read_proc_stat", return_value=SimpleNamespace(state="T")), patch.object(
                        resume, "seed_clock"), patch.object(s.Supervisor, "_owner_attach", return_value=None):
                    guard._owner_attach()
                guard._signal.assert_not_called()
                guard.clock.resume.assert_not_called()
                self.assertFalse(guard.resume_done)
                self.assertTrue(guard._pause_model.called)
                if kind == "cpu": guard._evaluate.assert_not_called()
                else:
                    guard._g_gpu.assert_called_once_with(guard._evaluate.return_value, force=True)
                    guard._g_source.assert_called_once_with(guard._evaluate.return_value, force=True)

    def test_identity_is_rechecked_after_fallible_probes(self):
        guard = self.candidate()
        guard._attach_mismatches.side_effect = [[], ["fixture parent birth changed"]]
        with patch.object(s, "read_proc_stat", return_value=SimpleNamespace(state="T")), patch.object(
                resume, "seed_clock"), patch.object(s.Supervisor, "_owner_attach", return_value=None):
            with self.assertRaises(RuntimeError): guard._owner_attach()
        guard._signal.assert_not_called(); guard.clock.resume.assert_not_called()

    def test_manual_resume_cannot_run_twice(self):
        guard = self.candidate(); guard.resume_attempted = True
        with patch.object(s.Supervisor, "_owner_attach", return_value=None): guard._owner_attach()
        guard._prior.assert_not_called(); guard._signal.assert_not_called()


class ActualOwnedCpuHandoff(unittest.TestCase):
    def test_parent_stop_then_same_child_resume_and_parent_genuine_reaping(self):
        with tempfile.TemporaryDirectory(prefix="manual_resume_cpu_fixture_") as temp:
            root = Path(temp).resolve(); control = root / "control"; control.mkdir(mode=0o700)
            run = root / "run"; model_py = root / "dummy.py"; parent_py = root / "parent.py"
            model_py.write_text(DUMMY); parent_py.write_text(PARENT)
            fx = s.FixtureOverrides(event_wall_s=30, aggregate_cpu_soft_s=120, aggregate_cpu_hard_s=130,
                cpu_margin_s=2, interpreters=(sys.executable,), poll_s=.03, gpu_interval_s=.03,
                source_interval_s=.05, exit_wait_s=4)
            common = dict(schema=s.SCHEMA_CONFIG, run_dir=str(run), event_ids=list(s.EVENT_IDS), **fx.policy,
                gpu_uuid=UUID, expected_sha256={str(resume.BASE): resume.BASE_SHA}, expected_model_entry=ENTRY)
            old_doc = dict(common, mode="spawn", state_path=str(control / "old_state.json"),
                exit_path=str(control / "old_exit.json"), environment={}, command=[sys.executable, "-I", "-B",
                    str(model_py), "--entry", ENTRY, "--run-dir", "{run}"])
            config_path = control / "old_config.json"; config_raw = json.dumps(old_doc).encode(); config_path.write_bytes(config_raw)
            parent = subprocess.Popen([sys.executable, "-I", "-B", str(parent_py), str(resume.BASE), str(config_path)],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            parent_birth = s.read_proc_stat(parent.pid).start_ticks
            child_birth = child_pid = None; guard = thread = None; outcome = []
            try:
                prior = wait_for(lambda: (lambda v: v if v and v.get("status") == "paused:device_monitor_unavailable" and
                    v.get("event_clock", {}).get("resolved") else None)(read_json(old_doc["state_path"])), "original real guard's telemetry hold")
                child_pid, child_birth = prior["model"]["pid"], prior["model"]["start_ticks"]
                self.assertEqual(s.read_proc_stat(child_pid).ppid, parent.pid)
                self.assertEqual(s.read_proc_stat(child_pid).state, "T")
                request = dict(original_state_path=old_doc["state_path"], pause_utc=prior["pause"]["utc"],
                    original_config_sha256=hashlib.sha256(config_raw).hexdigest())
                doc = dict(common, mode="attach", state_path=str(control / "new_state.json"),
                    exit_path=str(control / "new_exit.json"), arm_path=str(control / "arm.json"),
                    model_pid=child_pid, model_start_ticks=child_birth, old_parent_pid=parent.pid,
                    old_parent_start_ticks=parent_birth)
                cfg = s.build_config(doc, "attach", fixture=fx)
                for label, mutate in (
                    ("birth", lambda p: p["model"].update(start_ticks="0")),
                    ("other_violation", lambda p: p["violations"].append(dict(reason="source_changed"))),
                    ("different_config", lambda p: p["supervisor"].update(config_sha256="0" * 64)),
                    ("truncated_clock", lambda p: p["event_clock"].update(pause_count=2))):
                    bad = copy.deepcopy(prior); mutate(bad)
                    with self.subTest(refusal=label), self.assertRaises(s.Refusal):
                        resume.validate_prior(bad, request, cfg)
                guard = resume.ResumeSupervisor(cfg, request, gpu_probe=fake_probe)
                def body():
                    try: outcome.append(guard.run())
                    except BaseException as exc: outcome.append(exc)
                thread = threading.Thread(target=body, daemon=True); thread.start()
                wait_for(lambda: guard.phase == "shadow" and guard.ready, "new read-only shadow readiness")
                time.sleep(.12)
                self.assertEqual(guard.signal_journal, [], "no arm must mean no signals")
                self.assertEqual(s.read_proc_stat(child_pid).state, "T")
                self.assertNotEqual(s.read_proc_stat(parent.pid).state, "T")
                counter = read_json(run / "model/progress.json")["counters"]["evolve_calls"]
                s.write_exclusive(doc["arm_path"], guard._arm_template())
                wait_for(lambda: guard.resume_done, "one authorized resume")
                self.assertEqual(s.read_proc_stat(parent.pid).state, "T")
                resumed = s.read_proc_stat(child_pid)
                self.assertEqual((resumed.start_ticks, resumed.ppid), (child_birth, parent.pid))
                wait_for(lambda: read_json(run / "model/progress.json")["counters"]["evolve_calls"] > counter,
                         "same child's CPU heartbeat after CONT")
                order = [(e["target"], e["signal"]) for e in guard.signal_journal]
                self.assertEqual(order[:2], [("old_parent", "SIGSTOP"), ("model_group", "SIGCONT")])
                self.assertFalse((run / "exit.json").exists(), "original parent must not reap a live child")
                (run / "finish_fixture").touch()
                thread.join(timeout=8)
                self.assertFalse(thread.is_alive(), "new guard must finish after actual original-parent wait")
                self.assertEqual(outcome, [0])
                parent.wait(timeout=5)
                exit_receipt = read_json(run / "exit.json")
                effective = read_json(doc["exit_path"])
                self.assertEqual(exit_receipt["pid"], child_pid)
                self.assertTrue(exit_receipt["reaped"])
                self.assertEqual(exit_receipt["termination_reason"], "device_monitor_unavailable")
                self.assertTrue(effective["success"])
                self.assertTrue(effective["reaping"]["verified"])
                self.assertEqual(effective["reaping"]["model_state_at_parent_resume"], "zombie")
                self.assertIsNone(s.read_proc_stat(child_pid))
                self.assertEqual(sum(e["target"] == "model_group" and e["signal"] == "SIGCONT"
                                     for e in guard.signal_journal), 1)
            finally:
                if guard is not None: guard.request_stop(signal.SIGTERM)
                if child_pid is not None:
                    st = s.read_proc_stat(child_pid)
                    if st and st.start_ticks == child_birth and st.ppid == parent.pid and st.pgrp == child_pid:
                        try: os.killpg(child_pid, signal.SIGKILL)
                        except ProcessLookupError: pass
                st = s.read_proc_stat(parent.pid)
                if st and st.start_ticks == parent_birth:
                    if st.state == "T": os.kill(parent.pid, signal.SIGCONT)
                    try: parent.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.kill(parent.pid, signal.SIGKILL); parent.wait(timeout=5)
                if thread is not None: thread.join(timeout=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
