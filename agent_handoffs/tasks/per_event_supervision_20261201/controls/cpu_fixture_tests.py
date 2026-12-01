"""CPU-only fixture tests for supervisor.py. ROOT RUNS THESE; the author did not execute them.

    python -B cpu_fixture_tests.py

Only harmless CPU dummy subprocesses written into a private temporary directory
and synthetic, illustrative progress/history metadata are used. No model, no
GPU context, no nvidia-smi, no installs, no live run identity. The fake device
reading is injected ONLY here, through the explicit Python-level fixture
object that the production CLI can never construct. Cleanup signals only this
file's own authenticated dummy processes. Expected total wall time: well under
120 s.
"""
import hashlib
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import supervisor as sv  # noqa: E402

FIXTURE_UUID = "FIXTURE-CPU-ONLY-0000"
ENTRY = "fixture.fake_model_entry:main"

FAKE_MODEL = r'''
"""Harmless CPU dummy standing in for a four-event native model. Synthetic metadata only."""
import argparse, json, os, sys, time
p = argparse.ArgumentParser()
p.add_argument("--entry"); p.add_argument("--run-dir", required=True)
p.add_argument("--event-s", type=float, default=0.3)
p.add_argument("--stall-event", type=int, default=-1)
p.add_argument("--burn-cpu-s", type=float, default=0.0)
a = p.parse_args()
model = os.path.join(a.run_dir, "model"); hist = os.path.join(model, "surface_history_LOCAL_ONLY")
os.makedirs(hist)
EVENTS = ["wind_1", "water_1", "wind_2", "water_2"]
accepted = []; counters = dict(evolve_calls=0, movie_frames=0); cur = dict(stage="setup", active=None)
def progress(complete=False):
    doc = dict(profile="fixture", stage=cur["stage"], active_event=cur["active"], accepted_events=list(accepted),
               counters=dict(counters), complete=complete, failure=None)
    tmp = os.path.join(model, "progress.json.tmp")
    with open(tmp, "w") as f: f.write(json.dumps(doc))
    os.replace(tmp, os.path.join(model, "progress.json"))
def frame(phase, event_id):
    name = "frame_%05d.npz" % counters["movie_frames"]
    with open(os.path.join(hist, name), "wb") as f: f.write(b"FIXTURE PLACEHOLDER - NOT AN ARRAY\n")
    with open(os.path.join(hist, "index.jsonl"), "a") as f:
        f.write(json.dumps(dict(file=name, metadata=dict(phase=phase, event_id=event_id))) + "\n")
    counters["movie_frames"] += 1
progress(); frame("initial", None)
last = time.monotonic()
while time.process_time() < a.burn_cpu_s:
    for _ in range(20000): pass
    if time.monotonic() - last > 0.1:
        last = time.monotonic(); counters["evolve_calls"] += 1; progress()
for i, event_id in enumerate(EVENTS):
    cur.update(stage="wind" if event_id.startswith("wind") else "water_storm", active=event_id)
    end = time.monotonic() + a.event_s; n = 0
    while i == a.stall_event or time.monotonic() < end:
        counters["evolve_calls"] += 1; n += 1
        if n % 10 == 0: frame("rain", event_id)
        progress(); time.sleep(0.05)
    cur["stage"] = "boundary"; frame("boundary", event_id)
    accepted.append(dict(event_id=event_id, event_type=event_id.split("_")[0])); cur["active"] = None; progress()
with open(os.path.join(model, "result.json"), "w") as f:
    f.write(json.dumps(dict(complete=True, physical_complete=True, movie_history_complete=True, fixture=True)))
cur["stage"] = "complete"; progress(True)
sys.exit(0)
'''

FAKE_PARENT = r'''
"""Dummy with the OLD controller's shape: one whole-run wall limit, kill-on-limit cleanup, Popen owner."""
import datetime, hashlib, json, os, resource, signal, subprocess, sys, time
run, wall, soft, hard, uuid = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
cmd = sys.argv[6:]
os.mkdir(run)
def limits():
    if soft > 0: resource.setrlimit(resource.RLIMIT_CPU, (soft, hard))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (2 << 30, 2 << 30)); resource.setrlimit(resource.RLIMIT_NOFILE, (2048, 2048))
sha = lambda path: hashlib.sha256(open(path, "rb").read()).hexdigest()
rec = dict(command=cmd, utc_start=datetime.datetime.now(datetime.timezone.utc).isoformat(), physical_uuid=uuid,
           source_sha256={"controller": sha(__file__), os.path.realpath(cmd[2]): sha(cmd[2])}, limits=dict(wall_s=wall))
start = time.monotonic(); reason = None; child = None; code = None
try:
    with open(os.path.join(run, "stdout_LOCAL_ONLY.log"), "xb") as out, open(os.path.join(run, "stderr_LOCAL_ONLY.log"), "xb") as err:
        child = subprocess.Popen(cmd, cwd=run, stdout=out, stderr=err, start_new_session=True, preexec_fn=limits)
        rec.update(pid=child.pid, start_ticks=open("/proc/%d/stat" % child.pid).read().rsplit(")", 1)[1].split()[19])
        with open(os.path.join(run, "launch.json.tmp"), "w") as f: f.write(json.dumps(rec, indent=2) + "\n")
        os.replace(os.path.join(run, "launch.json.tmp"), os.path.join(run, "launch.json"))
        while child.poll() is None:
            # Deliberately park AFTER the live-child poll. On continuation the
            # old controller must execute its expired wall check before polling
            # again, reproducing the precise historical-reason race.
            if os.environ.get("FIXTURE_PARK_AFTER_POLL") == "1":
                with open(os.path.join(run, "parent_after_poll.ready"), "w") as f: f.write("ready")
                while not os.path.exists(os.path.join(run, "parent_after_poll.release")):
                    time.sleep(0.01)
            if time.monotonic() - start > wall: reason = "wall_limit"; break
            try: child.wait(timeout=0.2)
            except subprocess.TimeoutExpired: pass
except BaseException as exc:
    reason = "controller_exception:" + type(exc).__name__
finally:
    if child is not None:
        if child.poll() is None:  # the old behaviour that would destroy progress
            os.killpg(child.pid, signal.SIGTERM)
            try: child.wait(timeout=5)
            except subprocess.TimeoutExpired: os.killpg(child.pid, signal.SIGKILL)
        code = child.wait()
rec.update(exit_code=code, reaped=child is not None, termination_reason=reason, elapsed_s=time.monotonic() - start)
with open(os.path.join(run, "exit.json"), "w") as f: f.write(json.dumps(rec, indent=2) + "\n")
sys.exit(code if code else (2 if reason else 0))
'''


def fake_probe(uuid):
    """Explicit test-only device reading; never a production fallback."""
    return sv.GpuReading(uuid, 7, 0, "%s, 7, 0\n" % uuid)


def read_json(path):
    try:
        with open(path) as stream:
            return json.load(stream)
    except (OSError, ValueError):
        return None


def wait_for(fn, timeout=30.0, what="condition"):
    until = time.monotonic() + timeout
    while True:
        try:
            value = fn()
        except (KeyError, TypeError, IndexError):
            value = None
        if value:
            return value
        if time.monotonic() > until:
            raise AssertionError("timed out waiting for " + what)
        time.sleep(0.05)


def proc_state(pid, start_ticks=None):
    st = sv.read_proc_stat(pid)
    if st is None or (start_ticks is not None and st.start_ticks != str(start_ticks)):
        return None
    return st.state


def signals(sup):
    return [(e["target"], e["signal"]) for e in sup.signal_journal]


class FixtureCase(unittest.TestCase):
    def setUp(self):
        self.tmp = os.path.realpath(tempfile.mkdtemp(prefix="per_event_cpu_fixture_"))
        self.ctl, self.runs = os.path.join(self.tmp, "control"), os.path.join(self.tmp, "runs")
        os.mkdir(self.ctl, 0o700)
        os.mkdir(self.runs, 0o700)
        self.model_py, self.parent_py = os.path.join(self.tmp, "fake_model.py"), os.path.join(self.tmp, "fake_parent.py")
        for path, text in ((self.model_py, FAKE_MODEL), (self.parent_py, FAKE_PARENT)):
            with open(path, "w") as stream:
                stream.write(text)
        self.dummies, self.popens, self.threads, self.sups, self.n = [], [], [], [], 0

    def kill_dummy(self, pid, start_ticks, group):
        """Terminate ONLY a dummy created by this file, authenticated by PID and start ticks."""
        st = sv.read_proc_stat(pid)
        if st is None or st.start_ticks != str(start_ticks) or (group and st.pgrp != pid):
            return
        try:
            (os.killpg if group else os.kill)(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def tearDown(self):
        for pid, start_ticks, group in self.dummies:
            self.kill_dummy(pid, start_ticks, group)
        for popen in self.popens:
            try:
                popen.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        for thread in self.threads:
            thread.join(timeout=15)
        for sup in self.sups:
            if sup.child is not None and sup.child.returncode is None:
                try:
                    sup.child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        shutil.rmtree(self.tmp, ignore_errors=True)

    # -- builders -----------------------------------------------------------------------------------
    def fixture(self, **over):
        values = dict(event_wall_s=60, aggregate_cpu_soft_s=3600, aggregate_cpu_hard_s=3610, cpu_margin_s=5,
                      interpreters=(sys.executable,), poll_s=0.2, exit_wait_s=8.0)
        values.update(over)
        return sv.FixtureOverrides(**values)

    def common(self, mode, run, fx):
        self.n += 1
        return dict(schema=sv.SCHEMA_CONFIG, mode=mode, run_dir=run, event_ids=list(sv.EVENT_IDS), **fx.policy,
                    gpu_uuid=FIXTURE_UUID, expected_sha256={sv.SELF_PATH: sv.sha256_file(sv.SELF_PATH)},
                    expected_model_entry=ENTRY, state_path=os.path.join(self.ctl, "state_%d.json" % self.n),
                    exit_path=os.path.join(self.ctl, "exit_%d.json" % self.n))

    def start_parent(self, wall_s, model_args, cpu=(0, 0), park_after_poll=False):
        self.n += 1
        run = os.path.join(self.runs, "run_%d" % self.n)
        cmd = [sys.executable, "-B", self.parent_py, run, str(wall_s), str(cpu[0]), str(cpu[1]), FIXTURE_UUID,
               sys.executable, "-B", self.model_py, "--entry", ENTRY, "--run-dir", run] + model_args
        env = dict(os.environ)
        if park_after_poll:
            env['FIXTURE_PARK_AFTER_POLL'] = '1'
        parent = subprocess.Popen(cmd, env=env, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.popens.append(parent)
        self.dummies.append((parent.pid, sv.read_proc_stat(parent.pid).start_ticks, False))
        launch = wait_for(lambda: read_json(os.path.join(run, "launch.json")), 20, "dummy launch receipt")
        self.dummies.insert(0, (launch["pid"], launch["start_ticks"], True))
        wait_for(lambda: read_json(os.path.join(run, "model", "progress.json")), 20, "dummy progress")
        return run, parent, launch

    def attach_doc(self, run, parent, launch, fx, **over):
        doc = self.common("attach", run, fx)
        doc.update(model_pid=launch["pid"], model_start_ticks=str(launch["start_ticks"]), old_parent_pid=parent.pid,
                   old_parent_start_ticks=sv.read_proc_stat(parent.pid).start_ticks,
                   arm_path=os.path.join(self.ctl, "arm_%d.json" % self.n))
        doc.update(over)
        return doc

    def spawn_doc(self, name, fx, model_args):
        doc = self.common("spawn", os.path.join(self.runs, name), fx)
        doc.update(command=[sys.executable, "-B", self.model_py, "--entry", ENTRY, "--run-dir", "{run}"] + model_args,
                   environment={})
        return doc

    def start_sup(self, doc, fx, gpu_probe=None):
        sup = sv.Supervisor(sv.build_config(doc, doc["mode"], fixture=fx), gpu_probe=gpu_probe or fake_probe)
        box = []

        def body():
            try:
                box.append(sup.run())
            except BaseException as exc:  # noqa: BLE001 - reported by the assertions below
                box.append(exc)

        thread = threading.Thread(target=body, daemon=True)
        thread.start()
        self.threads.append(thread)
        self.sups.append(sup)
        return sup, thread, box

    def wait_state(self, doc, predicate, timeout=30.0, what="supervisor state"):
        return wait_for(lambda: (lambda s: s if s is not None and predicate(s) else None)(read_json(doc["state_path"])),
                        timeout, what)

    @staticmethod
    def write_arm(path, document):
        with open(path + ".tmp", "w") as stream:
            stream.write(json.dumps(document))
        os.replace(path + ".tmp", path)

    @staticmethod
    def evolve(run):
        return read_json(os.path.join(run, "model", "progress.json"))["counters"]["evolve_calls"]

    # -- (1) + (2 live) -------------------------------------------------------------------------------
    def test_1_handoff_stops_only_parent_and_child_completes_past_old_whole_limit(self):
        fx = self.fixture(event_wall_s=7)
        old_whole_wall = 5.0  # four 2 s events need ~8 s: fits per event, exceeds the old whole-run limit
        run, parent, launch = self.start_parent(old_whole_wall, ["--event-s", "2.0"], park_after_poll=True)
        launch_bytes = open(os.path.join(run, "launch.json"), "rb").read()
        doc = self.attach_doc(run, parent, launch, fx)
        sup, thread, box = self.start_sup(doc, fx)
        ready = self.wait_state(doc, lambda s: s["phase"] == "shadow" and s["shadow"]["ready"]
                                and s["event_clock"]["accepted_prefix"] == ["wind_1"], 20, "shadow ready after wind_1")
        self.assertEqual(sup.signal_journal, [], "shadow mode must not signal anything")
        self.assertNotEqual(proc_state(parent.pid), "T")
        self.assertFalse(ready["complete"])
        index = [json.loads(line) for line in open(os.path.join(run, "model/surface_history_LOCAL_ONLY/index.jsonl"))]
        name = next(r["file"] for r in index if r["metadata"]["phase"] == "boundary" and r["metadata"]["event_id"] == "wind_1")
        boundary_mtime = os.stat(os.path.join(run, "model/surface_history_LOCAL_ONLY", name)).st_mtime_ns / 1e9

        self.write_arm(doc["arm_path"], ready["shadow"]["arm_template"])
        owned = self.wait_state(doc, lambda s: s["phase"] == "owner", 15, "handoff")
        self.assertEqual(signals(sup), [("old_parent", "SIGSTOP")])
        self.assertEqual(proc_state(parent.pid), "T")
        self.assertTrue(os.path.exists(os.path.join(run, "parent_after_poll.ready")))
        with open(os.path.join(run, "parent_after_poll.release"), "w") as f:
            f.write('continue only after the model is already exited')
        self.assertNotIn(proc_state(launch["pid"], launch["start_ticks"]), (None, "T", "Z"))
        self.assertEqual(owned["model"]["pid"], launch["pid"])
        self.assertEqual(owned["model"]["pgid"], launch["pid"])
        # (2) the active event began at the prior accepted boundary frame, not at takeover.
        clock = owned["event_clock"]
        self.assertEqual(clock["current_event_id"], "water_1")
        self.assertEqual(clock["current_start_source"], "prior_accepted_boundary_frame_mtime")
        self.assertAlmostEqual(clock["current_start_epoch"], boundary_mtime, places=3)
        self.assertLess(clock["current_start_epoch"], sv.epoch_from_iso(owned["handoff"]["requested_utc"]))
        at_handoff = self.evolve(run)
        later = self.wait_state(doc, lambda s: s["metadata"]["native_progress"]["counters"]["evolve_calls"] > at_handoff + 3,
                                15, "progress after handoff")
        if later["event_clock"]["current_event_id"] == "water_1":
            self.assertEqual(later["event_clock"]["current_start_epoch"], clock["current_start_epoch"])
            self.assertGreater(later["event_clock"]["elapsed_active_s"], clock["elapsed_active_s"])

        thread.join(timeout=45)
        self.assertFalse(thread.is_alive())
        self.assertEqual(box, [0])
        parent.wait(timeout=15)
        receipt = read_json(doc["exit_path"])
        old_exit = read_json(os.path.join(run, "exit.json"))
        self.assertTrue(receipt["success"] and receipt["complete"])
        self.assertEqual(signals(sup), [("old_parent", "SIGSTOP"), ("old_parent", "SIGCONT")],
                         "the healthy model is never signalled; the parent is resumed exactly once")
        self.assertEqual((old_exit["pid"], old_exit["exit_code"], old_exit["reaped"]), (launch["pid"], 0, True))
        self.assertEqual(old_exit['termination_reason'], 'wall_limit',
                         'preserve legacy postmortem reason while genuine exit0/reaping remain valid')
        self.assertEqual(receipt["model"]["pid"], launch["pid"])
        reaping = receipt["reaping"]
        self.assertTrue(reaping["verified"] and reaping["old_parent_resumed_only_after_model_exit"])
        self.assertIn(reaping["model_state_at_parent_resume"], ("zombie", "gone"))
        self.assertGreaterEqual(sv.epoch_from_iso(reaping["old_parent_resumed_utc"]),
                                sv.epoch_from_iso(reaping["model_exit_observed_utc"]))
        self.assertIsNone(proc_state(launch["pid"], launch["start_ticks"]), "the original parent genuinely reaped")
        progress = read_json(os.path.join(run, "model", "progress.json"))
        self.assertEqual([e["event_id"] for e in progress["accepted_events"]], list(sv.EVENT_IDS))
        self.assertGreater(progress["counters"]["evolve_calls"], at_handoff)
        completed = receipt["event_clock"]["completed"]
        self.assertEqual([e["event_id"] for e in completed], list(sv.EVENT_IDS))
        self.assertTrue(all(e["active_wall_s"] <= 7 for e in completed))
        self.assertGreater(sum(e["wall_interval_s"] for e in completed), old_whole_wall)
        self.assertEqual(open(os.path.join(run, "launch.json"), "rb").read(), launch_bytes)
        self.assertTrue(receipt["old_source_receipt"]["unchanged"])

    # -- (2) pure reconstruction --------------------------------------------------------------------
    def test_2_event_start_reconstructed_from_prior_boundary_mtime_and_never_reset(self):
        run = os.path.join(self.runs, "synthetic")
        hist = os.path.join(run, "model", "surface_history_LOCAL_ONLY")
        os.makedirs(hist)
        now, mono = time.time(), 5000.0
        launch_start = now - 500.0

        def progress(ids, evolve=0, raw=None):
            with open(os.path.join(run, "model", "progress.json"), "w") as stream:
                stream.write(raw if raw is not None else json.dumps(dict(
                    accepted_events=[dict(event_id=i) for i in ids], counters=dict(evolve_calls=evolve), stage="x")))

        def frame(name, phase, event_id, mtime, newline=True):
            with open(os.path.join(hist, name), "wb") as stream:
                stream.write(b"synthetic placeholder\n")
            os.utime(os.path.join(hist, name), (mtime, mtime))
            with open(os.path.join(hist, "index.jsonl"), "a") as stream:
                stream.write(json.dumps(dict(file=name, metadata=dict(phase=phase, event_id=event_id))) + ("\n" if newline else ""))

        frame("f0.npz", "initial", None, now - 499)
        frame("f1.npz", "wind_block", "wind_1", now - 300)
        frame("f2.npz", "boundary", "wind_1", now - 100)
        progress(["wind_1"], 10)
        meta, clock = sv.RunMetadata(run, sv.EVENT_IDS), sv.EventClock(sv.EVENT_IDS, 144000, launch_start)

        def observe(dt):
            accepted, mtimes, errors = meta.poll()
            clock.observe(accepted, mtimes, now + dt, mono + dt)
            return clock.snapshot(now + dt, mono + dt), accepted, errors

        snap, _, _ = observe(0)  # "takeover": first observation ever
        self.assertTrue(snap["resolved"])
        self.assertEqual(snap["current_event_id"], "water_1")
        self.assertAlmostEqual(snap["current_start_epoch"], now - 100, places=3)
        self.assertAlmostEqual(snap["elapsed_active_s"], 100, delta=0.01)
        self.assertFalse(snap["current_start_observed_live"])
        self.assertAlmostEqual(snap["completed"][0]["wall_interval_s"], 400, delta=0.01)
        start = snap["current_start_epoch"]

        # every-second evolve updates and fresh movie frames never move the start
        progress(["wind_1"], 60)
        frame("f3.npz", "rain", "water_1", now + 29)
        frame("f4.npz", "recession", "water_1", now + 30)
        snap, _, _ = observe(30)
        self.assertEqual(snap["current_start_epoch"], start)
        self.assertAlmostEqual(snap["elapsed_active_s"], 130, delta=0.01)

        # a partial progress write is retained, never a new start
        progress(None, raw='{"accepted_events": [{"event_id": "wind_1"}, {"eve')
        snap, accepted, errors = observe(40)
        self.assertIsNone(accepted)
        self.assertTrue(errors)
        self.assertEqual((snap["current_event_id"], snap["current_start_epoch"]), ("water_1", start))
        self.assertAlmostEqual(snap["elapsed_active_s"], 140, delta=0.01)

        # rollback and a non-prefix are ignored and flagged
        progress([])
        snap, _, _ = observe(41)
        self.assertIn("accepted_rollback_ignored", snap["flags"])
        self.assertEqual(snap["accepted_prefix"], ["wind_1"])
        progress(["water_1"])
        snap, accepted, _ = observe(42)
        self.assertIsNone(accepted)
        self.assertEqual(snap["current_start_epoch"], start)

        # accepted without a locatable boundary frame (incomplete index line): keep charging the earlier start
        frame("f5.npz", "boundary", "water_1", now + 45, newline=False)
        progress(["wind_1", "water_1"], 90)
        snap, _, _ = observe(50)
        self.assertFalse(snap["resolved"])
        self.assertEqual((snap["current_event_id"], snap["current_start_epoch"]), ("water_1", start))
        self.assertAlmostEqual(snap["elapsed_active_s"], 150, delta=0.01)

        # the line completes: the new event starts at the boundary mtime, with the observation lag accounted
        with open(os.path.join(hist, "index.jsonl"), "a") as stream:
            stream.write("\n")
        snap, _, _ = observe(60)
        self.assertTrue(snap["resolved"] and snap["current_start_observed_live"])
        self.assertEqual(snap["current_event_id"], "wind_2")
        self.assertAlmostEqual(snap["current_start_epoch"], now + 45, places=3)
        self.assertAlmostEqual(snap["observation_lag_s"], 15, delta=0.01)
        self.assertAlmostEqual(snap["elapsed_active_s"], 15, delta=0.01)
        self.assertAlmostEqual(snap["completed"][1]["wall_interval_s"], 145, delta=0.01)

        # journaled pauses are excluded from active time
        clock.pause(now + 70, mono + 70, "fixture")
        self.assertAlmostEqual(clock.elapsed(mono + 90), 25, delta=0.01)
        clock.resume(now + 100, mono + 100)
        self.assertAlmostEqual(clock.elapsed(mono + 110), 35, delta=0.01)

        # all four accepted: finalization stays charged to the last event
        frame("f6.npz", "boundary", "wind_2", now + 120)
        frame("f7.npz", "boundary", "water_2", now + 150)
        progress(list(sv.EVENT_IDS), 200)
        snap, _, _ = observe(160)
        self.assertEqual(snap["current_event_id"], "water_2")
        self.assertTrue(snap["finalization_charged_to_last_event"])
        self.assertAlmostEqual(snap["elapsed_active_s"], 40, delta=0.01)
        self.assertEqual(len(snap["completed"]), 4)
        self.assertEqual(snap["completed"][2]["paused_excluded_s"], 30)

        short = sv.EventClock(sv.EVENT_IDS, 100, launch_start)
        short.observe([], {}, now, mono)
        self.assertTrue(short.expired(mono))

    # -- (3) ----------------------------------------------------------------------------------------
    def test_3_event_expiry_pauses_same_child_and_counters_stop(self):
        fx = self.fixture(event_wall_s=3)
        doc = self.spawn_doc("spawn_expiry", fx, ["--event-s", "0.5", "--stall-event", "1"])
        sup, thread, box = self.start_sup(doc, fx)
        wait_for(lambda: sup.child is not None and sup.model_start is not None, 15, "spawned dummy")
        pid, start = sup.child.pid, sup.model_start
        self.dummies.insert(0, (pid, start, True))
        held = self.wait_state(doc, lambda s: s["phase"] == "owner" and s["pause"] is not None, 25, "expiry pause")
        self.assertEqual(held["pause"]["reason"], "event_wall_limit")
        self.assertFalse(held["pause"]["auto_resume"])
        self.assertEqual(held["event_clock"]["current_event_id"], "water_1")
        self.assertEqual(held["event_clock"]["accepted_prefix"], ["wind_1"])
        self.assertEqual(held["model"]["pid"], pid)
        self.assertFalse(held["complete"])
        self.assertEqual(proc_state(pid, start), "T")
        before, cpu_before = self.evolve(doc["run_dir"]), sv.read_proc_stat(pid)
        time.sleep(1.5)
        after = self.wait_state(doc, lambda s: s["sequence"] > held["sequence"] + 2, 10, "holder still publishing")
        self.assertEqual(self.evolve(doc["run_dir"]), before, "native counters stop while held")
        self.assertEqual(sv.read_proc_stat(pid)[4:], cpu_before[4:], "same process, no CPU consumed, memory retained")
        self.assertEqual(proc_state(pid, start), "T")
        self.assertTrue(thread.is_alive(), "the supervisor remains a live holder")
        self.assertAlmostEqual(after["event_clock"]["elapsed_active_s"], held["event_clock"]["elapsed_active_s"], delta=0.3)
        self.assertEqual(signals(sup), [("model_group", "SIGSTOP")])
        self.assertFalse(os.path.exists(doc["exit_path"]))
        # Fixture cleanup: terminate ONLY this test's authenticated dummy group.
        self.kill_dummy(pid, start, True)
        thread.join(timeout=20)
        self.assertEqual(box, [2])
        receipt = read_json(doc["exit_path"])
        self.assertFalse(receipt["success"] or receipt["complete"])
        self.assertTrue(receipt["held_at_exit"])
        self.assertEqual(receipt["model_exit_code"], -signal.SIGKILL)
        self.assertEqual(receipt["violations"][0]["reason"], "event_wall_limit")
        self.assertEqual(signals(sup), [("model_group", "SIGSTOP")], "the supervisor itself never terminated the dummy")

    # -- (4) ----------------------------------------------------------------------------------------
    def test_4_cpu_margin_pause_then_resume_only_after_real_soft_limit_raise(self):
        fx = self.fixture(aggregate_cpu_soft_s=40, aggregate_cpu_hard_s=50, cpu_margin_s=2)
        # Kernel soft limit 4 s inside a larger existing hard cap; the dummy needs 6 s of CPU.
        run, parent, launch = self.start_parent(100.0, ["--event-s", "0.3", "--burn-cpu-s", "6"], cpu=(4, 3600))
        pid, start = launch["pid"], launch["start_ticks"]
        doc = self.attach_doc(run, parent, launch, fx)
        sup, thread, box = self.start_sup(doc, fx)
        ready = self.wait_state(doc, lambda s: s["phase"] == "shadow" and s["shadow"]["ready"], 15, "shadow ready")
        self.write_arm(doc["arm_path"], ready["shadow"]["arm_template"])
        held = self.wait_state(doc, lambda s: s["phase"] == "owner" and s["pause"] is not None, 20, "CPU pause")
        self.assertEqual(held["pause"]["reason"], sv.CPU_PENDING)
        self.assertTrue(held["pause"]["auto_resume"] and held["pause"]["cpu_admin_adjustment_pending"])
        self.assertEqual(held["resources"]["cpu"]["kernel_soft_s"], 4)
        self.assertLess(held["resources"]["cpu"]["used_s"], 4, "paused before SIGXCPU could destroy state")
        self.assertEqual(proc_state(pid, start), "T")
        ticks = sv.read_proc_stat(pid)[4:]
        time.sleep(1.5)
        still = read_json(doc["state_path"])
        self.assertEqual(still["pause"]["reason"], sv.CPU_PENDING, "no resume while the kernel limit is unchanged")
        self.assertEqual(sv.read_proc_stat(pid)[4:], ticks)
        self.assertEqual(signals(sup), [("old_parent", "SIGSTOP"), ("model_group", "SIGSTOP")])
        # The actual, unprivileged soft-limit raise within the dummy's existing hard cap.
        resource.prlimit(pid, resource.RLIMIT_CPU, (40, 3600))
        resumed = self.wait_state(doc, lambda s: s["pause"] is None and len(s["pause_history"]) == 1, 15, "CPU resume")
        self.assertEqual(resumed["model"]["pid"], pid)
        thread.join(timeout=45)
        self.assertEqual(box, [0])
        parent.wait(timeout=15)
        receipt = read_json(doc["exit_path"])
        self.assertTrue(receipt["success"])
        self.assertEqual(signals(sup), [("old_parent", "SIGSTOP"), ("model_group", "SIGSTOP"),
                                        ("model_group", "SIGCONT"), ("old_parent", "SIGCONT")])
        self.assertEqual([h["soft_hard_s"] for h in receipt["cpu_limit_history"]], [[4, 3600], [40, 3600]])
        self.assertGreater(receipt["resources"]["cpu"]["used_s"], 4, "same PID ran past its original soft limit")
        old_exit = read_json(os.path.join(run, "exit.json"))
        self.assertEqual((old_exit["pid"], old_exit["exit_code"]), (pid, 0))
        self.assertEqual(receipt["violations"], [])

    # -- (5) ----------------------------------------------------------------------------------------
    def test_5_identity_mismatch_or_unmatched_arm_sends_no_signal(self):
        fx = self.fixture()
        run, parent, launch = self.start_parent(90.0, ["--event-s", "40"])
        pid, start = launch["pid"], launch["start_ticks"]
        other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(90)"], start_new_session=True)
        self.popens.append(other)
        other_start = sv.read_proc_stat(other.pid).start_ticks
        self.dummies.append((other.pid, other_start, False))
        own = sv.read_proc_stat(os.getpid()).start_ticks
        cases = dict(
            wrong_model_start=dict(model_start_ticks=str(int(start) + 1)),
            wrong_parent=dict(old_parent_pid=other.pid, old_parent_start_ticks=other_start),
            wrong_parent_start=dict(old_parent_start_ticks=str(int(sv.read_proc_stat(parent.pid).start_ticks) + 1)),
            wrong_entry=dict(expected_model_entry="fixture.some_other_entry:main"))
        before = self.evolve(run)
        for label, change in cases.items():
            with self.subTest(label):
                doc = self.attach_doc(run, parent, launch, fx, **change)
                # Root "armed" exactly this (wrong) configuration: still nothing may be signalled.
                self.write_arm(doc["arm_path"], dict(
                    schema=sv.SCHEMA_ARM, allow_handoff=True, run_dir=run, gpu_uuid=FIXTURE_UUID,
                    model_pid=doc["model_pid"], model_start_ticks=doc["model_start_ticks"],
                    old_parent_pid=doc["old_parent_pid"], old_parent_start_ticks=doc["old_parent_start_ticks"],
                    supervisor_pid=os.getpid(), supervisor_start_ticks=own))
                sup = sv.Supervisor(sv.build_config(doc, "attach", fixture=fx), gpu_probe=fake_probe)
                self.assertEqual(sup.run(), 3)
                self.assertEqual((sup.signal_journal, sup.signal_count), ([], 0))
                self.assertEqual(read_json(doc["state_path"])["status"], "refused")
                self.assertFalse(os.path.exists(doc["exit_path"]))
                for check_pid in (pid, parent.pid, other.pid):
                    self.assertNotIn(proc_state(check_pid), (None, "T", "Z"))
        # Correct identities but an arm document that does not authorize: stay shadow, signal nothing.
        doc = self.attach_doc(run, parent, launch, fx)
        sup, thread, box = self.start_sup(doc, fx)
        ready = self.wait_state(doc, lambda s: s["phase"] == "shadow" and s["shadow"]["ready"], 15, "shadow ready")
        self.write_arm(doc["arm_path"], dict(ready["shadow"]["arm_template"], allow_handoff=False))
        self.wait_state(doc, lambda s: s["shadow"]["arm_problems"] == ["arm field allow_handoff differs"], 10, "arm rejected")
        self.write_arm(doc["arm_path"], dict(ready["shadow"]["arm_template"], model_start_ticks=str(int(start) + 1)))
        self.wait_state(doc, lambda s: s["shadow"]["arm_problems"] == ["arm field model_start_ticks differs"], 10, "arm rejected")
        time.sleep(1.0)
        self.assertEqual(read_json(doc["state_path"])["phase"], "shadow")
        self.assertEqual(sup.signal_count, 0)
        sup.request_stop(signal.SIGTERM)  # a stopped shadow leaves without touching the model
        thread.join(timeout=15)
        self.assertEqual(box, [3])
        self.assertEqual(sup.signal_count, 0)
        receipt = read_json(doc["exit_path"])
        self.assertFalse(receipt["success"] or receipt["ownership_assumed"])
        for check_pid in (pid, parent.pid):
            self.assertNotIn(proc_state(check_pid), (None, "T", "Z"))
        wait_for(lambda: self.evolve(run) > before, 10, "dummy model still progressing under its original parent")

    # -- spawn mode and supervisor signals ----------------------------------------------------------
    def test_6_spawn_natural_completion_is_success_only_with_native_result(self):
        fx = self.fixture()
        doc = self.spawn_doc("spawn_ok", fx, ["--event-s", "0.3"])
        sup, thread, box = self.start_sup(doc, fx)
        thread.join(timeout=30)
        self.assertEqual(box, [0])
        receipt, run = read_json(doc["exit_path"]), doc["run_dir"]
        self.assertTrue(receipt["success"] and receipt["native_result"]["movie_history_complete"])
        self.assertEqual(receipt["reaping"]["method"], "supervisor_popen_wait")
        self.assertEqual(sup.signal_journal, [])
        legacy, launch = read_json(os.path.join(run, "exit.json")), read_json(os.path.join(run, "launch.json"))
        self.assertEqual((legacy["exit_code"], legacy["reaped"], legacy["termination_reason"]), (0, True, None))
        self.assertEqual(launch["pid"], sup.child.pid)
        self.assertEqual(launch["limits"]["wall_policy"], "per_event")
        for name in ("stdout_LOCAL_ONLY.log", "stderr_LOCAL_ONLY.log", "used_fake_model.py", "controller_source.py",
                     "availability_LOCAL_ONLY.txt", "cache/cupy"):
            self.assertTrue(os.path.exists(os.path.join(run, name)), name)
        self.assertEqual([e["event_id"] for e in receipt["event_clock"]["completed"]], list(sv.EVENT_IDS))

    def test_7_signal_to_owning_supervisor_pauses_and_holds_never_kills(self):
        fx = self.fixture()
        doc = self.spawn_doc("spawn_signal", fx, ["--event-s", "0.3", "--stall-event", "0"])
        sup, thread, box = self.start_sup(doc, fx)
        self.wait_state(doc, lambda s: s["status"] == "supervising", 15, "supervising")
        pid, start = sup.child.pid, sup.model_start
        self.dummies.insert(0, (pid, start, True))
        sup.request_stop(signal.SIGTERM)
        held = self.wait_state(doc, lambda s: s["pause"] is not None, 10, "pause on supervisor signal")
        self.assertEqual(held["pause"]["reason"], "supervisor_SIGTERM")
        time.sleep(1.0)
        self.assertEqual(proc_state(pid, start), "T")
        self.assertTrue(thread.is_alive())
        self.assertEqual(signals(sup), [("model_group", "SIGSTOP")])
        self.kill_dummy(pid, start, True)
        thread.join(timeout=20)
        self.assertEqual(box, [2])
        self.assertFalse(read_json(doc["exit_path"])["success"])

    # -- production guards and pure decisions (no processes) ----------------------------------------
    def test_10_probe_failure_pauses_existing_dummy_and_retains_its_guard(self):
        fx = self.fixture()
        doc = self.spawn_doc('spawn_driver_timeout', fx, ['--event-s', '0.3', '--stall-event', '0'])
        calls = []

        def unavailable_after_idle(uuid):
            calls.append(uuid)
            if len(calls) == 1:
                return fake_probe(uuid)  # startup idle check succeeds before dummy spawn
            raise TimeoutError('illustrative driver timeout after bounded cleanup')

        sup, thread, box = self.start_sup(doc, fx, unavailable_after_idle)
        held = self.wait_state(doc, lambda state: state['pause'] is not None, 10, 'hold on failed probe')
        pid, start = held['model']['pid'], held['model']['start_ticks']
        self.dummies.insert(0, (pid, start, True))
        self.assertEqual(held['pause']['reason'], 'device_monitor_unavailable')
        self.assertEqual(proc_state(pid, start), 'T')
        self.assertTrue(thread.is_alive())
        self.assertEqual(signals(sup), [('model_group', 'SIGSTOP')])
        self.kill_dummy(pid, start, True)
        thread.join(timeout=10)
        self.assertEqual(box, [2])
        self.assertFalse(read_json(doc['exit_path'])['success'])

    def test_8_production_config_cannot_disable_or_fake_the_gpu_probe(self):
        run = os.path.join(self.runs, "prod_shape")
        os.mkdir(run)
        doc = dict(schema=sv.SCHEMA_CONFIG, mode="attach", run_dir=run, event_ids=list(sv.EVENT_IDS),
                   **sv.PRODUCTION_POLICY, gpu_uuid=sv.GPU_UUID_ALLOWLIST[0],
                   expected_sha256={sv.SELF_PATH: sv.sha256_file(sv.SELF_PATH)},
                   expected_model_entry="masy.paired_terrain_runner:main",
                   state_path=os.path.join(self.ctl, "p_state.json"), exit_path=os.path.join(self.ctl, "p_exit.json"),
                   arm_path=os.path.join(self.ctl, "p_arm.json"), model_pid=4194001, model_start_ticks="1",
                   old_parent_pid=4194002, old_parent_start_ticks="1")
        config = sv.build_config(doc, "attach")
        self.assertEqual((config.event_wall_s, config.cpu_soft_s, config.cpu_hard_s, config.cpu_margin_s),
                         (144000, 576000, 576010, 600))
        with self.assertRaises(sv.Refusal):
            sv.Supervisor(config, gpu_probe=fake_probe)  # never constructed, never run
        fx = self.fixture()
        bad = [dict(doc, event_wall_s=5), dict(doc, aggregate_cpu_hard_s=576000), dict(doc, gpu_uuid=FIXTURE_UUID),
               dict(doc, disable_gpu_checks=True), dict(doc, gpu_probe="fake"), dict(doc, event_ids=["wind_1"]),
               dict(doc, state_path=os.path.join(run, "state.json")), dict(doc, rss_limit_bytes=7 << 30),
               {k: v for k, v in doc.items() if k != "arm_path"}, dict(doc, mode="spawn")]
        for item in bad:
            with self.assertRaises(sv.Refusal):
                sv.build_config(item, "attach")
        with self.assertRaises(sv.Refusal):
            sv.build_config(dict(doc, **fx.policy), "attach", fixture=fx)  # a real UUID never meets a fake probe
        fixture_doc = self.spawn_doc("never_started", fx, [])
        idle = sv.Supervisor(sv.build_config(fixture_doc, "spawn", fixture=fx), gpu_probe=fake_probe)
        for forbidden in (signal.SIGTERM, signal.SIGKILL, signal.SIGINT):
            with self.assertRaises(AssertionError):
                idle._signal("model_group", forbidden, "must be impossible")
        self.assertEqual(idle.signal_count, 0)

    def test_9_pure_cpu_and_arm_decisions(self):
        d = sv.cpu_decision
        self.assertEqual(d(143500, 144000, 144010, 576000, 576010, 600)["action"], sv.CPU_PENDING)
        early = d(1000, 144000, 144010, 576000, 576010, 600)
        self.assertEqual((early["action"], early["cpu_admin_adjustment_pending"]), (None, True))
        raised = d(143500, 576000, 576010, 576000, 576010, 600)
        self.assertEqual((raised["action"], raised["kernel_limits_meet_request"]), (None, True))
        self.assertEqual(d(575500, 576000, 576010, 576000, 576010, 600)["action"], sv.CPU_AGGREGATE)
        self.assertEqual(d(575500, None, None, 576000, 576010, 600)["action"], sv.CPU_AGGREGATE)
        self.assertEqual(d(143500, 300000, 576010, 576000, 576010, 600)["kernel_limits_meet_request"], False)
        template = dict(schema=sv.SCHEMA_ARM, allow_handoff=True, model_pid=5, model_start_ticks="9")
        self.assertEqual(sv.validate_arm(dict(template), template), [])
        self.assertTrue(sv.validate_arm(dict(template, allow_handoff=1), template))
        self.assertTrue(sv.validate_arm(dict(template, model_pid="5"), template))
        self.assertTrue(sv.validate_arm(dict(template, extra=1), template))
        self.assertTrue(sv.validate_arm([], template))
        mism = sv.model_identity_mismatches(sv.ProcStat(5, "S", 4, 5, 7, 0, 0, "9"), pid=5, start_ticks="9", parent_pid=3)
        self.assertEqual(len(mism), 2)
        self.assertEqual(sv.parse_gpu_csv("FIXTURE-X, 12, 0\n", "FIXTURE-X").memory_used_mib, 12)
        with self.assertRaises(ValueError):
            sv.parse_gpu_csv("FIXTURE-Y, 12, 0\n", "FIXTURE-X")


if __name__ == "__main__":
    unittest.main(verbosity=2)
