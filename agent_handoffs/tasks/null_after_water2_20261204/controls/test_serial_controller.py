"""Tests for serial_controller.py. Standard library only; no GPU, model, array or physics.

    python -B -m unittest -v test_serial_controller        (run from this directory)

Everything here is SYNTHETIC METADATA in a private temporary directory, driven through
injected harmless commands (tiny scripts that write small JSON files). The documents carry
``synthetic_test_metadata`` and exist only to exercise the controller's gates and its
dispatch ordering. They are not, and must never be read as, evidence that any native model
initialized, ran or completed. Foreign "run A" births are plain sleeping interpreters owned
by this test process; the controller must leave them untouched.
"""
import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import serial_controller as sc  # noqa: E402

GPU = "GPU-00000000-1111-2222-3333-444444444444"
THREAD = "01234567-89ab-cdef-0123-456789abcdef"
LOCK_A, INPUT_A, LOCK_B, INPUT_B, DIGEST = "a1" * 32, "a2" * 32, "b1" * 32, "b2" * 32, "d0" * 32
PROFILE = "synthetic.profile.current"

NVIDIA_SMI = """#!{python}
import os, sys
root = os.path.dirname(os.path.abspath(__file__))
uuid = [a for a in sys.argv if a.startswith("--id=")][0][5:]
with open(os.path.join(root, "gpu_calls.log"), "a") as log:
    log.write(uuid + "\\n")
with open(os.path.join(root, "gpu_state.txt")) as state:
    print(uuid + ", " + state.read().strip())
"""

CODEX = """#!{python}
import json, os, sys
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "codex_calls.jsonl"), "a") as log:
    log.write(json.dumps(sys.argv[1:]) + "\\n")
"""

COMMON = """
import hashlib, json, os, subprocess, sys, time
ROOT = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(ROOT, "plan.json")) as stream:
    PLAN = json.load(stream)
def log(role):
    with open(os.path.join(ROOT, "dispatch.log"), "a") as stream:
        stream.write(role + "\\t" + os.environ.get("CUDA_VISIBLE_DEVICES", "") + "\\n")
def put(path, doc):
    with open(path + ".part", "w") as stream:
        json.dump(doc, stream)
    os.replace(path + ".part", path)
def ticks(pid):
    with open("/proc/%d/stat" % pid) as stream:
        return stream.read().rsplit(")", 1)[1].split()[19]
"""

PREFLIGHT = COMMON + """
log("preflight")
mode = PLAN["preflight"]
if "--checkpoint-only" not in sys.argv or mode == "fail":
    sys.exit(7)
if mode == "hang":
    time.sleep(120)
if mode == "tamper":
    with open(os.path.join(ROOT, "validator.py"), "a") as stream:
        stream.write("# changed after acceptance\\n")
doc = dict(PLAN["checkpoint_only"])
if mode == "executed_event":
    doc["physical_event_executed"] = True
put(PLAN["checkpoint_only_path"], doc)
"""

VALIDATOR = COMMON + """
log("validation")
mode = PLAN["validation"]
if mode == "refuse":
    sys.exit(4)
if mode != "no_receipt":
    doc = dict(PLAN["validation_receipt"], checkpoint_only_sha256=sys.argv[1])
    if mode == "mismatch":
        doc["initial_full_holder_digest_bitwise_equal"] = False
    put(PLAN["validation_receipt_path"], doc)
"""

GUARD = COMMON + """
log("guard")
mode = PLAN["guard"]
with open(sys.argv[1], "rb") as stream:
    if hashlib.sha256(stream.read()).hexdigest() != sys.argv[2] or mode == "refuse":
        sys.exit(3)  # like the launcher: no matching validation receipt, nothing launched
os.makedirs(os.path.join(PLAN["b_run"], "model"))
child = subprocess.Popen([sys.executable, "-c", "pass"])  # a harmless stand-in birth, not a model
model = dict(pid=child.pid, start_ticks=ticks(child.pid))
child.wait()
put(os.path.join(PLAN["b_run"], "launch.json"), model)
result, receipt = dict(PLAN["b_result"]), dict(PLAN["b_receipt"])
receipt["model"] = model
receipt["supervisor"] = dict(pid=os.getpid(), start_ticks=ticks(os.getpid()), config_sha256=PLAN["guard_config_sha256"])
if mode == "fail":
    result.update(complete=False, physical_complete=False)
    receipt.update(success=False, complete=False, physical_completion_claimed=False, held_at_exit=True,
                   violations=[dict(reason="event_wall_limit")])
put(os.path.join(PLAN["b_run"], "model", "result.json"), result)
put(PLAN["b_exit"], receipt)
sys.exit(2 if mode == "fail" else 0)
"""


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def start_ticks(pid):
    with open("/proc/%d/stat" % pid) as stream:
        return stream.read().rsplit(")", 1)[1].split()[19]


def guard_receipt(guard_birth, model_birth, initial_run_dir, events, **over):
    """Synthetic guard-exit metadata with the reviewed receipt keys (exercises the gate only)."""
    doc = dict(schema=sc.SCHEMA_GUARD_EXIT, synthetic_test_metadata=True, success=True, complete=True,
               physical_completion_claimed=True, model_exit_code=0, reaping=dict(verified=True),
               sources_unchanged_at_exit=True, ownership_assumed=True, violations=[], hold_error=False,
               held_at_exit=False, pause=None,
               native_result=dict(present=True, complete=True, physical_complete=True, movie_history_complete=True),
               policy=dict(sc.GUARD_POLICY, event_ids=list(events), fixture=False),
               supervisor=dict(guard_birth), model=dict(model_birth), run_dir=initial_run_dir, gpu_uuid=GPU, mode="spawn")
    doc.update(over)
    return doc


def native_result(lock, inputs, covers, **over):
    """Synthetic native-result metadata (exercises the gate only; no physics is represented)."""
    doc = dict(synthetic_test_metadata=True, complete=True, physical_complete=True, movie_history_complete=True,
               accepted_events=[dict(event_id=e, event_type=t) for e, t in zip(sc.EVENT_IDS, sc.EVENT_TYPES)],
               input_manifest_sha256=inputs, source_lock=dict(lock_sha256=lock),
               sediment_budget=dict(closes_within_native_bounds=True, residual_by_class_kg=[0.0, 1e-9],
                                    summed_native_bound_kg=1e-6, covers_full_prefix=covers,
                                    epoch_start_s_hex=(0.0 if covers else 7200.0).hex()),
               prefix_accounting_complete=covers, profile=PROFILE, scenario_kind="null", plants=False,
               initial_full_holder_digest=dict(sha256=DIGEST))
    doc.update(over)
    return doc


class Fixture:
    def __init__(self, test):
        self.test = test
        self.root = root = os.path.realpath(tempfile.mkdtemp(prefix="serial_controller_test_"))
        test.addCleanup(shutil.rmtree, root, True)
        self.task = self.path("task")
        os.mkdir(self.task, 0o700)
        self.a_run, self.a_exit = self.path("a_run"), self.path("a_guard_exit.json")
        os.makedirs(os.path.join(self.a_run, "model"))
        self.b_run, self.b_exit, self.b_state = self.path("b_run"), self.path("b_guard_exit.json"), self.path("b_guard_state.json")
        self.checkpoint, self.validation = self.path("checkpoint_only.json"), self.path("validation_receipt.json")
        for name, body in (("nvidia-smi", NVIDIA_SMI), ("codex", CODEX)):
            self.put(name, body.format(python=sys.executable))
            os.chmod(self.path(name), 0o700)
        for name, body in (("preflight.py", PREFLIGHT), ("validator.py", VALIDATOR), ("guard.py", GUARD),
                           ("guard_config.json", "{}\n"), ("lock.json", "{}\n"), ("input_manifest.json", "{}\n")):
            self.put(name, body)
        self.gpu("12, 0")
        self.plan()

    def path(self, name):
        return os.path.join(self.root, name)

    def put(self, name, text):
        with open(self.path(name), "w") as stream:
            stream.write(text if isinstance(text, str) else json.dumps(text))

    def gpu(self, state):
        self.put("gpu_state.txt", state + "\n")

    def plan(self, preflight="ok", validation="ok", guard="complete"):
        self.put("plan.json", dict(
            preflight=preflight, validation=validation, guard=guard, checkpoint_only_path=self.checkpoint,
            validation_receipt_path=self.validation, b_run=self.b_run, b_exit=self.b_exit,
            guard_config_sha256=sha(self.path("guard_config.json")),
            checkpoint_only=dict(synthetic_test_metadata=True, physical_event_executed=False, next_event_index=0,
                                 next_event="wind_1", time_s_hex=(0.0).hex(), source_lock_sha256=LOCK_B,
                                 epoch=dict(kind="original", prefix_accounting_complete=True)),
            validation_receipt=dict(schema=sc.SCHEMA_VALIDATION, synthetic_test_metadata=True, accepted=True,
                                    physical_event_executed=False, next_event_index=0, next_event="wind_1",
                                    time_s_hex=(0.0).hex(), initial_full_holder_digest_bitwise_equal=True,
                                    initial_full_holder_digest_sha256=DIGEST,
                                    original_initial_full_holder_digest_sha256=DIGEST, soil_config_equal=True,
                                    domain_equal=True, forcing_equal=True, source_lock_sha256=LOCK_B,
                                    input_manifest_sha256=INPUT_B, runner_profile=PROFILE),
            b_result=native_result(LOCK_B, INPUT_B, True),
            b_receipt=guard_receipt(dict(pid=2, start_ticks="0"), dict(pid=2, start_ticks="0"), self.b_run,
                                    sc.EVENT_IDS)))

    def dead(self):
        """A birth that genuinely existed and is now reaped and gone."""
        child = subprocess.Popen([sys.executable, "-c", "pass"])
        identity = dict(pid=child.pid, start_ticks=start_ticks(child.pid))
        child.wait()
        return identity

    def sleeper(self):
        """A live FOREIGN birth owned by the test, standing in for run A's guard or model."""
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])

        def reap():
            child.kill()
            child.wait()
        self.test.addCleanup(reap)
        return child, dict(pid=child.pid, start_ticks=start_ticks(child.pid))

    def write_a(self, guard, model, *, receipt=True, receipt_over=None, result_over=None):
        self.put(os.path.join("a_run", "launch.json"), dict(model))
        self.put(os.path.join("a_run", "model", "result.json"),
                 native_result(LOCK_A, INPUT_A, False, **(result_over or {})))
        if receipt:
            self.put("a_guard_exit.json", guard_receipt(guard, model, self.a_run, ["water_2"], **(receipt_over or {})))

    def configure(self, guard, model, *, preflight_timeout=30, wait_limit=5):
        python, env = sys.executable, dict(PATH="/usr/bin:/bin")
        pinned = [sc.SELF_PATH] + [self.path(n) for n in ("preflight.py", "validator.py", "guard.py",
                                                         "guard_config.json", "lock.json", "input_manifest.json")]
        self.put("config.json", dict(
            schema=sc.SCHEMA_CONFIG, task_dir=self.task, thread_id=THREAD, codex=self.path("codex"),
            nvidia_smi=self.path("nvidia-smi"), gpu_uuid=GPU, gpu_idle_max_mib=64, gpu_wait_limit_s=0.4, poll_s=0.05,
            event_ids=list(sc.EVENT_IDS), source_sha256={p: sha(p) for p in pinned},
            current=dict(guard=guard, model=model, run_dir=self.a_run, guard_exit_path=self.a_exit,
                         guard_event_ids=["water_2"], source_lock_sha256=LOCK_A, input_manifest_sha256=INPUT_A,
                         covers_full_prefix=False, initial_full_holder_digest_sha256=DIGEST,
                         wait_limit_s=wait_limit, settle_s=0.4),
            preflight=dict(command=[python, "-B", self.path("preflight.py"), "--checkpoint-only"], cwd=self.root,
                           environment=env, timeout_s=preflight_timeout, checkpoint_only_path=self.checkpoint),
            validation=dict(command=[python, "-B", self.path("validator.py"), "{checkpoint_only_sha256}"],
                            cwd=self.root, environment=env, timeout_s=30, receipt_path=self.validation),
            successor=dict(command=[python, "-B", self.path("guard.py"), "{validation_receipt}",
                                    "{validation_receipt_sha256}"], cwd=self.root, environment=env,
                           run_dir=self.b_run, guard_config_path=self.path("guard_config.json"),
                           guard_state_path=self.b_state, guard_exit_path=self.b_exit,
                           source_lock_path=self.path("lock.json"), input_manifest_path=self.path("input_manifest.json"),
                           source_lock_sha256=LOCK_B, input_manifest_sha256=INPUT_B, runner_profile=PROFILE,
                           scenario_kind="null", overhead_s=60, launch_confirm_s=30)))

    def run(self, prepare=None):
        cfg = sc.load_config(self.path("config.json"), sha(self.path("config.json")))
        return sc.run_controller(cfg, prepare=prepare)

    def ready(self, **plan):
        """Run A already genuinely complete and gone; return the exit code of one controller run."""
        guard, model = self.dead(), self.dead()
        self.write_a(guard, model)
        self.plan(**plan)
        self.configure(guard, model)
        return self.run()

    def dispatches(self):
        try:
            with open(self.path("dispatch.log")) as stream:
                return [line.split("\t")[0] for line in stream.read().splitlines()]
        except FileNotFoundError:
            return []

    def messages(self):
        try:
            with open(self.path("codex_calls.jsonl")) as stream:
                calls = [json.loads(line) for line in stream.read().splitlines()]
        except FileNotFoundError:
            return []
        for call in calls:  # the exact locally supported queue form, same thread, no model override
            self.test.assertEqual(call[:4] + call[5:], ["queue", "--thread", THREAD, "--message", "--resume"])
        return [call[4] for call in calls]

    def told(self, kind):
        return any(f"): {kind}. " in message for message in self.messages())

    def terminal(self):
        with open(os.path.join(self.task, sc.TERMINAL_NAME)) as stream:
            return json.load(stream)


class PureGates(unittest.TestCase):
    def setUp(self):
        self.guard, self.model = (4242, "100"), (4243, "101")
        self.args = dict(guard=self.guard, model=self.model, run_dir="/a", guard_event_ids=["water_2"])

    def receipt(self, **over):
        return guard_receipt(dict(pid=4242, start_ticks="100"), dict(pid=4243, start_ticks="101"), "/a", ["water_2"], **over)

    def test_guard_receipt_gate(self):
        self.assertEqual(sc.guard_receipt_problems(self.receipt(), **self.args), [])
        refused = [dict(success=False), dict(complete=False), dict(physical_completion_claimed=False),
                   dict(model_exit_code=1), dict(model_exit_code=None), dict(model_exit_code=False),
                   dict(reaping=dict(verified=False)), dict(reaping=None), dict(sources_unchanged_at_exit=False),
                   dict(violations=[dict(reason="event_wall_limit")]), dict(held_at_exit=True), dict(hold_error=True),
                   dict(pause=dict(reason="log_limit")), dict(ownership_assumed=False), dict(run_dir="/other"),
                   dict(schema="masy.per_event_supervision.state.v1"),
                   dict(native_result=dict(complete=True, physical_complete=False)),
                   dict(supervisor=dict(pid=4242, start_ticks="999")),  # same PID, another birth: PID reuse
                   dict(model=dict(pid=4243, start_ticks="999")),
                   dict(policy=dict(event_ids=["wind_2", "water_2"], fixture=False)),
                   dict(policy=dict(event_ids=["water_2"], fixture=True))]
        for over in refused:
            self.assertTrue(sc.guard_receipt_problems(self.receipt(**over), **self.args), over)
        # exit code 0 alone, without the guard's success and reaping, is never completion
        alone = dict(schema=sc.SCHEMA_GUARD_EXIT, model_exit_code=0)
        self.assertTrue(sc.guard_receipt_problems(alone, **self.args))
        self.assertTrue(sc.guard_receipt_problems(None, **self.args))

    def test_successor_guard_requires_original_per_event_policy_device_and_config(self):
        args = dict(self.args, guard_event_ids=sc.EVENT_IDS, gpu_uuid=GPU, mode="spawn", policy=sc.GUARD_POLICY,
                    guard_config_sha256="c" * 64)
        good = self.receipt(policy=dict(sc.GUARD_POLICY, event_ids=list(sc.EVENT_IDS), fixture=False),
                            supervisor=dict(pid=4242, start_ticks="100", config_sha256="c" * 64))
        self.assertEqual(sc.guard_receipt_problems(good, **args), [])
        whole_scenario_cap = dict(good, policy=dict(good["policy"], event_wall_s=36000))
        for bad in (whole_scenario_cap, dict(good, gpu_uuid="GPU-other"), dict(good, mode="attach"),
                    dict(good, supervisor=dict(pid=4242, start_ticks="100", config_sha256="d" * 64))):
            self.assertTrue(sc.guard_receipt_problems(bad, **args))

    def test_native_result_gate_and_truthful_prefix_coverage(self):
        args = dict(lock_sha256=LOCK_A, input_sha256=INPUT_A, covers_full_prefix=False)
        good = native_result(LOCK_A, INPUT_A, False)
        # Run A is a wind2 recovery: covers_full_prefix=false is truthful and accepted as such.
        self.assertEqual(sc.native_result_problems(good, **args), [])
        self.assertTrue(sc.native_result_problems(good, **dict(args, covers_full_prefix=True)))
        self.assertTrue(sc.native_result_problems(native_result(LOCK_A, INPUT_A, True), **args))
        budget = good["sediment_budget"]
        reorder = [good["accepted_events"][i] for i in (0, 2, 1, 3)]
        refused = [dict(complete=False), dict(physical_complete=False), dict(accepted_events=good["accepted_events"][:3]),
                   dict(accepted_events=reorder), dict(input_manifest_sha256=INPUT_B),
                   dict(source_lock=dict(lock_sha256=LOCK_B)), dict(sediment_budget=None),
                   dict(sediment_budget=dict(budget, closes_within_native_bounds=False)),
                   dict(sediment_budget=dict(budget, residual_by_class_kg=[1.0])),
                   dict(sediment_budget=dict(budget, residual_by_class_kg=[])),
                   dict(sediment_budget=dict(budget, epoch_start_s_hex=None)),
                   dict(verification_failure="x"), dict(prefix_accounting_complete=True)]
        for over in refused:
            self.assertTrue(sc.native_result_problems(native_result(LOCK_A, INPUT_A, False, **over), **args), over)
        full = dict(lock_sha256=LOCK_B, input_sha256=INPUT_B, covers_full_prefix=True, profile=PROFILE,
                    scenario_kind="null", holder_digest=DIGEST, full_history=True)
        self.assertEqual(sc.native_result_problems(native_result(LOCK_B, INPUT_B, True), **full), [])
        for over in (dict(movie_history_complete=False), dict(profile="old"), dict(scenario_kind="wind"),
                     dict(plants=True), dict(initial_full_holder_digest=dict(sha256="e" * 64))):
            self.assertTrue(sc.native_result_problems(native_result(LOCK_B, INPUT_B, True, **over), **full), over)

    def test_checkpoint_only_and_validation_gates(self):
        fx = Fixture(self)
        with open(fx.path("plan.json")) as stream:
            plan = json.load(stream)
        holder = plan["checkpoint_only"]
        self.assertEqual(sc.checkpoint_only_problems(holder, lock_sha256=LOCK_B), [])
        for over in (dict(physical_event_executed=True), dict(next_event_index=2), dict(next_event="wind_2"),
                     dict(time_s_hex=(7200.0).hex()), dict(source_lock_sha256=LOCK_A),
                     dict(epoch=dict(kind="legacy_wind2", prefix_accounting_complete=False))):
            self.assertTrue(sc.checkpoint_only_problems(dict(holder, **over), lock_sha256=LOCK_B), over)
        args = dict(lock_sha256=LOCK_B, input_sha256=INPUT_B, profile=PROFILE, checkpoint_only_sha256="f" * 64,
                    holder_digest=DIGEST)
        receipt = dict(plan["validation_receipt"], checkpoint_only_sha256="f" * 64)
        self.assertEqual(sc.validation_problems(receipt, **args), [])
        for over in (dict(accepted=False), dict(physical_event_executed=True), dict(next_event_index=1),
                     dict(time_s_hex=(1.0).hex()), dict(initial_full_holder_digest_bitwise_equal=False),
                     dict(initial_full_holder_digest_sha256="e" * 64), dict(soil_config_equal=False),
                     dict(domain_equal=False), dict(forcing_equal=False), dict(source_lock_sha256=LOCK_A),
                     dict(input_manifest_sha256=INPUT_A), dict(runner_profile="old"),
                     dict(checkpoint_only_sha256="0" * 64), dict(schema="other")):
            self.assertTrue(sc.validation_problems(dict(receipt, **over), **args), over)
        self.assertTrue(sc.validation_problems(None, **args))

    def test_controller_source_has_no_model_or_foreign_signal_path(self):
        with open(sc.SELF_PATH) as stream:
            source = stream.read()
        for forbidden in ("SIGSTOP", "SIGCONT", "os.kill("):
            self.assertNotIn(forbidden, source)
        start = source.index("    def stop_owned_child(")
        body = source[start:source.index("    def _child_record(")]
        self.assertEqual(source.count("os.killpg("), body.count("os.killpg("))
        self.assertIn("self.child_label not in STOPPABLE", body)
        self.assertEqual(sc.STOPPABLE, ("preflight", "validation"))


class ConfigRefusals(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture(self)
        self.fx.configure(self.fx.dead(), self.fx.dead())
        with open(self.fx.path("config.json")) as stream:
            self.doc = json.load(stream)

    def build(self, doc):
        return sc.build_config(doc, config_path=self.fx.path("config.json"), config_sha256="0" * 64)

    def test_external_config_hash_is_required_to_match(self):
        path = self.fx.path("config.json")
        self.assertEqual(sc.load_config(path, sha(path))["successor"]["monitor_limit_s"], 4 * 144000 + 60)
        with self.assertRaises(sc.Refusal):
            sc.load_config(path, "0" * 64)

    def test_strict_schema_and_bounds(self):
        self.build(self.doc)

        def changed(section, **over):
            doc = json.loads(json.dumps(self.doc))
            (doc if section is None else doc[section]).update(over)
            return doc
        unpinned = dict(self.doc["source_sha256"])
        del unpinned[self.fx.path("guard.py")]
        no_self = dict(self.doc["source_sha256"])
        del no_self[sc.SELF_PATH]
        other_gpu = dict(PATH="/usr/bin", CUDA_VISIBLE_DEVICES="GPU-99999999-1111-2222-3333-444444444444")
        python = sys.executable
        cases = [changed(None, extra=1), changed(None, poll_s=31), changed(None, gpu_uuid="0"),
                 changed(None, source_sha256=unpinned), changed(None, source_sha256=no_self),
                 changed(None, event_ids=["wind_1", "water_1"]), changed(None, thread_id="not-a-thread"),
                 changed("current", wait_limit_s=48 * 3600 + 1), changed("current", covers_full_prefix=None),
                 changed("current", guard_event_ids=["wind_1"]), changed("current", guard=dict(pid=1, start_ticks="5")),
                 changed("current", source_lock_sha256=LOCK_B),  # successor must use the NEW source lock
                 changed("preflight", timeout_s=901), changed("preflight", environment=other_gpu),
                 changed("preflight", command=[python, self.fx.path("preflight.py")]),  # not checkpoint-only
                 changed("preflight", command=[python, self.fx.path("preflight.py"), "--checkpoint-only",
                                               "--restart-from", "/x"]),
                 changed("validation", timeout_s=301),
                 changed("validation", command=[python, self.fx.path("validator.py"), "{run}"]),
                 changed("successor", overhead_s=4 * 3600 + 1), changed("successor", run_dir=self.fx.a_run),
                 changed("successor", monitor_limit_s=10)]
        for doc in cases:
            with self.assertRaises(sc.Refusal):
                self.build(doc)


class Dispatch(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture(self)

    def test_serial_order_device_pin_and_verified_completion(self):
        fx = self.fx
        self.assertEqual(fx.ready(), sc.EXIT_COMPLETE)
        with open(fx.path("dispatch.log")) as stream:
            lines = stream.read().splitlines()
        self.assertEqual(lines, [role + "\t" + GPU for role in ("preflight", "validation", "guard")])
        with open(fx.path("gpu_calls.log")) as stream:
            self.assertEqual(set(stream.read().split()), {GPU})  # only the selected UUID was ever queried
        for name in ("armed_LOCAL_ONLY.json", "current_accepted_LOCAL_ONLY.json", "dispatch_preflight_LOCAL_ONLY.json",
                     "dispatch_validation_LOCAL_ONLY.json", "dispatch_successor_guard_LOCAL_ONLY.json",
                     "child_preflight_LOCAL_ONLY.json", "child_validation_LOCAL_ONLY.json",
                     "child_successor_guard_LOCAL_ONLY.json", "successor_complete_LOCAL_ONLY.json",
                     "preflight.stdout_LOCAL_ONLY.log", "preflight.stderr_LOCAL_ONLY.log",
                     "successor_guard.stderr_LOCAL_ONLY.log", sc.JOURNAL_NAME, sc.STATE_NAME):
            self.assertTrue(os.path.exists(os.path.join(fx.task, name)), name)
        with open(os.path.join(fx.task, "child_successor_guard_LOCAL_ONLY.json")) as stream:
            child = json.load(stream)
        self.assertEqual((child["exit_code"], child["reaped"]), (0, True))
        with open(fx.b_exit) as stream:
            self.assertEqual(json.load(stream)["supervisor"]["pid"], child["pid"])
        with open(os.path.join(fx.task, "current_accepted_LOCAL_ONLY.json")) as stream:
            accepted = json.load(stream)
        self.assertIs(accepted["sediment_budget"]["covers_full_prefix"], False)
        self.assertEqual(accepted["signals_sent_to_run_a"], 0)
        self.assertTrue(fx.told("successor_guard_started"))
        self.assertTrue(fx.told("successor_complete_verified"))
        final = fx.messages()[-1]
        self.assertIn("Do NOT run the old comparison directly", final)
        self.assertIn("No unapproved A rerun", final)
        self.assertIs(fx.terminal()["completion_claimed"], True)
        # exactly once: a second arming of the same task directory dispatches nothing
        self.assertEqual(fx.run(), sc.EXIT_REFUSED)
        self.assertEqual(fx.dispatches(), ["preflight", "validation", "guard"])

    def test_duplicate_lease_is_refused(self):
        fx = self.fx
        guard, model = fx.dead(), fx.dead()
        fx.write_a(guard, model)
        fx.configure(guard, model)
        with open(os.path.join(fx.task, sc.LOCK_NAME), "a") as held:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertEqual(fx.run(), sc.EXIT_REFUSED)
        self.assertEqual(fx.dispatches(), [])
        self.assertFalse(os.path.exists(os.path.join(fx.task, sc.ARMED_NAME)))

    def stopped(self, kind, code=sc.EXIT_STOPPED, dispatches=()):
        self.assertEqual(self.fx.dispatches(), list(dispatches))
        self.assertTrue(self.fx.told(kind), self.fx.messages())
        terminal = self.fx.terminal()
        self.assertEqual((terminal["kind"], terminal["exit_code"], terminal["completion_claimed"]), (kind, code, False))
        self.assertFalse(os.path.exists(os.path.join(self.fx.task, "successor_complete_LOCAL_ONLY.json")))
        return terminal

    def run_a(self, guard, model, **write):
        self.fx.write_a(guard, model, **write)
        self.fx.configure(guard, model)
        return self.fx.run()

    def test_failed_a_launches_nothing(self):
        code = self.run_a(self.fx.dead(), self.fx.dead(), receipt_over=dict(
            success=False, complete=False, physical_completion_claimed=False, model_exit_code=1))
        self.assertEqual(code, sc.EXIT_STOPPED)
        self.stopped("current_failed_guard_receipt_not_accepted")

    def test_a_exit_zero_with_held_guard_or_changed_sources_launches_nothing(self):
        code = self.run_a(self.fx.dead(), self.fx.dead(), receipt_over=dict(sources_unchanged_at_exit=False))
        self.assertEqual(code, sc.EXIT_STOPPED)
        self.stopped("current_failed_guard_receipt_not_accepted")

    def test_a_native_result_mismatch_launches_nothing(self):
        for over in (dict(source_lock=dict(lock_sha256=LOCK_B)), dict(input_manifest_sha256=INPUT_B),
                     dict(accepted_events=[dict(event_id="water_2", event_type="water")])):
            self.fx = Fixture(self)
            self.assertEqual(self.run_a(self.fx.dead(), self.fx.dead(), result_over=over), sc.EXIT_STOPPED)
            self.stopped("current_failed_native_result_not_accepted")

    def test_native_failure_record_launches_nothing(self):
        self.fx.put(os.path.join("a_run", "model", "failure.json"), dict(synthetic_test_metadata=True))
        _, guard = self.fx.sleeper()
        _, model = self.fx.sleeper()
        self.assertEqual(self.run_a(guard, model, receipt=False), sc.EXIT_STOPPED)
        self.stopped("current_native_failure_recorded")

    def test_stale_complete_result_without_guard_receipt_is_not_completion(self):
        # Both births are gone and a complete-looking result exists, but the guard published nothing.
        self.assertEqual(self.run_a(self.fx.dead(), self.fx.dead(), receipt=False), sc.EXIT_STOPPED)
        self.stopped("current_process_lost_without_guard_receipt")

    def test_running_a_expires_honestly_and_is_never_signalled(self):
        fx = self.fx
        guard_proc, guard = fx.sleeper()
        model_proc, model = fx.sleeper()
        fx.write_a(guard, model, receipt=False)
        fx.configure(guard, model, wait_limit=0.5)
        self.assertEqual(fx.run(), sc.EXIT_EXPIRED)
        self.stopped("observer_expired_waiting_for_current", sc.EXIT_EXPIRED)
        self.assertIn("NOT a completion or failure finding", fx.messages()[-1])
        self.assertEqual((guard_proc.poll(), model_proc.poll()), (None, None))
        self.assertEqual(start_ticks(model["pid"]), model["start_ticks"])

    def test_accepted_receipt_with_births_still_present_launches_nothing(self):
        guard_proc, guard = self.fx.sleeper()
        model_proc, model = self.fx.sleeper()
        self.assertEqual(self.run_a(guard, model), sc.EXIT_STOPPED)
        self.stopped("current_births_still_present_after_accepted_receipt")
        self.assertEqual((guard_proc.poll(), model_proc.poll()), (None, None))  # foreign births preserved

    def test_cancellation_preserves_foreign_births(self):
        fx = self.fx
        guard_proc, guard = fx.sleeper()
        model_proc, model = fx.sleeper()
        fx.write_a(guard, model, receipt=False)
        fx.configure(guard, model)
        self.assertEqual(fx.run(prepare=lambda c: c.request_stop(signal.SIGTERM)), sc.EXIT_CANCELLED)
        self.stopped("controller_cancelled", sc.EXIT_CANCELLED)
        self.assertEqual((guard_proc.poll(), model_proc.poll()), (None, None))

    def test_busy_gpu_launches_nothing_and_uses_no_other_device(self):
        self.fx.gpu("9000, 97")
        self.assertEqual(self.fx.ready(), sc.EXIT_STOPPED)
        self.stopped("gpu_not_idle_within_bound")
        with open(self.fx.path("gpu_calls.log")) as stream:
            self.assertEqual(set(stream.read().split()), {GPU})

    def test_unreadable_gpu_is_not_idle(self):
        self.fx.gpu("not a reading")
        self.assertEqual(self.fx.ready(), sc.EXIT_STOPPED)
        self.stopped("gpu_not_idle_within_bound")

    def test_preflight_failure_stops_before_validation_and_b(self):
        self.assertEqual(self.fx.ready(preflight="fail"), sc.EXIT_STOPPED)
        self.stopped("preflight_exited_nonzero", dispatches=["preflight"])

    def test_preflight_that_executed_an_event_is_refused(self):
        self.assertEqual(self.fx.ready(preflight="executed_event"), sc.EXIT_STOPPED)
        self.stopped("preflight_record_not_accepted", dispatches=["preflight"])

    def test_preflight_timeout_stops_only_the_owned_child(self):
        fx = self.fx
        guard, model = fx.dead(), fx.dead()
        _, foreign = fx.sleeper()
        fx.write_a(guard, model)
        fx.plan(preflight="hang")
        fx.configure(guard, model, preflight_timeout=0.5)
        self.assertEqual(fx.run(), sc.EXIT_STOPPED)
        self.stopped("preflight_timeout", dispatches=["preflight"])
        with open(os.path.join(fx.task, "child_preflight_LOCAL_ONLY.json")) as stream:
            child = json.load(stream)
        self.assertEqual((child["stop_reason"], child["reaped"]), ("timeout", True))
        self.assertTrue(sc.birth_present(foreign))

    def test_validator_refusal_launches_no_b(self):
        self.assertEqual(self.fx.ready(validation="refuse"), sc.EXIT_STOPPED)
        self.stopped("validation_exited_nonzero", dispatches=["preflight", "validation"])

    def test_validator_success_without_receipt_launches_no_b(self):
        self.assertEqual(self.fx.ready(validation="no_receipt"), sc.EXIT_STOPPED)
        self.stopped("validation_receipt_not_accepted", dispatches=["preflight", "validation"])

    def test_validator_receipt_with_unequal_holder_launches_no_b(self):
        self.assertEqual(self.fx.ready(validation="mismatch"), sc.EXIT_STOPPED)
        self.stopped("validation_receipt_not_accepted", dispatches=["preflight", "validation"])

    def test_source_changed_before_arming_is_refused_silently(self):
        fx = self.fx
        guard, model = fx.dead(), fx.dead()
        fx.write_a(guard, model)
        fx.configure(guard, model)
        with open(fx.path("guard.py"), "a") as stream:
            stream.write("# edited\n")
        self.assertEqual(fx.run(), sc.EXIT_REFUSED)
        self.assertEqual((fx.dispatches(), fx.messages()), ([], []))

    def test_source_changed_between_dispatches_stops_the_next_dispatch(self):
        self.assertEqual(self.fx.ready(preflight="tamper"), sc.EXIT_STOPPED)
        self.stopped("source_or_control_hash_changed", dispatches=["preflight"])

    def test_existing_successor_output_refuses_arming(self):
        fx = self.fx
        guard, model = fx.dead(), fx.dead()
        fx.write_a(guard, model)
        fx.configure(guard, model)
        os.mkdir(fx.b_run)
        self.assertEqual(fx.run(), sc.EXIT_REFUSED)
        self.assertEqual(fx.dispatches(), [])

    def test_b_failure_is_reported_and_never_called_complete(self):
        self.assertEqual(self.fx.ready(guard="fail"), sc.EXIT_STOPPED)
        terminal = self.stopped("successor_failed_or_incomplete", dispatches=["preflight", "validation", "guard"])
        self.assertIs(terminal["successor_guard_dispatched"], True)
        self.assertIn("do not delete it", self.fx.messages()[-1])
        self.assertFalse(self.fx.told("successor_complete_verified"))

    def test_b_launcher_refusal_is_reported_as_no_launch(self):
        self.assertEqual(self.fx.ready(guard="refuse"), sc.EXIT_STOPPED)
        self.stopped("successor_launch_refused_or_failed", dispatches=["preflight", "validation", "guard"])
        self.assertFalse(os.path.exists(self.fx.b_run))

    def test_notification_failure_does_not_change_the_outcome(self):
        fx = self.fx
        os.unlink(fx.path("codex"))  # the queue helper cannot even be started
        self.assertEqual(fx.ready(), sc.EXIT_COMPLETE)
        self.assertTrue(os.path.exists(os.path.join(fx.task, "successor_complete_LOCAL_ONLY.json")))
        receipts = [n for n in os.listdir(fx.task) if n.endswith("_receipt_LOCAL_ONLY.json")]
        self.assertTrue(receipts)
        for name in receipts:
            with open(os.path.join(fx.task, name)) as stream:
                receipt = json.load(stream)
            self.assertEqual((receipt["status"], receipt["delivery_verified"]), ("notification_failed", False))


if __name__ == "__main__":
    unittest.main()
