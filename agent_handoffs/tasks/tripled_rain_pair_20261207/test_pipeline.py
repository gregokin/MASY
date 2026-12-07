"""Tests for pipeline.py and case_io.py. Standard library only; no GPU, model, array or physics.

    python -B -m unittest -v test_pipeline        (run from this directory)

Everything here is SYNTHETIC METADATA in a private temporary directory, driven through
harmless stand-in scripts (a fake helper, a fake guard, a fake nvidia-smi and a fake codex
that only write small JSON files). Documents carry ``synthetic_test_metadata`` and exist only
to exercise gates, classification, accounting arithmetic and dispatch ordering. They are not,
and must never be read as, evidence that any native model initialized, ran or completed, and
the export numbers are arbitrary rationals with no physical meaning. Foreign births are plain
sleeping interpreters owned by this test process; the pipeline must leave them untouched.
The native-backed case_io steps (bootstrap, parse_sequence, read_restart, ...) are NOT run here.
"""
import contextlib
import fcntl
import hashlib
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import case_io  # noqa: E402
import pipeline  # noqa: E402

VENDOR_PATH = os.path.join(HERE, "reference", "serial_controller.py")
GPU = "GPU-00000000-1111-2222-3333-444444444444"
THREAD = "01234567-89ab-cdef-0123-456789abcdef"
HOLDER, BASE_LOCK, CUR_GCFG, BASE_GCFG = "d0" * 32, "b1" * 32, "c0" * 32, "c1" * 32
PROFILE = case_io.PROFILE
EVENTS = list(case_io.EVENT_IDS)
BINDING = dict(occurrences_path=["water_occurrences"], occurrence_id_key="event_id",
               export_by_class_path=["exported_by_class_kg_exact"],
               required_true_paths=[["acceptance", "quiet"], ["acceptance", "rain_off"]],
               cumulative_path=["sediment_budget", "exported_by_class_kg_exact"], class_count=2, unit="kg")
# Arbitrary labelled rationals: [class 0, class 1] per water occurrence. No physical meaning.
EXPORTS = dict(current=dict(water_1=["3/2", "1/2"], water_2=["5/2", "1/4"]),
               baseline=dict(water_1=["1/2", "1/4"], water_2=["1", "0"]),
               wind=dict(water_1=["9/2", "3/2"], water_2=["15/2", "3/4"]),
               null=dict(water_1=["3/2", "3/4"], water_2=["3", "1/7"]))


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


VENDOR = pipeline.load_vendor(VENDOR_PATH, sha(VENDOR_PATH))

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
import json, os, sys, time
root = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(root, "codex_calls.jsonl"), "a") as log:
    log.write(json.dumps(sys.argv[1:]) + "\\n")
with open(os.path.join(root, "codex_mode.txt")) as stream:
    mode = stream.read().strip()
if mode == "hang":
    time.sleep(120)
sys.exit(1 if mode == "fail" else 0)
"""

COMMON = r'''
import hashlib, json, os, subprocess, sys, time
ROOT = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(ROOT, "behaviour.json")) as stream:
    B = json.load(stream)
args = sys.argv[1:]
def arg(name):
    return args[args.index(name) + 1]
def log(role, cid):
    with open(os.path.join(ROOT, "dispatch.log"), "a") as stream:
        stream.write(role + "\t" + cid + "\t" + os.environ.get("CUDA_VISIBLE_DEVICES", "") + "\n")
def put(path, doc):
    with open(path + ".part", "w") as stream:
        json.dump(doc, stream)
    os.replace(path + ".part", path)
def ticks(pid):
    with open("/proc/%d/stat" % pid) as stream:
        return stream.read().rsplit(")", 1)[1].split()[19]
'''

# A stand-in for case_io.py: it takes exactly the pipeline-built helper command line.
HELPER = COMMON + r'''
mode = arg("--mode")
with open(arg("--spec"), "rb") as stream:
    raw = stream.read()
if hashlib.sha256(raw).hexdigest() != arg("--spec-sha256"):
    sys.exit(9)
spec = json.loads(raw)
cid = spec["case_id"]
if mode == "checkpoint":
    log("preflight", cid)
    how = B["preflight"].get(cid, "ok")
    if "--checkpoint-only" not in args or how == "fail":
        sys.exit(7)
    if how == "hang":
        time.sleep(120)
    if how == "tamper":
        with open(os.path.join(ROOT, "supervisor.py"), "a") as stream:
            stream.write("# changed after acceptance\n")
    model = os.path.join(spec["paths"]["preflight_run"], "model")
    os.makedirs(model)
    put(os.path.join(model, "checkpoint_only.json"), dict(
        synthetic_test_metadata=True, physical_event_executed=how == "executed_event", next_event_index=0,
        next_event="wind_1", time_s_hex=(0.0).hex(), source_lock_sha256=spec["lock"]["sha256"],
        epoch=dict(kind="original", prefix_accounting_complete=True)))
elif mode == "validate":
    log("validation", cid)
    how = B["validation"].get(cid, "ok")
    if how == "refuse":
        sys.exit(4)
    if how != "no_receipt":
        doc = dict(B["validation_receipts"][cid], checkpoint_only_sha256=arg("--checkpoint-only-sha256"))
        if how == "base_rain":
            doc["rain_intensity_mm_h"] = 360.0
        put(spec["paths"]["validation_receipt"], doc)
else:
    sys.exit(8)
'''

# A stand-in for supervisor.py spawn mode: it takes exactly ``--mode spawn --config <guard config>``.
GUARD = COMMON + r'''
if arg("--mode") != "spawn":
    sys.exit(8)
with open(arg("--config"), "rb") as stream:
    raw = stream.read()
cfg, cfg_sha = json.loads(raw), hashlib.sha256(raw).hexdigest()
run = cfg["run_dir"]
cid = os.path.basename(run)[len("prod_"):]
log("guard", cid)
how = B["guard"].get(cid, "complete")
if how == "refuse":
    sys.exit(3)
os.makedirs(os.path.join(run, "model"))
child = subprocess.Popen([sys.executable, "-c", "pass"])  # a harmless stand-in birth, not a model
model = dict(pid=child.pid, start_ticks=ticks(child.pid))
child.wait()
me = dict(pid=os.getpid(), start_ticks=ticks(os.getpid()))
put(os.path.join(run, "launch.json"), dict(model, config_sha256=cfg_sha, physical_uuid=cfg["gpu_uuid"]))
if how == "hold":
    put(cfg["state_path"], dict(phase="owner", supervisor=me, hold_error=False,
                                violations=[dict(reason="event_wall_limit")],
                                pause=dict(reason="event_wall_limit", auto_resume=False)))
if how == "native_failure_then_hang":
    put(os.path.join(run, "model", "failure.json"), dict(synthetic_test_metadata=True, reason="native_test_error"))
if how in ("hold", "hang", "native_failure_then_hang"):
    time.sleep(300)
result, receipt = dict(B["results"][cid]), dict(B["receipt"])
receipt.update(model=model, supervisor=dict(me, config_sha256=cfg_sha), run_dir=run)
if how == "fail":
    result.update(complete=False, physical_complete=False)
    receipt.update(success=False, complete=False, physical_completion_claimed=False, model_exit_code=1)
if how == "crash_unresolved":
    result.update(complete=False, physical_complete=False)
    receipt.update(success=False, complete=False, physical_completion_claimed=False, model_exit_code=1,
                   held_at_exit=False, violations=[dict(reason="final_event_clock_unresolved")])
if how == "rain_on":
    result["water_occurrences"][1]["acceptance"]["rain_off"] = False
put(os.path.join(run, "model", "result.json"), result)
put(cfg["exit_path"], receipt)
sys.exit(2 if how in ("fail", "crash_unresolved") else 0)
'''


def start_ticks(pid):
    with open("/proc/%d/stat" % pid) as stream:
        return stream.read().rsplit(")", 1)[1].split()[19]


def proc_state(identity):
    """The /proc state letter of exactly this birth, or None when it is gone."""
    try:
        with open("/proc/%d/stat" % identity["pid"]) as stream:
            fields = stream.read().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return None
    return fields[0] if fields[19] == identity["start_ticks"] else None


def guard_receipt(guard, model, initial_run_dir, config_sha256, **over):
    """Synthetic guard-exit metadata with the reviewed receipt keys (exercises the gates only)."""
    doc = dict(schema=VENDOR.SCHEMA_GUARD_EXIT, synthetic_test_metadata=True, success=True, complete=True,
               physical_completion_claimed=True, model_exit_code=0, reaping=dict(verified=True),
               sources_unchanged_at_exit=True, ownership_assumed=True, violations=[], hold_error=False,
               held_at_exit=False, pause=None,
               native_result=dict(present=True, complete=True, physical_complete=True, movie_history_complete=True),
               policy=dict(case_io.GUARD_POLICY, event_ids=EVENTS, fixture=False),
               supervisor=dict(guard, config_sha256=config_sha256), model=dict(model), run_dir=initial_run_dir, gpu_uuid=GPU,
               mode="spawn",
               event_clock=dict(accepted_prefix=EVENTS, accepted_prefix_known=True, resolved=True,
                                current_event_id="water_2", expired=False, paused=False, frozen_at_process_exit=True,
                                finalization_charged_to_last_event=True, event_wall_s=144000.0, elapsed_active_s=9.0,
                                completed=[dict(event_id=e, active_wall_s=5.0) for e in EVENTS[:3]]))
    doc.update(over)
    return doc


def native_result(lock, inputs, kind, exports, **over):
    """Synthetic native-result metadata (exercises the gates and the arithmetic; no physics represented)."""
    total = [str(Fraction(exports["water_1"][i]) + Fraction(exports["water_2"][i])) for i in range(2)]
    doc = dict(synthetic_test_metadata=True, complete=True, physical_complete=True, movie_history_complete=True,
               accepted_events=[dict(event_id=e, event_type=e.split("_")[0]) for e in EVENTS],
               input_manifest_sha256=inputs, source_lock=dict(lock_sha256=lock),
               sediment_budget=dict(closes_within_native_bounds=True, residual_by_class_kg=[0.0, 1e-9],
                                    summed_native_bound_kg=1e-6, covers_full_prefix=True,
                                    epoch_start_s_hex=(0.0).hex(), exported_by_class_kg_exact=total),
               prefix_accounting_complete=True, profile=PROFILE, scenario_kind=kind, plants=False,
               initial_full_holder_digest=dict(sha256=HOLDER),
               water_occurrences=[dict(event_id=e, kind="storm", cause="declared_storm", rain_m3=1.0,
                                       clocks=dict(start_s_hex=float(t).hex(), end_s_hex=float(t+600).hex()),
                                       rain_end_s_hex=float(t+600).hex(), exported_by_class_kg_exact=list(exports[e]),
                                       acceptance=dict(quiet=True, rain_off=True))
                                  for e,t in (("water_1",7200), ("water_2",15000))])
    doc.update(over)
    return doc


def validation_receipt(spec, spec_sha256, **over):
    doc = dict(schema=case_io.SCHEMA_VALIDATION, synthetic_test_metadata=True, accepted=True,
               physical_event_executed=False, next_event="wind_1", next_event_index=0, time_s_hex=(0.0).hex(),
               case_id=spec["case_id"], kind=spec["kind"], spec_sha256=spec_sha256, lock_sha256=spec["lock"]["sha256"],
               inputs_sha256=spec["inputs"]["sha256"], base_inputs_sha256=spec["base_inputs"]["sha256"],
               runner_profile=PROFILE, initial_full_holder_digest_sha256=HOLDER, epoch_kind="original",
               accepted_transport=False, rain_intensity_mm_h=1080.0, rain_duration_s=600.0,
               initial_full_holder_digest_bitwise_equal=True, soil_config_equal=True, domain_equal=True,
               genesis_equal=True, frozen_regional_plane_equal=True, declared_inputs_only=True, forcing_verified=True,
               hydraulic_identity_equal=True,
               checkpoint=dict(path=os.path.join(spec["paths"]["preflight_run"], "model", "checkpoint.json"),
                               sha256="ab" * 32),
               artifacts=[dict(path="/synthetic/artifact", sha256="ab" * 32)])
    doc.update(over)
    return doc


class Fixture:
    CASES = (("wind_1080", "wind"), ("null_1080", "null"))

    def __init__(self, test):
        self.test = test
        self.root = root = os.path.realpath(tempfile.mkdtemp(prefix="tripled_rain_test_"))
        test.addCleanup(shutil.rmtree, root, True)
        test.addCleanup(self.reap_stand_in_guard)
        self.task = self.path("task")
        os.mkdir(self.task, 0o700)
        for name in ("cur_run", "base_run"):
            os.makedirs(self.path(name, "model"))
        for name in ("in_cur", "in_base", "in_wind", "in_null"):
            os.mkdir(self.path(name))
            self.put(os.path.join(name, "input_manifest.json"), dict(synthetic_test_metadata=True, name=name))
        for name, body in (("nvidia-smi", NVIDIA_SMI), ("codex", CODEX)):
            self.put(name, body.replace("{python}", sys.executable))
            os.chmod(self.path(name), 0o700)
        for name, body in (("helper.py", HELPER), ("supervisor.py", GUARD), ("lock.json", "{}\n")):
            self.put(name, body)
        self.put("codex_mode.txt", "ok\n")
        self.gpu("12, 0")
        self.lock = sha(self.path("lock.json"))
        self.modes = dict(preflight={}, validation={}, guard={})
        self.inputs = {name: sha(self.path(name, "input_manifest.json")) for name in ("in_cur", "in_base", "in_wind", "in_null")}
        guard, model = self.dead(), self.dead()
        self.baseline = dict(guard=guard, model=model)
        self.put("base_exit.json", guard_receipt(guard, model, self.path("base_run"), BASE_GCFG))
        self.put(os.path.join("base_run", "launch.json"), dict(model, config_sha256=BASE_GCFG, physical_uuid=GPU))
        self.put(os.path.join("base_run", "model", "result.json"),
                 native_result(BASE_LOCK, self.inputs["in_base"], "null", EXPORTS["baseline"]))

    def path(self, *names):
        return os.path.join(self.root, *names)

    def put(self, name, text):
        with open(self.path(name), "w") as stream:
            stream.write(text if isinstance(text, str) else json.dumps(text))

    def get(self, *names):
        with open(self.path(*names)) as stream:
            return json.load(stream)

    def gpu(self, state):
        self.put("gpu_state.txt", state + "\n")

    def dead(self):
        """A birth that genuinely existed and is now reaped and gone."""
        child = subprocess.Popen([sys.executable, "-c", "pass"])
        identity = dict(pid=child.pid, start_ticks=start_ticks(child.pid))
        child.wait()
        return identity

    def sleeper(self):
        """A live FOREIGN birth owned by the test, standing in for the existing run's guard or model."""
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])

        def reap():
            child.kill()
            child.wait()
        self.test.addCleanup(reap)
        return child, dict(pid=child.pid, start_ticks=start_ticks(child.pid))

    def reap_stand_in_guard(self):
        """Test hygiene only: a stand-in guard the pipeline (correctly) left running is the test's to end."""
        try:
            guard = self.get("task", pipeline.TERMINAL_NAME).get("guard")
        except (OSError, ValueError):
            return
        if guard and proc_state(guard) is not None:
            os.kill(guard["pid"], signal.SIGKILL)

    def write_current(self, guard, model, *, receipt=True, receipt_over=None, result_over=None, result=True):
        self.put(os.path.join("cur_run", "launch.json"), dict(model, config_sha256=CUR_GCFG, physical_uuid=GPU))
        if result:
            self.put(os.path.join("cur_run", "model", "result.json"),
                     native_result(self.lock, self.inputs["in_cur"], "wind", EXPORTS["current"], **(result_over or {})))
        if receipt:
            self.put("cur_exit.json", guard_receipt(guard, model, self.path("cur_run"), CUR_GCFG, **(receipt_over or {})))

    def spec_doc(self, index, guard, model, previous=None):
        cid, kind = self.CASES[index]
        paths = dict(preflight_run=self.path("pre_" + cid), validation_receipt=self.path("val_" + cid + ".json"),
                     production_run=self.path("prod_" + cid), guard_config=self.path("gcfg_" + cid + ".json"),
                     guard_state=self.path("gstate_" + cid + ".json"), guard_exit=self.path("gexit_" + cid + ".json"))
        common = dict(guard_config_sha256=CUR_GCFG, lock_sha256=self.lock, profile=PROFILE,
                      initial_full_holder_digest_sha256=HOLDER)
        if index == 0:
            forcing = dict(case_io.WIND_V2)
            predecessor = dict(common, mode="fixed", run_dir=self.path("cur_run"), guard_exit_path=self.path("cur_exit.json"),
                               input_manifest_sha256=self.inputs["in_cur"], scenario_kind="wind", guard=guard, model=model)
            inputs, base = "in_wind", "in_cur"
        else:
            forcing = dict(case_io.NULL_V1, null_files=["wind.yaml"], null_sha256="e1" * 32,
                           default_case_wind=dict(name="case/wind.yaml", sha256="e2" * 32))
            predecessor = dict(common, mode="pipeline_proof", run_dir=previous["paths"]["production_run"],
                               guard_exit_path=previous["paths"]["guard_exit"], guard_config_sha256=previous["gcfg_sha"],
                               input_manifest_sha256=self.inputs["in_wind"], scenario_kind="wind",
                               proof_path=os.path.join(self.task, "predecessor_proof_wind_1080.json"))
            inputs, base = "in_null", "in_base"
        return dict(schema=case_io.SCHEMA_SPEC, case_id=cid, kind=kind, physical_uuid=GPU, profile=PROFILE,
                    entrypoint=case_io.ENTRYPOINT, event_ids=EVENTS, guard_policy=dict(case_io.GUARD_POLICY),
                    vendor=dict(path=VENDOR_PATH, sha256=sha(VENDOR_PATH)),
                    lock=dict(path=self.path("lock.json"), sha256=self.lock),
                    inputs=dict(path=self.path(inputs), sha256=self.inputs[inputs]),
                    base_inputs=dict(path=self.path(base), sha256=self.inputs[base]),
                    declared_input_changes={"scenario.csv": dict(base_sha256="f1" * 32, sha256="f2" * 32)},
                    expected_initial=dict(full_holder_digest_sha256=HOLDER, soil_config_sha256="f3" * 32,
                                          shape=[64, 64], n_active=4000, genesis_manifest_sha256="f4" * 32),
                    hydraulic_identity=dict(kind="local_inertial"), rain=dict(case_io.RAIN), forcing=forcing,
                    expected_setup_subset={}, setup_absent_keys=[], paths=paths, predecessor=predecessor)

    def guard_config(self, spec_doc, spec_sha256):
        paths, helper, supervisor = spec_doc["paths"], self.path("helper.py"), self.path("supervisor.py")
        spec_path = self.path("spec_" + spec_doc["case_id"] + ".json")
        return dict(schema=pipeline.SCHEMA_GUARD_CONFIG, mode="spawn", run_dir=paths["production_run"],
                    event_ids=EVENTS, gpu_uuid=GPU, state_path=paths["guard_state"], exit_path=paths["guard_exit"],
                    expected_model_entry="--mode", environment={},
                    expected_sha256={supervisor: sha(supervisor), helper: sha(helper), VENDOR_PATH: sha(VENDOR_PATH),
                                     spec_path: spec_sha256},
                    command=[sys.executable, "-B", helper, "--mode", "production", "--spec", spec_path,
                             "--spec-sha256", spec_sha256, "--run", "{run}"], **case_io.GUARD_POLICY)

    def configure(self, guard, model, *, wait_limit=5, preflight_timeout=30, mutate=None, plan_over=None):
        """Write specs, guard configs, behaviour and the plan. ``mutate(index, spec_doc)`` edits a spec."""
        cases, previous, receipts, results = [], None, {}, {}
        for index, (cid, kind) in enumerate(self.CASES):
            doc = self.spec_doc(index, guard, model, previous)
            if mutate is not None:
                mutate(index, doc)
            self.put("spec_" + cid + ".json", doc)
            spec_sha = sha(self.path("spec_" + cid + ".json"))
            self.put("gcfg_" + cid + ".json", self.guard_config(doc, spec_sha))
            gcfg_sha = sha(self.path("gcfg_" + cid + ".json"))
            previous = dict(paths=doc["paths"], gcfg_sha=gcfg_sha)
            receipts[cid] = validation_receipt(doc, spec_sha)
            results[cid] = native_result(self.lock, doc["inputs"]["sha256"], kind, EXPORTS[kind])
            cases.append(dict(case_id=cid, kind=kind, spec=dict(path=self.path("spec_" + cid + ".json"), sha256=spec_sha),
                              guard_config=dict(path=self.path("gcfg_" + cid + ".json"), sha256=gcfg_sha),
                              preflight_timeout_s=preflight_timeout, validation_timeout_s=30, overhead_s=60,
                              launch_confirm_s=30))
        self.put("behaviour.json", dict(self.modes, validation_receipts=receipts, results=results,
                                        receipt=guard_receipt(dict(pid=2, start_ticks="0"), dict(pid=2, start_ticks="0"),
                                                              "/unset", "0" * 64)))
        base = self.baseline
        plan = dict(
            schema=pipeline.SCHEMA_PLAN, task_dir=self.task, thread_id=THREAD, codex=self.path("codex"),
            nvidia_smi=self.path("nvidia-smi"), python=sys.executable, gpu_uuid=GPU, gpu_idle_max_mib=64,
            gpu_wait_limit_s=0.4, poll_s=0.05, event_ids=EVENTS,
            sources={name: dict(path=path, sha256=sha(path)) for name, path in (
                ("pipeline", pipeline.SELF_PATH), ("case_io", self.path("helper.py")), ("vendor", VENDOR_PATH),
                ("supervisor", self.path("supervisor.py")))},
            controls={}, export_binding=BINDING,
            current=dict(guard=guard, model=model, run_dir=self.path("cur_run"), guard_exit_path=self.path("cur_exit.json"),
                         guard_state_path=self.path("cur_state.json"), guard_config_sha256=CUR_GCFG,
                         lock=dict(path=self.path("lock.json"), sha256=self.lock),
                         inputs=dict(path=self.path("in_cur"), sha256=self.inputs["in_cur"]), profile=PROFILE,
                         scenario_kind="wind", initial_full_holder_digest_sha256=HOLDER, wait_limit_s=wait_limit,
                         settle_s=0.4),
            baseline=dict(guard=base["guard"], model=base["model"], run_dir=self.path("base_run"), gpu_uuid=GPU,
                          guard_exit=dict(path=self.path("base_exit.json"), sha256=sha(self.path("base_exit.json"))),
                          result=dict(path=self.path("base_run", "model", "result.json"),
                                      sha256=sha(self.path("base_run", "model", "result.json"))),
                          launch=dict(path=self.path("base_run", "launch.json"),
                                      sha256=sha(self.path("base_run", "launch.json"))),
                          guard_config_sha256=BASE_GCFG, lock_sha256=BASE_LOCK,
                          input_manifest_sha256=self.inputs["in_base"], profile=PROFILE, scenario_kind="null",
                          initial_full_holder_digest_sha256=HOLDER),
            cases=cases)
        plan.update(plan_over or {})
        self.put("plan.json", plan)
        return plan

    def load(self):
        path = self.path("plan.json")
        return pipeline.load(path, sha(path), require_own_helper=False)

    def run(self, prepare=None, patch=None):
        plan, specs, vendor = self.load()
        if patch is not None:
            patch(vendor)
        with contextlib.redirect_stdout(io.StringIO()):
            return pipeline.run_controller(plan, specs, vendor, prepare=prepare)

    def ready(self, **kwargs):
        """The existing run already genuinely complete and gone; one pipeline run's exit code."""
        guard, model = self.dead(), self.dead()
        self.write_current(guard, model)
        self.configure(guard, model, **kwargs)
        return self.run()

    def dispatches(self):
        try:
            with open(self.path("dispatch.log")) as stream:
                rows = [line.split("\t") for line in stream.read().splitlines()]
        except FileNotFoundError:
            return []
        self.test.assertEqual({row[2] for row in rows}, {GPU})  # every child was pinned to the selected GPU
        return [row[0] + ":" + row[1] for row in rows]

    def messages(self):
        try:
            with open(self.path("codex_calls.jsonl")) as stream:
                calls = [json.loads(line) for line in stream.read().splitlines()]
        except FileNotFoundError:
            return []
        for call in calls:  # the exact queue form: same thread, message, resume; nothing else
            self.test.assertEqual(call[:4] + call[5:], ["queue", "--thread", THREAD, "--message", "--resume"])
        return [call[4] for call in calls]

    def told(self, kind):
        return sum(f"pipeline: {kind}. " in message for message in self.messages())

    def terminal(self):
        return self.get("task", pipeline.TERMINAL_NAME)


FULL = ["preflight:wind_1080", "validation:wind_1080", "guard:wind_1080",
        "preflight:null_1080", "validation:null_1080", "guard:null_1080"]


class PureGates(unittest.TestCase):
    def completion(self, receipt_over=None, result_over=None, launch_over=None, failure=False):
        guard, model = dict(pid=4242, start_ticks="100"), dict(pid=4243, start_ticks="101")
        receipt = guard_receipt(guard, model, "/run", "c" * 64, **(receipt_over or {}))
        result = native_result("a1" * 32, "a2" * 32, "wind", EXPORTS["current"], **(result_over or {}))
        launch = dict(model, config_sha256="c" * 64, physical_uuid=GPU)
        launch.update(launch_over or {})
        expect = dict(guard=(4242, "100"), model=(4243, "101"), run_dir="/run", gpu_uuid=GPU,
                      guard_config_sha256="c" * 64, lock_sha256="a1" * 32, input_manifest_sha256="a2" * 32,
                      profile=PROFILE, scenario_kind="wind", holder_digest=HOLDER)
        return case_io.completion_problems(VENDOR, receipt=receipt, result=result, launch=launch,
                                           failure_present=failure, expect=expect)

    def test_physical_completion_gate(self):
        self.assertEqual(case_io.flatten(self.completion()), [])
        clock = guard_receipt({}, {}, "", "")["event_clock"]
        budget = native_result("", "", "wind", EXPORTS["current"])["sediment_budget"]
        refused = dict(
            guard=[dict(success=False), dict(model_exit_code=1), dict(reaping=dict(verified=False)),
                   dict(sources_unchanged_at_exit=False), dict(held_at_exit=True), dict(hold_error=True),
                   dict(violations=[dict(reason="event_wall_limit")]), dict(pause=dict(reason="log_limit")),
                   dict(gpu_uuid="GPU-other"), dict(mode="attach"), dict(run_dir="/other"),
                   dict(policy=dict(case_io.GUARD_POLICY, event_ids=EVENTS, fixture=False, event_wall_s=36000)),
                   dict(policy=dict(case_io.GUARD_POLICY, event_ids=EVENTS, fixture=True)),
                   dict(supervisor=dict(pid=4242, start_ticks="999", config_sha256="c" * 64)),  # PID reuse
                   dict(supervisor=dict(pid=4242, start_ticks="100", config_sha256="d" * 64)),
                   dict(native_result=dict(complete=True, physical_complete=True, movie_history_complete=False))],
            clock=[dict(event_clock=None), dict(event_clock=dict(clock, accepted_prefix=EVENTS[:3])),
                   dict(event_clock=dict(clock, resolved=False)), dict(event_clock=dict(clock, expired=True)),
                   dict(event_clock=dict(clock, paused=True)), dict(event_clock=dict(clock, frozen_at_process_exit=False)),
                   dict(event_clock=dict(clock, elapsed_active_s=144001.0)),
                   dict(event_clock=dict(clock, completed=clock["completed"][:2])),
                   dict(event_clock=dict(clock, completed=[dict(event_id=e, active_wall_s=150000.0) for e in EVENTS[:3]]))])
        for group, variants in refused.items():
            for over in variants:
                self.assertTrue(self.completion(receipt_over=over)[group], over)
        for over in (dict(complete=False), dict(physical_complete=False), dict(movie_history_complete=False),
                     dict(accepted_events=[dict(event_id="water_2", event_type="water")]),
                     dict(source_lock=dict(lock_sha256="b" * 64)), dict(input_manifest_sha256="b" * 64),
                     dict(prefix_accounting_complete=False),  # a recovery epoch is never a full-prefix completion
                     dict(sediment_budget=dict(budget, covers_full_prefix=False)),
                     dict(sediment_budget=dict(budget, epoch_start_s_hex=(7200.0).hex())),
                     dict(sediment_budget=dict(budget, closes_within_native_bounds=False)),
                     dict(sediment_budget=dict(budget, residual_by_class_kg=[1.0])), dict(plants=True),
                     dict(scenario_kind="null"), dict(profile="old"), dict(verification_failure="x"),
                     dict(initial_full_holder_digest=dict(sha256="e" * 64))):
            self.assertTrue(self.completion(result_over=over)["native"], over)
        self.assertTrue(self.completion(failure=True)["native"])
        for over in (dict(pid=9), dict(config_sha256="d" * 64), dict(physical_uuid="GPU-other")):
            self.assertTrue(self.completion(launch_over=over)["launch"], over)

    def test_current_classification(self):
        base = dict(readable=True, receipt_present=False, failure_present=False, hold=None, guard_present=True,
                    model_present=True, native_result_present=False, waited_s=10.0, wait_limit_s=100.0, settle_s=5.0,
                    error_for_s=0.0, lost_for_s=0.0)

        def kind(**over):
            verdict = pipeline.classify_current(dict(base, **over))
            return verdict if verdict in (None, "receipt") else verdict[0]
        self.assertIsNone(kind())
        # a complete-looking native result BEFORE the guard's exit receipt is not completion
        self.assertIsNone(kind(native_result_present=True))
        self.assertIsNone(kind(native_result_present=True, model_present=False, lost_for_s=60.0))  # guard finishing
        self.assertEqual(kind(receipt_present=True), "receipt")
        self.assertEqual(kind(failure_present=True), "current_native_failure_recorded")
        self.assertEqual(kind(hold="paused: event_wall_limit"), "current_held_by_guard")
        self.assertEqual(kind(guard_present=False, lost_for_s=6.0), "current_supervision_lost_model_still_present")
        self.assertEqual(kind(guard_present=False, model_present=False, lost_for_s=6.0, native_result_present=True),
                         "current_process_lost_without_guard_receipt")
        self.assertIsNone(kind(guard_present=False, lost_for_s=1.0))  # within the settle window
        self.assertEqual(kind(readable=False, error_for_s=6.0), "current_monitoring_error")
        self.assertIsNone(kind(readable=False, error_for_s=1.0))
        self.assertEqual(pipeline.classify_current(dict(base, waited_s=100.0)),
                         ("observer_expired_waiting_for_current", True))
        # every stop is distinguished from the others and none is "receipt"
        self.assertEqual(pipeline.classify_current(dict(base, hold="hold_error", waited_s=100.0))[1], False)

    def test_guard_hold_reasons(self):
        self.assertIsNone(case_io.guard_hold_reason(dict(violations=[], hold_error=False, pause=None)))
        self.assertIsNone(case_io.guard_hold_reason(dict(pause=dict(reason="cpu_admin_adjustment_pending", auto_resume=True))))
        for doc in (dict(violations=[dict(reason="driver_device_limit")]), dict(hold_error=True),
                    dict(held_at_exit=True), dict(pause=dict(reason="polled_rss_limit", auto_resume=False))):
            self.assertIsNotNone(case_io.guard_hold_reason(doc), doc)
        done = dict(phase="done", violations=[dict(reason="event_wall_limit")])
        self.assertIsNone(pipeline.live_hold(done))  # a finished guard is judged by its exit receipt

    def test_exact_export_accounting(self):
        result = native_result("", "", "wind", EXPORTS["current"])
        exports, problems = pipeline.extract_exports(result, BINDING)
        self.assertEqual(problems, [])
        self.assertEqual(exports["total"], [Fraction(4), Fraction(3, 4)])
        self.assertEqual(exports["per_event"]["water_2"], [Fraction(5, 2), Fraction(1, 4)])
        baseline, _ = pipeline.extract_exports(native_result("", "", "null", EXPORTS["baseline"]), BINDING)
        rows = {(r["scope"], r["sediment_class"]): r for r in pipeline.comparison_rows(exports, baseline)}
        self.assertEqual(len(rows), 9)
        total = rows[("total", "all")]
        self.assertEqual((total["subject"], total["baseline"]), (Fraction(19, 4), Fraction(7, 4)))
        self.assertEqual((total["absolute_difference"], total["percentage_difference"]), (Fraction(3), Fraction(1200, 7)))
        for key in ("subject", "baseline", "absolute_difference"):
            # exact per-class accounting: classes sum to the all-class value, events sum to the total
            self.assertEqual(rows[("total", 0)][key] + rows[("total", 1)][key], total[key])
            for cls in (0, 1, "all"):
                self.assertEqual(rows[("water_1", cls)][key] + rows[("water_2", cls)][key], rows[("total", cls)][key])
        self.assertIsNone(rows[("water_2", 1)]["percentage_difference"])  # zero baseline: undefined, not invented
        self.assertEqual(rows[("water_2", 1)]["absolute_difference"], Fraction(1, 4))

        def problems_of(**over):
            return pipeline.extract_exports(dict(result, **over), BINDING)
        rows_in = result["water_occurrences"]
        budget = result["sediment_budget"]
        refused = [dict(water_occurrences=rows_in[1:]),                       # a water2-only (partial) accounting
                   dict(water_occurrences=rows_in + rows_in[1:]),             # an occurrence counted twice
                   dict(water_occurrences=[rows_in[1], rows_in[0]]),
                   dict(water_occurrences=[rows_in[0], dict(rows_in[1], exported_by_class_kg_exact=[float("nan"), 0.25])]),
                   dict(water_occurrences=[rows_in[0], dict(rows_in[1], exported_by_class_kg_exact=["5/2"])]),
                   dict(water_occurrences=[rows_in[0], dict(rows_in[1], exported_by_class_kg_exact=["1/0", "1"])]),
                   dict(water_occurrences=[rows_in[0], dict(rows_in[1], acceptance=dict(quiet=True, rain_off=False))]),
                   dict(water_occurrences=[dict(rows_in[0], acceptance=dict(rain_off=True)), rows_in[1]]),
                   dict(sediment_budget=dict(budget, exported_by_class_kg_exact=["8", "3/2"])),  # doubled cumulative
                   dict(sediment_budget={})]
        for over in refused:
            exports, problems = problems_of(**over)
            self.assertIsNone(exports, over)
            self.assertTrue(problems, over)
        self.assertIsNone(pipeline.extract_exports(None, BINDING)[0])
        for value, expected in ((7, Fraction(7)), ("-3/4", Fraction(-3, 4)), ([1, 3], Fraction(1, 3)),
                                (dict(numerator=2, denominator=5), Fraction(2, 5)), ((0.5).hex(), Fraction(1, 2))):
            self.assertEqual(pipeline.exact_fraction(value), expected)
        for value in (0.5, True, "0.5", "1e3", [1, 0], [1.0, 2], None, "nan"):
            with self.assertRaises(ValueError):
                pipeline.exact_fraction(value)

    def test_comparison_keeps_source_version_qualification_and_claims_nothing(self):
        def facts(label, lock, kind, exports):
            values, _ = pipeline.extract_exports(native_result("", "", kind, exports), BINDING)
            return dict(label=label, run_dir="/r", guard_exit_path="/e", guard_exit_sha256="1" * 64, result_path="/r/m",
                        result_sha256="2" * 64, source_lock_sha256=lock, input_manifest_sha256=label,
                        initial_full_holder_digest_sha256=HOLDER, profile=PROFILE, scenario_kind=kind, exports=values)
        subject = facts("s", "a" * 64, "wind", EXPORTS["current"])
        doc = pipeline.comparison_document("x", subject, facts("b", "b" * 64, "null", EXPORTS["baseline"]))
        q = doc["qualification"]
        self.assertIs(q["source_lock_equal"], False)
        self.assertIn("DIFFERENT immutable source locks", q["source_version"])
        self.assertIn("no causal attribution and no scientific validation", q["claim"])
        self.assertIs(q["initial_full_holder_equal"], True)
        same = pipeline.comparison_document("x", subject, facts("b", "a" * 64, "null", EXPORTS["baseline"]))
        self.assertIs(same["qualification"]["source_lock_equal"], True)
        row = [r for r in doc["rows"] if (r["scope"], r["sediment_class"]) == ("total", "all")][0]
        self.assertEqual(row["percentage_difference"]["exact"], "1200/7")
        csv_text, markdown = pipeline.comparison_csv(doc), pipeline.comparison_markdown(doc)
        self.assertEqual(len(csv_text.splitlines()), 10)
        self.assertIn("total,all,19/4,7/4,3/1,1200/7,", csv_text)
        self.assertIn("DIFFERENT immutable source locks", markdown)
        json.dumps(doc, allow_nan=False)  # metadata only: plain JSON, no arrays or payloads

    def test_scenario_csv_may_only_triple_the_rate(self):
        native_header = b"# schema=masy.paired_bare_sequence.v2\n# water_duration_s=600\n# water_intensity_mm_h=360\nevent_id,event_type,event_file\n"
        self.assertEqual(case_io.csv_rate_change_problems(native_header,
                            native_header.replace(b"mm_h=360",b"mm_h=1080")), [])
        self.assertTrue(case_io.csv_rate_change_problems(native_header,
                            native_header.replace(b"duration_s=600",b"duration_s=1800")))
        base = b"event_id,event_type,duration_s,intensity_mm_h\nwind_1,wind,7200,\nwater_1,water,600,360\n" \
               b"wind_2,wind,7200,\nwater_2,water,600,360\n"
        good = base.replace(b",360", b",1080")
        self.assertEqual(case_io.csv_rate_change_problems(base, good), [])
        self.assertEqual(case_io.csv_rate_change_problems(base, base.replace(b",360", b",1080.0")), [])
        refused = [base,                                                   # no change at all
                   base.replace(b",360", b",720"),                        # wrong rate
                   good.replace(b"water,600", b"water,1800"),             # tripled duration instead of / as well as rate
                   good.replace(b"intensity_mm_h", b"intensity"),         # header changed
                   good + b"water_3,water,600,1080\n",                    # an extra event
                   good.replace(b"wind_2,wind,7200", b"wind_2,wind,3600"),
                   good.replace(b"water_1,water,600,1080", b"water_1,water,600,1080,1")]
        for changed in refused:
            self.assertTrue(case_io.csv_rate_change_problems(base, changed), changed)

    def test_manifest_and_sequence_admit_only_the_declared_change(self):
        declared = {"scenario.csv": dict(base_sha256="1" * 64, sha256="2" * 64)}
        base = dict(schema="s", scenario_kind="wind", controls=dict(hydraulics=dict(kind="local_inertial")),
                    genesis=dict(manifest_sha256="g"), files={"scenario.csv": "1" * 64, "soil.json": "3" * 64,
                                                              "wind_1.yaml": "4" * 64})
        good = dict(base, files=dict(base["files"], **{"scenario.csv": "2" * 64}))
        self.assertEqual(case_io.manifest_change_problems(base, good, declared, "wind"), [])
        self.assertEqual(case_io.manifest_change_problems(dict(base,provenance={"rate":360}),
                            dict(good,provenance={"rate":1080}),declared,"wind"), [])
        self.assertTrue(case_io.manifest_change_problems(dict(base,provenance={}),
                            dict(good,provenance="not an object"),declared,"wind"))
        refused = [dict(good, files=dict(good["files"], **{"soil.json": "9" * 64})),       # soil changed
                   dict(good, files=dict(good["files"], **{"extra.npz": "9" * 64})),       # undeclared addition
                   dict(good, files=dict(good["files"], **{"scenario.csv": "8" * 64})),    # wrong declared hash
                   dict(good, controls=dict(hydraulics=dict(kind="implicit_pressure"))),   # hydraulic control changed
                   dict(good, genesis=dict(manifest_sha256="other")), dict(good, schema="s2"),
                   dict(good, scenario_kind="null"), base]
        for new in refused:
            self.assertTrue(case_io.manifest_change_problems(base, new, declared, "wind"), new)
        events = [dict(event_id=e, event_type=e.split("_")[0]) for e in EVENTS]
        seq = dict(schema="v2", events=events, water_duration_s=600.0, water_intensity_mm_h=360.0, quiet_s=1800.0)
        self.assertEqual(case_io.sequence_change_problems(seq, dict(seq, water_intensity_mm_h=1080.0)), [])
        for new in (seq, dict(seq, water_intensity_mm_h=720.0),
                    dict(seq, water_intensity_mm_h=1080.0, water_duration_s=1800.0),
                    dict(seq, water_intensity_mm_h=1080.0, quiet_s=600.0),
                    dict(seq, water_intensity_mm_h=1080.0, schema="v3"),
                    dict(seq, water_intensity_mm_h=1080.0, events=events[:2]),
                    dict(seq, water_intensity_mm_h=1080.0, extra=1)):
            self.assertTrue(case_io.sequence_change_problems(seq, new), new)

    def test_wind_and_null_forcing_blocks(self):
        west = [(90.0, 0.8, 300.0)] * 24
        self.assertEqual(case_io.wind_blocks_problems(west, 7200.0, 90.0), [])
        self.assertTrue(case_io.wind_blocks_problems(west, 7200.0, 270.0))           # wrong direction for the slot
        self.assertTrue(case_io.wind_blocks_problems(west[:23], 7200.0, 90.0))
        self.assertTrue(case_io.wind_blocks_problems([(90.0, 0.4, 300.0)] * 24, 7200.0, 90.0))
        self.assertTrue(case_io.wind_blocks_problems([(90.0, 0.8, 600.0)] * 12, 7200.0, 90.0))
        null = [(0.0, 0.0, 600.0)] * 12
        self.assertEqual(case_io.null_blocks_problems(null, 7200.0), [])             # zero shear: accepted
        self.assertTrue(case_io.null_blocks_problems(null[:11] + [(0.0, 1e-9, 600.0)], 7200.0))  # non-zero: refused
        self.assertTrue(case_io.null_blocks_problems([(0.0, 0.0, 300.0)] * 24, 7200.0))
        self.assertTrue(case_io.null_blocks_problems(null, 3600.0))
        files = {"wind_1.yaml": "1" * 64, "wind_2.yaml": "2" * 64, "wind.yaml": "1" * 64, "case/wind.yaml": "1" * 64}
        self.assertEqual(case_io.wind_file_problems(files), [])
        self.assertTrue(case_io.wind_file_problems(dict(files, **{"case/wind.yaml": "2" * 64})))
        forcing = dict(null_files=["wind.yaml"], null_sha256="5" * 64,
                       default_case_wind=dict(name="case/wind.yaml", sha256="6" * 64))
        null_files = {"wind.yaml": "5" * 64, "case/wind.yaml": "6" * 64}
        self.assertEqual(case_io.null_file_problems(null_files, null_files, forcing), [])
        self.assertTrue(case_io.null_file_problems(dict(null_files, **{"wind.yaml": "7" * 64}), null_files, forcing))
        self.assertTrue(case_io.null_file_problems(null_files, dict(null_files, **{"case/wind.yaml": "7" * 64}), forcing))
        expected = [dict(occurrence_id="wind_1", event_file="wind_1.yaml", file_sha256="1" * 64, blocks=24)]
        self.assertEqual(case_io.wind_metadata_problems([dict(expected[0], extra=1)], expected), [])
        self.assertTrue(case_io.wind_metadata_problems([dict(expected[0], file_sha256="2" * 64)], expected))
        self.assertTrue(case_io.wind_metadata_problems(None, expected))

    def spec(self, index=0, mutate=None):
        fx = Fixture(self)
        doc = fx.spec_doc(index, dict(pid=4242, start_ticks="100"), dict(pid=4243, start_ticks="101"),
                          dict(paths=dict(production_run="/p/run", guard_exit="/p/exit.json"), gcfg_sha="c" * 64))
        if mutate is not None:
            mutate(doc)
        return case_io.build_spec(doc, spec_path="/synthetic/spec.json", spec_sha256="5" * 64)

    def test_case_spec_is_strict(self):
        self.assertEqual(self.spec(0)["forcing"]["directions_deg"], [90.0, 270.0])
        self.assertEqual(self.spec(1)["forcing"]["blocks"], 12)

        def wind(**over):
            return lambda d: d.update(over)

        def nested(key, **over):
            return lambda d: d[key].update(over)
        refused = [(0, wind(extra=1)), (0, wind(schema="other")), (0, wind(kind="plants")), (0, wind(profile="old")),
                   (0, wind(entrypoint="masy.other:main")), (0, wind(physical_uuid="0")),
                   (0, nested("rain", intensity_mm_h=360.0)),                 # base rate
                   (0, nested("rain", duration_s=1800.0)),                    # tripled duration
                   (0, nested("rain", intensity_mm_h=True)),
                   (0, nested("forcing", directions_deg=[270.0, 90.0])),      # east then west
                   (0, nested("forcing", shear_velocity_m_s=0.4)), (0, nested("forcing", blocks=12)),
                   (0, nested("guard_policy", event_wall_s=36000)),           # a whole-scenario style cap
                   (0, nested("guard_policy", event_wall_s=144000.0)),
                   (0, nested("declared_input_changes", **{"wind.yaml": dict(base_sha256="1" * 64, sha256="2" * 64)})),
                   (0, nested("paths", production_run="relative/run")),
                   (0, lambda d: d["paths"].update(validation_receipt=d["paths"]["preflight_run"] + "/v.json")),
                   (0, lambda d: d["paths"].update(production_run=d["predecessor"]["run_dir"] + "/again")),
                   (0, nested("predecessor", mode="none")), (0, nested("predecessor", proof_path="/x")),
                   (0, nested("expected_initial", n_active=0)),
                   (0, lambda d: d["base_inputs"].update(d["inputs"])),       # never its own base
                   (1, nested("forcing", shear_velocity_m_s=0.1)),            # a "null" with non-zero shear
                   (1, nested("forcing", blocks=24, block_duration_s=300.0)),
                   (1, nested("forcing", null_files=[])), (1, nested("forcing", kind="null_v2")),
                   (1, nested("predecessor", guard=dict(pid=5, start_ticks="1")))]  # births are never invented ahead
        for index, mutate in refused:
            with self.assertRaises(case_io.Refusal):
                self.spec(index, mutate)

    def test_validation_receipt_binds_checkpoint_spec_lock_and_inputs(self):
        spec = self.spec(0)
        doc = validation_receipt(spec, "5" * 64, checkpoint_only_sha256="7" * 64)
        self.assertEqual(case_io.validation_receipt_problems(doc, spec, checkpoint_only_sha256="7" * 64), [])
        refused = [dict(accepted=False), dict(spec_sha256="6" * 64), dict(lock_sha256="6" * 64),
                   dict(inputs_sha256="6" * 64), dict(base_inputs_sha256="6" * 64), dict(case_id="null_1080"),
                   dict(kind="null"), dict(physical_event_executed=True), dict(next_event_index=1),
                   dict(time_s_hex=(1.0).hex()), dict(epoch_kind="restored"), dict(accepted_transport=True),
                   dict(rain_intensity_mm_h=360.0), dict(rain_duration_s=1800.0),
                   dict(initial_full_holder_digest_sha256="e" * 64), dict(initial_full_holder_digest_bitwise_equal=False),
                   dict(soil_config_equal=False), dict(genesis_equal=False), dict(frozen_regional_plane_equal=False),
                   dict(declared_inputs_only=False), dict(forcing_verified=False), dict(hydraulic_identity_equal=False),
                   dict(checkpoint=dict(path="/elsewhere/checkpoint.json", sha256="ab" * 32)), dict(artifacts=[]),
                   dict(checkpoint_only_sha256="8" * 64), dict(runner_profile="old")]
        for over in refused:
            self.assertTrue(case_io.validation_receipt_problems(dict(doc, **over), spec,
                                                                checkpoint_only_sha256="7" * 64), over)
        self.assertTrue(case_io.validation_receipt_problems(None, spec))

    def test_initial_state_and_checkpoint_gates(self):
        spec = self.spec(0)
        initial = spec["expected_initial"]
        setup = dict(synthetic_test_metadata=True, scenario_kind="wind", soil_config_sha256=initial["soil_config_sha256"],
                     initial_full_holder_digest=dict(sha256=HOLDER, host_equals_device=True), shape=[64, 64],
                     n_active=4000, genesis=dict(manifest_sha256=initial["genesis_manifest_sha256"]),
                     frozen_regional_plane_all_fields_bitwise_equal=True)
        self.assertEqual(case_io.setup_problems(setup, spec), [])
        for over in (dict(initial_full_holder_digest=dict(sha256="e" * 64, host_equals_device=True)),  # a previous final bed
                     dict(initial_full_holder_digest=dict(sha256=HOLDER, host_equals_device=False)),
                     dict(soil_config_sha256="e" * 64), dict(shape=[32, 64]), dict(n_active=3999),
                     dict(genesis=dict(manifest_sha256="e" * 64)), dict(scenario_kind="null"),
                     dict(frozen_regional_plane_all_fields_bitwise_equal=False), dict(wind_file="wind.yaml")):
            self.assertTrue(case_io.setup_problems(dict(setup, **over), spec), over)
        info = dict(physical_event_executed=False, next_event_index=0, next_event="wind_1", time_s_hex=(0.0).hex(),
                    source_lock_sha256=spec["lock"]["sha256"])
        progress = dict(accepted_events=[], active_event=None, counters=dict(wind_blocks=0, accepted_water_steps=0))
        self.assertEqual(case_io.preflight_record_problems(info, progress, spec["lock"]["sha256"]), [])
        self.assertTrue(case_io.preflight_record_problems(dict(info, time_s_hex=(7200.0).hex()), progress, spec["lock"]["sha256"]))
        self.assertTrue(case_io.preflight_record_problems(info, dict(progress, counters=dict(wind_blocks=1, accepted_water_steps=0)),
                                                          spec["lock"]["sha256"]))
        self.assertTrue(case_io.preflight_record_problems(info, dict(progress, accepted_events=[dict(event_id="wind_1")]),
                                                          spec["lock"]["sha256"]))
        envelope = dict(next_event_index=0, state=dict(accepted=[]), head=dict(role="boundary", time_s_hex=(0.0).hex()),
                        identity=dict(source_lock_sha256=spec["lock"]["sha256"], input_manifest_sha256=spec["inputs"]["sha256"],
                                      hydraulics=dict(kind="local_inertial")), epoch=dict(kind="original"))
        clean = dict(winds=[], occurrences=[])
        self.assertEqual(case_io.restart_problems(envelope, clean, spec), [])
        for over in (dict(next_event_index=1), dict(state=dict(accepted=["wind_1"])), dict(epoch=dict(kind="restored")),
                     dict(head=dict(role="boundary", time_s_hex=(7200.0).hex())),
                     dict(identity=dict(envelope["identity"], hydraulics=dict(kind="implicit_pressure"))),
                     dict(identity=dict(envelope["identity"], input_manifest_sha256="e" * 64)),
                     dict(identity=dict(envelope["identity"], source_lock_sha256="e" * 64))):
            self.assertTrue(case_io.restart_problems(dict(envelope, **over), clean, spec), over)
        self.assertTrue(case_io.restart_problems(envelope, dict(winds=[1], occurrences=[]), spec))
        self.assertTrue(case_io.restart_problems({}, clean, spec))
        run = "/run/dir"
        env = dict(CUDA_VISIBLE_DEVICES=GPU, CUPY_CACHE_DIR=run + "/cache/cupy", TMPDIR=run + "/tmp")
        self.assertEqual(case_io.environment_problems(env, run, GPU), [])
        self.assertTrue(case_io.environment_problems(dict(env, CUPY_CACHE_DIR="/home/shared/.cupy"), run, GPU))
        self.assertTrue(case_io.environment_problems(dict(env, CUDA_VISIBLE_DEVICES="GPU-other"), run, GPU))

    def test_predecessor_proof_binds_the_declared_run(self):
        pred = self.spec(1)["predecessor"]
        proof = dict({k: pred[k] for k in case_io.PREDECESSOR_BOUND}, schema=case_io.SCHEMA_PROOF,
                     completion_verified=True, case_id="wind_1080", gpu_uuid=GPU, guard_policy=dict(case_io.GUARD_POLICY),
                     guard=dict(pid=10, start_ticks="1"), model=dict(pid=11, start_ticks="2"), guard_exit_sha256="1" * 64,
                     result_path=pred["run_dir"] + "/model/result.json", result_sha256="2" * 64,
                     launch_path=pred["run_dir"] + "/launch.json", launch_sha256="3" * 64, dispatch_receipt_path="/d",
                     dispatch_receipt_sha256="4" * 64, plan_sha256="5" * 64, utc="t", note="n")
        self.assertEqual(case_io.proof_problems(proof, pred, GPU), [])
        for over in (dict(run_dir="/other"), dict(lock_sha256="e" * 64), dict(input_manifest_sha256="e" * 64),
                     dict(guard_config_sha256="e" * 64), dict(completion_verified=False), dict(gpu_uuid="GPU-other"),
                     dict(guard_policy=dict(case_io.GUARD_POLICY, event_wall_s=36000)), dict(model=None),
                     dict(result_path="/other/result.json"), dict(guard_exit_sha256="x")):
            self.assertTrue(case_io.proof_problems(dict(proof, **over), pred, GPU), over)
        self.assertTrue(case_io.proof_problems(dict(proof, extra=1), pred, GPU))
        self.assertTrue(case_io.proof_problems(None, pred, GPU))

    def test_sources_have_no_model_or_guard_signal_path(self):
        with open(pipeline.SELF_PATH) as stream:
            source = stream.read()
        for forbidden in ("SIGSTOP", "SIGCONT", "os.kill(", ".terminate(", ".kill(", "send_signal"):
            self.assertNotIn(forbidden, source)
        start = source.index("        def stop_owned_child(")
        body = source[start:source.index("        # -- stage 1: observe the existing run")]
        self.assertEqual(source.count("os.killpg("), 1)
        self.assertEqual(body.count("os.killpg("), 1)
        self.assertIn("role_of(self.child_label) not in STOPPABLE_ROLES", body)
        self.assertEqual(pipeline.STOPPABLE_ROLES, ("preflight", "validation"))
        self.assertEqual(pipeline.role_of("wind_1080_guard"), "guard")
        with open(case_io.SELF_PATH) as stream:
            helper = stream.read()
        for forbidden in ("SIGSTOP", "SIGCONT", "SIGTERM", "SIGKILL", "os.kill", "killpg", "subprocess", "import signal"):
            self.assertNotIn(forbidden, helper)


class NativeAccountingRegression(unittest.TestCase):
    """Synthetic cases shaped like the actual owning native occurrence schema."""
    def test_binary_float_occurrences_match_exact_lifetime_ledger(self):
        result = native_result("", "", "wind", EXPORTS["current"])
        a, b = 0.1, 0.2
        result["water_occurrences"][0]["exported_by_class_kg_exact"] = [a, 0.0]
        result["water_occurrences"][1]["exported_by_class_kg_exact"] = [b, 0.0]
        result["sediment_budget"]["exported_by_class_kg_exact"] = [str(Fraction(a)+Fraction(b)), "0/1"]
        exports, problems = pipeline.extract_exports(result, BINDING)
        self.assertEqual(problems, [])
        self.assertEqual(exports["total"], [Fraction(a)+Fraction(b), Fraction(0)])
        result["sediment_budget"]["exported_by_class_kg_exact"][0] = "3/10"
        self.assertTrue(pipeline.extract_exports(result, BINDING)[1])

    def test_recession_and_wind_handoff_exports_are_included_once(self):
        result = native_result("", "", "wind", EXPORTS["current"])
        def recession(event, cause, start, end):
            return dict(event_id=event, kind="recession", cause=cause, rain_m3=0.0, rain_end_s_hex=None,
                        clocks=dict(start_s_hex=float(start).hex(), end_s_hex=float(end).hex()),
                        exported_by_class_kg_exact=[0.125, 0.0], acceptance=dict(quiet=True, rain_off=True))
        followup = recession("water_1", "post_storm_surface_return", 7800, 7900)
        handoff = recession("wind_2", "wind_handoff_surface_return", 14900, 15000)
        rows = result["water_occurrences"]
        rows[1:1] = [followup, handoff]
        result["sediment_budget"]["exported_by_class_kg_exact"][0] = "17/4"
        exports, problems = pipeline.extract_exports(result, BINDING)
        self.assertEqual(problems, [])
        self.assertEqual(exports["per_event"]["water_1"][0], Fraction(13,8))
        self.assertEqual(exports["per_event"]["wind_2"][0], Fraction(1,8))
        self.assertEqual(exports["total"][0], Fraction(17,4))
        baseline, _ = pipeline.extract_exports(native_result("", "", "null", EXPORTS["baseline"]), BINDING)
        comparison = pipeline.comparison_rows(exports, baseline)
        handoff_rows = [r for r in comparison if r["scope"] == "wind_2" and r["sediment_class"] == 0]
        self.assertEqual(handoff_rows[0]["baseline"], Fraction(0))
        self.assertEqual(handoff_rows[0]["subject"], Fraction(1,8))
        # A repeated receipt or rain integrated during recession is refused.
        rows.insert(2, followup)
        self.assertTrue(pipeline.extract_exports(result, BINDING)[1])
        rows.pop(2)
        followup["rain_m3"] = 1.0
        self.assertTrue(pipeline.extract_exports(result, BINDING)[1])

    def test_rain_must_end_and_unknown_or_negative_exports_are_refused(self):
        result = native_result("", "", "wind", EXPORTS["current"])
        row = result["water_occurrences"][0]
        row["clocks"]["end_s_hex"] = float(7700).hex()
        self.assertTrue(pipeline.extract_exports(result, BINDING)[1])
        row["clocks"]["end_s_hex"] = float(7800).hex()
        row["event_id"] = "unknown"
        self.assertTrue(pipeline.extract_exports(result, BINDING)[1])
        row["event_id"] = "water_1"
        row["exported_by_class_kg_exact"][0] = -1.0
        self.assertTrue(pipeline.extract_exports(result, BINDING)[1])


class PlanRefusals(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture(self)
        self.births = (self.fx.dead(), self.fx.dead())

    def load(self, **kwargs):
        self.fx.configure(*self.births, **kwargs)
        return self.fx.load()

    def test_plan_is_bound_by_its_external_hash(self):
        plan, specs, _ = self.load()
        self.assertEqual([c["monitor_limit_s"] for c in plan["cases"]], [4 * 144000 + 60] * 2)
        self.assertEqual([s["kind"] for s in specs], ["wind", "null"])
        with self.assertRaises(pipeline.Refusal):
            pipeline.load(self.fx.path("plan.json"), "0" * 64, require_own_helper=False)
        with self.assertRaises(pipeline.Refusal):  # the CLI path additionally requires the real helper to be pinned
            pipeline.load(self.fx.path("plan.json"), sha(self.fx.path("plan.json")))

    def test_strict_plan_schema_and_bounds(self):
        plan = self.fx.configure(*self.births)

        def changed(section, **over):
            doc = json.loads(json.dumps(plan))
            (doc if section is None else doc[section]).update(over)
            return doc
        swapped = changed(None, cases=plan["cases"][::-1])
        one = changed(None, cases=plan["cases"][:1])
        command = changed(None)
        command["cases"][0]["command"] = ["/bin/sh", "-c", "anything"]  # no arbitrary workflow command exists
        refused = [changed(None, extra=1), changed(None, schema="other"), changed(None, poll_s=31),
                   changed(None, gpu_uuid="0"), changed(None, thread_id="not-a-thread"),
                   changed(None, event_ids=["wind_1", "water_1"]), changed(None, gpu_wait_limit_s=4 * 3600 + 1),
                   changed("current", wait_limit_s=48 * 3600 + 1), changed("current", settle_s=601),
                   changed("current", guard=dict(pid=1, start_ticks="5")), changed("current", model=plan["current"]["guard"]),
                   changed("baseline", scenario_kind="wind"), changed("baseline", initial_full_holder_digest_sha256="e" * 64),
                   changed("baseline", result=dict(path="/elsewhere/result.json", sha256="1" * 64)),
                   changed("export_binding", unit="t"), changed("export_binding", required_true_paths=[]),
                   changed("sources", pipeline=dict(path="/other/pipeline.py", sha256="1" * 64)),
                   swapped, one, command]
        for doc in refused:
            with self.assertRaises(pipeline.Refusal):
                pipeline.build_plan(doc, plan_path=self.fx.path("plan.json"), plan_sha256="0" * 64)
        for index, over in ((0, dict(overhead_s=4 * 3600 + 1)), (0, dict(preflight_timeout_s=901)),
                            (1, dict(validation_timeout_s=301)), (1, dict(monitor_limit_s=10))):
            doc = changed(None)
            doc["cases"][index].update(over)
            with self.assertRaises(pipeline.Refusal):
                pipeline.build_plan(doc, plan_path=self.fx.path("plan.json"), plan_sha256="0" * 64)

    def test_wrong_spec_or_guard_config_hash_is_refused(self):
        self.fx.configure(*self.births)
        for name in ("spec_wind_1080.json", "gcfg_null_1080.json"):
            original = open(self.fx.path(name)).read()
            self.fx.put(name, original + " ")
            with self.assertRaises(pipeline.Refusal):
                self.fx.load()
            self.fx.put(name, original)
        self.fx.load()

    def test_plan_and_spec_cross_bindings(self):
        def first(doc_update):
            return lambda index, doc: doc_update(doc) if index == 0 else None

        def second(doc_update):
            return lambda index, doc: doc_update(doc) if index == 1 else None
        fx = self.fx
        refused = [first(lambda d: d["predecessor"].update(lock_sha256="e" * 64)),          # not the current run's lock
                   first(lambda d: d["predecessor"].update(input_manifest_sha256="e" * 64)),
                   first(lambda d: d["predecessor"].update(model=dict(pid=77, start_ticks="1"))),
                   first(lambda d: d["base_inputs"].update(sha256=fx.inputs["in_base"], path=fx.path("in_base"))),
                   first(lambda d: d["expected_initial"].update(full_holder_digest_sha256="e" * 64)),  # not the genesis
                   first(lambda d: d.update(physical_uuid="GPU-99999999-1111-2222-3333-444444444444")),
                   second(lambda d: d["predecessor"].update(run_dir=fx.path("cur_run"))),   # must follow the wind case
                   second(lambda d: d["predecessor"].update(guard_config_sha256="e" * 64)),
                   second(lambda d: d["predecessor"].update(proof_path="/tmp/proof.json")),
                   second(lambda d: d["base_inputs"].update(sha256=fx.inputs["in_cur"], path=fx.path("in_cur"))),
                   second(lambda d: d["paths"].update(production_run=fx.path("prod_wind_1080")))]  # overlap
        for mutate in refused:
            with self.assertRaises(pipeline.Refusal):
                self.load(mutate=mutate)

    def test_guard_config_must_be_the_original_per_event_spawn_of_the_helper(self):
        plan, specs, _ = self.load()
        good = self.fx.get("gcfg_wind_1080.json")
        self.assertEqual(pipeline.guard_config_problems(good, plan, specs[0]), [])
        other_gpu = dict(CUDA_VISIBLE_DEVICES="GPU-99999999-1111-2222-3333-444444444444")
        for over in (dict(event_wall_s=36000), dict(event_wall_s=576000), dict(mode="attach"),
                     dict(run_dir="/elsewhere"), dict(exit_path="/elsewhere.json"), dict(gpu_uuid="GPU-other"),
                     dict(command=good["command"] + ["--replay"]), dict(command=["/bin/sh", "-c", "anything"]),
                     dict(command=good["command"][:4] + ["checkpoint"] + good["command"][5:]),
                     dict(expected_sha256={}), dict(environment=other_gpu), dict(expected_model_entry="other"),
                     dict(event_ids=EVENTS[:2])):
            self.assertTrue(pipeline.guard_config_problems(dict(good, **over), plan, specs[0]), over)
        self.assertTrue(pipeline.guard_config_problems(dict(good, extra=1), plan, specs[0]))
        self.assertTrue(pipeline.guard_config_problems(good, plan, specs[1]))  # a config is bound to ONE case


class Dispatch(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture(self)

    def stopped(self, kind, code=VENDOR.EXIT_STOPPED, dispatches=()):
        self.assertEqual(self.fx.dispatches(), list(dispatches))
        self.assertEqual(self.fx.told(kind), 1, self.fx.messages())
        terminal = self.fx.terminal()
        self.assertEqual((terminal["kind"], terminal["exit_code"], terminal["completion_claimed"]), (kind, code, False))
        self.assertEqual((terminal["signals_sent_to_any_model_or_guard"], terminal["automatic_recovery"]), (0, False))
        self.assertFalse(self.fx.told("pipeline_complete"))
        return terminal

    def run_current(self, guard, model, wait_limit=5, **write):
        self.fx.write_current(guard, model, **write)
        self.fx.configure(guard, model, wait_limit=wait_limit)
        return self.fx.run()

    def test_full_serial_order_comparisons_and_single_dispatch(self):
        fx = self.fx
        self.assertEqual(fx.ready(), VENDOR.EXIT_COMPLETE)
        self.assertEqual(fx.dispatches(), FULL)
        with open(fx.path("gpu_calls.log")) as stream:
            self.assertEqual(set(stream.read().split()), {GPU})  # only the selected UUID was ever queried
        names = set(os.listdir(fx.task))
        for name in [pipeline.ARMED_NAME, pipeline.CURRENT_ACCEPTED_NAME, pipeline.STATE_NAME, pipeline.TERMINAL_NAME,
                     VENDOR.JOURNAL_NAME, "predecessor_proof_wind_1080.json"] + [
                f"{stem}_{cid}_{role}_LOCAL_ONLY.json" for stem in ("dispatch", "child") for cid, _ in fx.CASES
                for role in ("preflight", "validation", "guard")] + [
                f"{cid}_{role}.{out}_LOCAL_ONLY.log" for cid, _ in fx.CASES for role in ("preflight", "guard")
                for out in ("stdout", "stderr")] + [f"complete_{cid}_LOCAL_ONLY.json" for cid, _ in fx.CASES] + [
                f"comparison_{name}_LOCAL_ONLY.{ext}" for name in (pipeline.COMPARISON_CURRENT, pipeline.COMPARISON_HIGHER)
                for ext in ("json", "csv", "md")]:
            self.assertIn(name, names)
        first = fx.get("task", f"comparison_{pipeline.COMPARISON_CURRENT}_LOCAL_ONLY.json")
        self.assertIs(first["qualification"]["source_lock_equal"], False)  # baseline ran under another lock
        rows = {(r["scope"], r["sediment_class"]): r for r in first["rows"]}
        self.assertEqual(rows[("total", "all")]["absolute_difference"]["exact"], "3/1")
        self.assertEqual(rows[("total", "all")]["percentage_difference"]["exact"], "1200/7")
        higher = fx.get("task", f"comparison_{pipeline.COMPARISON_HIGHER}_LOCAL_ONLY.json")
        self.assertIs(higher["qualification"]["source_lock_equal"], True)
        self.assertEqual((higher["subject"]["scenario_kind"], higher["baseline"]["scenario_kind"]), ("wind", "null"))
        # the second case's predecessor births were LEARNED from the first guard's receipts, never declared
        proof, guard_child = fx.get("task", "predecessor_proof_wind_1080.json"), fx.get("task", "child_wind_1080_guard_LOCAL_ONLY.json")
        self.assertEqual((guard_child["exit_code"], guard_child["reaped"]), (0, True))
        self.assertEqual(proof["guard"]["pid"], guard_child["pid"])
        self.assertEqual(proof["model"], fx.get("prod_wind_1080", "launch.json") and
                         {k: fx.get("prod_wind_1080", "launch.json")[k] for k in ("pid", "start_ticks")})
        dispatch = fx.get("task", "dispatch_null_1080_guard_LOCAL_ONLY.json")
        self.assertEqual(dispatch["command"], [sys.executable, "-B", fx.path("supervisor.py"), "--mode", "spawn",
                                               "--config", fx.path("gcfg_null_1080.json")])
        self.assertEqual([fx.told(k) for k in ("current_complete_comparison_recorded", "wind_1080_complete_verified",
                                               "pipeline_complete")], [1, 1, 1])
        for message in fx.messages():  # paths only: no export values, no arrays
            self.assertNotIn("1200/7", message)
            self.assertNotIn("19/4", message)
        self.assertIn("Independently verify", fx.messages()[0])
        self.assertIn("no approval is awaited and no delivery is assumed", fx.messages()[0])
        state = fx.get("task", pipeline.STATE_NAME)
        self.assertEqual((state["stage"], state["completed_cases"], state["completion_claimed"]),
                         ("pipeline_complete", ["wind_1080", "null_1080"], True))
        self.assertTrue(all(n["delivery_verified"] is False for n in state["notifications"]))
        self.assertIs(fx.terminal()["completion_claimed"], True)
        # relaunch: nothing is repeated or restarted, nothing new is queued
        self.assertEqual(fx.run(), VENDOR.EXIT_REFUSED)
        self.assertEqual(fx.dispatches(), FULL)
        self.assertEqual(len(fx.messages()), 3)

    def test_check_only_and_once_write_dispatch_signal_and_notify_nothing(self):
        fx = self.fx
        guard_proc, guard = fx.sleeper()
        model_proc, model = fx.sleeper()
        fx.write_current(guard, model, receipt=False)  # a complete-looking native result, no guard receipt
        fx.configure(guard, model)
        plan, specs, vendor = fx.load()
        before = sorted(os.listdir(fx.root))
        for observe in (False, True):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(pipeline.inspect(plan, specs, vendor, observe=observe), 0)
            report = json.loads(out.getvalue())
            self.assertEqual((report["armed"], report["dispatched"], report["notified"]), (False, False, False))
            self.assertEqual(report["baseline_exports_exact"]["total"], ["3/2", "1/4"])
        self.assertEqual(report["current_classification"], "waiting")  # native result before guard exit: not complete
        self.assertIs(report["current_observation"]["native_result_present"], True)
        self.assertEqual((os.listdir(fx.task), sorted(os.listdir(fx.root))), ([], before))
        self.assertEqual((fx.dispatches(), fx.messages()), ([], []))
        self.assertEqual((guard_proc.poll(), model_proc.poll()), (None, None))

    def test_duplicate_lease_is_refused(self):
        fx = self.fx
        guard, model = fx.dead(), fx.dead()
        fx.write_current(guard, model)
        fx.configure(guard, model)
        with open(os.path.join(fx.task, pipeline.LOCK_NAME), "a") as held:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertEqual(fx.run(), VENDOR.EXIT_REFUSED)
        self.assertEqual((fx.dispatches(), fx.messages()), ([], []))
        self.assertFalse(os.path.exists(os.path.join(fx.task, pipeline.ARMED_NAME)))

    def test_failed_current_launches_nothing(self):
        code = self.run_current(self.fx.dead(), self.fx.dead(), receipt_over=dict(
            success=False, complete=False, physical_completion_claimed=False, model_exit_code=1))
        self.assertEqual(code, VENDOR.EXIT_STOPPED)
        self.stopped("current_guard_receipt_not_accepted")

    def test_terminal_guard_hold_flags_do_not_claim_a_live_held_model(self):
        code = self.run_current(self.fx.dead(), self.fx.dead(), receipt_over=dict(
            success=False, complete=False, physical_completion_claimed=False, held_at_exit=True,
            violations=[dict(reason="event_wall_limit")]))
        self.assertEqual(code, VENDOR.EXIT_STOPPED)
        self.stopped("current_guard_receipt_not_accepted")
        self.assertNotIn("its memory is preserved by its guard", self.fx.messages()[-1])

    def test_current_crash_with_final_clock_violation_is_not_a_live_hold(self):
        code = self.run_current(self.fx.dead(), self.fx.dead(), receipt_over=dict(
            success=False, complete=False, physical_completion_claimed=False, model_exit_code=1,
            held_at_exit=False, violations=[dict(reason="final_event_clock_unresolved")]))
        self.assertEqual(code, VENDOR.EXIT_STOPPED)
        terminal = self.stopped("current_guard_receipt_not_accepted")
        self.assertIn("final_event_clock_unresolved",terminal["detail"])
        self.assertNotIn("its memory is preserved by its guard", self.fx.messages()[-1])

    def test_new_case_crash_with_final_clock_violation_is_not_a_live_hold(self):
        self.fx.modes["guard"]["wind_1080"] = "crash_unresolved"
        self.assertEqual(self.fx.ready(), VENDOR.EXIT_STOPPED)
        terminal = self.stopped("wind_1080_guard_receipt_not_accepted",dispatches=FULL[:3])
        self.assertIn("final_event_clock_unresolved",terminal["detail"])
        self.assertNotIn("its memory is preserved by its guard", self.fx.messages()[-1])

    def test_current_native_mismatch_or_partial_prefix_launches_nothing(self):
        for over in (dict(source_lock=dict(lock_sha256="e" * 64)), dict(input_manifest_sha256="e" * 64),
                     dict(prefix_accounting_complete=False)):
            self.fx = Fixture(self)
            self.assertEqual(self.run_current(self.fx.dead(), self.fx.dead(), result_over=over), VENDOR.EXIT_STOPPED)
            self.stopped("current_native_result_not_accepted")

    def test_current_rain_off_not_accepted_launches_nothing(self):
        rows = native_result("", "", "wind", EXPORTS["current"])["water_occurrences"]
        rows[1]["acceptance"]["rain_off"] = False
        code = self.run_current(self.fx.dead(), self.fx.dead(), result_over=dict(water_occurrences=rows))
        self.assertEqual(code, VENDOR.EXIT_STOPPED)
        self.stopped("current_water_export_accounting_not_accepted")
        self.assertFalse(os.path.exists(os.path.join(self.fx.task, pipeline.CURRENT_ACCEPTED_NAME)))

    def test_current_native_failure_before_guard_exit(self):
        self.fx.put(os.path.join("cur_run", "model", "failure.json"), dict(synthetic_test_metadata=True))
        guard_proc, guard = self.fx.sleeper()
        model_proc, model = self.fx.sleeper()
        self.assertEqual(self.run_current(guard, model, receipt=False), VENDOR.EXIT_STOPPED)
        self.stopped("current_native_failure_recorded")
        self.assertEqual((guard_proc.poll(), model_proc.poll()), (None, None))

    def test_current_held_by_its_guard_is_not_completion_and_is_never_signalled(self):
        fx = self.fx
        guard_proc, guard = fx.sleeper()
        model_proc, model = fx.sleeper()
        fx.put("cur_state.json", dict(phase="owner", supervisor=guard, hold_error=False,
                                      violations=[dict(reason="driver_device_limit")],
                                      pause=dict(reason="driver_device_limit", auto_resume=False)))
        self.assertEqual(self.run_current(guard, model, receipt=False), VENDOR.EXIT_STOPPED)
        self.stopped("current_held_by_guard")
        self.assertIn("A held model is incomplete", fx.messages()[-1])
        self.assertEqual((guard_proc.poll(), model_proc.poll()), (None, None))
        self.assertEqual((proc_state(guard), proc_state(model)), ("S", "S"))

    def test_missing_guard_without_receipt_is_not_completion(self):
        # Both births are gone and a complete-looking native result exists, but the guard published nothing.
        self.assertEqual(self.run_current(self.fx.dead(), self.fx.dead(), receipt=False), VENDOR.EXIT_STOPPED)
        self.stopped("current_process_lost_without_guard_receipt")

    def test_missing_guard_with_live_model_is_supervision_lost(self):
        model_proc, model = self.fx.sleeper()
        self.assertEqual(self.run_current(self.fx.dead(), model, receipt=False), VENDOR.EXIT_STOPPED)
        self.stopped("current_supervision_lost_model_still_present")
        self.assertIsNone(model_proc.poll())

    def test_native_result_before_guard_exit_expires_honestly(self):
        fx = self.fx
        guard_proc, guard = fx.sleeper()
        model_proc, model = fx.sleeper()
        self.assertEqual(self.run_current(guard, model, wait_limit=0.5, receipt=False), VENDOR.EXIT_EXPIRED)
        self.stopped("observer_expired_waiting_for_current", VENDOR.EXIT_EXPIRED)
        self.assertIn("NOT a completion or failure finding", fx.messages()[-1])
        self.assertEqual((guard_proc.poll(), model_proc.poll()), (None, None))
        self.assertEqual(start_ticks(model["pid"]), model["start_ticks"])

    def test_accepted_receipt_with_births_still_present_launches_nothing(self):
        guard_proc, guard = self.fx.sleeper()
        model_proc, model = self.fx.sleeper()
        self.assertEqual(self.run_current(guard, model), VENDOR.EXIT_STOPPED)
        self.stopped("current_births_still_present_after_accepted_receipt")
        self.assertEqual((guard_proc.poll(), model_proc.poll()), (None, None))  # foreign births preserved

    def test_cancellation_preserves_foreign_births(self):
        fx = self.fx
        guard_proc, guard = fx.sleeper()
        model_proc, model = fx.sleeper()
        fx.write_current(guard, model, receipt=False)
        fx.configure(guard, model)
        self.assertEqual(fx.run(prepare=lambda c: c.request_stop(signal.SIGTERM)), VENDOR.EXIT_CANCELLED)
        self.stopped("pipeline_cancelled", VENDOR.EXIT_CANCELLED)
        self.assertEqual((guard_proc.poll(), model_proc.poll()), (None, None))

    def test_tampered_baseline_or_changed_source_refuses_arming_silently(self):
        for target in ("base_run/model/result.json", "supervisor.py"):
            fx = self.fx = Fixture(self)
            guard, model = fx.dead(), fx.dead()
            fx.write_current(guard, model)
            fx.configure(guard, model)
            plan, specs, vendor = fx.load()
            with open(fx.path(target), "a") as stream:
                stream.write(" ")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(pipeline.run_controller(plan, specs, vendor), VENDOR.EXIT_REFUSED)
            self.assertEqual((fx.dispatches(), fx.messages()), ([], []))
            self.assertFalse(os.path.exists(os.path.join(fx.task, pipeline.ARMED_NAME)))

    def test_busy_or_unreadable_gpu_launches_nothing_and_uses_no_other_device(self):
        for reading in ("9000, 97", "not a reading"):
            self.fx = Fixture(self)
            self.fx.gpu(reading)
            self.assertEqual(self.fx.ready(), VENDOR.EXIT_STOPPED)
            self.stopped("gpu_not_idle_within_bound")
            with open(self.fx.path("gpu_calls.log")) as stream:
                self.assertEqual(set(stream.read().split()), {GPU})
            # the comparison of the completed existing run was still recorded and announced first
            self.assertEqual(self.fx.told("current_complete_comparison_recorded"), 1)

    def test_preflight_failure_or_executed_event_stops_before_validation(self):
        for how, kind in (("fail", "wind_1080_preflight_exited_nonzero"),
                          ("executed_event", "wind_1080_preflight_record_not_accepted")):
            self.fx = Fixture(self)
            self.fx.modes["preflight"]["wind_1080"] = how
            self.assertEqual(self.fx.ready(), VENDOR.EXIT_STOPPED)
            self.stopped(kind, dispatches=FULL[:1])

    def test_preflight_timeout_stops_only_the_owned_helper(self):
        fx = self.fx
        _, foreign = fx.sleeper()
        fx.modes["preflight"]["wind_1080"] = "hang"
        self.assertEqual(fx.ready(preflight_timeout=0.5), VENDOR.EXIT_STOPPED)
        self.stopped("wind_1080_preflight_timeout", dispatches=FULL[:1])
        child = fx.get("task", "child_wind_1080_preflight_LOCAL_ONLY.json")
        self.assertEqual((child["stop_reason"], child["reaped"]), ("timeout", True))
        self.assertEqual(proc_state(foreign), "S")

    def test_validation_refusal_missing_receipt_or_base_rain_launches_no_guard(self):
        for how, kind in (("refuse", "wind_1080_validation_exited_nonzero"),
                          ("no_receipt", "wind_1080_validation_receipt_not_accepted"),
                          ("base_rain", "wind_1080_validation_receipt_not_accepted")):  # 360 mm/h is not the case
            self.fx = Fixture(self)
            self.fx.modes["validation"]["wind_1080"] = how
            self.assertEqual(self.fx.ready(), VENDOR.EXIT_STOPPED)
            self.stopped(kind, dispatches=FULL[:2])
            self.assertFalse(os.path.exists(self.fx.path("prod_wind_1080")))

    def test_source_changed_between_dispatches_stops_the_next_dispatch(self):
        self.fx.modes["preflight"]["wind_1080"] = "tamper"
        self.assertEqual(self.fx.ready(), VENDOR.EXIT_STOPPED)
        self.stopped("source_or_control_hash_changed", dispatches=FULL[:1])

    def test_first_case_failure_never_dispatches_the_next_case(self):
        self.fx.modes["guard"]["wind_1080"] = "fail"
        self.assertEqual(self.fx.ready(), VENDOR.EXIT_STOPPED)
        terminal = self.stopped("wind_1080_guard_receipt_not_accepted", dispatches=FULL[:3])
        self.assertEqual((terminal["guard_dispatched_cases"], terminal["completed_cases"]), (["wind_1080"], []))
        self.assertIn("evidence are retained", self.fx.messages()[-1])
        self.assertTrue(os.path.exists(self.fx.path("prod_wind_1080", "model", "result.json")))  # attempt retained
        self.assertFalse(os.path.exists(os.path.join(self.fx.task, "predecessor_proof_wind_1080.json")))
        self.assertFalse(os.path.exists(self.fx.path("pre_null_1080")))

    def test_first_case_rain_off_not_accepted_never_dispatches_the_next_case(self):
        self.fx.modes["guard"]["wind_1080"] = "rain_on"
        self.assertEqual(self.fx.ready(), VENDOR.EXIT_STOPPED)
        self.stopped("wind_1080_water_export_accounting_not_accepted", dispatches=FULL[:3])

    def test_guard_refusal_is_reported_as_no_launch(self):
        self.fx.modes["guard"]["wind_1080"] = "refuse"
        self.assertEqual(self.fx.ready(), VENDOR.EXIT_STOPPED)
        self.stopped("wind_1080_launch_refused_or_failed", dispatches=FULL[:3])
        self.assertFalse(os.path.exists(self.fx.path("prod_wind_1080")))

    def test_second_case_failure_claims_no_pipeline_completion(self):
        self.fx.modes["guard"]["null_1080"] = "fail"
        self.assertEqual(self.fx.ready(), VENDOR.EXIT_STOPPED)
        terminal = self.stopped("null_1080_guard_receipt_not_accepted", dispatches=FULL)
        self.assertEqual(terminal["completed_cases"], ["wind_1080"])
        self.assertFalse(os.path.exists(os.path.join(
            self.fx.task, f"comparison_{pipeline.COMPARISON_HIGHER}_LOCAL_ONLY.json")))

    def test_held_case_stops_without_signalling_its_guard_and_without_overlap(self):
        fx = self.fx
        fx.modes["guard"]["wind_1080"] = "hold"
        self.assertEqual(fx.ready(), VENDOR.EXIT_STOPPED)
        terminal = self.stopped("wind_1080_held_by_guard", dispatches=FULL[:3])
        self.assertIs(terminal["guard_left_running"], True)
        self.assertEqual(proc_state(terminal["guard"]), "S")  # still alive and sleeping: never signalled
        self.assertIn("Do not resume, kill, restart", fx.messages()[-1])
        self.assertFalse(os.path.exists(fx.path("pre_null_1080")))  # no overlap on the one GPU

    def test_native_failure_before_guard_exit_notifies_without_signalling_guard(self):
        fx = self.fx
        fx.modes["guard"]["wind_1080"] = "native_failure_then_hang"
        self.assertEqual(fx.ready(), VENDOR.EXIT_STOPPED)
        terminal = self.stopped("wind_1080_native_failure_recorded_before_guard_exit", dispatches=FULL[:3])
        self.assertIs(terminal["guard_left_running"], True)
        self.assertEqual(proc_state(terminal["guard"]), "S")
        self.assertFalse(os.path.exists(fx.path("pre_null_1080")))

    def test_observer_expiry_leaves_the_guard_owning_and_is_not_an_outcome(self):
        fx = self.fx
        fx.modes["guard"]["wind_1080"] = "hang"
        guard, model = fx.dead(), fx.dead()
        fx.write_current(guard, model)
        fx.configure(guard, model)

        def shorten(controller):  # the plan itself can only express 4 x 40 h plus overhead
            controller.c["cases"][0]["monitor_limit_s"] = 0.6
        self.assertEqual(fx.run(prepare=shorten), VENDOR.EXIT_EXPIRED)
        terminal = self.stopped("observer_expired_monitoring_wind_1080", VENDOR.EXIT_EXPIRED, dispatches=FULL[:3])
        self.assertIs(terminal["guard_left_running"], True)
        self.assertEqual(proc_state(terminal["guard"]), "S")
        self.assertIn("NOT a completion or failure finding", fx.messages()[-1])

    def test_ambiguous_queue_timeout_is_never_retried(self):
        fx = self.fx
        fx.put("codex_mode.txt", "hang\n")
        guard, model = fx.dead(), fx.dead()
        fx.write_current(guard, model, receipt_over=dict(success=False))
        fx.configure(guard, model)

        def shorten(vendor):
            vendor.NOTIFY_TIMEOUT_S = 0.5
        self.assertEqual(fx.run(patch=shorten), VENDOR.EXIT_STOPPED)
        self.assertEqual(len(fx.messages()), 1)  # one attempt only: a duplicate could double-deliver
        receipt = [n for n in os.listdir(fx.task) if n.endswith("_receipt_LOCAL_ONLY.json")]
        doc = fx.get("task", receipt[0])
        self.assertEqual((doc["status"], doc["delivery_verified"], len(doc["attempts"])),
                         ("notification_outcome_unknown", False, 1))
        self.assertIs(doc["attempts"][0]["reaped"], True)  # the queue helper is bounded and reaped

    def test_definite_queue_failure_is_retried_at_most_three_times_and_changes_no_outcome(self):
        fx = self.fx
        fx.put("codex_mode.txt", "fail\n")
        self.assertEqual(fx.ready(), VENDOR.EXIT_COMPLETE)
        self.assertEqual(fx.dispatches(), FULL)
        self.assertEqual([fx.told(k) for k in ("current_complete_comparison_recorded", "wind_1080_complete_verified",
                                               "pipeline_complete")], [3, 3, 3])
        for name in (n for n in os.listdir(fx.task) if n.endswith("_receipt_LOCAL_ONLY.json")):
            doc = fx.get("task", name)
            self.assertEqual((doc["status"], doc["queue_succeeded"], doc["delivery_verified"]),
                             ("notification_failed", False, False))
        self.assertTrue(os.path.exists(os.path.join(fx.task, "notification_01_current_complete_comparison_recorded_01.stderr")))


if __name__ == "__main__":
    unittest.main()
