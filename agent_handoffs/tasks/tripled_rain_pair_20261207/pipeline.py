"""Read-only observer, export comparison and serial dispatcher for the tripled-rain pair.

    python -B pipeline.py --plan <JSON> --plan-sha256 <HEX> [--check-only | --once]

Stages (one exclusive lease, exclusive dispatch receipts, never repeated on relaunch):
  1. OBSERVE the existing full west-water-east-water run to its true completion
     (guard exit receipt + native result + both births gone). Read-only.
  2. Compare its native water-sediment export against the completed native null
     baseline (exact Fractions from native metadata), write JSON/CSV/Markdown
     receipts and queue a paths-only follow-up to the existing thread.
  3. For each of the two higher-rain cases, in series on the one selected GPU:
     checkpoint-only preflight -> validation -> the unchanged per-event guard in
     spawn mode, which alone owns production. Then verify genuine completion.
  4. Compare the two higher-rain cases the same way and notify.

This module never signals a model or a guard. The only processes it may stop are
its own bounded helpers: preflight, validation, the selected-GPU query and the
queue helper. An expired observer bound is an expiry, never an outcome. A hold,
failure or incomplete stage stops the pipeline and notifies; nothing is recovered
or restarted here. Only small metadata JSON is read (never arrays or native logs).
No command is taken from the plan: the three child commands are built here from
the pinned helper, the pinned supervisor and the hash-bound case specs.
Queue acceptance is not delivery. Standard library only.
"""
from __future__ import annotations

import argparse
import datetime
import fcntl
import hashlib
import json
import math
import os
import re
import signal
import stat
import subprocess
import sys
import time
from fractions import Fraction

if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import case_io  # noqa: E402
from case_io import EVENT_IDS, GUARD_POLICY, Refusal  # noqa: E402

SCHEMA_PLAN = "masy.tripled_rain_pair.plan.v1"
SCHEMA_STATE = "masy.tripled_rain_pair.state.v1"
SCHEMA_COMPARISON = "masy.tripled_rain_pair.export_comparison.v1"
SCHEMA_GUARD_CONFIG = "masy.per_event_supervision.config.v1"
WATER_IDS = ("water_1", "water_2")
CASE_KINDS = ("wind", "null")  # west-water-east-water first, then null-water-null-water

MAX_CURRENT_WAIT_S = 48 * 3600
MAX_PREFLIGHT_S = 900
MAX_VALIDATION_S = 300
MAX_POLL_S = 30
MAX_SETTLE_S = 600
MAX_GPU_WAIT_S = 4 * 3600
MAX_OVERHEAD_S = 4 * 3600
MAX_LAUNCH_CONFIRM_S = 3600
MAX_GPU_IDLE_MIB = 64
MAX_PLAN_BYTES = 1 << 20
OWNED_STOP_WAIT_S = 10

STOPPABLE_ROLES = ("preflight", "validation")  # the only children this pipeline may ever signal
GUARD_ROLE = "guard"
STATE_NAME = "state_LOCAL_ONLY.json"
ARMED_NAME = "armed_LOCAL_ONLY.json"
TERMINAL_NAME = "terminal_LOCAL_ONLY.json"
LOCK_NAME = "pipeline.lock"
CURRENT_ACCEPTED_NAME = "accepted_current_LOCAL_ONLY.json"
COMPARISON_CURRENT = "current_vs_null_baseline"
COMPARISON_HIGHER = "higher_rain_wind_vs_null"

SELF_PATH = os.path.realpath(__file__)
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\Z")
_RATIO = re.compile(r"(-?[0-9]{1,600})(?:/([0-9]{1,600}))?\Z")
_HEXFLOAT = re.compile(r"-?0x[0-9a-f]+(?:\.[0-9a-f]*)?p[+-]?[0-9]+\Z")

_TOP = ("schema", "task_dir", "thread_id", "codex", "nvidia_smi", "python", "gpu_uuid", "gpu_idle_max_mib",
        "gpu_wait_limit_s", "poll_s", "event_ids", "sources", "controls", "export_binding", "current", "baseline",
        "cases")
_SOURCES = ("pipeline", "case_io", "vendor", "supervisor")
_BINDING = ("occurrences_path", "occurrence_id_key", "export_by_class_path", "required_true_paths",
            "cumulative_path", "class_count", "unit")
_CURRENT = ("guard", "model", "run_dir", "guard_exit_path", "guard_state_path", "guard_config_sha256", "lock",
            "inputs", "profile", "scenario_kind", "initial_full_holder_digest_sha256", "wait_limit_s", "settle_s")
_BASELINE = ("guard", "model", "run_dir", "gpu_uuid", "guard_exit", "result", "launch", "guard_config_sha256",
             "lock_sha256", "input_manifest_sha256", "profile", "scenario_kind",
             "initial_full_holder_digest_sha256")
_CASE = ("case_id", "kind", "spec", "guard_config", "preflight_timeout_s", "validation_timeout_s", "overhead_s",
         "launch_confirm_s")
_GUARD_CONFIG = ("schema", "mode", "run_dir", "event_ids", "gpu_uuid", "expected_sha256", "expected_model_entry",
                 "state_path", "exit_path", "command", "environment") + tuple(GUARD_POLICY)


def load_vendor(path, sha256):
    """The pinned reference controller, executed from exactly its hashed bytes (pure validators and
    the reviewed bounded helpers are inherited from it; its own controller is never run)."""
    return case_io.load_pinned_module(path, sha256, "tripled_rain_vendor")


def role_of(label):
    return str(label).rsplit("_", 1)[-1]


# --- plan -------------------------------------------------------------------------------------------

def _key_path(value, name):
    if type(value) is not list or not 1 <= len(value) <= 8 or any(type(k) is not str or not k for k in value):
        raise Refusal(f"{name} must be a list of 1..8 JSON object keys")
    return list(value)


def build_binding(doc):
    """Where the native result carries its per-water-occurrence and cumulative exact exports.

    Root binds these names to the actual native result schema; nothing is estimated from inventory."""
    case_io.keys(doc, _BINDING, "export_binding")
    paths = doc["required_true_paths"]
    if type(paths) is not list or not 1 <= len(paths) <= 16:
        raise Refusal("export_binding.required_true_paths must list 1..16 acceptance flags (quiet, rain-off, ...)")
    if type(doc["class_count"]) is not int or not 1 <= doc["class_count"] <= 64:
        raise Refusal("export_binding.class_count must be an integer in 1..64")
    if doc["unit"] != "kg":
        raise Refusal("export_binding.unit must be kg")
    return dict(occurrences_path=_key_path(doc["occurrences_path"], "occurrences_path"),
                occurrence_id_key=case_io.text_field(doc["occurrence_id_key"], "occurrence_id_key"),
                export_by_class_path=_key_path(doc["export_by_class_path"], "export_by_class_path"),
                required_true_paths=[_key_path(p, "required_true_paths entry") for p in paths],
                cumulative_path=_key_path(doc["cumulative_path"], "cumulative_path"),
                class_count=doc["class_count"], unit="kg")


def build_plan(doc, *, plan_path, plan_sha256):
    """Strictly validate the Root-written plan. Nothing here touches a process."""
    f = case_io
    f.keys(doc, _TOP, "plan")
    if doc["schema"] != SCHEMA_PLAN:
        raise Refusal("plan schema differs")
    p = dict(plan_path=f.path_field(plan_path, "plan path"), plan_sha256=f.sha_field(plan_sha256, "plan sha256"))
    p["config_sha256"] = plan_sha256
    p["task_dir"] = task = f.path_field(doc["task_dir"], "task_dir")
    try:
        st = os.stat(task)
    except OSError:
        raise Refusal("task_dir does not exist") from None
    if not stat.S_ISDIR(st.st_mode) or os.path.realpath(task) != task or st.st_uid != os.geteuid() or st.st_mode & 0o022:
        raise Refusal("task_dir must be a canonical own directory not writable by group/other")
    if type(doc["thread_id"]) is not str or _UUID.fullmatch(doc["thread_id"]) is None:
        raise Refusal("thread_id must be the existing thread UUID")
    p["thread_id"] = doc["thread_id"]
    for key in ("codex", "nvidia_smi", "python"):
        p[key] = f.path_field(doc[key], key)
    p["gpu_uuid"] = f.gpu_field(doc["gpu_uuid"], "gpu_uuid")
    if type(doc["gpu_idle_max_mib"]) is not int or not 0 < doc["gpu_idle_max_mib"] <= MAX_GPU_IDLE_MIB:
        raise Refusal(f"gpu_idle_max_mib must be an integer in 1..{MAX_GPU_IDLE_MIB}")
    p["gpu_idle_max_mib"] = doc["gpu_idle_max_mib"]
    p["gpu_wait_limit_s"] = f.number_field(doc["gpu_wait_limit_s"], "gpu_wait_limit_s", MAX_GPU_WAIT_S)
    p["poll_s"] = f.number_field(doc["poll_s"], "poll_s", MAX_POLL_S)
    if doc["event_ids"] != list(EVENT_IDS):
        raise Refusal("event_ids must be exactly wind_1, water_1, wind_2, water_2 in order")
    f.keys(doc["sources"], _SOURCES, "sources")
    p["sources"] = {name: f.ref_field(doc["sources"][name], "sources." + name) for name in _SOURCES}
    if p["sources"]["pipeline"]["path"] != SELF_PATH:
        raise Refusal("sources.pipeline must pin this pipeline source: " + SELF_PATH)
    controls = doc["controls"]
    if type(controls) is not dict or len(controls) > 128:
        raise Refusal("controls must map at most 128 further pinned paths to SHA-256")
    p["controls"] = {f.path_field(k, "controls path"): f.sha_field(v, "controls value") for k, v in controls.items()}
    p["export_binding"] = build_binding(doc["export_binding"])

    cur = doc["current"]
    f.keys(cur, _CURRENT, "current")
    c = dict(guard=f.identity_field(cur["guard"], "current.guard"), model=f.identity_field(cur["model"], "current.model"),
             lock=f.ref_field(cur["lock"], "current.lock"), inputs=f.ref_field(cur["inputs"], "current.inputs"),
             wait_limit_s=f.number_field(cur["wait_limit_s"], "current.wait_limit_s", MAX_CURRENT_WAIT_S),
             settle_s=f.number_field(cur["settle_s"], "current.settle_s", MAX_SETTLE_S))
    for key in ("run_dir", "guard_exit_path", "guard_state_path"):
        c[key] = f.path_field(cur[key], "current." + key)
    for key in ("guard_config_sha256", "initial_full_holder_digest_sha256"):
        c[key] = f.sha_field(cur[key], "current." + key)
    for key in ("profile", "scenario_kind"):
        c[key] = f.text_field(cur[key], "current." + key)
    if c["guard"]["pid"] == c["model"]["pid"]:
        raise Refusal("current guard and model PIDs must differ")
    p["current"] = c

    base = doc["baseline"]
    f.keys(base, _BASELINE, "baseline")
    b = dict(guard=f.identity_field(base["guard"], "baseline.guard"), model=f.identity_field(base["model"], "baseline.model"),
             run_dir=f.path_field(base["run_dir"], "baseline.run_dir"), gpu_uuid=f.gpu_field(base["gpu_uuid"], "baseline.gpu_uuid"))
    for key in ("guard_exit", "result", "launch"):
        b[key] = f.ref_field(base[key], "baseline." + key)
    for key in ("guard_config_sha256", "lock_sha256", "input_manifest_sha256", "initial_full_holder_digest_sha256"):
        b[key] = f.sha_field(base[key], "baseline." + key)
    b["profile"] = f.text_field(base["profile"], "baseline.profile")
    if base["scenario_kind"] != "null":
        raise Refusal("baseline.scenario_kind must be null")
    b["scenario_kind"] = "null"
    if b["result"]["path"] != os.path.join(b["run_dir"], "model", "result.json") \
            or b["launch"]["path"] != os.path.join(b["run_dir"], "launch.json"):
        raise Refusal("baseline result/launch must be the native result and guard launch receipt of baseline.run_dir")
    if b["initial_full_holder_digest_sha256"] != c["initial_full_holder_digest_sha256"]:
        raise Refusal("current and baseline must share the one original initial full-holder digest")
    if case_io.overlap(b["run_dir"], c["run_dir"]):
        raise Refusal("baseline and current runs must be distinct")
    p["baseline"] = b

    cases = doc["cases"]
    if type(cases) is not list or len(cases) != len(CASE_KINDS):
        raise Refusal("cases must be exactly two: the wind case, then the null case")
    p["cases"] = []
    for index, (raw, kind) in enumerate(zip(cases, CASE_KINDS)):
        name = f"cases[{index}]"
        f.keys(raw, _CASE, name)
        if raw["kind"] != kind:
            raise Refusal(f"{name}.kind must be {kind}: west-water-east-water runs first, then null-water-null-water")
        case = dict(case_id=f.case_id_field(raw["case_id"], name + ".case_id"), kind=kind,
                    spec=f.ref_field(raw["spec"], name + ".spec"),
                    guard_config=f.ref_field(raw["guard_config"], name + ".guard_config"),
                    preflight_timeout_s=f.number_field(raw["preflight_timeout_s"], name + ".preflight_timeout_s", MAX_PREFLIGHT_S),
                    validation_timeout_s=f.number_field(raw["validation_timeout_s"], name + ".validation_timeout_s", MAX_VALIDATION_S),
                    overhead_s=f.number_field(raw["overhead_s"], name + ".overhead_s", MAX_OVERHEAD_S),
                    launch_confirm_s=f.number_field(raw["launch_confirm_s"], name + ".launch_confirm_s", MAX_LAUNCH_CONFIRM_S))
        case["monitor_limit_s"] = len(EVENT_IDS) * GUARD_POLICY["event_wall_s"] + case["overhead_s"]
        p["cases"].append(case)
    if p["cases"][0]["case_id"] == p["cases"][1]["case_id"]:
        raise Refusal("case_ids must differ")
    return p


def helper_command(plan, spec, mode, checkpoint_only_sha256=None):
    """The declared reviewed helper, and nothing else."""
    command = [plan["python"], "-B", plan["sources"]["case_io"]["path"], "--mode", mode]
    if mode == "checkpoint":
        command.append("--checkpoint-only")
    command += ["--spec", spec["spec_path"], "--spec-sha256", spec["spec_sha256"]]
    if mode == "validate":
        command += ["--checkpoint-only-sha256", checkpoint_only_sha256]
    return command


def guard_command(plan, case):
    """The exact pinned supervisor in spawn mode from the strict case guard config."""
    return [plan["python"], "-B", plan["sources"]["supervisor"]["path"], "--mode", "spawn",
            "--config", case["guard_config"]["path"]]


def guard_config_problems(doc, plan, spec):
    """Why a case guard config is NOT the original forty-hours-per-event spawn of the production helper."""
    if type(doc) is not dict or set(doc) != set(_GUARD_CONFIG):
        return ["guard config keys are not exactly the supervisor's spawn set"]
    out, paths, sources = [], spec["paths"], plan["sources"]
    if doc["schema"] != SCHEMA_GUARD_CONFIG or doc["mode"] != "spawn":
        out.append("guard config schema/mode is not the per-event supervisor in spawn mode")
    for key, value in GUARD_POLICY.items():
        if type(doc[key]) is not int or doc[key] != value:
            out.append(f"guard config {key} differs from the original limit {value}")
    if doc["event_ids"] != list(EVENT_IDS):
        out.append("guard config event roster differs")
    if doc["gpu_uuid"] != plan["gpu_uuid"]:
        out.append("guard config device differs from the selected GPU UUID")
    if (doc["run_dir"], doc["state_path"], doc["exit_path"]) != (
            paths["production_run"], paths["guard_state"], paths["guard_exit"]):
        out.append("guard config run/state/exit paths differ from the case spec")
    expected = helper_command(plan, spec, "production") + ["--run", "{run}"]
    if doc["command"] != expected:
        out.append("guard config command is not exactly the pinned production helper for this spec")
    entry = doc["expected_model_entry"]
    if type(entry) is not str or not entry or entry not in "\0".join(expected):
        out.append("guard config expected_model_entry is not part of the production command")
    pins = doc["expected_sha256"]
    required = {sources["supervisor"]["path"]: sources["supervisor"]["sha256"],
                sources["case_io"]["path"]: sources["case_io"]["sha256"],
                sources["vendor"]["path"]: sources["vendor"]["sha256"],
                spec["spec_path"]: spec["spec_sha256"]}
    if type(pins) is not dict or any(pins.get(path) != sha for path, sha in required.items()):
        out.append("guard config expected_sha256 does not pin the supervisor, helper, vendor and spec")
    env = doc["environment"]
    if type(env) is not dict or env.get("CUDA_VISIBLE_DEVICES", plan["gpu_uuid"]) != plan["gpu_uuid"]:
        out.append("guard config environment selects another device")
    return out


def cross_problems(plan, specs):
    """Plan <-> case-spec bindings: predecessors, bases, one genesis holder, fresh disjoint outputs."""
    out, cur, base = [], plan["current"], plan["baseline"]
    holder = cur["initial_full_holder_digest_sha256"]
    for case, spec in zip(plan["cases"], specs):
        cid = case["case_id"]
        if (spec["case_id"], spec["kind"], spec["physical_uuid"]) != (cid, case["kind"], plan["gpu_uuid"]):
            out.append(f"{cid}: spec case_id/kind/device differ from the plan")
        if spec["vendor"] != plan["sources"]["vendor"]:
            out.append(f"{cid}: spec vendor pin differs from the plan")
        if spec["paths"]["guard_config"] != case["guard_config"]["path"]:
            out.append(f"{cid}: spec guard config path differs from the plan")
        if spec["expected_initial"]["full_holder_digest_sha256"] != holder:
            out.append(f"{cid}: expected initial holder is not the one original genesis holder")
        if spec["predecessor"]["initial_full_holder_digest_sha256"] != holder:
            out.append(f"{cid}: predecessor holder is not the one original genesis holder")
    first, second = specs
    pred = first["predecessor"]
    expected = dict(mode="fixed", run_dir=cur["run_dir"], guard_exit_path=cur["guard_exit_path"],
                    guard_config_sha256=cur["guard_config_sha256"], lock_sha256=cur["lock"]["sha256"],
                    input_manifest_sha256=cur["inputs"]["sha256"], profile=cur["profile"],
                    scenario_kind=cur["scenario_kind"], guard=cur["guard"], model=cur["model"])
    out += [f"first case predecessor.{k} is not the current run's" for k, v in expected.items() if pred.get(k) != v]
    if first["base_inputs"]["sha256"] != cur["inputs"]["sha256"]:
        out.append("the wind case's own base must be the current west-water-east-water inputs")
    pred = second["predecessor"]
    expected = dict(mode="pipeline_proof", run_dir=first["paths"]["production_run"],
                    guard_exit_path=first["paths"]["guard_exit"],
                    guard_config_sha256=plan["cases"][0]["guard_config"]["sha256"],
                    lock_sha256=first["lock"]["sha256"], input_manifest_sha256=first["inputs"]["sha256"],
                    profile=first["profile"], scenario_kind=first["kind"])
    out += [f"second case predecessor.{k} is not the first case's" for k, v in expected.items() if pred.get(k) != v]
    if pred.get("mode") == "pipeline_proof" and os.path.dirname(pred["proof_path"]) != plan["task_dir"]:
        out.append("second case predecessor.proof_path must be a file directly inside task_dir")
    if second["base_inputs"]["sha256"] != base["input_manifest_sha256"]:
        out.append("the null case's own base must be the completed null baseline inputs")
    fresh = [spec["paths"][k] for spec in specs for k in case_io.FRESH_PATHS]
    if any(case_io.overlap(a, b) for i, a in enumerate(fresh) for b in fresh[i + 1:]):
        out.append("the two cases' fresh outputs overlap")
    if any(case_io.overlap(a, b) for a in fresh for b in (cur["run_dir"], base["run_dir"], cur["guard_exit_path"],
                                                          base["guard_exit"]["path"])):
        out.append("a fresh case output overlaps the current or baseline run")
    return out


def load(plan_path, plan_sha256, *, require_own_helper=True):
    """(plan, specs, vendor) from the externally hash-bound plan. Raises Refusal; touches no process."""
    case_io.path_field(plan_path, "plan path")
    case_io.sha_field(plan_sha256, "plan sha256")
    try:
        raw = case_io.read_bounded(plan_path, MAX_PLAN_BYTES)
        doc = json.loads(raw, parse_constant=case_io._no_constant)
    except (OSError, ValueError) as exc:
        raise Refusal("plan unreadable: " + str(exc)[:200]) from None
    if hashlib.sha256(raw).hexdigest() != plan_sha256:
        raise Refusal("plan differs from its externally supplied SHA-256")
    plan = build_plan(doc, plan_path=plan_path, plan_sha256=plan_sha256)
    if require_own_helper and plan["sources"]["case_io"]["path"] != case_io.SELF_PATH:
        raise Refusal("sources.case_io must pin the helper this pipeline imports: " + case_io.SELF_PATH)
    try:
        vendor = load_vendor(plan["sources"]["vendor"]["path"], plan["sources"]["vendor"]["sha256"])
    except OSError as exc:
        raise Refusal("vendor module unreadable: " + str(exc)[:200]) from None
    specs, pins = [], {plan_path: plan_sha256}

    def pin(path, sha):
        if pins.setdefault(path, sha) != sha:
            raise Refusal("one path is pinned to two different hashes: " + path)

    for ref in plan["sources"].values():
        pin(ref["path"], ref["sha256"])
    for path, sha in plan["controls"].items():
        pin(path, sha)
    cur = plan["current"]
    pin(cur["lock"]["path"], cur["lock"]["sha256"])
    pin(os.path.join(cur["inputs"]["path"], case_io.MANIFEST_NAME), cur["inputs"]["sha256"])
    for case in plan["cases"]:
        spec = case_io.load_spec(case["spec"]["path"], case["spec"]["sha256"])
        specs.append(spec)
        pin(spec["spec_path"], spec["spec_sha256"])
        pin(case["guard_config"]["path"], case["guard_config"]["sha256"])
        pin(spec["lock"]["path"], spec["lock"]["sha256"])
        for name in ("inputs", "base_inputs"):
            pin(os.path.join(spec[name]["path"], case_io.MANIFEST_NAME), spec[name]["sha256"])
        try:
            raw = case_io.read_bounded(case["guard_config"]["path"], MAX_PLAN_BYTES)
            guard_doc = json.loads(raw, parse_constant=case_io._no_constant)
        except (OSError, ValueError) as exc:
            raise Refusal("guard config unreadable: " + str(exc)[:200]) from None
        if hashlib.sha256(raw).hexdigest() != case["guard_config"]["sha256"]:
            raise Refusal("guard config differs from its plan hash: " + case["guard_config"]["path"])
        problems = guard_config_problems(guard_doc, plan, spec)
        if problems:
            raise Refusal(f"{case['case_id']} guard config refused: " + "; ".join(problems)[:1200])
    problems = cross_problems(plan, specs)
    if problems:
        raise Refusal("plan/spec bindings refused: " + "; ".join(problems)[:1500])
    plan["source_sha256"] = pins
    return plan, specs, vendor


# --- exact export accounting (pure) -----------------------------------------------------------------

def exact_fraction(value):
    """One exactly represented rational. A plain JSON float is refused: it is not an exact export."""
    if type(value) is int:
        return Fraction(value)
    if type(value) is str:
        match = _RATIO.fullmatch(value)
        if match is not None and int(match.group(2) or 1) != 0:
            return Fraction(int(match.group(1)), int(match.group(2) or 1))
        if _HEXFLOAT.fullmatch(value) is not None:
            return Fraction(float.fromhex(value))  # raises for a non-finite value
    pair = [value.get("numerator"), value.get("denominator")] if type(value) is dict and set(value) == {
        "numerator", "denominator"} else value
    if type(pair) is list and len(pair) == 2 and all(type(v) is int for v in pair) and pair[1] > 0:
        return Fraction(pair[0], pair[1])
    raise ValueError("not an exact rational export value: " + repr(value)[:80])


def _walk(doc, path):
    for key in path:
        if type(doc) is not dict or key not in doc:
            raise KeyError("/".join(path))
        doc = doc[key]
    return doc


def _class_values(doc, path, count, *, native_floats=False):
    values = _walk(doc, path)
    if type(values) is not list or len(values) != count:
        raise ValueError("/".join(path) + f" is not a list of exactly {count} sediment classes")
    # The owning runner records occurrence exports as float64 JSON numbers and
    # accumulates Fraction(float(v)) for every occurrence. Reproduce those exact
    # binary values; decimal rounding would disagree with its lifetime ledger.
    out = [Fraction(v) if native_floats and type(v) is float and math.isfinite(v)
           else exact_fraction(v) for v in values]
    if any(v < 0 for v in out):
        raise ValueError("sediment export cannot be negative")
    return out


def occurrence_identity(row):
    """Validate native storm/recession identity and return its exact clock interval.

    The native runner can close several zero-rain occurrences under one event ID,
    including wind handoff capacity returns. Preserve every accepted occurrence.
    """
    event_id, kind, cause = row.get("event_id"), row.get("kind"), row.get("cause")
    if event_id not in EVENT_IDS or kind not in ("storm", "recession"):
        raise ValueError("unknown native water occurrence event/kind")
    clocks = row.get("clocks")
    if type(clocks) is not dict:
        raise ValueError("native water occurrence has no clocks")
    def clock(key):
        value = clocks.get(key)
        if type(value) is not str or _HEXFLOAT.fullmatch(value) is None:
            raise ValueError("native water occurrence has no exact " + key)
        result = float.fromhex(value)
        if not math.isfinite(result):
            raise ValueError("native water clock is not finite")
        return result
    start, end = clock("start_s_hex"), clock("end_s_hex")
    if start < 0 or end < start:
        raise ValueError("native water interval is reversed or negative")
    rain = row.get("rain_m3")
    if type(rain) not in (int, float) or not math.isfinite(rain) or rain < 0:
        raise ValueError("native water occurrence rain inventory is invalid")
    rain_end = row.get("rain_end_s_hex")
    if kind == "storm":
        if event_id not in WATER_IDS or cause != "declared_storm" or rain <= 0:
            raise ValueError("native declared storm identity/rain is invalid")
        if type(rain_end) is not str or _HEXFLOAT.fullmatch(rain_end) is None:
            raise ValueError("native declared storm has no exact rainfall-end clock")
        stop = float.fromhex(rain_end)
        if not math.isfinite(stop) or stop != start + 600.0 or end < stop:
            raise ValueError("native storm did not integrate its complete 600 s rainfall")
    elif rain_end is not None or rain != 0 or cause not in (
            "pending_before_storm", "post_storm_surface_return", "pending_before_wind",
            "wind_handoff_surface_return"):
        raise ValueError("native recession integrated rain or has an unknown cause")
    return (event_id, kind, cause, start.hex(), end.hex()), start, end


def extract_exports(result, binding):
    """(exports, problems) from ONE native result: every water occurrence exactly once, plus the cumulative.

    exports = dict(per_event={water_1: [Fraction per class], water_2: [...]}, total=[Fraction per class]).
    The total is the native cumulative export and must equal the exact per-class sum of the occurrences,
    so nothing is double-counted, estimated from inventory, or recovered from a partial (water2-only) epoch.
    Every bound acceptance flag (quiet, rain-off, ...) must be literally true on every water occurrence."""
    if type(result) is not dict:
        return None, ["native result is not a JSON object"]
    problems, per_event = [], {e: [Fraction(0)] * binding["class_count"] for e in WATER_IDS}
    try:
        rows = _walk(result, binding["occurrences_path"])
        if type(rows) is not list or any(type(row) is not dict for row in rows):
            raise ValueError("water occurrences are not a list of objects")
        seen, storms, prior_event, prior_end = set(), [], -1, Fraction(0)
        for row in rows:
            event_id = row[binding["occurrence_id_key"]]
            identity, start, end = occurrence_identity(row)
            event_index = EVENT_IDS.index(event_id)
            if identity in seen or event_index < prior_event or Fraction(start) < prior_end:
                raise ValueError("native water occurrence is duplicated, overlaps or is out of order")
            seen.add(identity)
            prior_event, prior_end = event_index, Fraction(end)
            if row["kind"] == "storm":
                storms.append(event_id)
            values = _class_values(row, binding["export_by_class_path"], binding["class_count"], native_floats=True)
            if event_id not in per_event:
                per_event[event_id] = [Fraction(0)] * binding["class_count"]
            per_event[event_id] = [a + b for a, b in zip(per_event[event_id], values)]
            for path in binding["required_true_paths"]:
                try:
                    accepted = _walk(row, path) is True
                except KeyError:
                    accepted = False
                if not accepted:
                    problems.append(f"{event_id}: native acceptance flag {'/'.join(path)} is not true")
        if storms != list(WATER_IDS):
            raise ValueError("native declared storms are not exactly water_1, water_2 once each")
        total = _class_values(result, binding["cumulative_path"], binding["class_count"])
    except (KeyError, ValueError, OverflowError, ZeroDivisionError) as exc:
        return None, problems + [f"native export accounting unreadable: {type(exc).__name__}: {exc}"[:300]]
    for index in range(binding["class_count"]):
        if sum((values[index] for values in per_event.values()), Fraction(0)) != total[index]:
            problems.append(f"class {index}: the cumulative export is not the exact sum of the water occurrences")
    return (None if problems else dict(per_event=per_event, total=total)), problems


def _exact(value):
    if value is None:
        return dict(exact=None, approximate=None)
    try:
        approximate = float(value)
    except OverflowError:
        approximate = None
    return dict(exact=f"{value.numerator}/{value.denominator}", approximate=approximate)


def comparison_rows(subject, baseline):
    """Total and per-event rows, per class and over all classes: values, absolute and percentage difference."""
    count = len(subject["total"])
    if count != len(baseline["total"]):
        raise ValueError("the two runs carry different sediment class counts")
    rows = []
    scopes = ("total",) + tuple(e for e in EVENT_IDS if e in subject["per_event"] or e in baseline["per_event"])
    for scope in scopes:
        a = subject["total"] if scope == "total" else subject["per_event"].get(scope, [Fraction(0)] * count)
        b = baseline["total"] if scope == "total" else baseline["per_event"].get(scope, [Fraction(0)] * count)
        for cls in list(range(count)) + ["all"]:
            x = sum(a, Fraction(0)) if cls == "all" else a[cls]
            y = sum(b, Fraction(0)) if cls == "all" else b[cls]
            rows.append(dict(scope=scope, sediment_class=cls, subject=x, baseline=y, absolute_difference=x - y,
                             percentage_difference=None if y == 0 else (x - y) * 100 / y))
    return rows


_IDENTITY = ("label", "run_dir", "guard_exit_path", "guard_exit_sha256", "result_path", "result_sha256",
             "source_lock_sha256", "input_manifest_sha256", "initial_full_holder_digest_sha256", "profile",
             "scenario_kind")
_VALUES = ("subject", "baseline", "absolute_difference", "percentage_difference")


def comparison_document(name, subject, baseline, unit="kg"):
    """The machine-readable comparison. ``subject``/``baseline`` are verified run facts with ``exports``."""
    rows = comparison_rows(subject["exports"], baseline["exports"])
    same_lock = subject["source_lock_sha256"] == baseline["source_lock_sha256"]
    return dict(
        schema=SCHEMA_COMPARISON, name=name, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        unit=unit, subject={k: subject[k] for k in _IDENTITY}, baseline={k: baseline[k] for k in _IDENTITY},
        definition=dict(absolute_difference="subject - baseline",
                        percentage_difference="100 * (subject - baseline) / baseline; null where the baseline is zero",
                        total="native cumulative export, verified equal to all native storm/recession occurrences, "
                              "including any wind handoff water export",
                        all_classes="exact sum over sediment classes"),
        qualification=dict(
            source_lock_equal=same_lock,
            source_version="both runs used the same immutable source lock" if same_lock else
                           "the two runs used DIFFERENT immutable source locks; the difference includes any "
                           "source-version difference and is not a controlled comparison",
            initial_full_holder_equal=subject["initial_full_holder_digest_sha256"]
            == baseline["initial_full_holder_digest_sha256"],
            input_manifests_equal=subject["input_manifest_sha256"] == baseline["input_manifest_sha256"],
            basis="native result metadata only: per-occurrence and cumulative exact exports of two full-prefix "
                  "original-genesis runs; no arrays, no inventory estimate, no partial-epoch recovery",
            claim="bookkeeping difference of two authenticated native exports; no causal attribution and no "
                  "scientific validation is claimed"),
        rows=[dict(scope=r["scope"], sediment_class=r["sediment_class"], **{k: _exact(r[k]) for k in _VALUES})
              for r in rows])


def comparison_csv(doc):
    lines = ["scope,sediment_class," + ",".join(f"{k}_exact" for k in _VALUES) + "," + ",".join(_VALUES)]
    for row in doc["rows"]:
        cells = [row["scope"], str(row["sediment_class"])]
        cells += ["" if row[k]["exact"] is None else row[k]["exact"] for k in _VALUES]
        cells += ["" if row[k]["approximate"] is None else repr(row[k]["approximate"]) for k in _VALUES]
        lines.append(",".join(cells))
    return "\n".join(lines) + "\n"


def comparison_markdown(doc):
    def cell(value):
        return "n/a" if value["approximate"] is None else "%.9g" % value["approximate"]
    q, unit = doc["qualification"], doc["unit"]
    lines = [f"# Water-sediment export comparison: {doc['name']}", "",
             f"- Subject: `{doc['subject']['label']}` - `{doc['subject']['result_path']}`",
             f"- Baseline: `{doc['baseline']['label']}` - `{doc['baseline']['result_path']}`",
             f"- Subject source lock: `{doc['subject']['source_lock_sha256']}`",
             f"- Baseline source lock: `{doc['baseline']['source_lock_sha256']}`",
             f"- Source version: {q['source_version']}", f"- Basis: {q['basis']}", f"- Claim: {q['claim']}", "",
             f"| scope | class | subject ({unit}) | baseline ({unit}) | absolute difference ({unit}) | difference (%) |",
             "|---|---|---|---|---|---|"]
    lines += ["| %s | %s | %s | %s | %s | %s |" % (row["scope"], row["sediment_class"], cell(row["subject"]),
                                                 cell(row["baseline"]), cell(row["absolute_difference"]),
                                                 cell(row["percentage_difference"])) for row in doc["rows"]]
    return "\n".join(lines + ["", "Exact rational values are in the JSON and CSV receipts beside this file.", ""])


def write_text_exclusive(path, text):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        os.write(fd, text.encode())
        os.fsync(fd)
    finally:
        os.close(fd)


# --- read-only run evaluation -----------------------------------------------------------------------

def evaluate_run(vendor, binding, expect, guard_exit_path, label):
    """Read one guarded run's small receipts and judge genuine completion. Returns (problems, facts).

    ``problems`` is grouped (guard / native / clock / launch / export / unreadable); all empty means a
    genuine four-event physical completion with accepted water occurrences and exact export accounting."""
    run_dir = expect["run_dir"]
    result_path, launch_path = os.path.join(run_dir, "model", "result.json"), os.path.join(run_dir, "launch.json")
    try:
        receipt, receipt_sha = vendor.read_json(guard_exit_path)
        result, result_sha = vendor.read_json(result_path, vendor.MAX_RESULT_BYTES)
        launch, launch_sha = vendor.read_json(launch_path)
    except (OSError, ValueError) as exc:
        return dict(unreadable=[f"{type(exc).__name__}: {exc}"[:300]]), None
    problems = case_io.completion_problems(
        vendor, receipt=receipt, result=result, launch=launch, expect=expect,
        failure_present=os.path.lexists(os.path.join(run_dir, "model", "failure.json")))
    exports = None
    if receipt is not None:
        exports, problems["export"] = extract_exports(result, binding)
    model = vendor.identity_tuple(receipt.get("model")) if receipt is not None else None
    facts = dict(label=label, run_dir=run_dir, guard_exit_path=guard_exit_path, guard_exit_sha256=receipt_sha,
                 result_path=result_path, result_sha256=result_sha, launch_path=launch_path, launch_sha256=launch_sha,
                 source_lock_sha256=expect["lock_sha256"], input_manifest_sha256=expect["input_manifest_sha256"],
                 initial_full_holder_digest_sha256=expect["holder_digest"], profile=expect["profile"],
                 scenario_kind=expect["scenario_kind"], guard_config_sha256=expect["guard_config_sha256"],
                 guard=dict(pid=expect["guard"][0], start_ticks=expect["guard"][1]),
                 model=None if model is None else dict(pid=model[0], start_ticks=model[1]),
                 model_exit_code=None if receipt is None else receipt.get("model_exit_code"),
                 receipt_present=receipt is not None, hold=case_io.guard_hold_reason(receipt), exports=exports)
    return problems, facts


def public(facts):
    """Run facts without the in-memory Fractions (receipts carry the exact strings instead)."""
    out = {k: v for k, v in facts.items() if k != "exports"}
    if facts.get("exports") is not None:
        out["exports_exact"] = dict(
            total=[_exact(v)["exact"] for v in facts["exports"]["total"]],
            per_event={e: [_exact(v)["exact"] for v in values] for e, values in facts["exports"]["per_event"].items()})
    return out


def _tuple(identity):
    return identity["pid"], identity["start_ticks"]


def live_hold(state):
    """A hold recorded by a guard that is still supervising. A finished guard (phase done) is judged
    by its exit receipt instead, so a failure is never misreported as a hold."""
    if type(state) is not dict or state.get("phase") == "done":
        return None
    return case_io.guard_hold_reason(state)


def current_expect(plan):
    cur = plan["current"]
    return dict(guard=_tuple(cur["guard"]), model=_tuple(cur["model"]), run_dir=cur["run_dir"],
                gpu_uuid=plan["gpu_uuid"], guard_config_sha256=cur["guard_config_sha256"],
                lock_sha256=cur["lock"]["sha256"], input_manifest_sha256=cur["inputs"]["sha256"],
                profile=cur["profile"], scenario_kind=cur["scenario_kind"],
                holder_digest=cur["initial_full_holder_digest_sha256"])


def authenticate_baseline(plan, vendor):
    """The completed native null baseline: pinned receipts, source/input/initial identity, native audits,
    exact exports, both births gone. Returns (problems list, facts)."""
    base = plan["baseline"]
    expect = dict(guard=_tuple(base["guard"]), model=_tuple(base["model"]), run_dir=base["run_dir"],
                  gpu_uuid=base["gpu_uuid"], guard_config_sha256=base["guard_config_sha256"],
                  lock_sha256=base["lock_sha256"], input_manifest_sha256=base["input_manifest_sha256"],
                  profile=base["profile"], scenario_kind="null", holder_digest=base["initial_full_holder_digest_sha256"])
    problems, facts = evaluate_run(vendor, plan["export_binding"], expect, base["guard_exit"]["path"],
                                   "completed native null-water-null-water baseline")
    out = case_io.flatten(problems)
    if facts is not None:
        for key, name in (("guard_exit", "guard_exit_sha256"), ("result", "result_sha256"), ("launch", "launch_sha256")):
            if facts[name] != base[key]["sha256"]:
                out.append(f"baseline {key} differs from its pinned SHA-256 (or is absent)")
        out += [f"the baseline {name} birth is still present" for name in ("guard", "model")
                if vendor.birth_present(base[name])]
    return out, facts


def classify_current(o):
    """Pure classification of ONE read-only observation of the existing run. Returns
    None (keep waiting), "receipt" (a terminal guard receipt exists: verify it), or (kind, expired).

    A complete-looking native result before the guard's own exit receipt is NOT completion: it is
    still "keep waiting". Quiet, rain-off, a limit or a vanished process alone is never completion."""
    expired = o["waited_s"] >= o["wait_limit_s"]
    if not o["readable"]:
        if o["error_for_s"] >= o["settle_s"]:
            return "current_monitoring_error", False
    elif o["receipt_present"]:
        return "receipt"
    elif o["failure_present"]:
        return "current_native_failure_recorded", False
    elif o["hold"] is not None:
        return "current_held_by_guard", False
    elif not o["guard_present"] and o["lost_for_s"] >= o["settle_s"]:
        return ("current_supervision_lost_model_still_present" if o["model_present"]
                else "current_process_lost_without_guard_receipt"), False
    if expired:
        return "observer_expired_waiting_for_current", True
    return None


def observe_current(plan, vendor):
    """One bounded read-only observation of the existing run (metadata and /proc only)."""
    cur = plan["current"]
    o = dict(guard_present=vendor.birth_present(cur["guard"]), model_present=vendor.birth_present(cur["model"]),
             readable=True, error=None, receipt_present=False, failure_present=False, hold=None,
             native_result_present=os.path.lexists(os.path.join(cur["run_dir"], "model", "result.json")))
    try:
        receipt, _ = vendor.read_json(cur["guard_exit_path"])
        failure, _ = vendor.read_json(os.path.join(cur["run_dir"], "model", "failure.json"))
        state, _ = vendor.read_json(cur["guard_state_path"])
        if state is not None and receipt is None and vendor.identity_tuple(state.get("supervisor")) != _tuple(cur["guard"]):
            raise ValueError("the guard state file names another supervisor birth")
        o.update(receipt_present=receipt is not None, failure_present=failure is not None,
                 hold=None if receipt is not None else live_hold(state))
    except (OSError, ValueError) as exc:
        o.update(readable=False, error=f"{type(exc).__name__}: {exc}"[:300])
    return o


def existing_outputs(plan, specs):
    paths = [spec["paths"][k] for spec in specs for k in case_io.FRESH_PATHS]
    paths += [spec["predecessor"]["proof_path"] for spec in specs if spec["predecessor"]["mode"] == "pipeline_proof"]
    return [path for path in paths if os.path.lexists(path)]


def prior_activity(task_dir):
    return [name for name in sorted(os.listdir(task_dir))
            if name in (ARMED_NAME, TERMINAL_NAME, CURRENT_ACCEPTED_NAME)
            or name.startswith(("dispatch_", "complete_", "comparison_", "predecessor_proof_"))]


# --- controller -------------------------------------------------------------------------------------

def controller_class(vendor):
    """The pipeline controller, built on the pinned reference controller's reviewed bounded helpers
    (lease-free pieces only: notification queue, selected-GPU gate, owned-child spawn/bounds, journal)."""
    Stop, Cancelled = vendor.Stop, vendor.Cancelled

    class Pipeline(vendor.Controller):
        def __init__(self, plan, specs):
            super().__init__(plan)
            self.specs, self.binding = specs, plan["export_binding"]
            self.case_id = self.guard_birth = self.model_birth = None
            self.dispatched_cases, self.completed_cases, self.receipts, self.comparisons = [], [], [], {}

        # -- bookkeeping ----------------------------------------------------------------------------
        def fixed_paths(self):
            return dict(state=self.p(STATE_NAME), journal=self.p(vendor.JOURNAL_NAME), armed=self.p(ARMED_NAME),
                        terminal=self.p(TERMINAL_NAME), current_accepted=self.p(CURRENT_ACCEPTED_NAME),
                        comparisons={name: {ext: self.p(f"comparison_{name}_LOCAL_ONLY.{ext}")
                                            for ext in ("json", "csv", "md")}
                                     for name in (COMPARISON_CURRENT, COMPARISON_HIGHER)},
                        cases={case["case_id"]: dict(
                            complete=self.p(f"complete_{case['case_id']}_LOCAL_ONLY.json"),
                            dispatch={role: self.p(f"dispatch_{case['case_id']}_{role}_LOCAL_ONLY.json")
                                      for role in STOPPABLE_ROLES + (GUARD_ROLE,)},
                            child={role: self.p(f"child_{case['case_id']}_{role}_LOCAL_ONLY.json")
                                   for role in STOPPABLE_ROLES + (GUARD_ROLE,)},
                            **{k: spec["paths"][k] for k in case_io.FRESH_PATHS})
                            for case, spec in zip(self.c["cases"], self.specs)})

        def transition(self, stage, **facts):
            self.stage, self.last_facts = stage, facts
            self.seq += 1
            entry = dict(sequence=self.seq, utc=vendor.utc_now(), stage=stage, controller=self.own,
                         case_id=self.case_id, facts=facts)
            self.best_effort(lambda: self._append_journal(entry))
            self.best_effort(lambda: vendor.write_atomic(self.p(STATE_NAME), dict(
                entry, schema=SCHEMA_STATE, plan_sha256=self.c["plan_sha256"], gpu_uuid=self.c["gpu_uuid"],
                thread_id=self.c["thread_id"], role=None if self.child_label is None else role_of(self.child_label),
                owned_child=self.child_birth, owned_child_label=self.child_label, guard=self.guard_birth,
                model=self.model_birth, guard_dispatched_cases=list(self.dispatched_cases),
                completed_cases=list(self.completed_cases), completion_claimed=stage == "pipeline_complete",
                notifications=self.receipts[-32:], paths=self.fixed_paths(), storage_errors=self.storage_errors,
                note="observer state only; it grants nothing and is never evidence of physical completion")))

        def tell(self, kind, detail=""):
            """Queue one paths-only follow-up. Never raises; acceptance by the queue is not delivery."""
            receipt = self.notify(kind, detail)
            self.receipts.append(dict(utc=vendor.utc_now(), kind=kind, number=self.notifications,
                                      status=receipt.get("status"), queue_succeeded=receipt.get("queue_succeeded"),
                                      delivery_verified=False))
            return receipt

        def message(self, kind, alert_path):
            text = (f"Automated tripled-rain pipeline: {kind}. Stage: {self.stage}. Case: {self.case_id}. "
                    f"Guards dispatched: {', '.join(self.dispatched_cases) or 'none'}; verified complete: "
                    f"{', '.join(self.completed_cases) or 'none'}. Read {alert_path} and {self.p(STATE_NAME)}; "
                    f"all evidence stays local under {self.dir}. The pipeline sent no signal to any model or guard. ")
            paths = self.comparisons.get(COMPARISON_HIGHER if kind == "pipeline_complete" else COMPARISON_CURRENT)
            if kind in ("current_complete_comparison_recorded", "pipeline_complete") and paths:
                text += (f"Export comparison receipts (paths only, no data in this message): {paths['json']}, "
                         f"{paths['csv']}, {paths['md']}. Independently verify the guard receipts, native results and "
                         "the comparison arithmetic from the native metadata before reporting to the user, and keep "
                         "the source-version qualification recorded in the receipt. This is a bookkeeping comparison, "
                         "not a causal or scientific validation claim. ")
                if kind == "pipeline_complete":
                    return text + "Both higher-rain scenarios report genuine completion; nothing further is dispatched."
                return text + ("The pipeline now proceeds automatically to the two serial higher-rain scenarios "
                               "under their per-event guards; no approval is awaited and no delivery is assumed.")
            if kind.endswith("_complete_verified"):
                return text + ("Its per-event guard and native result report all four events complete with both "
                               "births gone; verify independently before telling the user. The pipeline proceeds "
                               "to the next declared stage automatically.")
            if kind.startswith("observer_expired"):
                return text + ("The observer's own bound expired. This is NOT a completion or failure finding and "
                               "nothing was stopped or killed; any guard still owns its model. Inspect the actual "
                               "process state and retained receipts, then report.")
            if kind.endswith("_held_by_guard"):
                return text + ("A guard records a hold or violation. A held model is incomplete, not failed and not "
                               "finished; its memory is preserved by its guard. Report the concrete cause. Do not "
                               "resume, kill, restart or change limits without the user's instruction. Nothing "
                               "further is dispatched.")
            return text + ("Verify the actual process state independently and report the outcome and concrete cause "
                           "to the user. Nothing further is dispatched and nothing is recovered automatically: do not "
                           "restart, rerun, alter controls or launch anything without Root/user approval. Failed "
                           "attempts and their evidence are retained; do not delete them.")

        # -- the only signal path -------------------------------------------------------------------
        def stop_owned_child(self):
            """Terminate ONLY an unreaped pipeline-owned preflight/validation helper. Never a guard or model."""
            child = self.child
            if child is None or role_of(self.child_label) not in STOPPABLE_ROLES or child.poll() is not None:
                return
            for sig in (signal.SIGTERM, signal.SIGKILL):
                now = vendor.birth(child.pid)
                if now is None or self.child_birth["start_ticks"] is None \
                        or now["start_ticks"] != self.child_birth["start_ticks"]:
                    return  # identity not provable: no signal
                try:
                    os.killpg(child.pid, sig)
                except (ProcessLookupError, PermissionError):
                    pass
                try:
                    child.wait(timeout=OWNED_STOP_WAIT_S)
                    return
                except subprocess.TimeoutExpired:
                    continue

        # -- stage 1: observe the existing run ------------------------------------------------------
        def wait_current(self):
            cur = self.c["current"]
            started = time.monotonic()
            lost_since = errors_since = None
            self.transition("waiting_for_current", guard=cur["guard"], model=cur["model"],
                            wait_limit_s=cur["wait_limit_s"])
            while True:
                self.check_stop()
                now = time.monotonic()
                o = observe_current(self.c, vendor)
                errors_since = None if o["readable"] else (now if errors_since is None else errors_since)
                lost_since = None if o["guard_present"] and o["model_present"] else (
                    now if lost_since is None else lost_since)
                o.update(waited_s=now - started, wait_limit_s=cur["wait_limit_s"], settle_s=cur["settle_s"],
                         error_for_s=0.0 if errors_since is None else now - errors_since,
                         lost_for_s=0.0 if lost_since is None else now - lost_since)
                verdict = classify_current(o)
                if verdict == "receipt":
                    break
                if verdict is not None:
                    kind, expired = verdict
                    raise Stop(kind, json.dumps(o, sort_keys=True, default=str)[:1200],
                               vendor.EXIT_EXPIRED if expired else vendor.EXIT_STOPPED)
                self.sleep(self.poll)
            problems, facts = evaluate_run(vendor, self.binding, current_expect(self.c), cur["guard_exit_path"],
                                           "existing west-water-east-water run")
            self.require_complete("current", problems, facts)
            deadline = time.monotonic() + cur["settle_s"]
            while vendor.birth_present(cur["model"]) or vendor.birth_present(cur["guard"]):
                if time.monotonic() >= deadline:
                    raise Stop("current_births_still_present_after_accepted_receipt",
                               "the model or guard birth is still present; nothing is launched and nothing is signalled")
                self.sleep(min(1.0, self.poll))
            self.verify_sources("accepting the existing run")
            self.exclusive(CURRENT_ACCEPTED_NAME, dict(
                public(facts), utc=vendor.utc_now(), accepted_event_ids=list(EVENT_IDS), both_births_gone=True,
                covers_full_prefix=True, signals_sent_by_pipeline=0,
                completion_authority="the per-event guard and the native result; this observer only verified them"),
                "acceptance of the existing run")
            self.transition("current_complete_and_gone", acceptance=self.p(CURRENT_ACCEPTED_NAME))
            return facts

        def require_complete(self, name, problems, facts):
            """Classify a non-accepted terminal state; raise Stop. Returns only for a genuine completion."""
            flat = case_io.flatten(problems)
            if not flat:
                return
            detail = "; ".join(flat)[:1500]
            if problems.get("unreadable"):
                raise Stop(name + "_outcome_unreadable", detail)
            if facts is not None and facts["hold"] is not None:
                # Terminal guard receipts may contain final_clock violations
                # after an exception/crash. They do not establish a live hold.
                detail = f"terminal model_exit_code={facts.get('model_exit_code')}; {facts['hold']} | {detail}"
            for group, kind in (("guard", "_guard_receipt_not_accepted"), ("launch", "_guard_receipt_not_accepted"),
                                ("native", "_native_result_not_accepted"), ("clock", "_event_clocks_not_accepted")):
                if problems.get(group):
                    raise Stop(name + kind, detail)
            raise Stop(name + "_water_export_accounting_not_accepted", detail)

        # -- stage 2 / 4: exact export comparison ---------------------------------------------------
        def compare(self, name, subject, baseline):
            try:
                doc = comparison_document(name, subject, baseline, self.binding["unit"])
            except (ValueError, KeyError, TypeError) as exc:
                raise Stop("export_comparison_failed", f"{name}: {type(exc).__name__}: {exc}"[:500]) from None
            paths = self.fixed_paths()["comparisons"][name]
            try:
                vendor.write_exclusive(paths["json"], doc)
                write_text_exclusive(paths["csv"], comparison_csv(doc))
                write_text_exclusive(paths["md"], comparison_markdown(doc))
            except FileExistsError:
                raise Stop("duplicate_dispatch_refused", f"comparison {name} already exists") from None
            except OSError as exc:
                raise Stop("receipt_unwritable", f"comparison {name}: {exc}"[:300]) from None
            self.comparisons[name] = paths
            self.transition("comparison_recorded", name=name, paths=paths)
            return paths

        def baseline_facts(self):
            problems, facts = authenticate_baseline(self.c, vendor)
            if problems:
                raise Stop("null_baseline_not_authenticated", "; ".join(problems)[:1500])
            return facts

        # -- stage 3: one higher-rain case ----------------------------------------------------------
        def helper_stage(self, timeout_s=None):
            env = dict(PATH=os.path.dirname(self.c["python"]) + ":/usr/bin:/bin", PYTHONDONTWRITEBYTECODE="1",
                       LC_ALL="C.UTF-8")
            return dict(environment=env, cwd=self.dir, timeout_s=timeout_s)

        def require_fresh(self, spec, names):
            stale = [spec["paths"][k] for k in names if os.path.lexists(spec["paths"][k])]
            if stale:
                raise Stop("case_output_already_exists", "exclusive fresh paths required: " + "; ".join(stale))

        def require_predecessor(self, spec):
            problems, _ = case_io.check_predecessor(spec, vendor)
            if problems:
                raise Stop("predecessor_not_complete_and_gone", "; ".join(problems)[:1500])

        def run_case(self, index):
            case, spec = self.c["cases"][index], self.specs[index]
            cid, paths = case["case_id"], spec["paths"]
            self.case_id, self.guard_birth, self.model_birth = cid, None, None
            self.verify_sources(cid + " preflight")
            self.require_predecessor(spec)
            self.require_fresh(spec, case_io.FRESH_PATHS)
            gate = self.wait_gpu_idle(cid + "_preflight")
            self.run_owned(cid + "_preflight", helper_command(self.c, spec, "checkpoint"),
                           self.helper_stage(case["preflight_timeout_s"]),
                           dict(case_id=cid, gpu_gate=gate, kind="checkpoint_only_no_transport",
                                spec_sha256=spec["spec_sha256"]))
            record_path = os.path.join(paths["preflight_run"], "model", "checkpoint_only.json")
            try:
                record, record_sha = vendor.read_json(record_path)
            except (OSError, ValueError) as exc:
                raise Stop(cid + "_preflight_record_unreadable", f"{type(exc).__name__}: {exc}"[:300]) from None
            problems = vendor.checkpoint_only_problems(record, lock_sha256=spec["lock"]["sha256"])
            if problems:
                raise Stop(cid + "_preflight_record_not_accepted", "; ".join(problems))
            self.transition(cid + "_preflight_accepted", checkpoint_only_path=record_path, checkpoint_only_sha256=record_sha)

            self.verify_sources(cid + " validation")
            self.require_fresh(spec, case_io.FRESH_PATHS[1:])
            self.run_owned(cid + "_validation", helper_command(self.c, spec, "validate", record_sha),
                           self.helper_stage(case["validation_timeout_s"]),
                           dict(case_id=cid, checkpoint_only_sha256=record_sha, spec_sha256=spec["spec_sha256"]))
            try:
                receipt, receipt_sha = vendor.read_json(paths["validation_receipt"])
                unchanged = vendor.read_json(record_path)[1] == record_sha
            except (OSError, ValueError) as exc:
                raise Stop(cid + "_validation_receipt_unreadable", f"{type(exc).__name__}: {exc}"[:300]) from None
            problems = case_io.validation_receipt_problems(receipt, spec, checkpoint_only_sha256=record_sha)
            if not unchanged:
                problems.append("the checkpoint-only record changed after its acceptance")
            if problems:
                raise Stop(cid + "_validation_receipt_not_accepted", "; ".join(problems)[:1500])
            validation = dict(receipt_path=paths["validation_receipt"], receipt_sha256=receipt_sha,
                              checkpoint_only_sha256=record_sha, checkpoint=receipt["checkpoint"])
            self.transition(cid + "_validation_accepted", **validation)

            self.verify_sources(cid + " guard launch")
            self.require_predecessor(spec)
            self.require_fresh(spec, case_io.FRESH_PATHS[2:])
            command, label = guard_command(self.c, case), f"{cid}_{GUARD_ROLE}"
            gate = self.wait_gpu_idle(label)
            dispatch_name = f"dispatch_{label}_LOCAL_ONLY.json"
            self.exclusive(dispatch_name, dict(
                label=label, case_id=cid, command=command, utc=vendor.utc_now(), controller=self.own, gpu_gate=gate,
                validation=validation, guard_config=case["guard_config"], spec=case["spec"],
                policy="unchanged per-event guard, spawn mode; forty hours per event; the guard alone owns production"),
                label)
            started = time.monotonic()
            logs = self.spawn(label, command, self.helper_stage())
            self.dispatched = True
            self.dispatched_cases.append(cid)
            self.guard_birth = dict(self.child_birth)
            self.transition(cid + "_guard_running", guard=self.guard_birth, command=command, raw_output=logs,
                            run_dir=paths["production_run"], monitor_limit_s=case["monitor_limit_s"])
            code, launched = self.watch_guard(case, spec, started)
            record = self._child_record(label, logs, started, None)
            self.transition(cid + "_guard_exited", child=record, model_launch_observed=launched)
            return self.verify_case(index, code, launched, validation, self.p(dispatch_name))

        def watch_guard(self, case, spec, started):
            """Observe only. The guard is never signalled; a hold, expiry or cancellation leaves it owning."""
            cid, paths, guard = case["case_id"], spec["paths"], self.child
            launch_path = os.path.join(paths["production_run"], "launch.json")
            failure_path = os.path.join(paths["production_run"], "model", "failure.json")
            launched = unconfirmed = False
            while True:
                code = guard.poll()
                if code is not None:
                    return code, launched
                self.check_stop()
                elapsed, hold = time.monotonic() - started, None
                try:
                    if not launched:
                        launch, _ = vendor.read_json(launch_path)
                        if vendor.identity_tuple(launch) is not None:
                            launched = True
                            self.model_birth = dict(pid=launch["pid"], start_ticks=launch["start_ticks"])
                            self.transition(cid + "_model_launched", model=self.model_birth, guard=self.guard_birth)
                        elif not unconfirmed and elapsed >= case["launch_confirm_s"]:
                            unconfirmed = True
                            self.transition(cid + "_launch_unconfirmed", guard=self.guard_birth)
                    else:
                        state, _ = vendor.read_json(paths["guard_state"])
                        hold = live_hold(state)
                except (OSError, ValueError):
                    pass  # an incomplete metadata read is retried on the next observation
                if os.path.lexists(failure_path):
                    raise Stop(cid + "_native_failure_recorded_before_guard_exit",
                               f"native failure evidence at {failure_path}; verify its diagnostics and guard "
                               "outcome independently; the guard and model were not signalled")
                if hold is not None and guard.poll() is None:
                    raise Stop(cid + "_held_by_guard", f"{hold}; see {paths['guard_state']}; the guard keeps "
                                                       "holding its model and was not signalled")
                if elapsed >= case["monitor_limit_s"]:
                    raise Stop("observer_expired_monitoring_" + cid,
                               "no terminal guard outcome within 4 x 40 h plus overhead; the guard still owns its "
                               "model and nothing was stopped", vendor.EXIT_EXPIRED)
                until = time.monotonic() + self.poll
                while self.stop_signal is None and time.monotonic() < until:
                    try:
                        guard.wait(timeout=min(1.0, self.poll))
                        break
                    except subprocess.TimeoutExpired:
                        pass

        def verify_case(self, index, code, launched, validation, dispatch_path):
            case, spec = self.c["cases"][index], self.specs[index]
            cid, paths = case["case_id"], spec["paths"]
            expect = dict(guard=(self.guard_birth["pid"], self.guard_birth["start_ticks"]), model=None,
                          run_dir=paths["production_run"], gpu_uuid=self.c["gpu_uuid"],
                          guard_config_sha256=case["guard_config"]["sha256"], lock_sha256=spec["lock"]["sha256"],
                          input_manifest_sha256=spec["inputs"]["sha256"], profile=spec["profile"],
                          scenario_kind=spec["kind"], holder_digest=spec["expected_initial"]["full_holder_digest_sha256"])
            problems, facts = evaluate_run(vendor, self.binding, expect, paths["guard_exit"],
                                           f"higher-rain {spec['kind']} case {cid}")
            if facts is not None and not facts["receipt_present"]:
                raise Stop(cid + ("_guard_exited_without_receipt" if launched else "_launch_refused_or_failed"),
                           f"guard exit code {code}; see {paths['guard_state']} and the raw guard output in {self.dir}")
            if code != 0:
                problems.setdefault("guard", []).append(f"guard process exit code is {code}")
            if facts is not None and facts["model"] is not None and vendor.birth_present(facts["model"]):
                problems.setdefault("launch", []).append("the completed model birth is still present")
            self.require_complete(cid, problems, facts)
            self.verify_sources(cid + " completion")
            self.model_birth = facts["model"]
            complete_name = f"complete_{cid}_LOCAL_ONLY.json"
            self.exclusive(complete_name, dict(
                public(facts), utc=vendor.utc_now(), case_id=cid, accepted_event_ids=list(EVENT_IDS),
                guard_exit_code=code, validation=validation, both_births_gone=True, signals_sent_by_pipeline=0,
                completion_authority="the per-event guard and the native result; this observer only verified them"),
                cid + " completion")
            self.completed_cases.append(cid)
            self.transition(cid + "_complete_verified", completion=self.p(complete_name))
            if index + 1 < len(self.specs):
                self.write_proof(self.specs[index + 1], facts, cid, dispatch_path)
            return facts

        def write_proof(self, successor, facts, cid, dispatch_path):
            """The successor's predecessor proof: births LEARNED from this guard's launch+exit receipts."""
            pred = successor["predecessor"]
            proof = dict({k: pred[k] for k in case_io.PREDECESSOR_BOUND}, schema=case_io.SCHEMA_PROOF,
                         completion_verified=True, case_id=cid, gpu_uuid=self.c["gpu_uuid"],
                         guard_policy=dict(GUARD_POLICY), guard=facts["guard"], model=facts["model"],
                         guard_exit_sha256=facts["guard_exit_sha256"], result_path=facts["result_path"],
                         result_sha256=facts["result_sha256"], launch_path=facts["launch_path"],
                         launch_sha256=facts["launch_sha256"], dispatch_receipt_path=dispatch_path,
                         dispatch_receipt_sha256=vendor.sha256_file(dispatch_path), plan_sha256=self.c["plan_sha256"],
                         utc=vendor.utc_now(),
                         note="grants nothing by itself: the helper re-reads and re-validates every bound receipt")
            try:
                vendor.write_exclusive(pred["proof_path"], proof)
            except FileExistsError:
                raise Stop("duplicate_dispatch_refused", "the predecessor proof already exists") from None
            except OSError as exc:
                raise Stop("receipt_unwritable", f"predecessor proof: {exc}"[:300]) from None
            self.transition(cid + "_predecessor_proof_written", path=pred["proof_path"])

        # -- lifecycle ------------------------------------------------------------------------------
        def arm(self):
            prior = prior_activity(self.dir)
            if prior:
                raise Refusal("this task directory was already armed or dispatched; nothing is repeated: "
                              + ", ".join(prior)[:800])
            changed = vendor.source_problems(self.c)
            if changed:
                raise Refusal("expected source/control hash differs: " + "; ".join(changed)[:1000])
            stale = existing_outputs(self.c, self.specs)
            if stale:
                raise Refusal("a case output already exists: " + "; ".join(stale)[:1000])
            problems, _ = authenticate_baseline(self.c, vendor)
            if problems:
                raise Refusal("the null baseline is not authenticated: " + "; ".join(problems)[:1200])
            cur = self.c["current"]
            try:
                vendor.write_exclusive(self.p(ARMED_NAME), dict(
                    utc=vendor.utc_now(), controller=self.own, plan_path=self.c["plan_path"],
                    plan_sha256=self.c["plan_sha256"], source_sha256=self.c["source_sha256"],
                    gpu_uuid=self.c["gpu_uuid"], thread_id=self.c["thread_id"],
                    current=dict(guard=cur["guard"], model=cur["model"], guard_present=vendor.birth_present(cur["guard"]),
                                 model_present=vendor.birth_present(cur["model"])),
                    bounds=dict(current_wait_s=cur["wait_limit_s"], poll_s=self.poll,
                                cases={c["case_id"]: dict(preflight_s=c["preflight_timeout_s"],
                                                          validation_s=c["validation_timeout_s"],
                                                          monitor_s=c["monitor_limit_s"]) for c in self.c["cases"]}),
                    paths=self.fixed_paths()))
            except FileExistsError:
                raise Refusal("this task directory was already armed") from None
            self.transition("armed")

        def stopped(self, kind, detail, code):
            """Every armed non-complete end: stop only an owned helper, record, notify. Never raises."""
            try:
                self.stop_owned_child()
            except Exception as exc:  # noqa: BLE001
                detail = f"{detail} | owned-helper cleanup error: {type(exc).__name__}: {exc}"
            guard_running = (self.child is not None and role_of(self.child_label) == GUARD_ROLE
                             and self.child.poll() is None)
            facts = dict(kind=kind, detail=str(detail)[:2000], exit_code=code, completion_claimed=False,
                         case_id=self.case_id, guard_dispatched_cases=list(self.dispatched_cases),
                         completed_cases=list(self.completed_cases), guard_left_running=guard_running,
                         guard=self.guard_birth, model=self.model_birth, owned_child=self.child_birth,
                         owned_child_label=self.child_label, previous_stage=self.stage,
                         previous_facts=self.last_facts, signals_sent_to_any_model_or_guard=0,
                         automatic_recovery=False)
            self.transition("stopped:" + kind, **facts)
            self.best_effort(lambda: vendor.write_atomic(self.p(TERMINAL_NAME), dict(facts, utc=vendor.utc_now())))
            self.tell(kind, detail)
            return code

        def run(self):
            try:
                self.arm()
            except (Refusal, vendor.Refusal) as exc:
                print(json.dumps(dict(status="refused", reason=str(exc)[:1000], dispatched=False)), flush=True)
                return vendor.EXIT_REFUSED
            try:
                current = self.wait_current()
                self.compare(COMPARISON_CURRENT, current, self.baseline_facts())
                self.tell("current_complete_comparison_recorded")  # then proceed: no approval is invented
                done = []
                for index, case in enumerate(self.c["cases"]):
                    done.append(self.run_case(index))
                    if index + 1 < len(self.c["cases"]):
                        self.tell(case["case_id"] + "_complete_verified")
                self.case_id = None
                self.compare(COMPARISON_HIGHER, done[0], done[1])
                self.transition("pipeline_complete", completed_cases=list(self.completed_cases),
                                comparisons=self.comparisons)
                self.best_effort(lambda: vendor.write_atomic(self.p(TERMINAL_NAME), dict(
                    utc=vendor.utc_now(), kind="pipeline_complete", exit_code=vendor.EXIT_COMPLETE,
                    completion_claimed=True, completed_cases=list(self.completed_cases),
                    comparisons=self.comparisons)))
                self.tell("pipeline_complete")
                return vendor.EXIT_COMPLETE
            except Cancelled as exc:
                return self.stopped("pipeline_cancelled", f"observer received {exc}; a running guard is preserved",
                                    vendor.EXIT_CANCELLED)
            except Stop as exc:
                return self.stopped(exc.kind, exc.detail, exc.exit_code)
            except Exception as exc:  # noqa: BLE001 - an observer fault is reported, never turned into an outcome
                return self.stopped("pipeline_exception", f"{type(exc).__name__}: {exc}"[:1000], vendor.EXIT_STOPPED)

    return Pipeline


def run_controller(plan, specs, vendor, *, install_signal_handlers=False, prepare=None):
    """One exclusive lease per task directory. ``prepare`` receives the controller (used by tests)."""
    try:
        lease = os.open(os.path.join(plan["task_dir"], LOCK_NAME),
                        os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    except OSError as exc:
        print(json.dumps(dict(status="refused", reason="lease unavailable: " + str(exc)[:200])), flush=True)
        return vendor.EXIT_REFUSED
    previous = {}
    try:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print(json.dumps(dict(status="refused", reason="another pipeline holds this lease")), flush=True)
            return vendor.EXIT_REFUSED
        controller = controller_class(vendor)(plan, specs)
        if prepare is not None:
            prepare(controller)
        if install_signal_handlers:
            for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
                previous[sig] = signal.signal(sig, lambda number, frame: controller.request_stop(number))
        return controller.run()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        os.close(lease)


def inspect(plan, specs, vendor, *, observe):
    """--check-only / --once: read-only. Writes nothing, dispatches nothing, signals nothing, notifies nothing."""
    cur = plan["current"]
    baseline_problems, baseline = authenticate_baseline(plan, vendor)
    report = dict(status="once" if observe else "check_only", armed=False, dispatched=False, notified=False,
                  wrote_nothing=True, changed_sources=vendor.source_problems(plan),
                  existing_outputs=existing_outputs(plan, specs), prior_activity=prior_activity(plan["task_dir"]),
                  baseline_problems=baseline_problems,
                  baseline_exports_exact=None if baseline is None else public(baseline).get("exports_exact"),
                  current_guard_present=vendor.birth_present(cur["guard"]),
                  current_model_present=vendor.birth_present(cur["model"]),
                  bounds=dict(current_wait_s=cur["wait_limit_s"], poll_s=plan["poll_s"],
                              case_monitor_s={c["case_id"]: c["monitor_limit_s"] for c in plan["cases"]}))
    if observe:
        o = observe_current(plan, vendor)
        o.update(waited_s=0.0, wait_limit_s=cur["wait_limit_s"], settle_s=cur["settle_s"], error_for_s=0.0,
                 lost_for_s=0.0)
        verdict = classify_current(o)
        report.update(current_observation=o, current_classification="waiting" if verdict is None else (
            verdict if verdict == "receipt" else verdict[0]))
        if verdict == "receipt":
            problems, facts = evaluate_run(vendor, plan["export_binding"], current_expect(plan),
                                           cur["guard_exit_path"], "existing west-water-east-water run")
            report.update(current_problems=case_io.flatten(problems),
                          current_exports_exact=None if facts is None else public(facts).get("exports_exact"))
    ready = not (report["changed_sources"] or report["existing_outputs"] or report["prior_activity"]
                 or baseline_problems)
    print(json.dumps(dict(report, ready_to_arm=ready), sort_keys=True, default=str), flush=True)
    return 0 if ready else vendor.EXIT_REFUSED


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__.split("\n\n")[0])
    parser.add_argument("--plan", required=True)
    parser.add_argument("--plan-sha256", required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check-only", action="store_true",
                       help="validate plan, specs, hashes, baseline and fresh outputs; write/dispatch/notify nothing")
    group.add_argument("--once", action="store_true",
                       help="--check-only plus ONE read-only observation of the existing run; nothing else")
    args = parser.parse_args(argv)
    try:
        plan, specs, vendor = load(args.plan, args.plan_sha256)
    except Refusal as exc:
        print(json.dumps(dict(status="refused", reason=str(exc)[:1000], dispatched=False)), flush=True)
        return 3
    if args.check_only or args.once:
        return inspect(plan, specs, vendor, observe=args.once)
    return run_controller(plan, specs, vendor, install_signal_handlers=True)


if __name__ == "__main__":
    raise SystemExit(main())
