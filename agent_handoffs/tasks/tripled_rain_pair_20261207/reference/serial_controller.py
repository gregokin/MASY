"""Serial successor observer/dispatcher: null-water-null-water after donor water2.

    python -B serial_controller.py --config <JSON> --config-sha256 <HEX> [--check-only]

Run A (the current donor water2 recovery) is only OBSERVED: its fixed guard
exit receipt, native result/failure metadata and /proc births are read. This
module never signals, attaches to, restarts or edits A, and never sends any
signal to a model process group or to the successor guard. The only processes
it may terminate are its own bounded helpers: the selected-GPU telemetry
query, the notification queue helper, and the observer-owned checkpoint-only
preflight / validation children.

After A is genuinely complete and both of its births are gone it dispatches,
exactly once and in series on the one selected GPU UUID:
  1. the declared checkpoint-only preflight (no transport),
  2. the declared validation helper, which must publish an accepted receipt,
  3. the unchanged per-event guard in spawn mode, which alone owns scenario B.
It then watches B to a terminal guard outcome and verifies native completion
before saying complete. It cannot grant completion or change timing/physics.
An observer bound that expires is reported as an expiry, never as an outcome.
Metadata JSON only is read (never arrays or raw simulation logs). Standard
library only.
"""
from __future__ import annotations

import argparse
import datetime
import errno
import fcntl
import hashlib
import json
import math
import os
import re
import signal
import stat
import subprocess
import time

SCHEMA_CONFIG = "masy.serial_successor.config.v1"
SCHEMA_STATE = "masy.serial_successor.state.v1"
SCHEMA_VALIDATION = "masy.null_successor.validation.v1"
SCHEMA_GUARD_EXIT = "masy.per_event_supervision.exit.v1"

EVENT_IDS = ("wind_1", "water_1", "wind_2", "water_2")
EVENT_TYPES = ("wind", "water", "wind", "water")
# The reviewed production guard policy: forty hours PER EVENT and the original resource limits.
GUARD_POLICY = dict(event_wall_s=144000, aggregate_cpu_soft_s=576000, aggregate_cpu_hard_s=576010,
                    rss_limit_bytes=6 << 30, driver_device_limit_mib=11136, per_log_limit_bytes=4 << 20)

MAX_CURRENT_WAIT_S = 48 * 3600
MAX_PREFLIGHT_S = 900
MAX_VALIDATION_S = 300
MAX_POLL_S = 30
MAX_SETTLE_S = 600
MAX_GPU_WAIT_S = 4 * 3600
MAX_OVERHEAD_S = 4 * 3600
MAX_LAUNCH_CONFIRM_S = 3600
MAX_GPU_IDLE_MIB = 64
GPU_QUERY_TIMEOUT_S = 10
NOTIFY_TIMEOUT_S = 45
NOTIFY_ATTEMPTS = 3
OWNED_STOP_WAIT_S = 10
OUTPUT_LIMIT_BYTES = 8 << 20
MAX_CONFIG_BYTES = 1 << 20
MAX_SOURCE_BYTES = 16 << 20
MAX_JSON_BYTES = 8 << 20
MAX_RESULT_BYTES = 64 << 20

EXIT_COMPLETE, EXIT_STOPPED, EXIT_REFUSED, EXIT_EXPIRED, EXIT_CANCELLED = 0, 2, 3, 4, 5
STOPPABLE = ("preflight", "validation")  # the only children this observer may ever signal
GUARD_LABEL = "successor_guard"
STATE_NAME = "state_LOCAL_ONLY.json"
JOURNAL_NAME = "transitions_LOCAL_ONLY.jsonl"
ARMED_NAME = "armed_LOCAL_ONLY.json"
TERMINAL_NAME = "terminal_LOCAL_ONLY.json"
LOCK_NAME = "controller.lock"

SELF_PATH = os.path.realpath(__file__)
ZERO_HEX = (0.0).hex()
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_DIGITS = re.compile(r"[0-9]{1,20}\Z")
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\Z")
_GPU = re.compile(r"GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\Z")
_TOKEN = re.compile(r"\{[a-z0-9_]+\}")
_KIND = re.compile(r"[^a-z0-9_]")

_TOP = ("schema", "task_dir", "thread_id", "codex", "nvidia_smi", "gpu_uuid", "gpu_idle_max_mib",
        "gpu_wait_limit_s", "poll_s", "event_ids", "source_sha256", "current", "preflight", "validation",
        "successor")
_CURRENT = ("guard", "model", "run_dir", "guard_exit_path", "guard_event_ids", "source_lock_sha256",
            "input_manifest_sha256", "covers_full_prefix", "initial_full_holder_digest_sha256", "wait_limit_s",
            "settle_s")
_PREFLIGHT = ("command", "cwd", "environment", "timeout_s", "checkpoint_only_path")
_VALIDATION = ("command", "cwd", "environment", "timeout_s", "receipt_path")
_SUCCESSOR = ("command", "cwd", "environment", "run_dir", "guard_config_path", "guard_state_path",
              "guard_exit_path", "source_lock_path", "input_manifest_path", "source_lock_sha256",
              "input_manifest_sha256", "runner_profile", "scenario_kind", "overhead_s", "launch_confirm_s")
_VALIDATION_TOKENS = ("{checkpoint_only_sha256}",)
_SUCCESSOR_TOKENS = ("{checkpoint_only_sha256}", "{validation_receipt}", "{validation_receipt_sha256}")


class Refusal(Exception):
    """Arming refused: nothing was dispatched, nothing was signalled, no notification is owed."""


class Stop(Exception):
    """An armed controller stops and notifies. No completion is claimed."""

    def __init__(self, kind, detail="", exit_code=EXIT_STOPPED):
        super().__init__(f"{kind}: {detail}")
        self.kind, self.detail, self.exit_code = kind, detail, exit_code


class Cancelled(Exception):
    """A termination signal reached the observer."""


# --- small helpers ---------------------------------------------------------------------------------

def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read_bounded(path, cap):
    """One regular non-symlink file under a byte cap."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, "not a regular file", path)
        if st.st_size > cap:
            raise OSError(errno.EFBIG, "file exceeds its read cap", path)
        parts, n = [], 0
        while True:
            data = os.read(fd, min(1 << 20, cap + 1 - n))
            if not data:
                break
            n += len(data)
            if n > cap:
                raise OSError(errno.EFBIG, "file grew beyond its read cap", path)
            parts.append(data)
        return b"".join(parts)
    finally:
        os.close(fd)


def sha256_file(path, cap=MAX_SOURCE_BYTES):
    return hashlib.sha256(read_bounded(path, cap)).hexdigest()


def _no_constant(name):
    raise ValueError("non-finite JSON constant: " + name)


def read_json(path, cap=MAX_JSON_BYTES):
    """(object, sha256) of one bounded JSON-object file; (None, None) when absent.

    Raises OSError/ValueError for anything unreadable, oversized, incomplete or non-finite."""
    try:
        raw = read_bounded(path, cap)
    except FileNotFoundError:
        return None, None
    doc = json.loads(raw, parse_constant=_no_constant)
    if type(doc) is not dict:
        raise ValueError("a JSON object is required: " + path)
    return doc, hashlib.sha256(raw).hexdigest()


def _dump(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=str) + "\n").encode()


def write_atomic(path, value):
    tmp = f"{path}.tmp.{os.getpid()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        os.write(fd, _dump(value))
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)


def write_exclusive(path, value):
    """Atomic AND exclusive: complete content appears at ``path`` or FileExistsError is raised."""
    tmp = f"{path}.new.{os.getpid()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        try:
            os.write(fd, _dump(value))
            os.fsync(fd)
        finally:
            os.close(fd)
        os.link(tmp, path)
    finally:
        os.unlink(tmp)


def birth(pid):
    """/proc metadata of one PID, or None when no such process exists. Never signals."""
    try:
        with open(f"/proc/{int(pid)}/stat", "rb") as stream:
            fields = stream.read(4096).decode("latin-1").rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return dict(state=fields[0], ppid=int(fields[1]), start_ticks=fields[19])


def birth_present(identity):
    """True only for the SAME birth (PID and start ticks). A reused PID is a different, foreign process."""
    now = birth(identity["pid"])
    return now is not None and now["start_ticks"] == identity["start_ticks"]


def identity_tuple(doc):
    if type(doc) is not dict or type(doc.get("pid")) is not int or type(doc.get("start_ticks")) is not str:
        return None
    return doc["pid"], doc["start_ticks"]


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


# --- completion gates (pure) -----------------------------------------------------------------------

def guard_receipt_problems(receipt, *, guard, model, run_dir, guard_event_ids, gpu_uuid=None, mode=None,
                           policy=None, guard_config_sha256=None):
    """Why a per-event guard exit receipt is NOT an accepted genuine completion. Empty means accepted.

    ``guard``/``model`` are expected (pid, start_ticks) births; ``model`` None skips that comparison."""
    if type(receipt) is not dict:
        return ["guard exit receipt is not a JSON object"]
    out = []
    if receipt.get("schema") != SCHEMA_GUARD_EXIT:
        out.append("guard exit schema differs")
    for key in ("success", "complete", "physical_completion_claimed", "sources_unchanged_at_exit",
                "ownership_assumed"):
        if receipt.get(key) is not True:
            out.append(key + " is not true")
    if type(receipt.get("model_exit_code")) is not int or receipt["model_exit_code"] != 0:
        out.append("model exit code is not the integer 0")
    reaping = receipt.get("reaping")
    if type(reaping) is not dict or reaping.get("verified") is not True:
        out.append("reaping.verified is not true")
    if receipt.get("violations") != []:
        out.append("violations are recorded or unreadable")
    if receipt.get("hold_error") is not False or receipt.get("held_at_exit") is not False \
            or receipt.get("pause") is not None:
        out.append("the guard records a hold, pause or hold error")
    native = receipt.get("native_result")
    if type(native) is not dict or native.get("complete") is not True or native.get("physical_complete") is not True:
        out.append("the guard did not observe a complete native result")
    policy_doc = receipt.get("policy") if type(receipt.get("policy")) is dict else {}
    if policy_doc.get("event_ids") != list(guard_event_ids):
        out.append("guard event roster differs")
    if policy_doc.get("fixture") is not False:
        out.append("only a production guard receipt is accepted")
    for key, value in (policy or {}).items():
        if type(policy_doc.get(key)) is not int or policy_doc[key] != value:
            out.append(f"guard policy {key} differs from the original limit")
    supervisor = receipt.get("supervisor")
    if identity_tuple(supervisor) is None or identity_tuple(supervisor) != tuple(guard):
        out.append("guard PID/start identity differs")
    if identity_tuple(receipt.get("model")) is None or (model is not None
                                                        and identity_tuple(receipt["model"]) != tuple(model)):
        out.append("model PID/start identity differs")
    if receipt.get("run_dir") != run_dir:
        out.append("guard run directory differs")
    if gpu_uuid is not None and receipt.get("gpu_uuid") != gpu_uuid:
        out.append("guard device differs from the selected GPU UUID")
    if mode is not None and receipt.get("mode") != mode:
        out.append("guard mode differs")
    if guard_config_sha256 is not None and (type(supervisor) is not dict
                                            or supervisor.get("config_sha256") != guard_config_sha256):
        out.append("guard configuration hash differs from the accepted one")
    return out


def native_result_problems(result, *, lock_sha256, input_sha256, covers_full_prefix, profile=None,
                           scenario_kind=None, holder_digest=None, full_history=False):
    """Why a native result is NOT the exact four-event physical completion. Empty means accepted.

    ``covers_full_prefix`` is the TRUTHFUL expected value: False for a recovery whose sediment
    accounting epoch starts at its restored boundary, True for an original full run."""
    if type(result) is not dict:
        return ["native result is not a JSON object"]
    out = []
    for key in ("complete", "physical_complete") + (("movie_history_complete",) if full_history else ()):
        if result.get(key) is not True:
            out.append("native " + key + " is not true")
    if "verification_failure" in result:
        out.append("native result records a verification failure")
    rows = result.get("accepted_events")
    if type(rows) is not list or any(type(row) is not dict for row in rows) \
            or [row.get("event_id") for row in rows] != list(EVENT_IDS):
        out.append("accepted events are not exactly wind_1, water_1, wind_2, water_2 in order")
    elif [row.get("event_type") for row in rows] != list(EVENT_TYPES):
        out.append("accepted event types are not wind, water, wind, water")
    if result.get("input_manifest_sha256") != input_sha256:
        out.append("input manifest hash differs")
    lock = result.get("source_lock")
    if type(lock) is not dict or lock.get("lock_sha256") != lock_sha256:
        out.append("source lock hash differs")
    budget = result.get("sediment_budget")
    if type(budget) is not dict:
        out.append("sediment budget is absent")
    else:
        residual, bound = budget.get("residual_by_class_kg"), budget.get("summed_native_bound_kg")
        try:
            epoch = float.fromhex(budget.get("epoch_start_s_hex"))
        except (TypeError, ValueError):
            epoch = None
        if budget.get("closes_within_native_bounds") is not True:
            out.append("sediment budget does not close within native bounds")
        if not (_finite(bound) and bound >= 0 and type(residual) is list and residual
                and all(_finite(v) and abs(v) <= bound for v in residual)):
            out.append("sediment residuals are absent, non-finite or exceed the summed native bound")
        if epoch is None or not math.isfinite(epoch) or epoch < 0:
            out.append("accounting epoch start is absent or invalid")
        if budget.get("covers_full_prefix") is not covers_full_prefix \
                or result.get("prefix_accounting_complete") is not covers_full_prefix:
            out.append(f"prefix coverage differs from the truthful expected {covers_full_prefix}")
        elif covers_full_prefix and epoch != 0.0:
            out.append("a full-prefix budget must start its epoch at time zero")
    if profile is not None and result.get("profile") != profile:
        out.append("runner profile differs")
    if scenario_kind is not None and result.get("scenario_kind") != scenario_kind:
        out.append("scenario kind differs")
    if holder_digest is not None:
        digest = result.get("initial_full_holder_digest")
        if type(digest) is not dict or digest.get("sha256") != holder_digest:
            out.append("initial full-holder digest differs")
    if full_history and result.get("plants") is not False:
        out.append("the successor must record no plants")
    return out


def checkpoint_only_problems(doc, *, lock_sha256):
    """The preflight must be a native clock-zero initialization holder with no physical event."""
    if type(doc) is not dict:
        return ["checkpoint-only record is absent or not a JSON object"]
    out = []
    if doc.get("physical_event_executed") is not False:
        out.append("a physical event was executed or its absence is not recorded")
    if type(doc.get("next_event_index")) is not int or doc["next_event_index"] != 0 or doc.get("next_event") != EVENT_IDS[0]:
        out.append("next cursor is not index 0 / wind_1")
    if doc.get("time_s_hex") != ZERO_HEX:
        out.append("native time is not exactly zero")
    if doc.get("source_lock_sha256") != lock_sha256:
        out.append("source lock hash differs from the successor lock")
    epoch = doc.get("epoch")
    if type(epoch) is not dict or epoch.get("kind") != "original" or epoch.get("prefix_accounting_complete") is not True:
        out.append("the holder is not an original clock-zero initialization (a restored/migrated epoch is refused)")
    return out


def validation_problems(doc, *, lock_sha256, input_sha256, profile, checkpoint_only_sha256, holder_digest=None):
    """Why the validation helper's receipt does NOT admit the successor. Empty means admitted."""
    if type(doc) is not dict:
        return ["validation receipt is absent or not a JSON object"]
    out = []
    if doc.get("schema") != SCHEMA_VALIDATION:
        out.append("validation schema differs")
    for key in ("accepted", "initial_full_holder_digest_bitwise_equal", "soil_config_equal", "domain_equal",
                "forcing_equal"):
        if doc.get(key) is not True:
            out.append(key + " is not true")
    if doc.get("physical_event_executed") is not False:
        out.append("a physical event was executed or its absence is not recorded")
    if type(doc.get("next_event_index")) is not int or doc["next_event_index"] != 0 or doc.get("next_event") != EVENT_IDS[0]:
        out.append("next cursor is not index 0 / wind_1")
    if doc.get("time_s_hex") != ZERO_HEX:
        out.append("native time is not exactly zero")
    digest, original = doc.get("initial_full_holder_digest_sha256"), doc.get("original_initial_full_holder_digest_sha256")
    if type(digest) is not str or _HEX.fullmatch(digest) is None or digest != original:
        out.append("initial full-holder digest is absent or differs from the original")
    elif holder_digest is not None and digest != holder_digest:
        out.append("initial full-holder digest differs from the configured original")
    if doc.get("source_lock_sha256") != lock_sha256:
        out.append("source lock hash differs from the successor lock")
    if doc.get("input_manifest_sha256") != input_sha256:
        out.append("input manifest hash differs from the successor inputs")
    if doc.get("runner_profile") != profile:
        out.append("runner profile differs")
    if doc.get("checkpoint_only_sha256") != checkpoint_only_sha256:
        out.append("receipt is not bound to this controller's observed checkpoint-only record")
    return out


# --- configuration ---------------------------------------------------------------------------------

def _keys(doc, keys, name):
    if type(doc) is not dict or set(doc) != set(keys):
        found = set(doc) if type(doc) is dict else set()
        raise Refusal("%s keys must be exactly the declared set; missing=%s unexpected=%s"
                      % (name, sorted(set(keys) - found), sorted(found - set(keys))))


def _path(value, name):
    if type(value) is not str or "\0" in value or not os.path.isabs(value) or os.path.normpath(value) != value:
        raise Refusal(f"{name} must be a canonical absolute path")
    return value


def _sha(value, name):
    if type(value) is not str or _HEX.fullmatch(value) is None:
        raise Refusal(f"{name} must be a lowercase SHA-256")
    return value


def _number(value, name, upper):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= upper:
        raise Refusal(f"{name} must be a positive number no greater than {upper}")
    return value


def _text(value, name):
    if type(value) is not str or not 0 < len(value) <= 200 or not value.isascii() or "\0" in value:
        raise Refusal(f"{name} must be a short non-empty ASCII string")
    return value


def _identity(value, name):
    _keys(value, ("pid", "start_ticks"), name)
    if type(value["pid"]) is not int or value["pid"] <= 1 or value["pid"] == os.getpid():
        raise Refusal(f"{name}.pid must be an explicit foreign PID")
    if type(value["start_ticks"]) is not str or _DIGITS.fullmatch(value["start_ticks"]) is None:
        raise Refusal(f"{name}.start_ticks must be the decimal start-ticks string")
    return dict(value)


def _command(value, name, tokens, pinned):
    if type(value) is not list or not 1 <= len(value) <= 256 or any(type(v) is not str or not v or "\0" in v for v in value):
        raise Refusal(f"{name} must be an explicit non-empty string array")
    _path(value[0], name + "[0]")
    for argument in value:
        for token in _TOKEN.findall(argument):
            if token not in tokens:
                raise Refusal(f"{name} contains the unsupported token {token}")
        if argument.endswith(".py") and os.path.isabs(argument) and argument not in pinned:
            raise Refusal(f"{name} names a script that is not hash-pinned in source_sha256: {argument}")
    return list(value)


def _stage(doc, keys, name, tokens, pinned, uuid, timeout_cap=None):
    _keys(doc, keys, name)
    out = dict(command=_command(doc["command"], name + ".command", tokens, pinned), cwd=_path(doc["cwd"], name + ".cwd"))
    env = doc["environment"]
    if type(env) is not dict or len(env) > 64 or any(type(k) is not str or type(v) is not str or not k
                                                     or "\0" in k + v or "=" in k for k, v in env.items()):
        raise Refusal(f"{name}.environment must be an explicit string dictionary")
    if env.get("CUDA_VISIBLE_DEVICES", uuid) != uuid:
        raise Refusal(f"{name}.environment selects a device other than the one selected GPU UUID")
    out["environment"] = dict(env)
    if timeout_cap is not None:
        out["timeout_s"] = _number(doc["timeout_s"], name + ".timeout_s", timeout_cap)
    return out


def build_config(doc, *, config_path, config_sha256):
    """Strictly validate the Root-written acceptance/config. Nothing here touches a process."""
    _keys(doc, _TOP, "configuration")
    if doc["schema"] != SCHEMA_CONFIG:
        raise Refusal("configuration schema differs")
    c = dict(config_path=_path(config_path, "config path"), config_sha256=_sha(config_sha256, "config sha256"))
    c["task_dir"] = task = _path(doc["task_dir"], "task_dir")
    try:
        st = os.stat(task)
    except OSError:
        raise Refusal("task_dir does not exist") from None
    if not stat.S_ISDIR(st.st_mode) or os.path.realpath(task) != task or st.st_uid != os.geteuid() or st.st_mode & 0o022:
        raise Refusal("task_dir must be a canonical own directory not writable by group/other")
    if type(doc["thread_id"]) is not str or _UUID.fullmatch(doc["thread_id"]) is None:
        raise Refusal("thread_id must be the existing thread UUID")
    c["thread_id"] = doc["thread_id"]
    c["codex"], c["nvidia_smi"] = _path(doc["codex"], "codex"), _path(doc["nvidia_smi"], "nvidia_smi")
    if type(doc["gpu_uuid"]) is not str or _GPU.fullmatch(doc["gpu_uuid"]) is None:
        raise Refusal("gpu_uuid must be one physical GPU UUID")
    c["gpu_uuid"] = uuid = doc["gpu_uuid"]
    if type(doc["gpu_idle_max_mib"]) is not int or not 0 < doc["gpu_idle_max_mib"] <= MAX_GPU_IDLE_MIB:
        raise Refusal(f"gpu_idle_max_mib must be an integer in 1..{MAX_GPU_IDLE_MIB}")
    c["gpu_idle_max_mib"] = doc["gpu_idle_max_mib"]
    c["gpu_wait_limit_s"] = _number(doc["gpu_wait_limit_s"], "gpu_wait_limit_s", MAX_GPU_WAIT_S)
    c["poll_s"] = _number(doc["poll_s"], "poll_s", MAX_POLL_S)
    if doc["event_ids"] != list(EVENT_IDS):
        raise Refusal("event_ids must be exactly wind_1, water_1, wind_2, water_2 in order")
    sources = doc["source_sha256"]
    if type(sources) is not dict or not 0 < len(sources) <= 128:
        raise Refusal("source_sha256 must map 1..128 paths to SHA-256")
    for path, digest in sources.items():
        _path(path, "source_sha256 path")
        _sha(digest, "source_sha256 value")
    if SELF_PATH not in sources:
        raise Refusal("source_sha256 must pin this controller source: " + SELF_PATH)
    if sources.get(c["config_path"], config_sha256) != config_sha256:
        raise Refusal("source_sha256 contradicts the external configuration hash")
    c["source_sha256"] = {**sources, c["config_path"]: config_sha256}

    cur = doc["current"]
    _keys(cur, _CURRENT, "current")
    current = dict(guard=_identity(cur["guard"], "current.guard"), model=_identity(cur["model"], "current.model"),
                   run_dir=_path(cur["run_dir"], "current.run_dir"),
                   guard_exit_path=_path(cur["guard_exit_path"], "current.guard_exit_path"),
                   source_lock_sha256=_sha(cur["source_lock_sha256"], "current.source_lock_sha256"),
                   input_manifest_sha256=_sha(cur["input_manifest_sha256"], "current.input_manifest_sha256"),
                   wait_limit_s=_number(cur["wait_limit_s"], "current.wait_limit_s", MAX_CURRENT_WAIT_S),
                   settle_s=_number(cur["settle_s"], "current.settle_s", MAX_SETTLE_S))
    if current["guard"]["pid"] == current["model"]["pid"]:
        raise Refusal("current guard and model PIDs must differ")
    roster = cur["guard_event_ids"]
    if type(roster) is not list or not roster or tuple(roster) != EVENT_IDS[-len(roster):]:
        raise Refusal("current.guard_event_ids must be the ordered remaining events ending in water_2")
    current["guard_event_ids"] = list(roster)
    if type(cur["covers_full_prefix"]) is not bool:
        raise Refusal("current.covers_full_prefix must be the truthful boolean of run A's accounting epoch")
    current["covers_full_prefix"] = cur["covers_full_prefix"]
    digest = cur["initial_full_holder_digest_sha256"]
    current["initial_full_holder_digest_sha256"] = None if digest is None else _sha(
        digest, "current.initial_full_holder_digest_sha256")
    c["current"] = current

    c["preflight"] = pre = _stage(doc["preflight"], _PREFLIGHT, "preflight", (), sources, uuid, MAX_PREFLIGHT_S)
    pre["checkpoint_only_path"] = _path(doc["preflight"]["checkpoint_only_path"], "preflight.checkpoint_only_path")
    if "--checkpoint-only" not in pre["command"]:
        raise Refusal("preflight.command must be the declared --checkpoint-only invocation (no transport)")
    if any(v.startswith(("--restart-from", "--legacy-wind2-evidence")) for v in pre["command"]):
        raise Refusal("preflight.command must initialize natively at clock zero, not restore or migrate a checkpoint")
    c["validation"] = val = _stage(doc["validation"], _VALIDATION, "validation", _VALIDATION_TOKENS, sources, uuid,
                                   MAX_VALIDATION_S)
    val["receipt_path"] = _path(doc["validation"]["receipt_path"], "validation.receipt_path")
    c["successor"] = suc = _stage(doc["successor"], _SUCCESSOR, "successor", _SUCCESSOR_TOKENS, sources, uuid)
    raw = doc["successor"]
    for key in ("run_dir", "guard_config_path", "guard_state_path", "guard_exit_path", "source_lock_path",
                "input_manifest_path"):
        suc[key] = _path(raw[key], "successor." + key)
    for key in ("guard_config_path", "source_lock_path", "input_manifest_path"):
        if suc[key] not in sources:
            raise Refusal(f"successor.{key} must be hash-pinned in source_sha256")
    suc["source_lock_sha256"] = _sha(raw["source_lock_sha256"], "successor.source_lock_sha256")
    suc["input_manifest_sha256"] = _sha(raw["input_manifest_sha256"], "successor.input_manifest_sha256")
    suc["runner_profile"] = _text(raw["runner_profile"], "successor.runner_profile")
    suc["scenario_kind"] = _text(raw["scenario_kind"], "successor.scenario_kind")
    suc["overhead_s"] = _number(raw["overhead_s"], "successor.overhead_s", MAX_OVERHEAD_S)
    suc["launch_confirm_s"] = _number(raw["launch_confirm_s"], "successor.launch_confirm_s", MAX_LAUNCH_CONFIRM_S)
    suc["monitor_limit_s"] = len(EVENT_IDS) * GUARD_POLICY["event_wall_s"] + suc["overhead_s"]
    if suc["source_lock_sha256"] == current["source_lock_sha256"]:
        raise Refusal("the successor must use the new current source lock, not run A's lock")
    fresh = [pre["checkpoint_only_path"], val["receipt_path"], suc["run_dir"], suc["guard_state_path"],
             suc["guard_exit_path"]]
    old = [current["run_dir"], current["guard_exit_path"]]
    if len(set(fresh)) != len(fresh) or any(a == b or a.startswith(b + os.sep) or b.startswith(a + os.sep)
                                            for a in fresh for b in old):
        raise Refusal("successor/preflight/validation outputs must be distinct and outside run A's paths")
    return c


def load_config(path, expected_sha256):
    path = _path(path, "config path")
    _sha(expected_sha256, "config sha256")
    try:
        raw = read_bounded(path, MAX_CONFIG_BYTES)
        doc = json.loads(raw, parse_constant=_no_constant)
    except (OSError, ValueError) as exc:
        raise Refusal("configuration unreadable: " + str(exc)[:200]) from None
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise Refusal("configuration differs from its externally supplied SHA-256")
    return build_config(doc, config_path=path, config_sha256=expected_sha256)


def source_problems(cfg):
    out = []
    for path, digest in cfg["source_sha256"].items():
        try:
            actual = sha256_file(path)
        except OSError as exc:
            actual = "unreadable: " + str(exc)[:100]
        if actual != digest:
            out.append(path)
    return out


def existing_outputs(cfg, names):
    paths = dict(checkpoint_only=cfg["preflight"]["checkpoint_only_path"], validation_receipt=cfg["validation"]["receipt_path"],
                 successor_run_dir=cfg["successor"]["run_dir"], successor_guard_state=cfg["successor"]["guard_state_path"],
                 successor_guard_exit=cfg["successor"]["guard_exit_path"])
    return [paths[name] for name in names if os.path.lexists(paths[name])]


_ALL_OUTPUTS = ("checkpoint_only", "validation_receipt", "successor_run_dir", "successor_guard_state",
                "successor_guard_exit")
_SUCCESSOR_OUTPUTS = _ALL_OUTPUTS[2:]


# --- controller ------------------------------------------------------------------------------------

class Controller:
    """waiting_for_current -> preflight -> validation -> successor guard -> verified terminal outcome."""

    def __init__(self, cfg):
        self.c, self.dir = cfg, cfg["task_dir"]
        self.poll = min(float(cfg["poll_s"]), MAX_POLL_S)
        self.own = dict(pid=os.getpid(), start_ticks=birth(os.getpid())["start_ticks"])
        self.stop_signal = None
        self.child = self.child_birth = self.child_label = None
        self.stage, self.seq, self.notifications = "init", 0, 0
        self.dispatched = False  # the successor guard was started
        self.storage_errors = []
        self.pending_probe = None
        self.last_facts = {}

    def p(self, name):
        return os.path.join(self.dir, name)

    def request_stop(self, signum):
        """Signal-handler body: only records."""
        if self.stop_signal is None:
            self.stop_signal = int(signum)

    # -- bookkeeping --------------------------------------------------------------------------------
    def best_effort(self, action):
        """Small record failures are remembered; they never suppress a notification or abandon a guard."""
        try:
            action()
        except (OSError, ValueError, TypeError) as exc:
            if len(self.storage_errors) < 16:
                self.storage_errors.append(f"{type(exc).__name__}: {exc}"[:200])

    def _append_journal(self, entry):
        fd = os.open(self.p(JOURNAL_NAME), os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        try:
            os.write(fd, (json.dumps(entry, sort_keys=True, allow_nan=False, default=str) + "\n").encode())
        finally:
            os.close(fd)

    def transition(self, stage, **facts):
        self.stage, self.last_facts = stage, facts
        self.seq += 1
        entry = dict(sequence=self.seq, utc=utc_now(), stage=stage, controller=self.own, facts=facts)
        self.best_effort(lambda: self._append_journal(entry))
        self.best_effort(lambda: write_atomic(self.p(STATE_NAME), dict(
            entry, schema=SCHEMA_STATE, config_sha256=self.c["config_sha256"], gpu_uuid=self.c["gpu_uuid"],
            successor_guard_dispatched=self.dispatched, owned_child=self.child_birth, owned_child_label=self.child_label,
            completion_claimed=stage == "successor_complete_verified", storage_errors=self.storage_errors,
            note="observer state only; it grants nothing and is never evidence of physical completion")))

    def check_stop(self):
        if self.stop_signal is not None:
            raise Cancelled(signal.Signals(self.stop_signal).name)

    def sleep(self, seconds):
        until = time.monotonic() + min(float(seconds), MAX_POLL_S)
        while True:
            self.check_stop()
            remaining = until - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(1.0, remaining))

    def verify_sources(self, purpose):
        changed = source_problems(self.c)
        if changed:
            raise Stop("source_or_control_hash_changed", f"before {purpose}: " + "; ".join(changed)[:1000])

    def exclusive(self, name, value, purpose):
        """A run-owned receipt that must exist exactly once before the action it records."""
        try:
            write_exclusive(self.p(name), value)
        except FileExistsError:
            raise Stop("duplicate_dispatch_refused", f"{name} already exists; {purpose} is not repeated") from None
        except OSError as exc:
            raise Stop("receipt_unwritable", f"{name}: {exc}"[:300]) from None

    # -- notification -------------------------------------------------------------------------------
    def message(self, kind, alert_path):
        suc, cur = self.c["successor"], self.c["current"]
        text = (f"Automated serial successor controller (null-water-null-water after donor water2): {kind}. "
                f"Controller stage: {self.stage}. Successor guard dispatched: {'yes' if self.dispatched else 'no'}. "
                f"Read {alert_path} and {self.p(STATE_NAME)}; all evidence stays local under {self.dir}. "
                "The controller sent no signal to run A or to any model group. ")
        if kind == "successor_complete_verified":
            return text + (
                f"The per-event guard and the native result under {suc['run_dir']} report all four events complete; "
                "verify this independently before telling the user. Then prepare the requested movies and export "
                "comparison. Do NOT run the old comparison directly: run A's prefix accounting is a new epoch and "
                f"its water1 audit lives in the ORIGINAL run, not in {cur['run_dir']}. Combine the authenticated "
                "original water1 audit and the new water2 audit exactly once, splice A history only through the "
                "original wind2 and then the new water2, compare against B, and record the user's requested version "
                "difference. No unapproved A rerun and no new solver choice.")
        if kind in ("successor_guard_started", "successor_model_launched"):
            return text + ("Informational only: B is owned by its unchanged per-event guard (40 h per event). This "
                           "is not a completion claim. Tell the user B started; change nothing.")
        if kind.startswith("observer_expired"):
            return text + ("The observer's own bound expired. This is NOT a completion or failure finding and nothing "
                           "was stopped or killed. Inspect the actual process state and retained receipts, then report.")
        if kind == "successor_held_or_violation_observed":
            return text + ("The B guard state shows a hold, violation or hold error. A held model is incomplete, not "
                           "failed and not finished; its memory is preserved by the guard. Report the concrete cause "
                           "to the user. Do not resume, kill, restart or change limits without the user's instruction.")
        return text + (
            "Verify the actual process state independently and report the outcome and concrete cause to the user. "
            "Do not restart, rerun A, alter controls or physics, or launch anything without Root/user approval. "
            + (f"B's last accepted boundary checkpoint is retained under {suc['run_dir']}; do not delete it. "
               if self.dispatched else "No successor scenario was started. "))

    def _queue(self, command, stem, attempt):
        code, launch_error, reaped, timed_out = None, None, False, False
        handles = []
        try:
            try:
                for suffix in ("stdout", "stderr"):
                    handles.append(open(self.p(f"{stem}_{attempt:02d}.{suffix}"), "ab"))
            except OSError as exc:  # a full or unwritable directory must not suppress the queue attempt
                launch_error = "capture unavailable: " + str(exc)[:200]
            out, err = handles if len(handles) == 2 else (subprocess.DEVNULL, subprocess.DEVNULL)
            try:
                helper = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=err)
                try:
                    code = helper.wait(timeout=NOTIFY_TIMEOUT_S)
                    reaped = True
                except subprocess.TimeoutExpired:
                    timed_out = True
                    helper.terminate()  # only this queue helper
                    try:
                        helper.wait(timeout=5)
                        reaped = True
                    except subprocess.TimeoutExpired:
                        helper.kill()
                        try:
                            helper.wait(timeout=5)
                            reaped = True
                        except subprocess.TimeoutExpired:
                            pass
            except OSError as exc:
                launch_error = f"{type(exc).__name__}: {exc}"[:300]
        finally:
            for handle in handles:
                try:
                    handle.close()
                except OSError:
                    pass
        status = ("notification_outcome_unknown" if timed_out else
                  "followup_queued" if code == 0 else "notification_failed")
        return dict(utc=utc_now(), attempt=attempt, exit_code=code, reaped=reaped, timed_out=timed_out,
                    launch_error=launch_error, queue_succeeded=code == 0, status=status)

    def notify(self, kind, detail=""):
        """Queue one follow-up to the existing thread. Never raises; queue success is not delivery."""
        try:
            self.notifications += 1
            stem = "notification_%02d_%s" % (self.notifications, _KIND.sub("_", kind)[:60])
            alert_path = self.p(stem + "_alert_LOCAL_ONLY.json")
            alert = dict(utc=utc_now(), kind=kind, detail=str(detail)[:2000], stage=self.stage, facts=self.last_facts,
                         controller=self.own, successor_guard_dispatched=self.dispatched,
                         owned_child=self.child_birth, owned_child_label=self.child_label,
                         simulation_payloads_local=True, storage_errors=self.storage_errors)
            self.best_effort(lambda: write_atomic(alert_path, alert))
            command = [self.c["codex"], "queue", "--thread", self.c["thread_id"], "--message",
                       self.message(kind, alert_path), "--resume"]
            attempts = []
            for attempt in range(1, NOTIFY_ATTEMPTS + 1):
                attempts.append(self._queue(command, stem, attempt))
                if attempts[-1]["status"] != "notification_failed":
                    break  # no duplicate retry after success or an ambiguous timeout
                if attempt < NOTIFY_ATTEMPTS:
                    time.sleep(self.poll)
            receipt = dict(kind=kind, thread_id=self.c["thread_id"], command=command, attempts=attempts,
                           status=attempts[-1]["status"], queue_succeeded=attempts[-1]["queue_succeeded"],
                           delivery_verified=False,
                           note="queue acceptance is not delivery or consumption; no delivery receipt is claimed")
            self.best_effort(lambda: write_atomic(self.p(stem + "_receipt_LOCAL_ONLY.json"), receipt))
            self.best_effort(lambda: self._append_journal(dict(utc=utc_now(), notification=kind, status=receipt["status"])))
            return receipt
        except Exception as exc:  # noqa: BLE001 - a notification problem never changes control flow
            self.best_effort(lambda: self._append_journal(dict(utc=utc_now(), notification=kind,
                                                               error=f"{type(exc).__name__}: {exc}"[:300])))
            return dict(kind=kind, status="notification_failed", queue_succeeded=False)

    # -- selected GPU -------------------------------------------------------------------------------
    def gpu_probe(self):
        """One bounded query of ONLY the selected UUID. Any doubt is 'not idle'."""
        uuid = self.c["gpu_uuid"]
        if self.pending_probe is not None:
            if self.pending_probe.poll() is None:
                return dict(ok=False, idle=False, error="previous driver helper still pending; no new query launched")
            self.pending_probe = None
        try:
            probe = subprocess.Popen([self.c["nvidia_smi"], "--query-gpu=uuid,memory.used,utilization.gpu",
                                      "--format=csv,noheader,nounits", "--id=" + uuid], stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        except OSError as exc:
            return dict(ok=False, idle=False, error=f"{type(exc).__name__}: {exc}"[:200])
        try:
            out, err = probe.communicate(timeout=GPU_QUERY_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            try:
                probe.kill()  # ONLY this telemetry helper
            except ProcessLookupError:
                pass
            try:
                probe.communicate(timeout=2)
            except subprocess.TimeoutExpired:
                self.pending_probe = probe
            return dict(ok=False, idle=False, error="driver query timed out")
        rows = [line for line in out.splitlines() if line.strip()]
        cells = [cell.strip() for cell in rows[0].split(",")] if len(rows) == 1 else []
        if probe.returncode != 0 or len(cells) != 3 or cells[0] != uuid or not cells[1].isdigit() or not cells[2].isdigit():
            return dict(ok=False, idle=False, error=("driver query exit %s: %s" % (probe.returncode, (out + err)[:200])))
        memory, utilization = int(cells[1]), int(cells[2])
        return dict(ok=True, uuid=uuid, memory_used_mib=memory, utilization_pct=utilization,
                    idle=memory < self.c["gpu_idle_max_mib"] and utilization == 0)

    def wait_gpu_idle(self, purpose):
        """Fresh selected-UUID gate immediately before a dispatch. Bounded wait; never another device."""
        deadline, announced = time.monotonic() + self.c["gpu_wait_limit_s"], False
        while True:
            self.check_stop()
            reading = self.gpu_probe()
            if reading["idle"]:
                self.transition("gpu_gate_passed_for_" + purpose, reading=reading)
                return reading
            if not announced:
                announced = True
                self.transition("gpu_busy_waiting_for_" + purpose, reading=reading)
            if time.monotonic() >= deadline:
                raise Stop("gpu_not_idle_within_bound", f"{purpose} not dispatched; no other device is used: {reading}")
            self.sleep(self.poll)

    # -- owned children -----------------------------------------------------------------------------
    def spawn(self, label, command, spec):
        """Start one child in its own session with separate raw stdout/stderr, pinned to the selected GPU."""
        env = dict(spec["environment"], CUDA_VISIBLE_DEVICES=self.c["gpu_uuid"])
        paths = [self.p(f"{label}.{suffix}_LOCAL_ONLY.log") for suffix in ("stdout", "stderr")]
        fds = []
        try:
            for path in paths:
                fds.append(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600))
            child = subprocess.Popen(command, cwd=spec["cwd"], env=env, stdin=subprocess.DEVNULL, stdout=fds[0],
                                     stderr=fds[1], start_new_session=True)
        except (OSError, ValueError) as exc:
            raise Stop(label + "_launch_failed", f"{type(exc).__name__}: {exc}"[:300]) from None
        finally:
            for fd in fds:
                os.close(fd)
        now = birth(child.pid)
        self.child, self.child_label = child, label
        self.child_birth = dict(pid=child.pid, start_ticks=None if now is None else now["start_ticks"])
        return paths

    def stop_owned_child(self):
        """Terminate ONLY an unreaped observer-owned preflight/validation child. Never a guard or model."""
        child = self.child
        if child is None or self.child_label not in STOPPABLE or child.poll() is not None:
            return
        for sig in (signal.SIGTERM, signal.SIGKILL):
            now = birth(child.pid)
            if now is None or self.child_birth["start_ticks"] is None or now["start_ticks"] != self.child_birth["start_ticks"]:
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

    def _child_record(self, label, paths, started, stop_reason):
        child = self.child
        code = child.poll()
        sizes = {}
        for path in paths:
            try:
                sizes[path] = os.stat(path).st_size
            except OSError:
                sizes[path] = None
        record = dict(label=label, pid=self.child_birth["pid"], start_ticks=self.child_birth["start_ticks"],
                      exit_code=code, reaped=code is not None, stop_reason=stop_reason,
                      elapsed_s=round(time.monotonic() - started, 3), raw_output_bytes=sizes, utc_end=utc_now())
        self.best_effort(lambda: write_atomic(self.p(f"child_{label}_LOCAL_ONLY.json"), record))
        if code is not None:
            self.child = self.child_label = None
        return record

    def run_owned(self, label, command, spec, receipt):
        """Dispatch-once, bounded, reaped preflight/validation child. Nonzero or stopped is a Stop."""
        self.exclusive(f"dispatch_{label}_LOCAL_ONLY.json", dict(receipt, label=label, command=command, utc=utc_now(),
                                                                 controller=self.own), label)
        started = time.monotonic()
        paths = self.spawn(label, command, spec)
        self.transition(label + "_running", child=self.child_birth, raw_output=paths, timeout_s=spec["timeout_s"])
        reason = None
        while True:
            try:
                self.child.wait(timeout=min(1.0, self.poll))
                break
            except subprocess.TimeoutExpired:
                pass
            sizes = [os.stat(path).st_size if os.path.exists(path) else 0 for path in paths]
            if self.stop_signal is not None:
                reason = "cancelled"
            elif time.monotonic() - started > spec["timeout_s"]:
                reason = "timeout"
            elif max(sizes) > OUTPUT_LIMIT_BYTES:
                reason = "output_limit"
            if reason is not None:
                self.stop_owned_child()
                break
        record = self._child_record(label, paths, started, reason)
        self.transition(label + "_exited", child=record)
        if reason == "cancelled":
            raise Cancelled(signal.Signals(self.stop_signal).name)
        if reason is not None:
            raise Stop(f"{label}_{reason}", f"owned {label} child stopped; see {paths[1]}")
        if record["exit_code"] != 0:
            raise Stop(f"{label}_exited_nonzero", f"exit code {record['exit_code']}; see {paths[1]}")
        return record

    # -- stage 1: observe run A ---------------------------------------------------------------------
    def wait_current(self):
        cur = self.c["current"]
        failure_path = os.path.join(cur["run_dir"], "model", "failure.json")
        started = time.monotonic()
        lost_since = errors_since = None
        self.transition("waiting_for_current", guard=cur["guard"], model=cur["model"], wait_limit_s=cur["wait_limit_s"])
        while True:
            self.check_stop()
            now = time.monotonic()
            model_present, guard_present = birth_present(cur["model"]), birth_present(cur["guard"])
            receipt = receipt_sha = failure = None
            readable = True
            try:
                receipt, receipt_sha = read_json(cur["guard_exit_path"])
                failure, _ = read_json(failure_path)
                errors_since = None
            except (OSError, ValueError) as exc:
                readable = False
                errors_since = now if errors_since is None else errors_since
                if now - errors_since >= cur["settle_s"]:
                    raise Stop("current_monitoring_error", f"{type(exc).__name__}: {exc}"[:300]) from None
            if readable and receipt is not None:
                break
            if readable and failure is not None:
                raise Stop("current_native_failure_recorded", failure_path)
            if readable:
                if model_present and guard_present:
                    lost_since = None
                else:
                    lost_since = now if lost_since is None else lost_since
                    if now - lost_since >= cur["settle_s"] and not guard_present:
                        # Quiet, rain-off, a limit or exit alone is never completion: without the
                        # guard's own receipt run A is not accepted and nothing is launched.
                        raise Stop("current_supervision_lost_model_still_present" if model_present
                                   else "current_process_lost_without_guard_receipt", cur["guard_exit_path"])
            if now - started >= cur["wait_limit_s"]:
                raise Stop("observer_expired_waiting_for_current",
                           "run A produced no terminal guard receipt within the observer bound; nothing was stopped",
                           EXIT_EXPIRED)
            self.sleep(self.poll)

        problems = guard_receipt_problems(
            receipt, guard=(cur["guard"]["pid"], cur["guard"]["start_ticks"]),
            model=(cur["model"]["pid"], cur["model"]["start_ticks"]), run_dir=cur["run_dir"],
            guard_event_ids=cur["guard_event_ids"])
        if failure is not None:
            problems.append("a native failure record exists")
        if problems:
            raise Stop("current_failed_guard_receipt_not_accepted", "; ".join(problems)[:1500])
        result_path = os.path.join(cur["run_dir"], "model", "result.json")
        try:
            result, result_sha = read_json(result_path, MAX_RESULT_BYTES)
            launch, _ = read_json(os.path.join(cur["run_dir"], "launch.json"))
        except (OSError, ValueError) as exc:
            raise Stop("current_failed_native_result_not_accepted", f"{type(exc).__name__}: {exc}"[:300]) from None
        problems = native_result_problems(
            result, lock_sha256=cur["source_lock_sha256"], input_sha256=cur["input_manifest_sha256"],
            covers_full_prefix=cur["covers_full_prefix"], holder_digest=cur["initial_full_holder_digest_sha256"])
        if identity_tuple(launch) != (cur["model"]["pid"], cur["model"]["start_ticks"]):
            problems.append("run A launch receipt does not name the expected model birth")
        if problems:
            raise Stop("current_failed_native_result_not_accepted", "; ".join(problems)[:1500])
        deadline = time.monotonic() + cur["settle_s"]
        while birth_present(cur["model"]) or birth_present(cur["guard"]):
            if time.monotonic() >= deadline:
                raise Stop("current_births_still_present_after_accepted_receipt",
                           "run A's model or guard birth is still present; nothing is launched and nothing is signalled")
            self.sleep(min(1.0, self.poll))
        accepted = dict(utc=utc_now(), guard=cur["guard"], model=cur["model"], guard_exit_path=cur["guard_exit_path"],
                        guard_exit_sha256=receipt_sha, result_path=result_path, result_sha256=result_sha,
                        accepted_event_ids=list(EVENT_IDS), source_lock_sha256=cur["source_lock_sha256"],
                        input_manifest_sha256=cur["input_manifest_sha256"],
                        sediment_budget=dict(covers_full_prefix=result["sediment_budget"]["covers_full_prefix"],
                                             epoch_start_s_hex=result["sediment_budget"]["epoch_start_s_hex"],
                                             closes_within_native_bounds=True),
                        restart_epoch=result.get("restart_epoch"), both_births_gone=True,
                        earlier_events_replayed_by_controller=False, signals_sent_to_run_a=0)
        self.exclusive("current_accepted_LOCAL_ONLY.json", accepted, "run A acceptance")
        self.transition("current_complete_and_gone", acceptance=self.p("current_accepted_LOCAL_ONLY.json"))

    # -- stage 2/3: checkpoint-only preflight, then validation ---------------------------------------
    def run_preflight(self):
        pre, suc = self.c["preflight"], self.c["successor"]
        self.verify_sources("preflight")
        stale = existing_outputs(self.c, _ALL_OUTPUTS)
        if stale:
            raise Stop("preparation_output_already_exists", "; ".join(stale))
        gate = self.wait_gpu_idle("preflight")
        self.run_owned("preflight", list(pre["command"]), pre, dict(gpu_gate=gate, kind="checkpoint_only_no_transport"))
        try:
            doc, sha = read_json(pre["checkpoint_only_path"])
        except (OSError, ValueError) as exc:
            raise Stop("preflight_record_unreadable", f"{type(exc).__name__}: {exc}"[:300]) from None
        problems = checkpoint_only_problems(doc, lock_sha256=suc["source_lock_sha256"])
        if problems:
            raise Stop("preflight_record_not_accepted", "; ".join(problems))
        self.transition("preflight_accepted", checkpoint_only_path=pre["checkpoint_only_path"], checkpoint_only_sha256=sha)
        return sha

    def run_validation(self, checkpoint_sha):
        val, suc, cur = self.c["validation"], self.c["successor"], self.c["current"]
        self.verify_sources("validation")
        stale = existing_outputs(self.c, ("validation_receipt",) + _SUCCESSOR_OUTPUTS)
        if stale:
            raise Stop("preparation_output_already_exists", "; ".join(stale))
        try:
            if read_json(self.c["preflight"]["checkpoint_only_path"])[1] != checkpoint_sha:
                raise ValueError("checkpoint-only record changed after acceptance")
        except (OSError, ValueError) as exc:
            raise Stop("preflight_record_changed", f"{type(exc).__name__}: {exc}"[:300]) from None
        command = [v.replace("{checkpoint_only_sha256}", checkpoint_sha) for v in val["command"]]
        self.run_owned("validation", command, val, dict(checkpoint_only_sha256=checkpoint_sha))
        try:
            doc, sha = read_json(val["receipt_path"])
        except (OSError, ValueError) as exc:
            raise Stop("validation_receipt_unreadable", f"{type(exc).__name__}: {exc}"[:300]) from None
        problems = validation_problems(
            doc, lock_sha256=suc["source_lock_sha256"], input_sha256=suc["input_manifest_sha256"],
            profile=suc["runner_profile"], checkpoint_only_sha256=checkpoint_sha,
            holder_digest=cur["initial_full_holder_digest_sha256"])
        if problems:
            raise Stop("validation_receipt_not_accepted", "; ".join(problems))
        accepted = dict(receipt_path=val["receipt_path"], receipt_sha256=sha, checkpoint_only_sha256=checkpoint_sha,
                        initial_full_holder_digest_sha256=doc["initial_full_holder_digest_sha256"])
        self.transition("validation_accepted", **accepted)
        return accepted

    # -- stage 4: the one successor guard -------------------------------------------------------------
    def run_successor(self, validation):
        suc = self.c["successor"]
        self.verify_sources("successor guard launch")
        stale = existing_outputs(self.c, _SUCCESSOR_OUTPUTS)
        if stale:
            raise Stop("successor_output_already_exists", "exclusive fresh launch required: " + "; ".join(stale))
        try:
            if read_json(self.c["validation"]["receipt_path"])[1] != validation["receipt_sha256"]:
                raise ValueError("validation receipt changed after acceptance")
        except (OSError, ValueError) as exc:
            raise Stop("validation_receipt_changed", f"{type(exc).__name__}: {exc}"[:300]) from None
        command = [v.replace("{checkpoint_only_sha256}", validation["checkpoint_only_sha256"])
                   .replace("{validation_receipt_sha256}", validation["receipt_sha256"])
                   .replace("{validation_receipt}", validation["receipt_path"]) for v in suc["command"]]
        gate = self.wait_gpu_idle("successor")
        self.exclusive("dispatch_successor_guard_LOCAL_ONLY.json", dict(
            label=GUARD_LABEL, command=command, utc=utc_now(), controller=self.own, gpu_gate=gate, validation=validation,
            policy="unchanged per-event guard, spawn mode; forty hours per event; the guard alone owns B"), GUARD_LABEL)
        started = time.monotonic()
        paths = self.spawn(GUARD_LABEL, command, suc)
        self.dispatched = True
        guard_birth = dict(self.child_birth)
        self.transition("successor_guard_running", guard=guard_birth, raw_output=paths, run_dir=suc["run_dir"],
                        monitor_limit_s=suc["monitor_limit_s"])
        self.notify("successor_guard_started")
        code, launched = self.watch_successor(started)
        record = self._child_record(GUARD_LABEL, paths, started, None)
        self.transition("successor_guard_exited", child=record, model_launch_observed=launched)
        return self.verify_successor(guard_birth, code, launched, validation)

    def watch_successor(self, started):
        """Observe only. The guard is never signalled; a hold, expiry or cancellation leaves it owning B."""
        suc = self.c["successor"]
        launch_path = os.path.join(suc["run_dir"], "launch.json")
        launched = unconfirmed_told = hold_told = False
        while True:
            code = self.child.poll()
            if code is not None:
                return code, launched
            self.check_stop()
            elapsed = time.monotonic() - started
            try:
                if not launched:
                    launch, _ = read_json(launch_path)
                    if identity_tuple(launch) is not None:
                        launched = True
                        self.transition("successor_model_launched", model=dict(pid=launch["pid"], start_ticks=launch["start_ticks"]),
                                        guard=self.child_birth, run_dir=suc["run_dir"])
                        self.notify("successor_model_launched")
                    elif not unconfirmed_told and elapsed >= suc["launch_confirm_s"]:
                        unconfirmed_told = True
                        self.notify("successor_launch_unconfirmed", "the guard is running but no model launch receipt exists yet")
                elif not hold_told:
                    state, _ = read_json(suc["guard_state_path"])
                    pause = None if state is None else state.get("pause")
                    if state is not None and (state.get("violations") or state.get("hold_error") is True
                                              or (type(pause) is dict and pause.get("auto_resume") is not True)):
                        hold_told = True
                        self.transition("successor_held_or_violation_observed", guard_status=state.get("status"),
                                        guard=self.child_birth, guard_state_path=suc["guard_state_path"])
                        self.notify("successor_held_or_violation_observed", str(state.get("status"))[:200])
            except (OSError, ValueError):
                pass  # an incomplete metadata read is retried on the next observation
            if elapsed >= suc["monitor_limit_s"]:
                raise Stop("observer_expired_monitoring_successor",
                           "B reached no terminal guard outcome within 4 x 40 h plus overhead; the guard still owns it "
                           "and nothing was stopped", EXIT_EXPIRED)
            until = time.monotonic() + self.poll
            while self.stop_signal is None and time.monotonic() < until:
                try:
                    self.child.wait(timeout=min(1.0, self.poll))
                    break
                except subprocess.TimeoutExpired:
                    pass

    def verify_successor(self, guard_birth, code, launched, validation):
        suc = self.c["successor"]
        model_dir = os.path.join(suc["run_dir"], "model")
        retained = dict(run_dir=suc["run_dir"], guard_exit_code=code,
                        last_checkpoint_record_present=os.path.exists(os.path.join(model_dir, "last_checkpoint.json")),
                        native_failure_record_present=os.path.exists(os.path.join(model_dir, "failure.json")))
        self.last_facts = dict(self.last_facts, retained=retained)
        try:
            receipt, receipt_sha = read_json(suc["guard_exit_path"])
            result, result_sha = read_json(os.path.join(model_dir, "result.json"), MAX_RESULT_BYTES)
            launch, _ = read_json(os.path.join(suc["run_dir"], "launch.json"))
        except (OSError, ValueError) as exc:
            raise Stop("successor_outcome_unreadable", f"{type(exc).__name__}: {exc}"[:300]) from None
        if receipt is None:
            raise Stop("successor_guard_exited_without_receipt" if launched else "successor_launch_refused_or_failed",
                       f"guard exit code {code}; see {suc['guard_state_path']} and the raw guard output in {self.dir}")
        problems = guard_receipt_problems(
            receipt, guard=(guard_birth["pid"], guard_birth["start_ticks"]), model=None, run_dir=suc["run_dir"],
            guard_event_ids=EVENT_IDS, gpu_uuid=self.c["gpu_uuid"], mode="spawn", policy=GUARD_POLICY,
            guard_config_sha256=self.c["source_sha256"][suc["guard_config_path"]])
        if code != 0:
            problems.append(f"guard process exit code is {code}")
        if identity_tuple(launch) is None or identity_tuple(launch) != identity_tuple(receipt.get("model")):
            problems.append("guard model identity differs from the launch receipt")
        elif birth_present(dict(pid=launch["pid"], start_ticks=launch["start_ticks"])):
            problems.append("the completed model birth is still present")
        problems += native_result_problems(
            result, lock_sha256=suc["source_lock_sha256"], input_sha256=suc["input_manifest_sha256"],
            covers_full_prefix=True, profile=suc["runner_profile"], scenario_kind=suc["scenario_kind"],
            holder_digest=validation["initial_full_holder_digest_sha256"], full_history=True)
        if retained["native_failure_record_present"]:
            problems.append("a native failure record exists")
        changed = source_problems(self.c)
        if changed:
            problems.append("source/control hash changed by the end: " + "; ".join(changed)[:500])
        if problems:
            raise Stop("successor_failed_or_incomplete", "; ".join(problems)[:1500])
        complete = dict(utc=utc_now(), run_dir=suc["run_dir"], guard=guard_birth, model=receipt["model"],
                        guard_exit_path=suc["guard_exit_path"], guard_exit_sha256=receipt_sha,
                        result_path=os.path.join(model_dir, "result.json"), result_sha256=result_sha,
                        accepted_event_ids=list(EVENT_IDS), source_lock_sha256=suc["source_lock_sha256"],
                        input_manifest_sha256=suc["input_manifest_sha256"], validation=validation,
                        completion_authority="the per-event guard and the native result; this observer only verified them",
                        comparison_run_by_controller=False)
        self.exclusive("successor_complete_LOCAL_ONLY.json", complete, "successor completion")
        self.transition("successor_complete_verified", completion=self.p("successor_complete_LOCAL_ONLY.json"))
        self.best_effort(lambda: write_atomic(self.p(TERMINAL_NAME), dict(
            utc=utc_now(), kind="successor_complete_verified", exit_code=EXIT_COMPLETE, completion_claimed=True)))
        self.notify("successor_complete_verified")
        return EXIT_COMPLETE

    # -- lifecycle ------------------------------------------------------------------------------------
    def arm(self):
        prior = [name for name in sorted(os.listdir(self.dir))
                 if name in (ARMED_NAME, TERMINAL_NAME) or name.startswith("dispatch_")]
        if prior:
            raise Refusal("this task directory was already armed or dispatched: " + ", ".join(prior))
        changed = source_problems(self.c)
        if changed:
            raise Refusal("expected source/control hash differs: " + "; ".join(changed)[:1000])
        stale = existing_outputs(self.c, _ALL_OUTPUTS)
        if stale:
            raise Refusal("a successor/preparation output already exists: " + "; ".join(stale))
        cur = self.c["current"]
        try:
            write_exclusive(self.p(ARMED_NAME), dict(
                utc=utc_now(), controller=self.own, config_path=self.c["config_path"],
                config_sha256=self.c["config_sha256"], source_sha256=self.c["source_sha256"],
                gpu_uuid=self.c["gpu_uuid"], thread_id=self.c["thread_id"],
                current=dict(guard=cur["guard"], model=cur["model"], guard_present=birth_present(cur["guard"]),
                             model_present=birth_present(cur["model"])),
                bounds=dict(current_wait_s=cur["wait_limit_s"], preflight_s=self.c["preflight"]["timeout_s"],
                            validation_s=self.c["validation"]["timeout_s"],
                            successor_monitor_s=self.c["successor"]["monitor_limit_s"])))
        except FileExistsError:
            raise Refusal("this task directory was already armed") from None
        self.transition("armed")

    def stopped(self, kind, detail, code):
        """Every armed non-complete end: stop only an owned helper child, record, notify. Never raises."""
        try:
            self.stop_owned_child()
        except Exception as exc:  # noqa: BLE001
            detail = f"{detail} | owned-child cleanup error: {type(exc).__name__}: {exc}"
        guard_running = self.child is not None and self.child_label == GUARD_LABEL and self.child.poll() is None
        facts = dict(kind=kind, detail=str(detail)[:2000], exit_code=code, completion_claimed=False,
                     successor_guard_dispatched=self.dispatched, successor_guard_left_running=guard_running,
                     owned_child=self.child_birth, owned_child_label=self.child_label, previous_stage=self.stage,
                     previous_facts=self.last_facts)
        self.transition("stopped:" + kind, **facts)
        self.best_effort(lambda: write_atomic(self.p(TERMINAL_NAME), dict(facts, utc=utc_now())))
        self.notify(kind, detail)
        return code

    def run(self):
        try:
            self.arm()
        except Refusal as exc:
            print(json.dumps(dict(status="refused", reason=str(exc)[:1000], dispatched=False)), flush=True)
            return EXIT_REFUSED
        try:
            self.wait_current()
            checkpoint_sha = self.run_preflight()
            validation = self.run_validation(checkpoint_sha)
            return self.run_successor(validation)
        except Cancelled as exc:
            return self.stopped("controller_cancelled", f"observer received {exc}; a running guard is preserved",
                                EXIT_CANCELLED)
        except Stop as exc:
            return self.stopped(exc.kind, exc.detail, exc.exit_code)
        except Exception as exc:  # noqa: BLE001 - an observer fault is reported, never turned into an outcome
            return self.stopped("controller_exception", f"{type(exc).__name__}: {exc}"[:1000], EXIT_STOPPED)


def run_controller(cfg, *, install_signal_handlers=False, prepare=None):
    """One lease per task directory. ``prepare`` receives the constructed controller (used by tests)."""
    try:
        lease = os.open(os.path.join(cfg["task_dir"], LOCK_NAME),
                        os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    except OSError as exc:
        print(json.dumps(dict(status="refused", reason="lease unavailable: " + str(exc)[:200])), flush=True)
        return EXIT_REFUSED
    previous = {}
    try:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print(json.dumps(dict(status="refused", reason="another controller holds this lease")), flush=True)
            return EXIT_REFUSED
        controller = Controller(cfg)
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


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--check-only", action="store_true",
                        help="validate the configuration, hashes and fresh outputs; write, dispatch and notify nothing")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config, args.config_sha256)
    except Refusal as exc:
        print(json.dumps(dict(status="refused", reason=str(exc)[:1000], dispatched=False)), flush=True)
        return EXIT_REFUSED
    if args.check_only:
        changed, stale = source_problems(cfg), existing_outputs(cfg, _ALL_OUTPUTS)
        cur = cfg["current"]
        print(json.dumps(dict(status="check_only", armed=False, changed_sources=changed, existing_outputs=stale,
                              current_guard_present=birth_present(cur["guard"]),
                              current_model_present=birth_present(cur["model"]),
                              successor_monitor_limit_s=cfg["successor"]["monitor_limit_s"]), sort_keys=True), flush=True)
        return EXIT_REFUSED if changed or stale else 0
    return run_controller(cfg, install_signal_handlers=True)


if __name__ == "__main__":
    raise SystemExit(main())
