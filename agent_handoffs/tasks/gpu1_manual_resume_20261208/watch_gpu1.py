"""Read-only, birth-bound evidence watch for the resumed four-event GPU1 run.

Never controls a model, GPU, guard, restart or successor. One terminal alert may
queue one request in the existing thread; independent verification is required.
"""
from pathlib import Path
from contextlib import ExitStack
import argparse
import datetime
import fcntl
import hashlib
import json
import math
import os
import re
import stat
import subprocess
import sys
import time

TASK = Path(__file__).resolve().parent
ATTEMPT = TASK / "attempt02_LOCAL_ONLY"
RUN = Path("/home/okin/MASY/agent_handoffs/tasks/tripled_rain_pair_20261207/wind_1080/full_01_LOCAL_ONLY")
GUARD_STATE = ATTEMPT / "guard_state_LOCAL_ONLY.json"
GUARD = dict(pid=3758163, start_ticks="157462283")
MODEL = dict(pid=3018145, start_ticks="147550021")
GPU_UUID = "GPU-b02858c1-29c3-9ea9-33b1-831c33f8cf75"
LOCK_SHA = "47fc50b75dee91e479dee6cbaf6f0051876ca05fb817c409a8608b6a4f16d2c1"
INPUT_SHA = "c50db994282b9b85d8e22384e455cbc2308cffac1768ba0f39c547a68a262707"
PROFILE = "masy.paired_terrain_runner.current_20261203.cuda.v1"
EVENTS = ["wind_1", "water_1", "wind_2", "water_2"]
THREAD = "01a1cd67-0f97-7563-a20d-3c46c2168527"
SCHEMA = "masy.resumed_gpu1_watch.v1"
MAX_BYTES = 8 << 20
OUTPUTS = ("watch_gpu1_claim_LOCAL_ONLY.json", "watch_gpu1_state_LOCAL_ONLY.json",
           "watch_gpu1_alert_LOCAL_ONLY.json", "watch_gpu1_callback_stdout_LOCAL_ONLY.log",
           "watch_gpu1_callback_stderr_LOCAL_ONLY.log", "watch_gpu1_notification_ack_LOCAL_ONLY.json")


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read_bytes(path, limit=MAX_BYTES, *, optional=False):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        if optional:
            return None
        raise
    with os.fdopen(fd, "rb") as handle:
        before = os.fstat(handle.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size > limit:
            raise ValueError("bounded regular watch metadata required")
        raw = handle.read(limit + 1)
        after = os.fstat(handle.fileno())
    stamp = lambda x: (x.st_dev, x.st_ino, x.st_size, x.st_mtime_ns, x.st_ctime_ns)
    if stamp(before) != stamp(after) or len(raw) > limit or len(raw) != before.st_size:
        raise ValueError("watch metadata changed during read")
    return raw


def strict_json(raw):
    def reject_constant(value):
        raise ValueError("nonfinite JSON constant in watch metadata: " + value)
    def finite_float(value):
        parsed = float(value)
        if not math.isfinite(parsed):
            raise ValueError("nonfinite JSON number in watch metadata: " + value)
        return parsed
    return json.loads(raw, parse_constant=reject_constant, parse_float=finite_float)


def read_json(path, *, optional=True):
    raw = read_bytes(path, optional=optional)
    return None if raw is None else strict_json(raw)


def process_state(identity):
    """Read only the expected birth. A zombie remains present until reaped."""
    try:
        fields = (Path("/proc") / str(identity["pid"]) / "stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return fields[0] if fields[19] == identity["start_ticks"] else None


def own_identity():
    pid = os.getpid()
    fields = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
    return dict(pid=pid, start_ticks=fields[19])


def guard_matches(record, config):
    if type(record) is not dict:
        return False
    parent, model = record.get("supervisor", {}), record.get("model", {})
    return (type(parent) is dict and type(model) is dict
        and all(parent.get(k) == config["guard"][k] for k in ("pid", "start_ticks"))
        and all(model.get(k) == config["model"][k] for k in ("pid", "start_ticks"))
        and parent.get("config_sha256") == config["guard_config_sha256"]
        and record.get("run_dir") == config["run_dir"] and record.get("gpu_uuid") == config["gpu_uuid"])


def terminal(config, *, recheck_missing=True):
    run = Path(config["run_dir"])
    failure = read_json(run / "model/failure.json")
    if failure is not None:
        return "native_failure", dict(evidence=str(run / "model/failure.json"),
            error_type=failure.get("error_type"), error_code=failure.get("error_code"),
            error_detail=failure.get("error_detail"))
    guard, exited = read_json(config["guard_state"]), read_json(config["guard_exit"])
    if guard is not None and not guard_matches(guard, config):
        return "guard_evidence_mismatch", dict(evidence=config["guard_state"])
    # The acknowledged original incident is nested under authorized_manual_resume.
    # Only this replacement guard's CURRENT pause/errors/violations can hold it.
    if guard is not None and (guard.get("pause") is not None or guard.get("hold_error") is True or guard.get("violations")):
        return "guard_hold", dict(evidence=config["guard_state"], pause=guard.get("pause"),
            violations=guard.get("violations"), errors=guard.get("errors"))
    if exited is not None:
        result = read_json(run / "model/result.json")
        ids = [] if result is None else [row.get("event_id") for row in result.get("accepted_events", [])]
        policy = exited.get("policy", {})
        good_guard = (guard_matches(exited, config) and exited.get("schema") == "masy.per_event_supervision.exit.v1"
            and exited.get("success") is True and exited.get("sources_unchanged_at_exit") is True
            and exited.get("reaping", {}).get("verified") is True
            and type(exited.get("model_exit_code")) is int and exited["model_exit_code"] == 0
            and not exited.get("violations") and not exited.get("hold_error") and exited.get("pause") is None
            and policy.get("fixture") is False and policy.get("event_wall_s") == 144000
            and policy.get("event_ids") == EVENTS
            and exited.get("event_clock", {}).get("accepted_prefix") == EVENTS)
        good_native = (type(result) is dict and result.get("complete") is True
            and result.get("physical_complete") is True and result.get("movie_history_complete") is True
            and ids == EVENTS and result.get("profile") == PROFILE
            and result.get("source_lock", {}).get("lock_sha256") == config["lock_sha256"]
            and result.get("input_manifest_sha256") == config["inputs_sha256"])
        if good_guard and good_native:
            if process_state(config["model"]) is not None or process_state(config["guard"]) is not None:
                return None, None  # Includes zombies: both exact births must be gone.
            return "completion_evidence", dict(guard_exit=config["guard_exit"], native_result=str(run / "model/result.json"),
                accepted_event_ids=ids, model_and_guard_absent=True)
        return "terminal_evidence_needs_diagnosis", dict(guard_exit=config["guard_exit"],
            native_result=str(run / "model/result.json"), guard_success=exited.get("success"), accepted_event_ids=ids)
    if process_state(config["guard"]) in (None, "Z", "X"):
        if recheck_missing:
            return terminal(config, recheck_missing=False)
        return "supervisor_missing", dict(evidence=config["guard_state"], model_state=process_state(config["model"]))
    if guard is None:
        raise ValueError("replacement guard state missing while its exact birth remains live")
    return None, None


def validate_config(config):
    keys = {"schema", "task_dir", "run_dir", "guard_state", "guard_exit", "guard", "model", "guard_config_sha256",
            "gpu_uuid", "lock_sha256", "inputs_sha256", "profile", "event_ids", "thread_id", "codex"}
    if (type(config) is not dict or set(config) != keys or config["schema"] != SCHEMA
            or config["task_dir"] != str(TASK) or config["run_dir"] != str(RUN)
            or config["guard_state"] != str(GUARD_STATE) or config["guard"] != GUARD or config["model"] != MODEL
            or config["gpu_uuid"] != GPU_UUID or config["lock_sha256"] != LOCK_SHA
            or config["inputs_sha256"] != INPUT_SHA or config["profile"] != PROFILE
            or config["event_ids"] != EVENTS or config["thread_id"] != THREAD):
        raise ValueError("exact resumed GPU1 watch scope required")
    if type(config["guard_config_sha256"]) is not str or re.fullmatch(r"[0-9a-f]{64}", config["guard_config_sha256"]) is None:
        raise ValueError("replacement guard configuration SHA256 required")
    for key in ("task_dir", "run_dir", "guard_state", "guard_exit", "codex"):
        path = Path(config[key])
        if not path.is_absolute() or path.resolve() != path:
            raise ValueError("canonical watch path required: " + key)
    exit_path = Path(config["guard_exit"])
    if exit_path.parent != ATTEMPT or exit_path == GUARD_STATE or not re.fullmatch(r"[A-Za-z0-9_.-]+\.json", exit_path.name):
        raise ValueError("replacement guard exit must remain inside attempt02")
    if not Path(config["codex"]).is_file() or not os.access(config["codex"], os.X_OK):
        raise ValueError("notification executable unavailable")
    if any((TASK / name).exists() or (TASK / name).is_symlink() for name in OUTPUTS):
        raise ValueError("existing watch/output; no duplicate or automatic replacement")


def callback_message(kind, alert, storage_error=None):
    location = ("Read " + str(alert)) if storage_error is None else (
        "Watch evidence could not be persisted: " + storage_error[:800])
    message = ("Resumed GPU1 watch: " + kind + ". " + location
        + ". Independently verify the actual native/guard evidence, identities, budgets and reaping. "
        + "This alert is not a physical completion or failure claim. Acknowledge in "
        + str(TASK / "watch_gpu1_notification_ack_LOCAL_ONLY.json") + ". ")
    if kind == "completion_evidence":
        message += ("Only after independent verification confirms completion, continue the already authorized null successor "
                    "under its standing serial GPU1 authorization. Do not change physics, scheduling or affect GPU0.")
    else:
        message += "Diagnose and report the concrete cause. Do not resume, restart or launch the null successor from this alert."
    return message


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--config", required=True); parser.add_argument("--config-sha256", required=True)
    args = parser.parse_args(argv)
    raw = read_bytes(args.config)
    if hashlib.sha256(raw).hexdigest() != args.config_sha256:
        raise ValueError("watch configuration differs from its external SHA256")
    config = strict_json(raw); validate_config(config)
    # The directory lock also prevents simultaneous callbacks when storage is
    # unavailable and a persistent claim cannot be written. No contents change.
    fd = os.open(TASK, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("another GPU1 watch owns this task") from None
        validate_config(config)
        return watch_locked(config, args.config_sha256)
    finally:
        os.close(fd)


def watch_locked(config, config_sha256):
    """Called only while this process owns the task directory lock."""
    identity = own_identity()
    storage_errors = []
    try:
        with (TASK / OUTPUTS[0]).open("x") as handle:
            json.dump(dict(watcher=identity, config_sha256=config_sha256, utc=utc()), handle)
    except FileExistsError:
        raise ValueError("existing watch claim; no duplicate callback") from None
    except OSError as exc:
        storage_errors.append("claim: " + str(exc)[:600])
    state = dict(schema=SCHEMA, status="watching", watcher=identity, guard=GUARD, model=MODEL,
                 config_sha256=config_sha256, thread_id=THREAD, model_actions=0,
                 physical_completion_claimed=False, callback_attempts=0)
    def save(**updates):
        state.update(updates, utc=utc())
        if storage_errors:
            state["storage_errors"] = list(storage_errors)
        try:
            temp = TASK / (OUTPUTS[1] + ".tmp")
            temp.write_text(json.dumps(state, indent=2, allow_nan=False) + "\n")
            os.replace(temp, TASK / OUTPUTS[1])
            return True
        except (OSError, ValueError) as exc:
            if len(storage_errors) < 8:
                storage_errors.append("state: " + str(exc)[:600])
            return False
    start = time.monotonic(); errors = 0
    initial_saved = save()
    while True:
        if storage_errors or not initial_saved:
            kind, evidence = "watch_storage_error", dict(error="; ".join(storage_errors))
            break
        try:
            kind, evidence = terminal(config); errors = 0
            state.pop("monitoring_error", None); state.pop("consecutive_monitoring_errors", None)
        except Exception as exc:
            errors += 1
            if not save(monitoring_error=f"{type(exc).__name__}: {exc}", consecutive_monitoring_errors=errors):
                kind, evidence = "watch_storage_error", dict(error="; ".join(storage_errors))
                break
            kind, evidence = ("monitoring_error", dict(error=str(exc))) if errors >= 3 else (None, None)
        if kind is None and time.monotonic() - start > 168 * 3600:
            kind, evidence = "monitoring_expired", dict(model_failure_claimed=False)
        if kind is not None:
            break
        if not save(status="watching", elapsed_watch_s=time.monotonic() - start):
            kind, evidence = "watch_storage_error", dict(error="; ".join(storage_errors))
            break
        time.sleep(30)
    alert = TASK / OUTPUTS[2]
    try:
        with alert.open("x") as handle:
            json.dump(dict(kind=kind, evidence=evidence, utc=utc(), model_actions=0,
                           physical_completion_claimed=False), handle, indent=2, allow_nan=False)
    except (OSError, ValueError) as exc:
        storage_errors.append("alert: " + str(exc)[:600])
    save(status="terminal_evidence_observed", kind=kind, alert=str(alert), callback_attempts=1)
    command = [config["codex"], "queue", "--thread", THREAD, "--message",
               callback_message(kind, alert, "; ".join(storage_errors) if storage_errors else None), "--resume"]
    try:
        with ExitStack() as stack:
            try:
                out = stack.enter_context((TASK / OUTPUTS[3]).open("x"))
                err = stack.enter_context((TASK / OUTPUTS[4]).open("x"))
            except OSError as exc:
                storage_errors.append("callback logs: " + str(exc)[:600])
                out = err = subprocess.DEVNULL
            result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=out, stderr=err, timeout=45)
        save(status="callback_queued" if result.returncode == 0 else "callback_failed",
             callback_exit_code=result.returncode, callback_reaped=True, callback_reaping="subprocess.run_wait",
             queue_is_not_delivery=True)
    except subprocess.TimeoutExpired as exc:
        # subprocess.run terminates and waits for its own notification helper on timeout.
        save(status="callback_failed", callback_error=f"{type(exc).__name__}: {exc}", callback_reaped=True,
             callback_reaping="subprocess.run_timeout_cleanup", queue_is_not_delivery=True)
    except Exception as exc:
        save(status="callback_failed", callback_error=f"{type(exc).__name__}: {exc}", callback_reaped=False,
             callback_reaping="not_verified", queue_is_not_delivery=True)
    if storage_errors:
        # The owning launcher may capture this even if task-local writes fail.
        try:
            print(json.dumps(dict(state, storage_errors=storage_errors), allow_nan=False), file=sys.stderr, flush=True)
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
