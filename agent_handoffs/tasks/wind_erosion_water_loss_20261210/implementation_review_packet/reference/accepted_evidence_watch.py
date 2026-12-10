"""Birth-bound, read-only observation of the two authorized telemetry recoveries.

No model/guard/GPU actions and no successor dispatch. Notifications request
independent verification in the existing user thread. Recoverable telemetry
pauses remain under their guard and never count as model failure or completion.
"""
from contextlib import ExitStack
from pathlib import Path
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

TASK = Path(__file__).resolve().parent.parent
THREAD = "01a1cd67-0f97-7563-a20d-3c46c2168527"
SCHEMA = "masy.telemetry_recovery_watch.v1"
MAX_BYTES = 8 << 20
CASES = {
    "gpu0": dict(
        run_dir="/home/okin/MASY/agent_handoffs/tasks/thin_soil_numerics_20261208/full_wtw_01_LOCAL_ONLY",
        gpu_uuid="GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871",
        lock_sha256="5b1d1a8bd0ee5628c42b3f75f8cc1ee2cc1def5e359ba1fd60038ec8acf3a70c",
        inputs_sha256="ceab74640dedeb7b46f55bf447bdd03573109755142c6f5256227adc6cc588ef",
        profile="masy.paired_shallow_wtw_runner.cuda.v1",
        event_ids=["wind_1", "water_1", "wind_2"]),
    "gpu1": dict(
        run_dir="/home/okin/MASY/agent_handoffs/tasks/tripled_rain_pair_20261207/wind_1080/full_01_LOCAL_ONLY",
        gpu_uuid="GPU-b02858c1-29c3-9ea9-33b1-831c33f8cf75",
        lock_sha256="47fc50b75dee91e479dee6cbaf6f0051876ca05fb817c409a8608b6a4f16d2c1",
        inputs_sha256="c50db994282b9b85d8e22384e455cbc2308cffac1768ba0f39c547a68a262707",
        profile="masy.paired_terrain_runner.current_20261203.cuda.v1",
        event_ids=["wind_1", "water_1", "wind_2", "water_2"]),
}
TELEMETRY_POLICY = dict(consecutive_failures=3, outage_s=30, healthy_reads=2,
                        healthy_spacing_s=1, auto_resume=True)
LIMITS = dict(event_wall_s=144000, aggregate_cpu_soft_s=576000,
              aggregate_cpu_hard_s=576010, rss_limit_bytes=6442450944,
              driver_device_limit_mib=11136, per_log_limit_bytes=4194304)
OUTPUTS = ("watch_claim_LOCAL_ONLY.json", "watch_state_LOCAL_ONLY.json",
           "watch_alert_LOCAL_ONLY.json", "watch_callback_stdout_LOCAL_ONLY.log",
           "watch_callback_stderr_LOCAL_ONLY.log", "watch_notification_ack_LOCAL_ONLY.json",
           "watch_recoverable_pause_info_LOCAL_ONLY.json",
           "watch_info_callback_stdout_LOCAL_ONLY.log", "watch_info_callback_stderr_LOCAL_ONLY.log",
           "watch_recoverable_pause_info_ack_LOCAL_ONLY.json")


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
    """Observe only the bound birth; zombies still require genuine reaping."""
    try:
        fields = (Path("/proc") / str(identity["pid"]) / "stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return fields[0] if fields[19] == identity["start_ticks"] else None


def own_identity():
    pid = os.getpid()
    fields = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
    return dict(pid=pid, start_ticks=fields[19])


def _object(value):
    return value if type(value) is dict else {}


def guard_matches(record, config):
    if type(record) is not dict:
        return False
    guard, model = _object(record.get("supervisor")), _object(record.get("model"))
    return (all(guard.get(k) == config["guard"][k] for k in ("pid", "start_ticks"))
        and all(model.get(k) == config["model"][k] for k in ("pid", "start_ticks"))
        and guard.get("config_sha256") == config["guard_config_sha256"]
        and record.get("run_dir") == config["run_dir"] and record.get("gpu_uuid") == config["gpu_uuid"])


def policy_matches(record, config):
    policy = _object(record.get("policy"))
    telemetry = policy.get("telemetry_recovery")
    return (type(telemetry) is dict and set(telemetry) == set(TELEMETRY_POLICY)
        and all(type(telemetry[k]) is type(v) and telemetry[k] == v for k, v in TELEMETRY_POLICY.items())
        and policy.get("fixture") is False and policy.get("event_ids") == config["event_ids"]
        and all(type(policy.get(k)) is int and policy[k] == v for k, v in LIMITS.items()))


def recoverable_pause(guard):
    pause = guard.get("pause")
    return (type(pause) is dict and pause.get("reason") == "device_monitor_unavailable"
        and pause.get("auto_resume") is True and not pause.get("additional_reasons")
        and not guard.get("violations") and not guard.get("errors") and not guard.get("hold_error"))


def terminal(config, *, recheck_missing=True):
    run = Path(config["run_dir"])
    failure = read_json(run / "model/failure.json")
    if failure is not None:
        if type(failure) is not dict:
            raise ValueError("native failure metadata must be an object")
        return "native_failure", dict(evidence=str(run / "model/failure.json"),
            error_type=failure.get("error_type"), error_code=failure.get("error_code"),
            error_detail=failure.get("error_detail"))
    guard, exited = read_json(config["guard_state"]), read_json(config["guard_exit"])
    if guard is not None and not guard_matches(guard, config):
        return "guard_evidence_mismatch", dict(evidence=config["guard_state"])
    if guard is not None and not policy_matches(guard, config):
        return "guard_policy_mismatch", dict(evidence=config["guard_state"])
    recovering = guard is not None and recoverable_pause(guard)
    if guard is not None and not recovering and (guard.get("pause") is not None
            or guard.get("hold_error") or guard.get("violations") or guard.get("errors")):
        return "guard_hold", dict(evidence=config["guard_state"], pause=guard.get("pause"),
            violations=guard.get("violations"), errors=guard.get("errors"))
    if exited is not None:
        result = read_json(run / "model/result.json")
        native = _object(result)
        reaping = _object(_object(exited).get("reaping"))
        rows = native.get("accepted_events", [])
        ids = [row.get("event_id") for row in rows] if type(rows) is list and all(type(row) is dict for row in rows) else []
        good_guard = (guard_matches(exited, config) and policy_matches(exited, config)
            and exited.get("schema") == "masy.per_event_supervision.exit.v1"
            and exited.get("success") is True and exited.get("sources_unchanged_at_exit") is True
            and reaping.get("verified") is True and reaping.get("method") == "original_parent_wait"
            and reaping.get("original_popen_verified") is True
            and type(reaping.get("original_exit_code")) is int and reaping["original_exit_code"] == 0
            and reaping.get("original_reaped") is True and reaping.get("model_process_absent_after") is True
            and type(exited.get("model_exit_code")) is int and exited["model_exit_code"] == 0
            and not exited.get("violations") and not exited.get("errors")
            and not exited.get("hold_error") and exited.get("pause") is None
            and _object(exited.get("event_clock")).get("accepted_prefix") == config["event_ids"])
        good_native = (native.get("complete") is True and native.get("physical_complete") is True
            and native.get("movie_history_complete") is True and ids == config["event_ids"]
            and native.get("profile") == config["profile"]
            and _object(native.get("source_lock")).get("lock_sha256") == config["lock_sha256"]
            and native.get("input_manifest_sha256") == config["inputs_sha256"])
        if good_guard and good_native:
            if process_state(config["model"]) is not None or process_state(config["guard"]) is not None:
                return None, None
            return "completion_evidence", dict(guard_exit=config["guard_exit"],
                native_result=str(run / "model/result.json"), accepted_event_ids=ids,
                model_and_guard_absent=True)
        return "terminal_evidence_needs_diagnosis", dict(guard_exit=config["guard_exit"],
            native_result=str(run / "model/result.json"), guard_success=_object(exited).get("success"),
            accepted_event_ids=ids)
    if process_state(config["guard"]) in (None, "Z", "X"):
        if recheck_missing:
            return terminal(config, recheck_missing=False)
        return "supervisor_missing", dict(evidence=config["guard_state"], model_state=process_state(config["model"]))
    if guard is None:
        raise ValueError("guard state missing while its bound birth remains live")
    return None, dict(recoverable_pause=guard["pause"], evidence=config["guard_state"]) if recovering else None


def _own_directory(path):
    info = path.stat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o022:
        raise ValueError("watch output directory must be owned and private")


def validate_config(config):
    keys = {"schema", "case_id", "task_dir", "run_dir", "guard_state", "guard_exit", "guard", "model",
            "guard_config_sha256", "gpu_uuid", "lock_sha256", "inputs_sha256", "profile", "event_ids", "thread_id", "codex"}
    if type(config) is not dict or set(config) != keys or config.get("schema") != SCHEMA:
        raise ValueError("exact telemetry watch configuration schema required")
    selected = CASES.get(config["case_id"])
    if (selected is None or any(config[k] != v for k, v in selected.items())
            or config["task_dir"] != str(TASK / "cases" / config["case_id"])
            or config["thread_id"] != THREAD):
        raise ValueError("watch configuration is outside the two authorized cases")
    for key in ("guard", "model"):
        birth = config[key]
        if (type(birth) is not dict or set(birth) != {"pid", "start_ticks"}
                or type(birth["pid"]) is not int or birth["pid"] <= 1
                or type(birth["start_ticks"]) is not str or re.fullmatch(r"[0-9]+", birth["start_ticks"]) is None):
            raise ValueError("exact process PID and birth required: " + key)
    if config["guard"]["pid"] == config["model"]["pid"]:
        raise ValueError("model and guard identities must differ")
    if type(config["guard_config_sha256"]) is not str or re.fullmatch(r"[0-9a-f]{64}", config["guard_config_sha256"]) is None:
        raise ValueError("guard configuration SHA256 required")
    for key in ("task_dir", "run_dir", "guard_state", "guard_exit", "codex"):
        path = Path(config[key])
        if not path.is_absolute() or path.resolve() != path:
            raise ValueError("canonical watch path required: " + key)
    directory = Path(config["task_dir"])
    _own_directory(directory)
    for key in ("guard_state", "guard_exit"):
        path = Path(config[key])
        if directory not in path.parents or not re.fullmatch(r"[A-Za-z0-9_.-]+\.json", path.name):
            raise ValueError("guard evidence must stay within the selected case")
        _own_directory(path.parent)
    if config["guard_state"] == config["guard_exit"]:
        raise ValueError("guard state and exit must differ")
    if not Path(config["codex"]).is_file() or not os.access(config["codex"], os.X_OK):
        raise ValueError("notification executable unavailable")
    if any((directory / name).exists() or (directory / name).is_symlink() for name in OUTPUTS):
        raise ValueError("existing watch/output; no duplicate or automatic replacement")


def callback_message(config, kind, alert, storage_error=None):
    directory = Path(config["task_dir"])
    location = "Read " + str(alert) if storage_error is None else "Watch evidence could not be persisted: " + storage_error[:800]
    ack = OUTPUTS[9 if kind == "recoverable_telemetry_pause_information" else 5]
    message = ("Authorized preserved " + config["case_id"].upper() + " telemetry recovery watch: " + kind + ". " + location
        + ". Independently verify actual native/guard evidence, identities, budgets and genuine original-parent reaping. "
        + "This alert alone is not physical completion or model failure. Acknowledge in "
        + str(directory / ack) + ". ")
    if kind == "completion_evidence" and config["case_id"] == "gpu1":
        message += ("Only after independently verifying full completion, continue the already authorized null successor "
                    "under the standing serial GPU1 authorization; this watcher dispatched nothing. Preserve GPU0 and all source locks.")
    elif kind == "completion_evidence":
        message += "Only after independent physical completion verification, prepare the requested 5 cm scenario outputs. Preserve GPU1."
    elif kind == "recoverable_telemetry_pause_information":
        message += ("Informational: the recoverable telemetry pause exceeds 300 seconds; its existing guard still owns recovery. "
                    "The read-only watch continues. Do not signal, restart, change controls or dispatch a successor because of this message.")
    else:
        message += "Diagnose and report the concrete cause; do not resume, restart, change controls or dispatch another scenario because of this alert."
    return message


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--config", required=True)
    parser.add_argument("--config-sha256", required=True)
    args = parser.parse_args(argv)
    path = Path(args.config)
    if not path.is_absolute() or path.resolve() != path:
        raise ValueError("canonical configuration path required")
    raw = read_bytes(path)
    if hashlib.sha256(raw).hexdigest() != args.config_sha256:
        raise ValueError("watch configuration differs from its external SHA256")
    config = strict_json(raw)
    validate_config(config)
    directory = Path(config["task_dir"])
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("another watch owns this case") from None
        validate_config(config)
        return watch_locked(config, args.config_sha256)
    finally:
        os.close(fd)


def _pause_duration(pause):
    """Optional display timing must never terminate a recoverable-pause watch."""
    value = pause.get("utc")
    if type(value) is not str:
        return 0.0
    try:
        parsed = datetime.datetime.fromisoformat(value)
        if parsed.tzinfo is None:
            return 0.0
        return max(0.0, (datetime.datetime.now(datetime.timezone.utc) - parsed).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return 0.0


def watch_locked(config, config_sha256):
    """The caller holds this case directory's exclusive lock throughout."""
    directory = Path(config["task_dir"])
    identity = own_identity()
    storage_errors = []
    try:
        with (directory / OUTPUTS[0]).open("x") as handle:
            json.dump(dict(watcher=identity, config_sha256=config_sha256, utc=utc()), handle, allow_nan=False)
    except FileExistsError:
        raise ValueError("existing watch claim; no duplicate callback") from None
    except OSError as exc:
        storage_errors.append("claim: " + str(exc)[:600])
    state = dict(schema=SCHEMA, case_id=config["case_id"], status="watching", watcher=identity,
        guard=config["guard"], model=config["model"], config_sha256=config_sha256,
        thread_id=THREAD, model_actions=0, physical_completion_claimed=False,
        callback_attempts=0, terminal_callback_attempts=0, informational_callback_attempts=0)

    def save(**updates):
        state.update(updates, utc=utc())
        if storage_errors:
            state["storage_errors"] = list(storage_errors)
        try:
            temporary = directory / (OUTPUTS[1] + ".tmp")
            temporary.write_text(json.dumps(state, indent=2, allow_nan=False) + "\n")
            os.replace(temporary, directory / OUTPUTS[1])
            return True
        except (OSError, ValueError) as exc:
            if len(storage_errors) < 8:
                storage_errors.append("state: " + str(exc)[:600])
            return False

    def notify(kind, evidence, *, informational=False):
        # Each notification owns its outcome: an informational callback's old
        # exit code/error must not describe the subsequent terminal callback.
        for key in ("callback_exit_code", "callback_error", "callback_reaped", "callback_reaping", "queue_is_not_delivery"):
            state.pop(key, None)
        alert = directory / OUTPUTS[6 if informational else 2]
        try:
            with alert.open("x") as handle:
                json.dump(dict(kind=kind, evidence=evidence, utc=utc(), case_id=config["case_id"],
                    model_actions=0, physical_completion_claimed=False, watch_continues=informational),
                    handle, indent=2, allow_nan=False)
        except (OSError, ValueError) as exc:
            storage_errors.append("alert: " + str(exc)[:600])
        counter = "informational_callback_attempts" if informational else "terminal_callback_attempts"
        state[counter] += 1
        save(status="informational_evidence_observed" if informational else "terminal_evidence_observed",
             kind=kind, alert=str(alert), callback_attempts=state["callback_attempts"] + 1)
        command = [config["codex"], "queue", "--thread", THREAD, "--message",
                   callback_message(config, kind, alert, "; ".join(storage_errors) if storage_errors else None), "--resume"]
        out_index, err_index = (7, 8) if informational else (3, 4)
        try:
            with ExitStack() as stack:
                try:
                    out = stack.enter_context((directory / OUTPUTS[out_index]).open("x"))
                    err = stack.enter_context((directory / OUTPUTS[err_index]).open("x"))
                except OSError as exc:
                    storage_errors.append("callback logs: " + str(exc)[:600])
                    out = err = subprocess.DEVNULL
                result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=out, stderr=err, timeout=45)
            save(status="callback_queued" if result.returncode == 0 else "callback_failed",
                 callback_exit_code=result.returncode, callback_reaped=True,
                 callback_reaping="subprocess.run_wait", queue_is_not_delivery=True)
        except subprocess.TimeoutExpired as exc:
            save(status="callback_failed", callback_error=f"{type(exc).__name__}: {exc}",
                 callback_reaped=True, callback_reaping="subprocess.run_timeout_cleanup", queue_is_not_delivery=True)
        except Exception as exc:
            save(status="callback_failed", callback_error=f"{type(exc).__name__}: {exc}",
                 callback_reaped=False, callback_reaping="not_verified", queue_is_not_delivery=True)

    start = time.monotonic()
    errors = 0
    info_notified = False
    initial_saved = save()
    while True:
        if storage_errors or not initial_saved:
            kind, evidence = "watch_storage_error", dict(error="; ".join(storage_errors))
            break
        try:
            kind, evidence = terminal(config)
            errors = 0
            state.pop("monitoring_error", None)
            state.pop("consecutive_monitoring_errors", None)
            if (kind is None and evidence and "recoverable_pause" in evidence and not info_notified
                    and _pause_duration(evidence["recoverable_pause"]) > 300):
                info_notified = True
                notify("recoverable_telemetry_pause_information", evidence, informational=True)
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
    notify(kind, evidence)
    if storage_errors:
        try:
            print(json.dumps(dict(state, storage_errors=storage_errors), allow_nan=False), file=sys.stderr, flush=True)
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
