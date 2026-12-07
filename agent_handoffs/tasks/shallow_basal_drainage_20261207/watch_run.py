"""Read-only bounded watch for the one authorized three-event GPU0 experiment.

No signals, model controls, restarts, other tasks, solver changes or GPU actions.
Callbacks request independent verification of terminal evidence in this thread.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import re
import subprocess
import time

EVENTS = ["wind_1", "water_1", "wind_2"]


def read(path):
    p = Path(path)
    if not p.exists():
        return None
    if p.is_symlink() or p.stat().st_size > 8 << 20:
        raise RuntimeError("bounded regular watch JSON required")
    return json.loads(p.read_text())


def alive(identity):
    path = Path("/proc") / str(identity["pid"]) / "stat"
    if not path.exists():
        return False
    try:
        fields = path.read_text().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return False
    return fields[19] == str(identity["start_ticks"]) and fields[0] not in ("Z", "X")


def terminal(config, *, recheck_missing=True):
    run = Path(config["run_dir"])
    failure = read(run / "model/failure.json")
    guard = read(config["guard_state"])
    exited = read(config["guard_exit"])
    result = read(run / "model/result.json")
    if failure is not None:
        return "native_failure", dict(error_type=failure.get("error_type"), error_code=failure.get("error_code"),
            error_detail=failure.get("error_detail"), evidence=str(run / "model/failure.json"),
            guard_violations=None if guard is None else guard.get("violations"))
    if guard is not None and (guard.get("hold_error") is True or guard.get("violations")):
        return "guard_hold", dict(violations=guard.get("violations"), errors=guard.get("errors"), evidence=config["guard_state"])
    if exited is not None:
        ids = [] if result is None else [row.get("event_id") for row in result.get("accepted_events", [])]
        complete = (result is not None and result.get("complete") is True and result.get("physical_complete") is True
            and result.get("movie_history_complete") is True and ids == EVENTS
            and result.get("profile") == "masy.paired_shallow_wtw_runner.cuda.v1"
            and result.get("source_lock", {}).get("lock_sha256") == config["lock_sha256"]
            and result.get("input_manifest_sha256") == config["inputs_sha256"]
            and exited.get("success") is True)
        if complete:
            native_guard = exited.get("supervisor", {})
            native_model = exited.get("model", {})
            complete = all(native_guard.get(k) == config["guard"][k] for k in ("pid", "start_ticks")) and all(
                native_model.get(k) == config["model"][k] for k in ("pid", "start_ticks"))
        if complete and (alive(config["model"]) or alive(config["guard"])):
            return None, None  # a success receipt may precede the guard's final exit
        return ("completion_evidence" if complete else "terminal_evidence_needs_diagnosis"), dict(
            guard_success=exited.get("success"), accepted_event_ids=ids,
            native_result=str(run / "model/result.json"), guard_exit=config["guard_exit"])
    if not alive(config["guard"]):
        if recheck_missing:
            # The guard can publish its exit receipt between the earlier read
            # and the liveness test. Read terminal evidence again before alerting.
            return terminal(config, recheck_missing=False)
        return "supervisor_missing", dict(model_alive=alive(config["model"]), evidence=config["guard_state"])
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--config-sha256", required=True)
    args = ap.parse_args()
    path = Path(args.config)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 8 << 20:
        raise RuntimeError("bounded regular watch configuration required")
    body = path.read_bytes()
    if hashlib.sha256(body).hexdigest() != args.config_sha256:
        raise RuntimeError("watch configuration differs from its external hash")
    c = json.loads(body)
    T = Path(c["task_dir"])
    expected_keys = {"schema", "task_dir", "run_dir", "guard_state", "guard_exit", "guard", "model",
                     "lock_sha256", "inputs_sha256", "thread_id", "codex", "gpu_uuid"}
    if (set(c) != expected_keys or c["schema"] != "masy.shallow_wtw_watch.v1"
            or T != Path(__file__).resolve().parent or T.resolve(strict=True) != T
            or c["gpu_uuid"] != "GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871"
            or re.fullmatch(r"[0-9a-f-]{36}", c["thread_id"]) is None):
        raise RuntimeError("explicit original-task watch scope required")
    for key in ("run_dir", "guard_state", "guard_exit", "codex"):
        value = Path(c[key])
        if not value.is_absolute() or value.resolve() != value or (key != "codex" and not value.is_relative_to(T)):
            raise RuntimeError("canonical scoped watch path required: " + key)
    if not Path(c["codex"]).is_file() or not os.access(c["codex"], os.X_OK):
        raise RuntimeError("notification executable unavailable")
    for key in ("lock_sha256", "inputs_sha256"):
        if type(c[key]) is not str or re.fullmatch(r"[0-9a-f]{64}", c[key]) is None:
            raise RuntimeError("pinned watch source/input identity required")
    for key in ("guard", "model"):
        value = c[key]
        if (type(value) is not dict or set(value) != {"pid", "start_ticks"} or type(value["pid"]) is not int
                or value["pid"] <= 1 or type(value["start_ticks"]) is not str or not value["start_ticks"].isdigit()):
            raise RuntimeError("exact model/guard birth identities required")
    for name in ("watch_state_LOCAL_ONLY.json", "watch_claim_LOCAL_ONLY.json", "watch_alert_LOCAL_ONLY.json",
                 "watch_callback_stdout_LOCAL_ONLY.log", "watch_callback_stderr_LOCAL_ONLY.log"):
        if (T / name).exists():
            raise RuntimeError("refuse duplicate watch or old output: " + name)
    identity = dict(pid=os.getpid(), start_ticks=Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")", 1)[1].split()[19])
    with (T / "watch_claim_LOCAL_ONLY.json").open("x") as claim:
        json.dump(identity, claim)
    state = dict(status="watching", watcher=identity, model_actions=0, thread_id=c["thread_id"])
    def save(**updates):
        state.update(updates, utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        tmp = T / "watch_state_LOCAL_ONLY.json.tmp"
        tmp.write_text(json.dumps(state, indent=2) + "\n")
        os.replace(tmp, T / "watch_state_LOCAL_ONLY.json")
    start = time.monotonic()
    failures = 0
    save()
    while True:
        try:
            kind, evidence = terminal(c)
            failures = 0
            state.pop("monitoring_error", None)
            state.pop("consecutive_monitoring_errors", None)
        except Exception as exc:
            failures += 1
            save(monitoring_error=f"{type(exc).__name__}: {exc}", consecutive_monitoring_errors=failures)
            kind, evidence = (("monitoring_error", {"error": str(exc)}) if failures >= 3 else (None, None))
        if kind is None and time.monotonic() - start > 168 * 3600:
            kind, evidence = "monitoring_expired", dict(model_failure_claimed=False)
        if kind is not None:
            break
        save(status="watching", elapsed_watch_s=time.monotonic() - start)
        time.sleep(30)
    alert = dict(kind=kind, evidence=evidence, model_actions=0, physical_completion_claimed=False,
                 utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    alert_path = T / "watch_alert_LOCAL_ONLY.json"
    with alert_path.open("x") as f:
        json.dump(alert, f, indent=2)
        f.write("\n")
    save(status="terminal_evidence_observed", alert=str(alert_path), kind=kind)
    message = ("Authorized 5 cm fixed-bed GPU0 watch: " + kind + ". Read " + str(alert_path) + " and actual guard/native diagnostics. "
        "Independently verify physical completion or explain the concrete failure/guard/monitoring cause. "
        "Do not restart, change controls or affect GPU1. A watch alert alone is not model failure or completion. "
        "Acknowledge in watch_notification_ack_LOCAL_ONLY.json; if complete, prepare the scenario outputs.")
    command = [c["codex"], "queue", "--thread", c["thread_id"], "--message", message, "--resume"]
    try:
        with (T / "watch_callback_stdout_LOCAL_ONLY.log").open("x") as out, (T / "watch_callback_stderr_LOCAL_ONLY.log").open("x") as err:
            queued = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=out, stderr=err, timeout=45)
        save(status="callback_queued" if queued.returncode == 0 else "callback_failed",
             callback_exit_code=queued.returncode, queue_is_not_delivery=True)
    except Exception as exc:
        save(status="callback_failed", callback_error=f"{type(exc).__name__}: {exc}", queue_is_not_delivery=True)


if __name__ == "__main__":
    main()
