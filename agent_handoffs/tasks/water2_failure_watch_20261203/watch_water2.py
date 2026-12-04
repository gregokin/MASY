"""Read-only water2 failure/completion bridge to the user's existing thread."""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "water2_donor_restart_20261203"
THREAD = "01a1cd67-0f97-7563-a20d-3c46c2168527"
MODEL = {"pid": 2314211, "start_ticks": "120568010"}
GUARD = {"pid": 2314208, "start_ticks": "120567975"}
MAX_JSON_BYTES = 8 << 20
POLL_S = 30
GRACE_S = 90
WALL_LIMIT_S = 42 * 3600


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read_json(path):
    try:
        with path.open("rb") as f:
            raw = f.read(MAX_JSON_BYTES + 1)
    except FileNotFoundError:
        return None
    if len(raw) > MAX_JSON_BYTES:
        raise ValueError("observer JSON exceeds its bound: " + str(path))
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise ValueError("observer expects a JSON object: " + str(path))
    return result


def write_json(path, value):
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", prefix=path.name + ".", suffix=".tmp",
                                         dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            json.dump(value, f, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def best_effort_write(path, value):
    try:
        write_json(path, value)
        return None
    except OSError as exc:
        return f"{type(exc).__name__}: {exc}"


def alive(identity):
    try:
        fields = Path(f"/proc/{identity['pid']}/stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return False
    return fields[19] == identity["start_ticks"] and fields[0] not in ("Z", "X")


def classify(terminal, failure, model_alive, guard_alive, missing_s):
    if failure is not None:
        return "native_failure"
    if terminal is not None:
        if (terminal.get("success") is True and terminal.get("complete") is True
                and terminal.get("model_exit_code") == 0):
            return "completed"
        return "guard_or_model_failure"
    if (not model_alive or not guard_alive) and missing_s >= GRACE_S:
        if not model_alive:
            return "model_exited_guard_pending" if guard_alive else "process_lost"
        return "supervision_lost_model_still_alive"
    return None


def snapshot():
    values, errors = [], {}
    paths = (RUN / "water2_guard_exit_LOCAL_ONLY.json",
             RUN / "water2_from_wind2_01_LOCAL_ONLY/model/failure.json",
             RUN / "water2_from_wind2_01_LOCAL_ONLY/model/progress.json",
             RUN / "water2_guard_state_LOCAL_ONLY.json")
    for path in paths:
        try:
            values.append(read_json(path))
        except (OSError, ValueError) as exc:
            errors[str(path)] = f"{type(exc).__name__}: {exc}"
            values.append(None)
    return (*values, errors)


def followup(alert):
    # No raw logs, arrays or terrain leave the machine. This prompts this same
    # existing task to inspect the retained evidence and explain the outcome.
    return (f"Automated water2 watch: {alert['kind']}. User asked to be notified of failures AND WHY. "
            f"Read {HERE}/alert_LOCAL_ONLY.json and the actual retained water2 guard/native diagnostics in {RUN}. "
            "Verify current process state; report the outcome and concrete cause, distinguishing a native error, "
            "resource guard, missing supervisor or monitoring error. Do not restart, alter controls or launch another scenario. "
            "Verify physical completion independently before claiming success; native failure may precede process exit. "
            "A pending guard or expired watch alone is not model failure. "
            f"After reporting, write {HERE}/notification_ack_LOCAL_ONLY.json with this alert_id: {alert['alert_id']}. "
            "If already acknowledged, avoid a duplicate user notification.")


def notify(codex, alert, attempt=1):
    command = [codex, "queue", "--thread", THREAD, "--message", followup(alert), "--resume"]
    code, launch_error, reaped, timed_out = None, None, False, False
    out = err = None
    try:
        stem = f"notification_{alert['alert_id'][:16]}_{attempt:02d}"
        try:
            out = (HERE / (stem + ".stdout")).open("a")
            err = (HERE / (stem + ".stderr")).open("a")
        except OSError as exc:
            # A full log directory must not suppress the queue attempt.
            launch_error = "capture unavailable: " + str(exc)
        try:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL,
                                     stdout=out if out is not None else subprocess.DEVNULL,
                                     stderr=err if err is not None else subprocess.DEVNULL)
            try:
                code = child.wait(timeout=45)
            except subprocess.TimeoutExpired:
                timed_out = True
                child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            reaped = True
        except OSError as exc:
            launch_error = f"{type(exc).__name__}: {exc}"
    finally:
        for handle in (out, err):
            if handle is not None:
                handle.close()
    status = "notification_outcome_unknown" if timed_out else "followup_queued" if code == 0 else "notification_failed"
    receipt = dict(utc=utc(), command=command, exit_code=code, reaped=reaped, launch_error=launch_error,
                   timed_out=timed_out, queue_succeeded=(code == 0), status=status,
                   alert_id=alert["alert_id"], attempt=attempt)
    best_effort_write(HERE / "notification_receipt_LOCAL_ONLY.json", receipt)
    return receipt


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--once", action="store_true", help="read once; never notify")
    ap.add_argument("--codex", required=True)
    args = ap.parse_args(argv)
    started = time.monotonic()
    deadline_epoch = time.time() + WALL_LIMIT_S
    missing_since = None
    errors_since = None
    reads = 0
    with (HERE / "watcher.lock").open("a") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("A water2 watcher is already running.", flush=True)
            return 0 if args.once else 2
        while True:
            reads += 1
            kind = None
            now = time.monotonic()
            observation = dict(utc=utc(), status="watching", pid=os.getpid(),
                start_ticks=Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")", 1)[1].split()[19],
                watched_model=MODEL, watched_guard=GUARD, poll_s=POLL_S, reads=reads,
                thread_id=THREAD, elapsed_wall_s=now - started, max_wall_s=WALL_LIMIT_S,
                deadline_utc=dt.datetime.fromtimestamp(deadline_epoch, dt.timezone.utc).isoformat(),
                model_controls_changed=False)
            try:
                terminal, failure, progress, guard, read_errors = snapshot()
                ma, ga = alive(MODEL), alive(GUARD)
                missing_since = (missing_since if missing_since is not None else now) if not ma or not ga else None
                kind = classify(terminal, failure, ma, ga, 0 if missing_since is None else now - missing_since)
                observation.update(model_alive=ma, guard_alive=ga, native_failure_recorded=failure is not None,
                    native_stage=None if progress is None else progress.get("stage"),
                    counters=None if progress is None else progress.get("counters"),
                    supervisor_status=None if guard is None else guard.get("status"), read_errors=read_errors)
                # Auxiliary read errors never mask a valid primary outcome.
                primary_errors = any(path.endswith(("water2_guard_exit_LOCAL_ONLY.json", "failure.json"))
                                     for path in read_errors)
                if primary_errors and kind is None:
                    raise ValueError("primary outcome record unreadable: " + str(read_errors))
                errors_since = None
            except (OSError, ValueError, KeyError, IndexError) as exc:
                errors_since = errors_since if errors_since is not None else now
                observation["read_error"] = f"{type(exc).__name__}: {exc}"
                if now - errors_since >= GRACE_S:
                    kind = "monitoring_error"
            if kind is None and (now - started >= WALL_LIMIT_S or time.time() >= deadline_epoch):
                kind = "watch_expired_no_terminal_outcome"
            if args.once:
                observation["status"] = "once"
                print(json.dumps(observation), flush=True)
                return 0
            write_error = best_effort_write(HERE / "watch_state_LOCAL_ONLY.json", observation)
            if write_error:
                observation["write_error"] = write_error
                kind = kind or "monitor_storage_error"
            if kind is not None:
                token = hashlib.sha256(f"{MODEL}|{GUARD}|{kind}".encode()).hexdigest()
                alert = dict(utc=utc(), alert_id=token, kind=kind, observation=observation,
                             native_evidence_directory=str(RUN), simulation_payloads_local=True)
                best_effort_write(HERE / "alert_LOCAL_ONLY.json", alert)
                for attempt in range(1, 4):
                    delivery = notify(args.codex, alert, attempt)
                    if delivery["status"] != "notification_failed":
                        break  # no duplicate retry after an ambiguous timeout
                    if attempt < 3:
                        time.sleep(POLL_S)
                observation.update(status=delivery["status"],
                                   alert_id=token, kind=kind)
                best_effort_write(HERE / "watch_state_LOCAL_ONLY.json", observation)
                return 0 if delivery["queue_succeeded"] else 2
            time.sleep(POLL_S)


if __name__ == "__main__":
    raise SystemExit(main())
