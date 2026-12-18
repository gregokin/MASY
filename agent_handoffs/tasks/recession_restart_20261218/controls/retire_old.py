"""Retire only the authenticated old attempt after replacement preflight passes.

The original guard first holds its own model. The child has default, unblocked
SIGTERM; its owning Popen parent performs the real wait. No physics completion
is claimed. Old artifacts and checkpoints are retained. No other GPU is used.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import signal
import time

TASK = Path(__file__).resolve().parent.parent
OLD = TASK.parent / "water1_cap_restart_20261216"
RUN = OLD / "full_restart_01_LOCAL_ONLY"
MODEL = (246645, "10270077")
GUARD = (246642, "10270042")
WATCH = (249200, "10276528")
OLD_CONFIG_SHA = "555863555321f6124c480d24e5f5ff54b82cce1aedc76a69334edbeea7e9ac64"


def need(value, why):
    if not value:
        raise RuntimeError(why)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def require_default_term():
    status = dict(line.split(":", 1) for line in Path(f"/proc/{MODEL[0]}/status").read_text().splitlines() if ":" in line)
    for key in ["SigCgt", "SigIgn", "SigBlk"]:
        need(not int(status[key].strip(), 16) & (1 << (signal.SIGTERM - 1)),
             "model SIGTERM must be default and unblocked")


def proc(identity):
    p = Path("/proc") / str(identity[0])
    try:
        fields = (p / "stat").read_text().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return None
    need(fields[19] == identity[1], "process birth changed")
    return dict(state=fields[0], ppid=int(fields[1]), pgid=int(fields[2]))


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--acceptance-sha256", required=True)
    args = ap.parse_args()
    acceptance = TASK / "restart_acceptance_LOCAL_ONLY.json"
    need(sha(acceptance) == args.acceptance_sha256, "restart acceptance changed")
    accepted = read(acceptance)
    need(accepted.get("accepted") is True and accepted.get("user_authorized_restart") is True
         and accepted.get("native_cold_transition_verified") is True
         and accepted.get("ordinary_cold_restore_verified") is True
         and accepted.get("unresolved_blocking_findings") == [], "accepted replacement preflight required")
    for ref in accepted["references"]:
        need(sha(ref["path"]) == ref["sha256"], "accepted controller/evidence changed")
    need(sha(OLD / "guard_config_LOCAL_ONLY.json") == OLD_CONFIG_SHA, "old guard config changed")
    for path, digest in read(OLD / "guard_config_LOCAL_ONLY.json")["expected_sha256"].items():
        need(sha(path) == digest, "old pinned source changed: " + path)
    child, owner = proc(MODEL), proc(GUARD)
    need(child and owner and child["ppid"] == GUARD[0] and child["pgid"] == MODEL[0]
         and child["state"] not in ("Z", "X") and owner["state"] not in ("T", "t", "Z", "X"),
         "exact original guard/model custody required")
    require_default_term()
    need(not (OLD / "guard_exit_LOCAL_ONLY.json").exists(), "old guard already exited")
    need(not (RUN / "model/failure.json").exists(), "old attempt has new native failure evidence")
    progress = read(RUN / "model/progress.json")
    need(progress.get("active_event") == "water_1" and progress.get("complete") is False
         and [r["event_id"] for r in progress["accepted_events"]] == ["wind_1"],
         "only the incomplete old water1 may be replaced")
    output = TASK / "old_retirement_01_LOCAL_ONLY"
    output.mkdir(exist_ok=False)
    for path in [OLD / "guard_state_LOCAL_ONLY.json", RUN / "model/progress.json"]:
        (output / ("before_" + path.name)).write_bytes(path.read_bytes())
    actions = []
    started = time.monotonic()
    success, error = False, None

    def emit(identity, signum, purpose, *, allow_exited=False):
        before = proc(identity)
        if allow_exited and (before is None or before["state"] in ("Z", "X")):
            return
        need(before is not None, "signal target disappeared")
        try:
            fd = os.pidfd_open(identity[0])
        except ProcessLookupError:
            if allow_exited and proc(identity) is None:
                return
            raise
        try:
            bound = proc(identity)
            if allow_exited and (bound is None or bound["state"] in ("Z", "X")):
                return
            need(bound is not None, "signal target birth changed after pidfd open")
            try:
                signal.pidfd_send_signal(fd, signum)
            except ProcessLookupError:
                after = proc(identity)
                if allow_exited and (after is None or after["state"] in ("Z", "X")):
                    return
                raise
        finally:
            os.close(fd)
        actions.append(dict(pid=identity[0], start_ticks=identity[1],
            signal=signal.Signals(signum).name, purpose=purpose,
            utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
        (output / "actions_LOCAL_ONLY.json").write_text(json.dumps(actions, indent=2) + "\n")

    try:
        watcher = proc(WATCH)
        if watcher and watcher["state"] not in ("Z", "X"):
            command = Path(f"/proc/{WATCH[0]}/cmdline").read_bytes()
            need(str(OLD / "observer_controls/watch.py").encode() in command,
                 "old observer command differs")
            emit(WATCH, signal.SIGTERM, "replace only this attempt's old read-only observer")
        emit(GUARD, signal.SIGTERM, "owner-authenticated hold for user-authorized policy restart")
        deadline = time.monotonic() + 15
        while True:
            try:
                state = read(OLD / "guard_state_LOCAL_ONLY.json")
            except (ValueError, OSError):
                need(time.monotonic() < deadline, "old guard hold metadata unavailable")
                time.sleep(0.1)
                continue
            child = proc(MODEL)
            if child and child["state"] == "T" and (state.get("pause") or {}).get("stop_confirmed"):
                break
            need(time.monotonic() < deadline, "old owning guard did not confirm its hold")
            time.sleep(0.1)
        for path in [OLD / "guard_state_LOCAL_ONLY.json", RUN / "model/progress.json"]:
            (output / ("held_" + path.name)).write_bytes(path.read_bytes())
        held_progress = read(output / "held_progress.json")
        need(held_progress.get("active_event") == "water_1" and held_progress.get("complete") is False
             and [r["event_id"] for r in held_progress["accepted_events"]] == ["wind_1"],
             "old attempt crossed an accepted event boundary before its hold; keep it preserved")
        need(not (RUN / "model/failure.json").exists(), "old attempt failed before its hold; keep it preserved")
        # A stopped process cannot change dispositions between this check and
        # delivery of its pending default SIGTERM.
        need(proc(MODEL)["state"] == "T", "old model escaped its owning hold")
        require_default_term()
        emit(MODEL, signal.SIGTERM, "terminate only the held old attempt after accepted replacement preflight")
        emit(MODEL, signal.SIGCONT, "deliver pending default SIGTERM without resuming physical execution", allow_exited=True)
        deadline = time.monotonic() + 45
        while not (OLD / "guard_exit_LOCAL_ONLY.json").exists() or not (RUN / "exit.json").exists():
            need(time.monotonic() < deadline, "original Popen wait receipt not available")
            time.sleep(0.1)
        exited, waited = read(OLD / "guard_exit_LOCAL_ONLY.json"), read(RUN / "exit.json")
        need(waited.get("pid") == MODEL[0] and str(waited.get("start_ticks")) == MODEL[1]
             and waited.get("reaped") is True and waited.get("exit_code") == -signal.SIGTERM,
             "original Popen did not reap the authorized termination")
        reap = exited.get("reaping", {})
        need(reap.get("verified") is True and reap.get("method") == "supervisor_popen_wait"
             and reap.get("model_process_absent_after") is True and proc(MODEL) is None,
             "genuine original-parent reaping required")
        success = True
    except BaseException as exc:
        error = str(exc)
        raise
    finally:
        (output / "result_LOCAL_ONLY.json").write_text(json.dumps(dict(
            complete=success, purpose="user_authorized_recession_policy_restart",
            original_model=dict(pid=MODEL[0], start_ticks=MODEL[1]),
            original_guard=dict(pid=GUARD[0], start_ticks=GUARD[1]),
            genuine_original_parent_reaping=success,
            physical_completion_claimed=False, model_native_failure_claimed=False,
            error=error, actions=actions, other_gpu_actions=0,
            wall_s=time.monotonic() - started,
            utc=datetime.datetime.now(datetime.timezone.utc).isoformat()), indent=2) + "\n")
    print(json.dumps(dict(retired=success, genuine_original_parent_reaping=success)))


if __name__ == "__main__":
    main()
