"""One source-only review after the reported reset; no model or GPU actions.

Adapted from the independently accepted upstream-integration review waiter.
The sole continuation is queued to the existing user-authorized task/thread.
"""
from pathlib import Path
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time

T = Path(__file__).resolve().parent


def main():
    cfg = json.loads((T / "review_retry_config.json").read_text())
    started = time.monotonic()
    state = dict(status="waiting", pid=os.getpid(),
        start_ticks=Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")", 1)[1].split()[19],
        retry_at_utc=cfg["retry_at_utc"], attempts=0, thread_id=cfg["thread_id"], model_actions=0)

    def publish(**values):
        state.update(values, utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        tmp = T / "review_retry_state.json.tmp"
        tmp.write_text(json.dumps(state, indent=2) + "\n")
        os.replace(tmp, T / "review_retry_state.json")

    def check_file(path, expected):
        if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError("source changed before review: " + str(path))

    def verify_sources():
        freeze = json.loads((T / "candidate_source_freeze_02.json").read_text())
        for record in freeze["repositories"].values():
            root = Path(record["root"])
            actual = {str(p.relative_to(root)) for p in (root / "src").rglob("*") if p.is_file() and "__pycache__" not in p.parts}
            expected_runtime = {name for name in record["files"] if name.startswith("src/")}
            if actual != expected_runtime:
                raise RuntimeError("candidate runtime source file set changed")
            for name, expected in record["files"].items():
                check_file(root / name, expected["sha256"])
        for name, expected in cfg["packet_files"].items():
            check_file(T / "integration_review_retry_packet" / name, expected)
        for name, expected in cfg["controller_sources"].items():
            check_file(T / name, expected)

    def queue(message):
        if len(message.encode()) > 1000:
            raise RuntimeError("same-thread continuation message exceeds its bound")
        cmd = [cfg["codex"], "queue", "--thread", cfg["thread_id"], "--message", message, "--resume"]
        with (T / "review_retry_callback.stdout.txt").open("x") as out, (T / "review_retry_callback.stderr.txt").open("x") as err:
            result = subprocess.run(cmd, stdout=out, stderr=err, timeout=45)
        (T / "review_retry_callback.json").write_text(json.dumps(dict(command=cmd,
            exit_code=result.returncode, queued_is_not_delivery=True,
            utc=datetime.datetime.now(datetime.timezone.utc).isoformat()), indent=2) + "\n")
        return result.returncode

    try:
        verify_sources()
        publish()
        print(json.dumps(state), flush=True)
        deadline = datetime.datetime.fromisoformat(cfg["retry_at_utc"]).timestamp()
        while time.time() < deadline:
            if (T / "review_retry.cancel").exists():
                publish(status="cancelled")
                return 0
            if time.monotonic() - started > 4 * 3600:
                raise RuntimeError("finite source-review reset wait expired")
            publish()
            time.sleep(min(10, max(.1, deadline - time.time())))
        verify_sources()
        publish(status="reviewing", attempts=1)
        cmd = [sys.executable, "-I", "-B", str(T / "launch_claude.py"), "integration_review_retry",
               "--review", "--workspace", "integration_review_retry_packet", "--limit", "1200"]
        with (T / "review_retry_launcher.stdout.txt").open("x") as out, (T / "review_retry_launcher.stderr.txt").open("x") as err:
            child = subprocess.Popen(cmd, stdout=out, stderr=err)
            publish(review_launcher=dict(pid=child.pid,
                start_ticks=Path(f"/proc/{child.pid}/stat").read_text().rsplit(")", 1)[1].split()[19], command=cmd))
            code = child.wait(timeout=1260)  # launcher enforces and reaps its own 1200 s source-only child
        publish(status="review_closed", review_exit_code=code, review_launcher_reaped=True)
        qcode = queue(cfg["continuation_message"])
        publish(status="callback_queued" if qcode == 0 else "callback_failed", callback_exit_code=qcode)
        return 0
    except Exception as exc:
        publish(status="failed", error_type=type(exc).__name__, error_detail=str(exc))
        try:
            queue("Authorized shallow-bed review continuation failed. Read agent_handoffs/tasks/"
                  "shallow_basal_drainage_20261207/review_retry_state.json and continue unaffected work. "
                  "No model or guard was changed. Do not infer completion.")
        except Exception as inner:
            publish(callback_error=str(inner))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
