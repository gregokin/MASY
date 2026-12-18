"""Dispatch the accepted replacement only after genuine old-parent reaping."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import time

TASK = Path(__file__).resolve().parent.parent
UUID = "GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871"


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--config-sha256", required=True)
    args = ap.parse_args()
    path = TASK / "guard_config_LOCAL_ONLY.json"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.config_sha256:
        raise ValueError("guard configuration differs from the external SHA256")
    config = json.loads(raw)
    for name, sha in config["expected_sha256"].items():
        p = Path(name)
        if p.is_symlink() or not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            raise ValueError("accepted restart source/evidence changed: " + name)
    accepted = json.loads((TASK / "restart_acceptance_LOCAL_ONLY.json").read_text())
    if (accepted.get("accepted") is not True or accepted.get("user_authorized_restart") is not True
            or accepted.get("native_cold_transition_verified") is not True
            or accepted.get("ordinary_cold_restore_verified") is not True
            or accepted.get("unresolved_blocking_findings") != []):
        raise ValueError("accepted native cold transition/restore required")
    if (TASK / "guard_state_LOCAL_ONLY.json").exists() or (TASK / "full_restart_01_LOCAL_ONLY").exists():
        raise ValueError("existing guard/run; no duplicate dispatch")
    raw_gpu = subprocess.check_output(["/usr/lib/wsl/lib/nvidia-smi",
        "--query-gpu=uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True, timeout=10)
    rows = [line.split(",") for line in raw_gpu.splitlines() if line.split(",")[0].strip() == UUID]
    if len(rows) != 1 or int(rows[0][1]) > 1 or int(rows[0][2]) != 0:
        raise ValueError("authorized GPU0 is not idle; no new model dispatched")
    command = ["/home/okin/MAPLE/.venv/bin/python", "-B", str(TASK / "controls/spawn_guard.py"),
        "--config", str(path), "--config-sha256", hashlib.sha256(raw).hexdigest()]
    stamp = lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()
    record = dict(command=command, utc_start=stamp(), user_authorized=True,
        gpu_uuid=UUID, gpu_idle_row=rows[0], imported_prefix=["wind_1"],
        remaining_events=["water_1", "wind_2"],
        completion_policy=dict(max_excess_depth_m=1e-4, mean_excess_depth_m=1e-4/300),
        physical_completion_claimed=False,
        ownership="detached guard owns the actual model Popen and genuine wait")
    with (TASK / "dispatch_claim_LOCAL_ONLY.json").open("x") as f:
        json.dump(record, f, indent=2)
    with (TASK / "guard_stdout_LOCAL_ONLY.log").open("x") as out, (TASK / "guard_stderr_LOCAL_ONLY.log").open("x") as err:
        child = subprocess.Popen(command, cwd=TASK, env=os.environ.copy(), stdin=subprocess.DEVNULL,
            stdout=out, stderr=err, start_new_session=True)
    record.update(pid=child.pid,
        start_ticks=Path(f"/proc/{child.pid}/stat").read_text().rsplit(")", 1)[1].split()[19])
    time.sleep(0.2)
    code = child.poll()
    record.update(exit_code=code, reaped_by_launcher=code is not None, utc=stamp(),
        status="dispatched" if code is None else "guard_exited_before_confirmation")
    with (TASK / "production_guard_launch_LOCAL_ONLY.json").open("x") as f:
        json.dump(record, f, indent=2)
    print(json.dumps(record), flush=True)
    return 0 if code is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
