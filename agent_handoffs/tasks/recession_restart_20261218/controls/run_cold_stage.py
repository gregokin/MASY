"""Bounded owned checkpoint-only GPU0 stage; never runs physical events."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import resource
import re
import subprocess
import time

TASK = Path(__file__).resolve().parent.parent
UUID = "GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871"


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--stage", choices=("migration", "preflight"), required=True)
    ap.add_argument("--spec", required=True)
    args = ap.parse_args()
    spec_path = Path(args.spec)
    if spec_path.parent != TASK or spec_path.is_symlink() or spec_path.resolve() != spec_path:
        raise ValueError("canonical task-owned stage specification required")
    raw = spec_path.read_bytes()
    spec = json.loads(raw)
    run = Path(spec["run_dir"])
    if (spec["stage"] != args.stage or run.parent != TASK
            or re.fullmatch(args.stage + r"_[0-9]{2}_LOCAL_ONLY", run.name) is None):
        raise ValueError("exact checkpoint-only stage output required")
    run.mkdir(exist_ok=False)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": UUID, "OMP_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    command = ["/home/okin/MAPLE/.venv/bin/python", "-B", str(TASK / "controls/launch_case.py"),
        "--stage", args.stage, "--spec", str(spec_path),
        "--spec-sha256", hashlib.sha256(raw).hexdigest(), "--run-dir", str(run)]
    start = time.monotonic()
    record = dict(stage=args.stage, command=command, gpu_uuid=UUID,
        wall_limit_s=600, physical_event_authorized=False,
        utc_start=datetime.datetime.now(datetime.timezone.utc).isoformat())

    def limits():
        resource.setrlimit(resource.RLIMIT_CPU, (600, 610))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    timed_out = False
    with (run / "stdout_LOCAL_ONLY.log").open("x") as out, (run / "stderr_LOCAL_ONLY.log").open("x") as err:
        child = subprocess.Popen(command, cwd=TASK, env=env, stdin=subprocess.DEVNULL,
            stdout=out, stderr=err, start_new_session=True, preexec_fn=limits)
        record.update(pid=child.pid,
            start_ticks=Path(f"/proc/{child.pid}/stat").read_text().rsplit(")", 1)[1].split()[19], reaped=False)
        (run / "launch_LOCAL_ONLY.json").write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps(dict(stage=args.stage, pid=child.pid)), flush=True)
        try:
            code = child.wait(timeout=600)
        except subprocess.TimeoutExpired:
            timed_out = True
            child.terminate()
            try:
                code = child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill()
                code = child.wait()
    record.update(exit_code=code, reaped=True, timed_out=timed_out,
        wall_s=time.monotonic() - start,
        utc_end=datetime.datetime.now(datetime.timezone.utc).isoformat())
    (run / "launch_LOCAL_ONLY.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record), flush=True)
    return 0 if code == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
