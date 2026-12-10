"""Own one short synthetic GPU0 check, with exact command and reaping receipt."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import resource
import signal
import shutil
import subprocess
import time

T = Path(__file__).resolve().parent
UUID = "GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--attempt', type=int, choices=range(1, 5), default=1)
    ap.add_argument('--suite', choices=('loss','native'), default='loss')
    args = ap.parse_args()
    ref_path = T/f'component_cuda_refs_{args.attempt:02d}_LOCAL_ONLY.json'
    if args.attempt == 1 and not ref_path.exists():
        ref_path = T/'component_cuda_refs_LOCAL_ONLY.json'  # retained original attempt
    refs = json.loads(ref_path.read_text())
    smi = "/usr/lib/wsl/lib/nvidia-smi"
    if not smi:
        raise RuntimeError("nvidia-smi unavailable; no GPU check launched")
    raw = subprocess.check_output([smi, "--query-gpu=uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True, timeout=10)
    row = [line.split(",") for line in raw.splitlines() if line.split(",")[0].strip() == UUID]
    if len(row) != 1 or int(row[0][1]) > 1 or int(row[0][2]) != 0:
        raise RuntimeError("authorized GPU0 is not idle; no GPU check launched")
    run = T/f'component_cuda_{args.attempt:02d}_LOCAL_ONLY'
    run.mkdir(exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=UUID, PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1",
        CUPY_CACHE_DIR=str(run / "cache/cupy"), CUDA_CACHE_PATH=str(run / "cache/cuda"))
    for name in ("CUPY_CACHE_DIR", "CUDA_CACHE_PATH"):
        Path(env[name]).mkdir(parents=True)
    script = T / "component_check.py"
    cmd = ["/home/okin/MAPLE/.venv-cupy/bin/python", "-I", "-B", str(script)]
    cmd += ["--capsule", refs["capsule"], "--capsule-sha256", refs["capsule_sha256"],
            "--lock", refs["lock"], "--lock-sha256", refs["lock_sha256"], "--output", str(run / "result.json"),
            '--suite', args.suite]
    stamp = lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()
    wall_limit = 600
    record = dict(command=cmd, utc_start=stamp(), role="synthetic component qualification only",
        physical_uuid=UUID, user_scope="new 5 cm fixed-bed wind-water-wind experiment; preserve GPU1",
        source_refs=refs, gpu_idle_row=row[0], wall_limit_s=wall_limit, script_sha256=hashlib.sha256(script.read_bytes()).hexdigest())
    receipt = run / "launch_LOCAL_ONLY.json"
    def save():
        receipt.write_text(json.dumps(record, indent=2) + "\n")
    def limits():
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_CPU, (600, 610))
        resource.setrlimit(resource.RLIMIT_FSIZE, (2 << 30, 2 << 30))
    start = time.monotonic()
    stopped = []
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda number, frame: stopped.append(number))
    with (run / "stdout_LOCAL_ONLY.log").open("x") as out, (run / "stderr_LOCAL_ONLY.log").open("x") as err:
        child = subprocess.Popen(cmd, cwd=T, env=env, stdout=out, stderr=err,
                                  start_new_session=True, preexec_fn=limits)
        record.update(pid=child.pid, start_ticks=Path(f"/proc/{child.pid}/stat").read_text().rsplit(")", 1)[1].split()[19], status="running")
        save()
        print(json.dumps({k: record[k] for k in ("pid", "start_ticks", "status")}), flush=True)
        reason = None
        try:
            while child.poll() is None:
                if stopped:
                    reason = 'synthetic_check_cancelled'
                    break
                if time.monotonic() - start > wall_limit:
                    reason = "synthetic_check_wall_limit"
                    break
                status = Path(f"/proc/{child.pid}/status")
                if status.exists():
                    rss = [int(line.split()[1]) * 1024 for line in status.read_text().splitlines() if line.startswith("VmRSS:")]
                    if rss and rss[0] > 3 << 30:
                        reason = "synthetic_check_host_memory_limit"
                        break
                try:
                    child.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
        except BaseException:
            reason = "synthetic_check_launcher_interrupted"
            raise
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
            code = child.wait()
            record.update(status="closed", exit_code=code, reaped=True, termination_reason=reason,
                          received_signals=stopped, wall_s=time.monotonic() - start, utc_end=stamp())
            save()
            print(json.dumps({k: record[k] for k in ("status", "exit_code", "wall_s", "termination_reason")}), flush=True)
    return code if reason is None else 2


if __name__ == "__main__":
    raise SystemExit(main())
