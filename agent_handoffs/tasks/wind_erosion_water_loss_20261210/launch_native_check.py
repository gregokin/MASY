"""Bounded public-cold-worker checks on the reviewed immutable source pair.

Only source verification, the short synthetic sequence/restart and the full
clock-zero checkpoint preflight are supported. This cannot launch production.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import time

T = Path(__file__).resolve().parent
UUID = "GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("role", choices=("verify", "short", "restart", "preserve", "preflight", "preflight_restore"))
    args = ap.parse_args()
    accepted = json.loads((T / "source_acceptance.json").read_text())
    prepared = json.loads((T / "runtime_01_LOCAL_ONLY/prepared.json").read_text())
    ref = prepared["lock"]
    if sha(ref["path"]) != ref["sha256"]:
        raise RuntimeError("source lock differs from its external SHA256")
    lock = json.loads(Path(ref["path"]).read_text())
    if (lock["qualification"]["sources"]["masy"]["commit"] != accepted["masy_commit"]
            or lock["qualification"]["sources"]["syrup"]["commit"] != accepted["native_commit"]):
        raise RuntimeError("source lock does not contain the independently accepted commits")
    library = importlib.util.spec_from_file_location("shallow_pinned_bootstrap", T / "launch_bound_case.py")
    helper = importlib.util.module_from_spec(library)
    library.loader.exec_module(helper)
    runtime = helper.load_pinned_runtime(lock)
    runtime.verify(ref["path"], expected_sha256=ref["sha256"])
    if args.role != "verify":
        smi = "/usr/lib/wsl/lib/nvidia-smi"
        if smi is None:
            raise RuntimeError("nvidia-smi unavailable; no check launched")
        rows = subprocess.check_output([smi, "--query-gpu=uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True, timeout=10)
        rows = [row.split(",") for row in rows.splitlines() if row.split(",")[0].strip() == UUID]
        if len(rows) != 1 or int(rows[0][1]) > 1 or int(rows[0][2]) != 0:
            raise RuntimeError("authorized GPU0 is not idle; no native check launched")
    else:
        rows = []
    label = {"verify": "cold_verify", "short": "short_wtw", "restart": "short_restart", "preflight": "full_preflight",
             "preflight_restore": "full_preflight_restore", "preserve":"short_preserve"}[args.role]
    run = T / (label + "_01_LOCAL_ONLY")
    run.mkdir(exist_ok=False)
    argv = []
    entry = None
    if args.role != "verify":
        name = ('full_input_ref_LOCAL_ONLY.json' if args.role.startswith('preflight') else
                'short_preserve_input_ref_LOCAL_ONLY.json' if args.role == 'preserve' else 'short_input_ref_LOCAL_ONLY.json')
        inputs = json.loads((T/name).read_text())
        argv = ["--inputs", inputs["path"], "--inputs-sha256", inputs["sha256"],
                "--output", str(run / "model"), "--run-dir", str(run),
                "--failure-diagnostics", "--detailed-water-diagnostics"]
        entry = "masy.paired_shallow_wind_loss_wtw_runner:main"
        if args.role.startswith("preflight"):
            argv += ["--checkpoint-only"]
        if args.role == "preflight_restore":
            checkpoint = T / "full_preflight_01_LOCAL_ONLY/model/restart/after_00_initial.json"
            argv += ["--restart-from", str(checkpoint), "--restart-sha256", sha(checkpoint)]
        if args.role == "restart":
            checkpoint = T / "short_wtw_01_LOCAL_ONLY/model/restart/after_02_water_1.json"
            argv += ["--restart-from", str(checkpoint), "--restart-sha256", sha(checkpoint)]
    boot = runtime.bootstrap_spec(ref["path"], expected_sha256=ref["sha256"], run_dir=str(run), entrypoint=entry, argv=argv)
    env = {**boot["env"], "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "PYTHONUNBUFFERED": "1", "PYTHONFAULTHANDLER": "1"}
    if env.get("CUDA_VISIBLE_DEVICES") != UUID:
        raise RuntimeError("actual check environment is not pinned to authorized GPU0")
    for name in ("HOME", "TMPDIR", "XDG_CACHE_HOME", "CUPY_CACHE_DIR", "CUDA_CACHE_PATH", "NUMBA_CACHE_DIR", "MPLCONFIGDIR"):
        if name in env:
            Path(env[name]).mkdir(parents=True, exist_ok=True)
    stamp = lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()
    rec = dict(role=args.role, command=boot["argv"], environment=env, lock=ref, utc_start=stamp(),
        physical_uuid=UUID, gpu_idle_rows=rows, source_acceptance_sha256=sha(T / "source_acceptance.json"),
        wall_limit_s=1200, scope="bounded native check; not user production")
    def publish():
        (run / "launch_LOCAL_ONLY.json").write_text(json.dumps(rec, indent=2) + "\n")
    def limits():
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_CPU, (1200, 1210))
        resource.setrlimit(resource.RLIMIT_FSIZE, (2 << 30, 2 << 30))
    started = time.monotonic()
    stopped = []
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda number, frame: stopped.append(number))
    with (run / "stdout_LOCAL_ONLY.log").open("x") as out, (run / "stderr_LOCAL_ONLY.log").open("x") as err:
        if stopped:
            raise RuntimeError("native check launch cancelled")
        child = subprocess.Popen(boot["argv"], cwd=T, env=env, stdout=out, stderr=err,
                                  start_new_session=True, preexec_fn=limits)
        reason = None
        try:
            rec.update(pid=child.pid, start_ticks=Path(f"/proc/{child.pid}/stat").read_text().rsplit(")", 1)[1].split()[19], status="running")
            publish()
            print(json.dumps({k: rec[k] for k in ("role", "pid", "start_ticks", "status")}), flush=True)
            while child.poll() is None:
                if stopped:
                    reason = "native_check_cancelled"
                    break
                if time.monotonic() - started > 1200:
                    reason = "native_check_wall_limit"
                    break
                status = Path(f"/proc/{child.pid}/status")
                if status.exists():
                    rss = [int(row.split()[1]) * 1024 for row in status.read_text().splitlines() if row.startswith("VmRSS:")]
                    if rss and rss[0] > 6 << 30:
                        reason = "native_check_memory_limit"
                        break
                try:
                    child.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
        except BaseException:
            reason = "native_check_launcher_interrupted"
            raise
        finally:
            # This group belongs only to the finite synthetic/checkpoint check.
            # Clean up any helper remaining after its leader has exited, too.
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            if child.poll() is None:
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            code = child.wait()
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            rec.update(status="closed", exit_code=code, reaped=True, termination_reason=reason,
                       group_cleanup_attempted=True, received_signals=stopped,
                       wall_s=time.monotonic() - started, utc_end=stamp())
            publish()
            print(json.dumps({k: rec[k] for k in ("role", "status", "exit_code", "wall_s", "termination_reason")}), flush=True)
    return code if reason is None else 2


if __name__ == "__main__":
    raise SystemExit(main())
