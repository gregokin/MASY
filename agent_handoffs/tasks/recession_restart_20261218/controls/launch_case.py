"""Cold-launch one explicit policy-transition, restore preflight, or continuation."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import re
import sys
import types

TASK = Path(__file__).resolve().parent.parent
CONTROL = TASK / "controls"
ENTRY = "masy.paired_transport_balance_wtw_runner:main"
UUID = "GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871"
BASE_LAUNCH = TASK.parent / "water1_cap_restart_20261216/controls/launch_bound_case.py"
BASE_SHA = "42be2840f32e5f3e7e1da4b1ec358baba4676300b4f67a381b544e0eeaac020b"


def pinned_module(path, digest, name):
    raw = path.read_bytes()
    if path.is_symlink() or hashlib.sha256(raw).hexdigest() != digest:
        raise RuntimeError("pinned helper changed")
    m = types.ModuleType(name)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(raw, str(path), "exec"), m.__dict__)
    return m


def validate(spec, plan, args):
    keys = {"schema", "stage", "entrypoint", "run_dir", "plan", "restart_checkpoint", "transition_proof"}
    if (type(spec) is not dict or set(spec) != keys
            or spec["schema"] != "masy.recession_restart_stage.v1"
            or spec["entrypoint"] != ENTRY or spec["stage"] != args.stage
            or os.environ.get("CUDA_VISIBLE_DEVICES") != UUID):
        raise ValueError("closed approved stage and selected GPU0 required")
    run = Path(plan["stage_run_dirs"][args.stage])
    prefix = "full_restart" if args.stage == "run" else args.stage
    if run.parent != TASK or re.fullmatch(prefix + r"_[0-9]{2}_LOCAL_ONLY", run.name) is None:
        raise ValueError("a task-owned stage directory is required")
    if (args.run_dir != str(run) or spec["run_dir"] != str(run)
            or run.resolve(strict=True) != run or (run / "model").exists()):
        raise ValueError("a fresh canonical stage output directory is required")
    if (plan["schema"] != "masy.recession_restart_plan.v1"
            or plan["gpu_uuid"] != UUID or plan["max_excess_depth_m"] != 1e-4
            or plan["mean_excess_depth_m"] != 1e-4 / 300
            or plan["event_wall_s"] != 720000 or plan["max_event_calls"] != 72000):
        raise ValueError("policy or preserved budgets differ")
    return run


def check_restart(spec, plan, read):
    """Shared by launcher and cold worker: authenticate the stage's parent."""
    checkpoint = spec["restart_checkpoint"]
    envelope = read(checkpoint["path"], checkpoint["sha256"])
    identity = envelope["identity"]
    expected_lock = plan["parent_lock"] if spec["stage"] == "migration" else plan["lock"]
    if (identity["source_lock_sha256"] != expected_lock["sha256"]
            or identity["input_manifest_sha256"] != plan["inputs"]["sha256"]
            or envelope["next_event_index"] != 1
            or envelope["head"]["time_s_hex"] != float(7200).hex()
            or [r["event_id"] for r in envelope["state"]["accepted"]] != ["wind_1"]):
        raise ValueError("the unchanged original accepted wind1 prefix is required")
    if spec["stage"] == "migration":
        if (checkpoint != plan["parent_checkpoint"] or spec["transition_proof"] is not None
                or "completion_policy_revision" in identity):
            raise ValueError("transition must start from the original wind1 authority")
    else:
        proof_ref = spec["transition_proof"]
        proof = read(proof_ref["path"], proof_ref["sha256"])
        revision = identity.get("completion_policy_revision")
        if (proof.get("verified") is not True or proof["new_checkpoint"] != checkpoint
                or proof["parent_checkpoint"] != plan["parent_checkpoint"]
                or proof.get("bitwise_equal_native_arrays") != 49
                or proof.get("equal_native_metadata_groups") != 8
                or proof.get("physical_events_executed") is not False
                or type(revision) is not dict
                or revision.get("controller_plan_sha256") != spec["plan"]["sha256"]
                or encoded_real(revision.get("max_excess_depth_m")) != 1e-4
                or encoded_real(revision.get("mean_excess_depth_m")) != 1e-4 / 300):
            raise ValueError("independently verified policy-only boundary transition required")
    return envelope


def encoded_real(value):
    """The owning restart envelope canonically encodes floats as hexadecimal."""
    if type(value) is not dict or set(value) != {"float_hex"}:
        raise ValueError("canonical native-envelope float required")
    result = float.fromhex(value["float_hex"])
    if not math.isfinite(result) or result.hex() != value["float_hex"]:
        raise ValueError("canonical finite native-envelope float required")
    return result


def native_args(spec, plan):
    run = Path(spec["run_dir"])
    checkpoint = spec["restart_checkpoint"]
    args = ["--inputs", plan["inputs"]["path"], "--inputs-sha256", plan["inputs"]["sha256"],
        "--output", str(run / "model"), "--run-dir", str(run),
        "--restart-from", checkpoint["path"], "--restart-sha256", checkpoint["sha256"],
        "--failure-diagnostics", "--detailed-water-diagnostics"]
    if spec["stage"] != "run":
        args.append("--checkpoint-only")
    return args


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--spec-sha256", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--stage", choices=("migration", "preflight", "run"), required=True)
    args = ap.parse_args()
    base = pinned_module(BASE_LAUNCH, BASE_SHA, "_recession_original_cold_launcher")
    spec = base.read(args.spec, args.spec_sha256)
    ref = spec["plan"]
    plan = base.read(ref["path"], ref["sha256"])
    run = validate(spec, plan, args)
    for name, sha in plan["control_sources"].items():
        p = Path(name)
        if (p.is_symlink() or not p.is_file() or p.resolve() != p
                or hashlib.sha256(p.read_bytes()).hexdigest() != sha):
            raise ValueError("external controller source changed: " + name)
    checkpoint = spec["restart_checkpoint"]
    check_restart(spec, plan, base.read)
    lock_ref = plan["lock"]
    lock = base.read(lock_ref["path"], lock_ref["sha256"])
    base.read(str(Path(plan["inputs"]["path"]) / "input_manifest.json"), plan["inputs"]["sha256"])
    runtime = base.load_pinned_runtime(lock)
    runtime.verify(lock_ref["path"], expected_sha256=lock_ref["sha256"])
    argv = native_args(spec, plan)
    boot = runtime.bootstrap_spec(lock_ref["path"], expected_sha256=lock_ref["sha256"],
        run_dir=str(run), entrypoint=ENTRY, argv=argv)
    index = boot["argv"].index("-c") + 1
    original = boot["argv"][index]
    tail = "sys.exit(worker_main(sys.argv[1:]))\n"
    if not original.endswith(tail):
        raise ValueError("original cold authentication head changed")
    worker = CONTROL / "worker.py"
    sha = plan["control_sources"][str(worker)]
    extra = ("import types\n"
        + "control_path=pathlib.Path(" + repr(str(worker)) + ")\n"
        + "control_raw=control_path.read_bytes()\n"
        + "if control_path.is_symlink() or hashlib.sha256(control_raw).hexdigest()!=" + repr(sha) + ":\n"
        + "    raise RuntimeError('completion controller source differs')\n"
        + "control=types.ModuleType('_masy_recession_restart_controller')\n"
        + "control.__file__=str(control_path)\n"
        + "sys.modules[control.__name__]=control\n"
        + "exec(compile(control_raw,str(control_path),'exec'),control.__dict__)\n"
        + "sys.exit(control.worker_main(sys.argv[1:]," + repr(ref["path"]) + ","
        + repr(ref["sha256"]) + "," + repr(args.stage) + ","
        + repr(args.spec) + "," + repr(args.spec_sha256) + "))\n")
    boot["argv"][index] = original[:-len(tail)] + extra
    env = {**boot["env"], "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "PYTHONUNBUFFERED": "1", "PYTHONFAULTHANDLER": "1"}
    if env.get("CUDA_VISIBLE_DEVICES") != UUID:
        raise ValueError("actual worker must use the authorized physical GPU0")
    for name in ("HOME", "TMPDIR", "XDG_CACHE_HOME", "CUPY_CACHE_DIR", "CUDA_CACHE_PATH", "NUMBA_CACHE_DIR", "MPLCONFIGDIR"):
        if name in env:
            Path(env[name]).mkdir(parents=True, exist_ok=True)
    receipt = dict(stage=args.stage, command=boot["argv"], environment=env,
        source_lock=lock_ref, input_manifest=plan["inputs"], restart_checkpoint=checkpoint,
        controller_plan=ref, external_controller=dict(path=str(worker), sha256=sha),
        original_cold_bootstrap_sha256=hashlib.sha256(original.encode()).hexdigest(),
        actual_cold_bootstrap_sha256=hashlib.sha256(boot["argv"][index].encode()).hexdigest())
    with (run / "actual_bootstrap_LOCAL_ONLY.json").open("x") as f:
        json.dump(receipt, f, indent=2)
        f.write("\n")
    os.execve(boot["argv"][0], boot["argv"], env)


if __name__ == "__main__":
    main()
