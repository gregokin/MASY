"""Guard-owned execution of the authorized corrected case from its verified wind-1 checkpoint."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys

ENTRY = "masy.paired_transport_balance_wtw_runner:main"
UUID = "GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871"


def load_pinned_runtime(lock):
    """Verify the immutable MASY object before importing its runtime verifier."""
    source = Path(lock["objects"]["masy"]["path"]) / "source"
    if source.resolve(strict=True) != source:
        raise RuntimeError("canonical immutable MASY object required")
    expected = {row[0]: (row[1], row[2]) for row in lock["qualification"]["sources"]["masy"]["files"]}
    seen = set()
    for parent, dirs, files in os.walk(source, followlinks=False):
        for name in dirs:
            p = Path(parent) / name
            if p.is_symlink() or p.stat().st_mode & 0o222:
                raise RuntimeError("mutable or symlinked MASY source directory")
        for name in files:
            p = Path(parent) / name
            rel = p.relative_to(source).as_posix()
            st = p.lstat()
            if p.is_symlink() or not p.is_file() or rel not in expected or st.st_nlink != 1 or st.st_mode & 0o222:
                raise RuntimeError("unexpected or mutable MASY source file")
            size, digest = expected[rel]
            if st.st_size != size or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
                raise RuntimeError("MASY source bytes differ from the pinned lock")
            seen.add(rel)
    if seen != set(expected):
        raise RuntimeError("MASY source files missing")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source / "src"))
    from masy import triplet_current_terrain_runtime as runtime
    if not Path(runtime.__file__).resolve().is_relative_to(source / "src"):
        raise RuntimeError("runtime verifier imported outside the pinned MASY object")
    return runtime


def read(path, expected):
    p = Path(path)
    if p.is_symlink() or not p.is_file() or p.stat().st_size > 8 << 20:
        raise RuntimeError("regular bounded pinned JSON required")
    body = p.read_bytes()
    if hashlib.sha256(body).hexdigest() != expected:
        raise RuntimeError("pinned JSON changed: " + str(p))
    return json.loads(body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--spec-sha256", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--entrypoint", choices=(ENTRY,), required=True)
    ap.add_argument("--checkpoint-only", action="store_true")
    args = ap.parse_args()
    spec = read(args.spec, args.spec_sha256)
    if set(spec) != {"schema","entrypoint","gpu_uuid","run_dir","lock","inputs","restart_checkpoint","migration_proof","execution_plan"}:
        raise RuntimeError("closed corrected handoff production specification required")
    if (spec["schema"] != "masy.transport_balance_handoff_restart.production.v1" or spec["entrypoint"] != ENTRY
            or spec["gpu_uuid"] != UUID or os.environ.get("CUDA_VISIBLE_DEVICES") != UUID):
        raise RuntimeError("explicit shallow production scope/device required")
    R = Path(args.run_dir)
    task = Path(__file__).resolve().parent.parent
    if (R not in (task/"full_restart_01_LOCAL_ONLY",task/"preflight_01_LOCAL_ONLY")
            or str(R.resolve(strict=True)) != args.run_dir or args.run_dir != spec["run_dir"] or (R / "model").exists()):
        raise RuntimeError("guard-created fresh canonical output required")
    ref = spec["lock"]
    lock = read(ref["path"], ref["sha256"])
    checkpoint = spec["restart_checkpoint"]
    envelope = read(checkpoint["path"], checkpoint["sha256"])
    proof = read(spec["migration_proof"]["path"], spec["migration_proof"]["sha256"])
    inputs = spec["inputs"]
    read(str(Path(inputs["path"]) / "input_manifest.json"), inputs["sha256"])
    if (proof["verified"] is not True or proof["source_lock_sha256"] != ref["sha256"]
            or proof["input_manifest_sha256"] != inputs["sha256"]
            or proof["migrated_checkpoint"] != checkpoint or envelope["next_event_index"] != 1
            or envelope["head"]["time_s_hex"] != float(7200).hex()
            or envelope["identity"]["source_lock_sha256"] != ref["sha256"]
            or envelope["identity"]["input_manifest_sha256"] != inputs["sha256"]):
        raise RuntimeError("the verified migrated wind handoff/provenance does not match")
    if (proof.get("bitwise_equal_native_arrays") != 49 or proof.get("equal_native_metadata_groups") != 8
            or proof.get("events_executed_during_migration") != []
            or envelope["identity"].get("numerical_source_migration_purpose") != "production"
            or envelope["identity"].get("device_uuid") != UUID
            or [e["event_id"] for e in envelope["state"]["accepted"]] != ["wind_1"]
            or inputs["sha256"] != "df15badeb7bc39b4ca87c36d7cf8cb50ab395c1626682ad06fc79e5431e74798"):
        raise RuntimeError("exact accepted production migration and original wind prefix required")
    plan_ref = spec["execution_plan"]
    plan = read(plan_ref["path"], plan_ref["sha256"])
    if (plan["lock"] != ref or plan["inputs"] != inputs or plan["restart_checkpoint"] != checkpoint
            or plan["base_entrypoint"] != ENTRY or plan["max_event_calls"] != 72000
            or plan["event_wall_s"] != 720000 or plan["gpu_uuid"] != UUID):
        raise RuntimeError("explicit execution budget differs from the restart/source/input binding")
    for source,digest in plan["control_sources"].items():
        if hashlib.sha256(Path(source).read_bytes()).hexdigest() != digest:
            raise RuntimeError("budget controller source changed: " + source)
    runtime = load_pinned_runtime(lock)
    runtime.verify(ref["path"], expected_sha256=ref["sha256"])
    argv = ["--inputs", inputs["path"], "--inputs-sha256", inputs["sha256"],
            "--output", str(R / "model"), "--run-dir", str(R),
            "--restart-from", checkpoint["path"], "--restart-sha256", checkpoint["sha256"],
            "--failure-diagnostics", "--detailed-water-diagnostics"]
    if args.checkpoint_only:
        argv += ["--checkpoint-only"]
    boot = runtime.bootstrap_spec(ref["path"], expected_sha256=ref["sha256"], run_dir=str(R), entrypoint=ENTRY, argv=argv)
    # Keep the exact original cold authentication head. The separately pinned
    # additional controller is explicit; no locked source or target is patched.
    code_index = boot["argv"].index("-c") + 1
    original_bootstrap = boot["argv"][code_index]
    tail = "sys.exit(worker_main(sys.argv[1:]))\n"
    if not original_bootstrap.endswith(tail):
        raise RuntimeError("unrecognized original cold worker bootstrap")
    worker = Path(__file__).with_name("budget_worker.py")
    worker_sha = plan["control_sources"][str(worker)]
    extra = ("import types\n" +
        "control_path=pathlib.Path("+repr(str(worker))+")\n" +
        "control_raw=control_path.read_bytes()\n" +
        "if control_path.is_symlink() or hashlib.sha256(control_raw).hexdigest()!="+repr(worker_sha)+":\n" +
        "    raise RuntimeError('execution budget controller hash differs')\n" +
        "control=types.ModuleType('_masy_water_budget_control')\n" +
        "control.__file__=str(control_path)\n" +
        "sys.modules[control.__name__]=control\n" +
        "exec(compile(control_raw,str(control_path),'exec'),control.__dict__)\n" +
        "sys.exit(control.worker_main(sys.argv[1:],"+repr(plan_ref["path"])+","+repr(plan_ref["sha256"])+"))\n")
    boot["argv"][code_index] = original_bootstrap[:-len(tail)] + extra
    env = {**boot["env"], "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "PYTHONUNBUFFERED": "1", "PYTHONFAULTHANDLER": "1"}
    if env.get("CUDA_VISIBLE_DEVICES") != UUID:
        raise RuntimeError("actual model environment is not pinned to authorized GPU0")
    for name in ("HOME", "TMPDIR", "XDG_CACHE_HOME", "CUPY_CACHE_DIR", "CUDA_CACHE_PATH", "NUMBA_CACHE_DIR", "MPLCONFIGDIR"):
        if name in env:
            Path(env[name]).mkdir(parents=True, exist_ok=True)
    with (R / "actual_bootstrap_LOCAL_ONLY.json").open("x") as stream:
        json.dump(dict(command=boot["argv"], environment=env, lock=ref, inputs=inputs,
                       restart_checkpoint=checkpoint, entrypoint=ENTRY, execution_plan=plan_ref,
                       external_controller=dict(path=str(worker),sha256=worker_sha),
                       original_cold_bootstrap_sha256=hashlib.sha256(original_bootstrap.encode()).hexdigest(),
                       actual_cold_bootstrap_sha256=hashlib.sha256(boot["argv"][code_index].encode()).hexdigest()), stream, indent=2)
        stream.write("\n")
    os.execve(boot["argv"][0], boot["argv"], env)


if __name__ == "__main__":
    main()
