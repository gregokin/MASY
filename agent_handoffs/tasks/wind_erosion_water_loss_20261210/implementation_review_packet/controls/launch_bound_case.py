"""Guard-owned execution of the approved shallow case from its verified initial checkpoint."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys

ENTRY = "masy.paired_shallow_wind_loss_wtw_runner:main"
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
    args = ap.parse_args()
    spec = read(args.spec, args.spec_sha256)
    if (spec["schema"] != "masy.shallow_wind_loss_wtw_production_spec.v1" or spec["entrypoint"] != ENTRY
            or spec["gpu_uuid"] != UUID or os.environ.get("CUDA_VISIBLE_DEVICES") != UUID):
        raise RuntimeError("explicit shallow production scope/device required")
    R = Path(args.run_dir)
    if str(R.resolve(strict=True)) != args.run_dir or args.run_dir != spec["run_dir"] or (R / "model").exists():
        raise RuntimeError("guard-created fresh canonical output required")
    ref = spec["lock"]
    lock = read(ref["path"], ref["sha256"])
    checkpoint = spec["initial_checkpoint"]
    envelope = read(checkpoint["path"], checkpoint["sha256"])
    proof = read(spec["preflight_proof"]["path"], spec["preflight_proof"]["sha256"])
    inputs = spec["inputs"]
    read(str(Path(inputs["path"]) / "input_manifest.json"), inputs["sha256"])
    if (proof["verified"] is not True or proof["source_lock_sha256"] != ref["sha256"]
            or proof["input_manifest_sha256"] != inputs["sha256"]
            or proof["initial_checkpoint"] != checkpoint or envelope["next_event_index"] != 0
            or envelope["head"]["time_s_hex"] != float(0).hex()
            or envelope["identity"]["source_lock_sha256"] != ref["sha256"]
            or envelope["identity"]["input_manifest_sha256"] != inputs["sha256"]):
        raise RuntimeError("the verified initial checkpoint/provenance does not match")
    runtime = load_pinned_runtime(lock)
    runtime.verify(ref["path"], expected_sha256=ref["sha256"])
    argv = ["--inputs", inputs["path"], "--inputs-sha256", inputs["sha256"],
            "--output", str(R / "model"), "--run-dir", str(R),
            "--restart-from", checkpoint["path"], "--restart-sha256", checkpoint["sha256"],
            "--failure-diagnostics", "--detailed-water-diagnostics"]
    boot = runtime.bootstrap_spec(ref["path"], expected_sha256=ref["sha256"], run_dir=str(R), entrypoint=ENTRY, argv=argv)
    env = {**boot["env"], "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "PYTHONUNBUFFERED": "1", "PYTHONFAULTHANDLER": "1"}
    if env.get("CUDA_VISIBLE_DEVICES") != UUID:
        raise RuntimeError("actual model environment is not pinned to authorized GPU0")
    for name in ("HOME", "TMPDIR", "XDG_CACHE_HOME", "CUPY_CACHE_DIR", "CUDA_CACHE_PATH", "NUMBA_CACHE_DIR", "MPLCONFIGDIR"):
        if name in env:
            Path(env[name]).mkdir(parents=True, exist_ok=True)
    with (R / "actual_bootstrap_LOCAL_ONLY.json").open("x") as stream:
        json.dump(dict(command=boot["argv"], environment=env, lock=ref, inputs=inputs,
                       initial_checkpoint=checkpoint, entrypoint=ENTRY), stream, indent=2)
        stream.write("\n")
    os.execve(boot["argv"][0], boot["argv"], env)


if __name__ == "__main__":
    main()
