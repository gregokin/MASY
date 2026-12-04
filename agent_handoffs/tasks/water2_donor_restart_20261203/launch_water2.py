"""Cold donor-enabled water2, only after externally bound independent acceptance."""
from pathlib import Path
import hashlib
import json
import os
import sys

T = Path(__file__).resolve().parent
REQUIRED_EVIDENCE = {"physical_recovery", "independent_review", "source_audit",
                     "native_cpu", "native_cuda", "saved_failure_gpu", "masy_checks"}


def validate_evidence(refs):
    if not isinstance(refs, list) or not refs:
        raise ValueError("named physical and independent-review evidence required")
    roles = []
    for ref in refs:
        if not isinstance(ref, dict) or set(ref) != {"role", "path", "sha256"}:
            raise ValueError("named qualification evidence reference required")
        roles.append(ref["role"])
        if hashlib.sha256(Path(ref["path"]).read_bytes()).hexdigest() != ref["sha256"]:
            raise ValueError("accepted qualification evidence changed: " + ref["path"])
    if len(roles) != len(set(roles)) or not REQUIRED_EVIDENCE.issubset(roles):
        raise ValueError("missing or duplicate named qualification evidence")


def validate_checkpoint(checkpoint, lock_sha256, inputs_sha256):
    from masy.paired_restart import read_restart
    envelope, _, _ = read_restart(checkpoint["path"], checkpoint["sha256"])
    if (envelope["next_event_index"] != 3
            or [r["event_id"] for r in envelope["state"]["accepted"]] != ["wind_1", "water_1", "wind_2"]
            or envelope["head"]["role"] != "boundary"
            or envelope["head"]["time_s_hex"] != "0x1.0b8e666666664p+14"
            or envelope["identity"].get("hydraulic_limiter") != "donor"
            or envelope["identity"].get("source_lock_sha256") != lock_sha256
            or envelope["identity"].get("input_manifest_sha256") != inputs_sha256
            or envelope["epoch"].get("kind") != "legacy_wind2_recovery"):
        raise ValueError("only the qualified donor-bound original wind2 checkpoint may launch water2")
    return envelope


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    run_dir = Path(argv[0]).resolve(strict=True)
    raw = (T / "acceptance_LOCAL_ONLY.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != argv[1]:
        raise ValueError("external donor-restart acceptance hash differs")
    accepted = json.loads(raw)
    if accepted["accepted"] is not True or accepted["next_event"] != "water_2":
        raise ValueError("independent accepted water2 qualification required")
    validate_evidence(accepted["evidence"])
    ref = accepted["lock"]
    lock_raw = Path(ref["path"]).read_bytes()
    if hashlib.sha256(lock_raw).hexdigest() != ref["sha256"]:
        raise ValueError("donor compatibility runtime lock changed")
    lock = json.loads(lock_raw)
    source = Path(lock["objects"]["masy"]["path"]) / "source"
    for row in lock["qualification"]["sources"]["masy"]["files"]:
        f = source / row[0]
        if (f.is_symlink() or f.stat().st_mode & 0o222 or f.stat().st_size != row[1]
                or hashlib.sha256(f.read_bytes()).hexdigest() != row[2]):
            raise ValueError("frozen MASY bootstrap source changed")
    sys.path.insert(0, str(source / "src"))
    from masy import triplet_terrain_runtime as rt
    rt.verify(ref["path"], expected_sha256=ref["sha256"])
    checkpoint, inputs = accepted["checkpoint"], accepted["inputs"]
    validate_checkpoint(checkpoint, ref["sha256"], inputs["sha256"])
    if hashlib.sha256((Path(inputs["path"]) / "input_manifest.json").read_bytes()).hexdigest() != inputs["sha256"]:
        raise ValueError("original forcing/case inputs changed")
    args = ["--inputs", inputs["path"], "--inputs-sha256", inputs["sha256"],
            "--output", str(run_dir / "model"), "--run-dir", str(run_dir),
            "--failure-diagnostics", "--detailed-water-diagnostics", "--hydraulic-limiter", "donor",
            "--restart-from", checkpoint["path"], "--restart-sha256", checkpoint["sha256"]]
    spec = rt.bootstrap_spec(ref["path"], expected_sha256=ref["sha256"], run_dir=str(run_dir),
                             entrypoint="masy.paired_terrain_runner:main", argv=args)
    if spec["env"]["CUDA_VISIBLE_DEVICES"] != os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise ValueError("guard device differs from locked donor runtime")
    env = {**spec["env"], "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "PYTHONUNBUFFERED": "1", "PYTHONFAULTHANDLER": "1"}
    (run_dir / "actual_bootstrap_LOCAL_ONLY.json").write_text(json.dumps(dict(
        command=spec["argv"], environment=env, lock=ref, restart=checkpoint,
        next_event="water_2", hydraulic_limiter="donor", earlier_transport_forbidden=True), indent=2) + "\n")
    os.execve(spec["argv"][0], spec["argv"], env)


if __name__ == "__main__":
    main()
