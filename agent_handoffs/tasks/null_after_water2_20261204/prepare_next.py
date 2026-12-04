"""CPU-only preparation of the user-requested serial null scenario.

Reuses accepted current-source qualification; does not run a GPU model or change
any existing run. Saved genesis and forcing stay local.
"""
from pathlib import Path
import hashlib
import json
import shutil
import sys

T = Path(__file__).resolve().parent
UPSTREAM = T.parent / "upstream_integration_20261203"
ORIGINAL = T.parent / "paired_rotated_crop_runs_20261201"
EXPECTED_Q = "b854d303115b4ff5a4154e2bd7cd1a4935fb55697eb758fe141a57efc4274c36"
EXPECTED_INPUT = "de4ea78f45098fc12b9ae80a0b1ac4623a0b29a017b35afd2caa4e55f04e0e34"
GPU = "GPU-b02858c1-29c3-9ea9-33b1-831c33f8cf75"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")


def main():
    qpath = UPSTREAM / "latest_public_runtime_01/qualification.json"
    if digest(qpath) != EXPECTED_Q:
        raise ValueError("accepted current-upstream qualification changed")
    q = json.loads(qpath.read_text())
    sys.path.insert(0, str(UPSTREAM / "masy_worktree/src"))
    from masy import triplet_current_terrain_runtime as runtime
    from masy import triplet_lock as tl

    old_root = ORIGINAL / "inputs_null_02_LOCAL_ONLY"
    old_manifest = old_root / "input_manifest.json"
    if digest(old_manifest) != EXPECTED_INPUT:
        raise ValueError("original null forcing manifest changed")
    old = json.loads(old_manifest.read_text())
    new_root = T / "inputs_null_current_01_LOCAL_ONLY"
    new_root.mkdir(exist_ok=True)
    for name, sha in old["files"].items():
        source = old_root / name
        target = new_root / name
        if source.is_symlink() or digest(source) != sha:
            raise ValueError("original input changed: " + name)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if digest(target) != sha:
                raise ValueError("existing successor input differs: " + name)
        else:
            shutil.copyfile(source, target)
        if digest(source) != sha or digest(target) != sha:
            raise ValueError("concurrent input change: " + name)
        target.chmod(0o444)
    new = json.loads(json.dumps(old))
    new["schema"] = "masy.paired_bare_inputs.v2"
    new["controls"]["hydraulics"] = dict(
        kind="local_inertial", limiter="donor",
        friction_treatment="implicit_quadratic", momentum_weight=1.0, cfl_max=0.5)
    new["provenance"]["requested_source_selection"] = dict(
        branch="integration/masy-current-upstreams-20261203",
        previous_input_manifest_sha256=EXPECTED_INPUT,
        prior_input_files_byte_identical=True,
        original_genesis_reused=True,
        scientific_controls="qualified current local-inertial donor; no experimental pressure solver")
    new_manifest = new_root / "input_manifest.json"
    if new_manifest.exists():
        if json.loads(new_manifest.read_text()) != new:
            raise ValueError("existing successor input manifest differs")
    else:
        write_json(new_manifest, new)
    (new_root / "input_manifest.json").chmod(0o444)
    if digest(old_manifest) != EXPECTED_INPUT:
        raise ValueError("original manifest changed during preparation")

    proposals = {name: {key: value[key] for key in ("repo", "ref")}
                 for name, value in q["sources"].items()}
    draft = runtime.draft_qualification(proposals, interpreter=q["interpreter"],
        maple_bundle=q["maple_bundle"], device=dict(logical_ordinal=0, physical_uuid=GPU),
        entrypoints=("masy.paired_current_runner:main",), limits=q["limits"])
    next_q = draft["qualification"]
    if next_q["sources"] != q["sources"]:
        raise ValueError("one or more of the four accepted sources changed")
    next_q["status"] = "qualified"
    base = T / "runtime_01"
    base.mkdir()
    (base / "unqualified_observation.json").write_bytes(tl.canonical(draft))
    next_q_path = base / "qualification.json"
    next_q_path.write_bytes(tl.canonical(next_q))
    q_sha = digest(next_q_path)
    result = runtime.prepare(str(next_q_path), expected_sha256=q_sha, destination=str(base / "code"))
    runtime.verify(result["lock"]["path"], expected_sha256=result["lock"]["sha256"])
    result.update(qualification_sha256=q_sha, accepted_code_qualification_sha256=EXPECTED_Q,
        code_only=True, full_crop_gpu_preflight_pending=True, model_executed=False,
        inputs=dict(path=str(new_root), sha256=digest(new_root / "input_manifest.json")))
    write_json(base / "prepared.json", result)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
