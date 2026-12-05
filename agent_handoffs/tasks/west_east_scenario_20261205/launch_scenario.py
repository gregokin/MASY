"""Hash-bound cold launcher for the current-source west/east scenario."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys

T = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path, limit=8 << 20):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError("plain bounded JSON required: " + str(path))
    raw = path.read_bytes()
    if len(raw) > limit:
        raise ValueError("JSON grew beyond bound")
    return json.loads(raw)


def same_birth_alive(birth):
    try:
        fields = Path('/proc/{}/stat'.format(birth['pid'])).read_text().rsplit(')', 1)[1].split()
    except FileNotFoundError:
        return False
    return fields[19] == str(birth['start_ticks']) and fields[0] not in ('Z', 'X')


def require_previous_complete(a):
    previous = a["previous"]
    guard = read_json(previous["guard_exit"])
    result = read_json(previous["result"])
    if not (guard.get("success") is True and guard.get("complete") is True
            and guard.get("physical_completion_claimed") is True
            and guard.get("model_exit_code") == 0
            and guard.get("reaping", {}).get("verified") is True
            and guard.get("sources_unchanged_at_exit") is True
            and guard.get("violations") == []):
        raise ValueError("previous scenario has no accepted successful terminal guard receipt")
    if not (result.get("complete") is True and result.get("physical_complete") is True
            and result.get("source_lock", {}).get("lock_sha256") == previous["lock_sha256"]
            and result.get("input_manifest_sha256") == previous["inputs_sha256"]
            and [r["event_id"] for r in result.get("accepted_events", [])]
                == ["wind_1", "water_1", "wind_2", "water_2"]
            and result.get("sediment_budget", {}).get("closes_within_native_bounds") is True):
        raise ValueError("previous native model result is incomplete or has a different identity")
    for key in ("model", "supervisor"):
        birth = previous[key]
        observed = guard.get(key, {})
        if any(str(observed.get(k)) != str(birth[k]) for k in ("pid", "start_ticks")):
            raise ValueError("previous terminal process identity differs: " + key)
        if same_birth_alive(birth):
            raise ValueError("previous process has not exited: " + key)


def load_acceptance(path, sha256):
    if digest(path) != sha256:
        raise ValueError("external scenario acceptance hash differs")
    a = read_json(path)
    if a.get("accepted") is not True or a.get("unresolved_blocking_findings") != []:
        raise ValueError("independent acceptance required")
    for group in ("evidence", "controls"):
        for ref in a[group]:
            if digest(ref["path"]) != ref["sha256"]:
                raise ValueError("accepted " + group + " changed: " + ref["path"])
    ref = a["lock"]
    if digest(ref["path"]) != ref["sha256"]:
        raise ValueError("current-source lock changed")
    lock = read_json(ref["path"])
    if lock["qualification"]["device"]["physical_uuid"] != a["physical_uuid"]:
        raise ValueError("locked device differs")
    source = Path(lock["objects"]["masy"]["path"]) / "source"
    for row in lock["qualification"]["sources"]["masy"]["files"]:
        f = source / row[0]
        if (f.is_symlink() or f.stat().st_mode & 0o222 or f.stat().st_size != row[1]
                or digest(f) != row[2]):
            raise ValueError("immutable bootstrap source changed")
    sys.path.insert(0, str(source / "src"))
    from masy import triplet_current_terrain_runtime as runtime
    runtime.verify(ref["path"], expected_sha256=ref["sha256"])
    inputs = a["inputs"]
    if digest(Path(inputs["path"]) / "input_manifest.json") != inputs["sha256"]:
        raise ValueError("scenario input manifest changed")
    return a, lock, runtime


def validation_checkpoint(a, acceptance_sha256):
    receipt = read_json(a["preflight_validation_path"])
    if (receipt.get("accepted") is not True
            or receipt.get("acceptance_sha256") != acceptance_sha256
            or receipt.get("lock_sha256") != a["lock"]["sha256"]
            or receipt.get("inputs_sha256") != a["inputs"]["sha256"]
            or receipt.get("initial_full_holder_digest") != a["initial_full_holder_digest"]
            or receipt.get("physical_event_executed") is not False):
        raise ValueError("matching accepted full-domain preflight required")
    for ref in receipt["artifacts"]:
        if digest(ref["path"]) != ref["sha256"]:
            raise ValueError("preflight artifact changed: " + ref["path"])
    ref = receipt["checkpoint"]
    if digest(ref["path"]) != ref["sha256"]:
        raise ValueError("preflight checkpoint changed")
    from masy.paired_restart import read_restart
    e, _, _ = read_restart(ref["path"], ref["sha256"])
    if (e["next_event_index"] != 0 or e["state"]["accepted"] != []
            or e["head"]["role"] != "boundary" or e["head"]["time_s_hex"] != "0x0.0p+0"
            or e["identity"]["source_lock_sha256"] != a["lock"]["sha256"]
            or e["identity"]["input_manifest_sha256"] != a["inputs"]["sha256"]
            or e["identity"].get("hydraulics") != a["hydraulic_identity"]):
        raise ValueError("only the accepted current-source clock-zero checkpoint can launch")
    return ref


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--mode", choices=("checkpoint", "production"), required=True)
    ap.add_argument("--checkpoint-only", action="store_true")
    ap.add_argument("--acceptance", required=True)
    ap.add_argument("--acceptance-sha256", required=True)
    ap.add_argument("--run", required=True)
    args = ap.parse_args(argv)
    if args.checkpoint_only != (args.mode == "checkpoint"):
        raise ValueError("checkpoint mode requires --checkpoint-only; production forbids it")
    a, _, runtime = load_acceptance(args.acceptance, args.acceptance_sha256)
    require_previous_complete(a)
    run_dir = Path(args.run).resolve(strict=True)
    expected = a["preflight_run"] if args.mode == "checkpoint" else a["production_run"]
    if str(run_dir) != expected or (run_dir / "model").exists():
        raise ValueError("fresh declared run directory required; no replay or overwrite")
    ref, inputs = a["lock"], a["inputs"]
    native_args = ["--inputs", inputs["path"], "--inputs-sha256", inputs["sha256"],
        "--output", str(run_dir / "model"), "--run-dir", str(run_dir),
        "--failure-diagnostics", "--detailed-water-diagnostics"]
    checkpoint = None
    if args.mode == "checkpoint":
        native_args += ["--checkpoint-only"]
    else:
        checkpoint = validation_checkpoint(a, args.acceptance_sha256)
        native_args += ["--restart-from", checkpoint["path"], "--restart-sha256", checkpoint["sha256"]]
    selected = os.environ.get("CUDA_VISIBLE_DEVICES")
    if selected != a["physical_uuid"]:
        raise ValueError("launcher device differs from accepted GPU1 runtime")
    for relative in ("home", "tmp", "cache/cupy", "cache/cuda", "cache/numba", "cache/matplotlib"):
        (run_dir / relative).mkdir(parents=True, exist_ok=True)
    spec = runtime.bootstrap_spec(ref["path"], expected_sha256=ref["sha256"],
        run_dir=str(run_dir), entrypoint="masy.paired_current_runner:main", argv=native_args)
    if spec["env"]["CUDA_VISIBLE_DEVICES"] != selected:
        raise ValueError("bootstrap device differs from accepted GPU1 runtime")
    env = {**spec["env"], "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "PYTHONUNBUFFERED": "1", "PYTHONFAULTHANDLER": "1"}
    with (run_dir / "actual_bootstrap_LOCAL_ONLY.json").open("x") as f:
        json.dump(dict(command=spec["argv"], environment=env, lock=ref, checkpoint=checkpoint,
            mode=args.mode, inputs=inputs, acceptance_sha256=args.acceptance_sha256), f, indent=2)
        f.write("\n")
    os.execve(spec["argv"][0], spec["argv"], env)


if __name__ == "__main__":
    main()
