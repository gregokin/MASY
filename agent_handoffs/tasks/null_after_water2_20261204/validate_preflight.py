"""Host-only validation after genuine current-source checkpoint-only GPU setup."""
from pathlib import Path
import argparse
import datetime
import json
import sys

T = Path(__file__).resolve().parent
sys.path.insert(0, str(T))
from launch_null import digest, load_acceptance, read_json, require_previous_complete


def validate(a, lock, acceptance_sha256, checkpoint_only_sha256):
    from masy import triplet_lock as tl
    sys.path[:0] = tl.import_prefix(lock)
    from masy.paired_restart import read_restart, canonical
    from maple_syrup.floating_boundary_checkpoint_cuda import read_accepted_boundary_manifest
    root = Path(a["preflight_run"]) / "model"
    if digest(root / "checkpoint_only.json") != checkpoint_only_sha256:
        raise ValueError("externally observed checkpoint-only record changed")
    info = read_json(root / "checkpoint_only.json")
    setup = read_json(root / "setup.json")
    progress = read_json(root / "progress.json")
    if (info.get("physical_event_executed") is not False or info.get("next_event_index") != 0
            or info.get("next_event") != "wind_1" or info.get("time_s_hex") != "0x0.0p+0"
            or info.get("source_lock_sha256") != a["lock"]["sha256"]
            or progress.get("accepted_events") != [] or progress.get("active_event") is not None
            or progress.get("counters", {}).get("wind_blocks") != 0
            or progress.get("counters", {}).get("accepted_water_steps") != 0):
        raise ValueError("preflight advanced transport or lacks a genuine clock-zero checkpoint")
    if (setup.get("scenario_kind") != "null"
            or setup.get("initial_full_holder_digest", {}).get("sha256") != a["initial_full_holder_digest"]
            or setup.get("initial_full_holder_digest", {}).get("host_equals_device") is not True
            or setup.get("soil_config_sha256") != a["soil_config_sha256"]
            or setup.get("shape") != a["shape"] or setup.get("n_active") != a["n_active"]
            or setup.get("genesis", {}).get("manifest_sha256") != a["genesis_manifest_sha256"]
            or setup.get("frozen_regional_plane_all_fields_bitwise_equal") is not True):
        raise ValueError("full native starting bed/soil/domain differs from scenario A")
    old_inputs = a["original_null_inputs"]
    old_manifest_path = Path(old_inputs["path"]) / "input_manifest.json"
    if digest(old_manifest_path) != old_inputs["sha256"]:
        raise ValueError("original null forcing manifest changed")
    old_manifest = read_json(old_manifest_path)
    new_manifest = read_json(Path(a["inputs"]["path"]) / "input_manifest.json")
    if old_manifest["files"] != new_manifest["files"]:
        raise ValueError("terrain/forcing file table differs from original null scenario")
    for name, sha in new_manifest["files"].items():
        if digest(Path(a["inputs"]["path"]) / name) != sha:
            raise ValueError("preflight terrain/forcing bytes changed: " + name)
    cp = info["checkpoint"]
    e, receipts, native_dir = read_restart(cp["path"], cp["sha256"])
    if canonical(e["setup"]) != canonical(setup):
        raise ValueError("checkpoint setup differs from the checked setup record")
    if (e["next_event_index"] != 0 or e["state"]["accepted"] != []
            or e["head"]["role"] != "boundary" or e["head"]["time_s_hex"] != "0x0.0p+0"
            or e["identity"]["source_lock_sha256"] != a["lock"]["sha256"]
            or e["identity"]["input_manifest_sha256"] != a["inputs"]["sha256"]
            or e["identity"].get("hydraulics") != a["hydraulic_identity"]
            or e["epoch"].get("kind") != "original"
            or receipts["winds"] or receipts["occurrences"]):
        raise ValueError("new current-source native initial checkpoint identity differs")
    native = read_accepted_boundary_manifest(native_dir, e["identity"], e["native"]["manifest_sha256"])
    paths = [root / "checkpoint_only.json", root / "setup.json", root / "progress.json",
        Path(cp["path"]), Path(cp["path"]).parent / e["receipts"]["file"],
        native_dir / "accepted_boundary_checkpoint.json"]
    for name, row in native["files"].items():
        path = native_dir / name
        if path.is_symlink() or path.stat().st_size != row["size"] or digest(path) != row["sha256"]:
            raise ValueError("native checkpoint payload changed: " + name)
        paths.append(path)
    return dict(schema="masy.null_successor.validation.v1", accepted=True, acceptance_sha256=acceptance_sha256,
        initial_full_holder_digest_bitwise_equal=True, soil_config_equal=True,
        domain_equal=True, forcing_equal=True, next_event_index=0, next_event="wind_1",
        time_s_hex="0x0.0p+0", runner_profile="masy.paired_terrain_runner.current_20261203.cuda.v1",
        checkpoint_only_sha256=checkpoint_only_sha256,
        initial_full_holder_digest_sha256=a["initial_full_holder_digest"],
        original_initial_full_holder_digest_sha256=a["initial_full_holder_digest"],
        source_lock_sha256=a["lock"]["sha256"], input_manifest_sha256=a["inputs"]["sha256"],
        lock_sha256=a["lock"]["sha256"], inputs_sha256=a["inputs"]["sha256"],
        initial_full_holder_digest=a["initial_full_holder_digest"],
        physical_event_executed=False, checkpoint=cp, initial_native_manifest_sha256=e["native"]["manifest_sha256"],
        artifacts=[dict(path=str(p), sha256=digest(p)) for p in paths],
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat())


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--acceptance", required=True)
    ap.add_argument("--acceptance-sha256", required=True)
    ap.add_argument("--checkpoint-only-sha256", required=True)
    args = ap.parse_args()
    a, lock, _ = load_acceptance(args.acceptance, args.acceptance_sha256)
    require_previous_complete(a)
    receipt = validate(a, lock, args.acceptance_sha256, args.checkpoint_only_sha256)
    path = Path(a["preflight_validation_path"])
    with path.open("x") as f:
        json.dump(receipt, f, sort_keys=True, indent=2)
        f.write("\n")
    path.chmod(0o444)
    print(json.dumps(dict(accepted=True, path=str(path), sha256=digest(path))))


if __name__ == "__main__":
    main()
