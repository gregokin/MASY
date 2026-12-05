"""Host-only validation after genuine current-source checkpoint-only GPU setup."""
from pathlib import Path
import argparse
import datetime
import json
import sys

T = Path(__file__).resolve().parent
sys.path.insert(0, str(T))
from launch_scenario import digest, load_acceptance, read_json, require_previous_complete


def validate_forcing_inputs(a, setup):
    old_inputs = a["base_inputs"]
    old_manifest_path = Path(old_inputs["path"]) / "input_manifest.json"
    if digest(old_manifest_path) != old_inputs["sha256"]:
        raise ValueError("base forcing manifest changed")
    old_manifest = read_json(old_manifest_path)
    new_manifest = read_json(Path(a["inputs"]["path"]) / "input_manifest.json")
    changed = {"wind.yaml", "case/wind.yaml", "scenario.csv"}
    added = {"wind_1.yaml", "wind_2.yaml"}
    if (set(new_manifest["files"]) != set(old_manifest["files"]) | added
            or any(new_manifest["files"][name] != sha for name, sha in old_manifest["files"].items() if name not in changed)
            or new_manifest["controls"] != old_manifest["controls"]
            or new_manifest["genesis"] != old_manifest["genesis"]):
        raise ValueError("only the declared wind/sequence inputs may differ from the completed baseline")
    if any(new_manifest["files"][name] != new_manifest["files"]["wind_1.yaml"]
            for name in ("wind.yaml", "case/wind.yaml")):
        raise ValueError("native case/admission wind and required default record must equal the first requested wind")
    from masy.paired_terrain_runner import parse_sequence
    from masy.paired_current_wind import SequentialWindOccurrence
    sequence = parse_sequence((Path(a["inputs"]["path"]) / "scenario.csv").read_bytes(), "wind",
        input_schema=new_manifest["schema"], files=new_manifest["files"])
    if digest(Path(old_inputs["path"]) / "scenario.csv") != old_manifest["files"]["scenario.csv"]:
        raise ValueError("baseline sequence bytes changed")
    base_sequence = parse_sequence((Path(old_inputs["path"]) / "scenario.csv").read_bytes(),
        old_manifest["scenario_kind"], input_schema=old_manifest["schema"], files=old_manifest["files"])
    if ({k: v for k, v in sequence.items() if k not in ("schema", "events")}
            != {k: v for k, v in base_sequence.items() if k not in ("schema", "events")}):
        raise ValueError("non-wind sequence controls differ from the completed baseline")
    metadata = setup.get("wind_events", [])
    if (len(metadata) != 2 or [m["event_id"] for m in metadata] != ["wind_1", "wind_2"] or "wind_file" in setup):
        raise ValueError("native setup lacks truthful per-event wind metadata")
    rows = [r for r in sequence["events"] if r["event_type"] == "wind"]
    if [(r["event_id"], r["event_file"]) for r in rows] != [("wind_1", "wind_1.yaml"), ("wind_2", "wind_2.yaml")]:
        raise ValueError("the west/east event-file mapping differs")
    for index, (row, direction) in enumerate(zip(rows, (90.0, 270.0))):
        occ = SequentialWindOccurrence.read(Path(a["inputs"]["path"]) / row["event_file"],
            index=index, occurrence_id=row["event_id"])
        if occ.sha256 != new_manifest["files"][row["event_file"]]:
            raise ValueError("wind event body differs from its native occurrence hash")
        if (len(occ.blocks) != 24 or occ.declared_duration_s != 7200.0
                or any(float(b.direction_deg) != direction or float(b.shear_velocity_m_s) != 0.8 or float(b.duration_s) != 300.0 for b in occ.blocks)):
            raise ValueError("native wind record does not match the requested model-relative west/east forcing")
        expected = dict(event_file=row["event_file"], file_sha256=occ.sha256, occurrence_index=index,
            occurrence_id=row["event_id"], occurrence_sha256=occ.occurrence_sha256,
            declared_duration_s=occ.declared_duration_s, blocks=len(occ.blocks))
        if any(metadata[index].get(k) != v for k, v in expected.items()):
            raise ValueError("native setup wind metadata differs from independently parsed occurrences")
    if sequence["water_duration_s"] != 600.0 or sequence["water_intensity_mm_h"] != 360.0:
        raise ValueError("rain forcing differs from the completed baseline")
    for name, sha in new_manifest["files"].items():
        if digest(Path(a["inputs"]["path"]) / name) != sha:
            raise ValueError("preflight terrain/forcing bytes changed: " + name)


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
    if (setup.get("scenario_kind") != "wind"
            or setup.get("initial_full_holder_digest", {}).get("sha256") != a["initial_full_holder_digest"]
            or setup.get("initial_full_holder_digest", {}).get("host_equals_device") is not True
            or setup.get("soil_config_sha256") != a["soil_config_sha256"]
            or setup.get("shape") != a["shape"] or setup.get("n_active") != a["n_active"]
            or setup.get("genesis", {}).get("manifest_sha256") != a["genesis_manifest_sha256"]
            or setup.get("frozen_regional_plane_all_fields_bitwise_equal") is not True):
        raise ValueError("full native starting bed/soil/domain differs from the completed baseline")
    validate_forcing_inputs(a, setup)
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
    return dict(schema="masy.west_east.validation.v1", accepted=True, acceptance_sha256=acceptance_sha256,
        initial_full_holder_digest_bitwise_equal=True, soil_config_equal=True,
        domain_equal=True, non_wind_inputs_equal=True, wind_directions_verified=True, forcing_equal=False, next_event_index=0, next_event="wind_1",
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
