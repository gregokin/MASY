"""Create a distinct hashed input set for the explicitly approved shallow profile."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import sys

T = Path(__file__).resolve().parent
P = T.parent / "thin_bed_wtw_20261207"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("short", "full"))
    args = ap.parse_args()
    sys.path.insert(0, str(P / "masy_worktree/src"))
    original = P / ("tiny_inputs_01_LOCAL_ONLY" if args.kind == "short" else "proposed_inputs_01_LOCAL_ONLY")
    case = T / "short_case_01_LOCAL_ONLY" if args.kind == "short" else None
    genesis = T / "short_initial_bed_01_LOCAL_ONLY/genesis" if args.kind == "short" else P / "initial_bed_01_LOCAL_ONLY/genesis"
    destination = T / (args.kind + "_inputs_01_LOCAL_ONLY")
    destination.mkdir(exist_ok=False)
    old = json.loads((original / "input_manifest.json").read_text())
    for name, digest in old["files"].items():
        assert sha(original / name) == digest
        source = case / name[5:] if case is not None and name.startswith("case/") else original / name
        if case is not None and name == "reference_regional_slope.npz":
            source = case / name
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    from masy import paired_terrain_runner as paired
    record = dict(old)
    record["schema"] = paired.SHALLOW_WTW_INPUT_SCHEMA
    record["controls"] = {**old["controls"], "soil": dict(paired.SHALLOW_SOIL_CONTROLS)}
    record["genesis"] = dict(directory=str(genesis), manifest_sha256=sha(genesis / "manifest_v2.json"))
    record["files"] = {name: sha(destination / name) for name in old["files"]}
    record["provenance"] = dict(purpose="synthetic engineering control" if args.kind == "short" else "user 5 cm fixed-bed experiment",
        scientific_choices_approved=True, mechanically_nonerodible_base=True,
        fixed_coefficients_from_same_nominal_equal_layer_mapping=True,
        partial_layer_donor_depth_equivalence=False, bare_base_infiltration="zero",
        bottom_drainage="existing above-field-capacity gravity; separately accounted one-way export under positive cover",
        source_manifest_sha256=sha(original / "input_manifest.json"))
    path = destination / "input_manifest.json"
    path.write_text(json.dumps(record, indent=2) + "\n")
    selected = paired.validate_inputs(destination, sha(path), schema=paired.SHALLOW_WTW_INPUT_SCHEMA)
    paired.verify_genesis(record["genesis"])
    assert selected[1]["controls"]["soil"] == paired.SHALLOW_SOIL_CONTROLS
    ref = dict(path=str(destination), sha256=sha(path), kind=args.kind,
               model_launched=False, scientific_choices_pending=False)
    (T / (args.kind + "_input_ref_LOCAL_ONLY.json")).write_text(json.dumps(ref, indent=2) + "\n")
    print(json.dumps(ref))


if __name__ == "__main__":
    main()
