"""Author a small synthetic 5 cm counterpart through the accepted native compiler."""
from pathlib import Path
import hashlib
import json
import shutil
import sys

T = Path(__file__).resolve().parent
P = T.parent / "thin_bed_wtw_20261207"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ref = P / "preprocessing_runtime_01_LOCAL_ONLY/code/triplet_lock.json"
    lock = json.loads(ref.read_text())
    assert sha(ref) == "981a3ef73e607d0dd96cd09bbcf182b8eb6675b2ce33360ae95d32ac5daaa8d5"
    sys.path.insert(0, str(Path(lock["objects"]["masy"]["path"]) / "source/src"))
    from masy import triplet_current_terrain_runtime as runtime, triplet_lock
    runtime.verify(ref, expected_sha256=sha(ref))
    sys.path[:0] = triplet_lock.import_prefix(lock)
    import numpy as np
    import yaml
    from maple_syrup import native_case_profile as ncp
    from maple.core.types.topographic_commit import committed_elevation_m
    from maple.case_tools.generators.regional_plane import regional_slope_result_to_arrays
    original = P / "tiny_inputs_01_LOCAL_ONLY"
    inputs = json.loads((original / "input_manifest.json").read_text())
    for name, digest in inputs["files"].items():
        assert sha(original / name) == digest
    G = Path(inputs["genesis"]["directory"])
    assert sha(G / "manifest_v2.json") == inputs["genesis"]["manifest_sha256"]
    old_genesis = json.loads((G / "manifest_v2.json").read_text())
    for name, row in old_genesis["artifacts"].items():
        assert sha(G / name) == row["sha256"]
    world = np.load(G / "elevation_south_first.npy", allow_pickle=False)
    original_north = np.loadtxt(original / "case/source/surface.asc", skiprows=6)
    valid_north = original_north != -32767.
    mask = np.ascontiguousarray(np.flipud(valid_north))
    base = np.where(valid_north, np.flipud(world), -32767.)
    surface = np.where(valid_north, base + .05, -32767.)
    C = T / "short_case_01_LOCAL_ONLY"
    (C / "source").mkdir(parents=True, exist_ok=False)
    header = "\n".join((original / "case/source/surface.asc").read_text().splitlines()[:6]) + "\n"
    for name, values in (("base", base), ("surface", surface)):
        with (C / "source" / (name + ".asc")).open("x") as stream:
            stream.write(header)
            np.savetxt(stream, values, fmt="%.17g")
    case = yaml.safe_load((original / "case/case.yaml").read_text())
    case["run_name"] = "masy_synthetic_shallow_basal_qualification"
    case["topography"]["nz"] = 1
    assert case["fixed_base"]["sediment_input"] == "total_surface"
    (C / "case.yaml").write_text(yaml.safe_dump(case, sort_keys=False))
    for name in ("model.yaml", "wind.yaml", "slope.yaml"):
        shutil.copyfile(original / "case" / name, C / name)
    source = ncp.verify_source_profile(Path(lock["qualification"]["maple_bundle"]["target"]),
        expected_syrup_digest=lock["qualification"]["sources"]["syrup"]["package_sha256"],
        profile=lock["qualification"]["native_profile"])
    compiled = ncp.admit_package_case(source, C).compiled
    assert np.array_equal(compiled.domain.valid_mask, mask)
    assert np.array_equal(compiled.fixed_base.elevation_m[mask], world[mask])
    np.testing.assert_array_equal(committed_elevation_m(compiled.committed_topography)[mask], np.flipud(surface)[mask])
    np.savez(C / "reference_regional_slope.npz", **regional_slope_result_to_arrays(compiled.regional_slope_result))
    scene = dict(synthetic=True, scope="small engineering control; not the user's full landscape",
        fixed_base_sha256=compiled.fixed_base.sha256, domain_sha256=compiled.domain.sha256,
        native_depth_fp_tolerance_m=64 * np.finfo(float).eps * max(1., float(np.abs(world[mask]).max())),
        authored_artifacts={str(p.relative_to(C)): dict(sha256=sha(p), bytes=p.stat().st_size)
                           for p in sorted(C.rglob("*")) if p.is_file()})
    (C / "landscape_manifest.json").write_text(json.dumps(scene, indent=2) + "\n")
    spec = json.loads((P / "genesis_spec_LOCAL_ONLY.json").read_text())
    spec.update(output=str(T / "short_initial_bed_01_LOCAL_ONLY"), case_directory=str(C),
                landscape_manifest_sha256=sha(C / "landscape_manifest.json"))
    path = T / "short_genesis_spec_LOCAL_ONLY.json"
    path.write_text(json.dumps(spec, indent=2) + "\n")
    source.recheck()
    print(json.dumps(dict(spec=str(path), sha256=sha(path), shape=list(mask.shape), n_active=int(mask.sum()),
                         user_landscape_executed=False)))


if __name__ == "__main__":
    main()
