"""Independent read-only verification of the full 5 cm checkpoint and its cold restore."""
from pathlib import Path
import datetime
import hashlib
import importlib.util
import json
import os
import sys

import numpy as np

T = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for body in iter(lambda: stream.read(1 << 20), b""):
            h.update(body)
    return h.hexdigest()


def equal(a, b, name):
    if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
        raise RuntimeError("native initial/restore array differs: " + name)


def require_closed_launch(launch):
    if (launch.get('status') != 'closed' or type(launch.get('exit_code')) is not int
            or launch['exit_code'] != 0 or launch.get('reaped') is not True
            or 'termination_reason' not in launch or launch['termination_reason'] is not None):
        raise RuntimeError('native qualification did not close normally and genuinely reap')


def main():
    cache=T/'full_proof_cache_LOCAL_ONLY/numba'
    cache.mkdir(parents=True,exist_ok=True)
    os.environ['NUMBA_CACHE_DIR']=str(cache)
    ref = json.loads((T / "runtime_01_LOCAL_ONLY/prepared.json").read_text())["lock"]
    if sha(ref['path']) != ref['sha256']:
        raise RuntimeError('source lock differs from its external SHA256')
    lock = json.loads(Path(ref["path"]).read_text())
    spec = importlib.util.spec_from_file_location('verified_preflight_bootstrap', T/'launch_bound_case.py')
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    runtime = helper.load_pinned_runtime(lock)
    runtime.verify(ref['path'], expected_sha256=ref['sha256'])
    sys.path[:0] = lock["sys_path_prefix"]
    from maple.io.outputs.snapshot import load_state_snapshot
    from masy.paired_restart import read_restart
    from maple_syrup import floating_boundary_checkpoint_cuda as native
    inputs_ref = json.loads((T / "full_input_ref_LOCAL_ONLY.json").read_text())
    inputs = json.loads((Path(inputs_ref["path"]) / "input_manifest.json").read_text())
    G = Path(inputs["genesis"]["directory"])
    genesis = json.loads((G / "manifest_v2.json").read_text())
    if sha(G / "manifest_v2.json") != inputs["genesis"]["manifest_sha256"]:
        raise RuntimeError("initial native genesis manifest changed")
    for name, row in genesis["artifacts"].items():
        if sha(G / name) != row["sha256"]:
            raise RuntimeError("initial native genesis artifact changed")
    snapshot = load_state_snapshot(G / "native_state.npz")
    mask = snapshot["domain"].valid_mask
    initial_world = np.load(G / "elevation_south_first.npy", allow_pickle=False)
    if mask.shape != (259, 202) or int(mask.sum()) != 46646:
        raise RuntimeError("the checkpoint is not the requested reduced, rotated footprint")
    A = T / "full_preflight_01_LOCAL_ONLY"
    B = T / "full_preflight_restore_01_LOCAL_ONLY"
    folders = [p / "model/restart/after_00_initial.native" for p in (A, B)]
    metadata = []
    count = 0
    for R, N in zip((A, B), folders):
        launch = json.loads((R / "launch_LOCAL_ONLY.json").read_text())
        require_closed_launch(launch)
        checkpoint_only = json.loads((R / "model/checkpoint_only.json").read_text())
        if not (launch["exit_code"] == 0 and launch["reaped"] is True
                and checkpoint_only["physical_event_executed"] is False
                and checkpoint_only["time_s_hex"] == 0.0.hex() and checkpoint_only["next_event_index"] == 0):
            raise RuntimeError("clock-zero native checkpoint check did not genuinely finish")
        cp_ref=json.loads((R/'model/last_checkpoint.json').read_text())
        envelope, _receipts, directory=read_restart(cp_ref['path'],cp_ref['sha256'])
        if directory != N:
            raise RuntimeError('preflight checkpoint directory differs from its authenticated envelope')
        meta=native.read_accepted_boundary_manifest(N,envelope['identity'],envelope['native']['manifest_sha256'])
        if meta['receipt']['n_arrays'] != 49:
            raise RuntimeError('preflight checkpoint has the wrong native holder census')
        for filename,row in meta['files'].items():
            if (N/filename).stat().st_size != row['size'] or sha(N/filename) != row['sha256']:
                raise RuntimeError('preflight native payload differs from its sealed manifest')
        metadata.append(meta)
        if (meta["config"]["bottom_drainage"] != "open_through_base" or meta["root"]["diffusion_mode"] != "constant"
                or meta["identity"]["source_lock_sha256"] != ref["sha256"]
                or meta["identity"]["input_manifest_sha256"] != inputs_ref["sha256"]):
            raise RuntimeError("native preflight source/input/soil policy differs")
        if meta["head"]["t_s_hex"] != 0.0.hex() or meta["head"]["role"] != "boundary":
            raise RuntimeError("initial native checkpoint is not an accepted zero-clock boundary")
        if (meta['wind_context']['record'].get('soil_water_policy') != 'remove_net_erosion'
                or meta['head']['record']['ledger'].get('wind_erosion_loss_m3') != 0.0):
            raise RuntimeError('native initial water-loss policy or its zero ledger is not bound')
        if (envelope['identity'].get('wind_soil_water_policy') != 'remove_net_erosion'
                or envelope['state'].get('wind_erosion_loss_m3') != 0.0):
            raise RuntimeError('combined initial checkpoint does not bind the new loss policy')
    for filename in ("native_bed.npz", "boundary_state.npz"):
        with np.load(folders[0] / filename, allow_pickle=False) as a, np.load(folders[1] / filename, allow_pickle=False) as b:
            if a.files != b.files:
                raise RuntimeError("cold restored checkpoint array names differ")
            for name in a.files:
                equal(a[name], b[name], filename + "/" + name)
                count += 1
    if count != 49:
        raise RuntimeError('preflight comparison did not verify the full 49-array native census')
    for key in ("bed", "bed_storage", "config", "dims", "head", "root", "routing", "wind_context"):
        if metadata[0][key] != metadata[1][key]:
            raise RuntimeError("cold restored native metadata differs: " + key)
    original = T.parent/'thin_soil_numerics_20261208/full_preflight_01_LOCAL_ONLY/model/restart/after_00_initial.native'
    same_initial_count = 0
    for filename in ('native_bed.npz', 'boundary_state.npz'):
        with np.load(folders[0]/filename, allow_pickle=False) as fresh, np.load(original/filename, allow_pickle=False) as prior:
            if fresh.files != prior.files:
                raise RuntimeError('new policy changed the physical initial holder roster')
            for name in fresh.files:
                equal(fresh[name], prior[name], 'same initial state/'+filename+'/'+name)
                same_initial_count += 1
    with np.load(folders[0] / "native_bed.npz", allow_pickle=False) as bed:
        for holder, field, name in (("voxel_column", "mass_kg", "vox__mass_kg"),
                ("active_layer", "mass_kg", "act__mass_kg"),
                ("sediment_availability", "available_mass_kg", "avl__available_mass_kg"),
                ("sediment_availability", "bound_mass_kg", "avl__bound_mass_kg"),
                ("water", "depth_m", "wat__depth_m"),
                ("water", "mobile_mass_by_cell_class_kg", "wat__mobile_mass_by_cell_class_kg")):
            equal(bed[name], getattr(snapshot[holder], field), holder + "/" + field)
        for holder, filename in (("committed_topography", "committed_topography.npz"), ("ledger", "sediment_ledger.npz")):
            with np.load(G / filename, allow_pickle=False) as original:
                for name, value in metadata[0]["bed"]["native"][holder]["fields"].items():
                    if type(value) is dict and "array" in value:
                        equal(bed[value["array"]], original[name], holder + "/" + name)
    with np.load(folders[0] / "boundary_state.npz", allow_pickle=False) as state:
        equal(state["host_active"], mask.reshape(-1), "domain active mask")
        depth = state["host_depth"][mask.reshape(-1)]
        tolerance = 64 * np.finfo(float).eps * max(1., float(np.abs(initial_world[mask]).max()))
        if not np.all(np.isfinite(depth)) or np.max(np.abs(depth - .05)) > tolerance:
            raise RuntimeError("actual native sediment cover is not 5 cm")
        if np.any(state["fl_water"][1:, mask.reshape(-1)] != 0):
            raise RuntimeError("absent lower soil layers contain water")
        if np.any(state["hist_wetting"] != 0) or np.any(state["hist_cum_intake"] != 0):
            raise RuntimeError("fresh initial matrix history is not zero")
    frozen = A / "model/inputs/case/source"
    base = np.flipud(np.loadtxt(frozen / "base.asc", skiprows=6))
    surface = np.flipud(np.loadtxt(frozen / "surface.asc", skiprows=6))
    equal(np.ascontiguousarray(base[mask]), np.ascontiguousarray(snapshot["fixed_base"].elevation_m[mask]), "fixed relief bed")
    equal(np.ascontiguousarray(surface[mask]), np.ascontiguousarray(initial_world[mask]), "initial world elevation")
    checkpoint = A / "model/restart/after_00_initial.json"
    proof = dict(verified=True, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        scope="full-domain native clock-zero checkpoint and genuine cold restoration; no transport",
        source_lock_sha256=ref["sha256"], input_manifest_sha256=inputs_ref["sha256"],
        initial_checkpoint=dict(path=str(checkpoint), sha256=sha(checkpoint)),
        bitwise_equal_restored_arrays=count, native_initial_bed_equals_genesis=True,
        fixed_base_and_world_surface_equal=True, active_cells=int(mask.sum()), shape=list(mask.shape),
        native_depth_min_m=float(depth.min()), native_depth_max_m=float(depth.max()),
        zero_water_in_absent_layers=True, fresh_matrix_history=True, physical_events_executed=False)
    proof.update(wind_soil_water_policy='remove_net_erosion',
                 initial_wind_erosion_loss_m3=0.0, bitwise_equal_prior_initial_arrays=same_initial_count)
    (T / "full_preflight_verification_LOCAL_ONLY.json").write_text(json.dumps(proof, indent=2) + "\n")
    print(json.dumps(proof, indent=2))


if __name__ == "__main__":
    main()
