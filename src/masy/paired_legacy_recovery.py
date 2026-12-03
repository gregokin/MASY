"""Explicit recovery of the historical bare-case wind2 inspection snapshot.

This is a new native context/accounting epoch, not an old checkpoint decoder.
Every saved physical array is retained. Missing historical commit counters and
prefix audits are recorded as unknown; no prefix transport is executed.
"""
from __future__ import annotations

import dataclasses
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path
import zipfile


SCHEMA = "masy.legacy_wind2_evidence.v1"
MAX_EVIDENCE_BYTES = 1 << 20
MAX_ARRAY_BYTES = 256 << 20
END_HEX = "0x1.0b8e666666664p+14"
_SCALARS = {"bed.committed_topography.last_commit_time_s": float.fromhex(END_HEX),
            "bed.committed_topography.commit_count": 1, "bed.ledger.largest_residual_kg": 0.0}
_EXTRA = {"soil_water_m", "wetting_m", "cumulative_intake_m", "surface_depth_m",
          "qx_m2_s", "qy_m2_s", "routing_source_m"}


class LegacyRecoveryError(ValueError):
    pass


def _need(ok, message):
    if not ok:
        raise LegacyRecoveryError(message)


def _same(np, a, b):
    return (a.shape == b.shape and a.dtype == b.dtype and np.array_equal(
        np.ascontiguousarray(a).view(np.uint8), np.ascontiguousarray(b).view(np.uint8)))


def evidence(path, expected_sha256, *, input_sha256, genesis_sha256):
    from masy.paired_terrain_runner import _read_regular
    sha, _, raw = _read_regular(path, MAX_EVIDENCE_BYTES, keep=True)
    _need(sha == expected_sha256, "legacy evidence manifest changed")
    record = json.loads(raw)
    _need(type(record) is dict and set(record) == {"schema", "source_lock", "input_manifest_sha256",
        "genesis_manifest_sha256", "files"} and record["schema"] == SCHEMA, "invalid legacy evidence schema")
    _need(record["input_manifest_sha256"] == input_sha256 and record["genesis_manifest_sha256"] == genesis_sha256,
          "legacy case/forcing/genesis differ from requested run")
    _need(set(record["files"]) == {"snapshot", "setup", "failure", "closures", "fixed_outlets"},
          "legacy evidence file census differs")
    for name, ref in record["files"].items():
        _need(type(ref) is dict and set(ref) == {"path", "sha256"}, "invalid evidence reference")
        _need(Path(ref["path"]).is_absolute(), "legacy evidence paths must be absolute")
        cap = MAX_ARRAY_BYTES if name == "snapshot" else 8 << 20
        _need(_read_regular(ref["path"], cap, keep=False)[0] == ref["sha256"], "legacy evidence changed: " + name)
    ref = record["source_lock"]
    _need(type(ref) is dict and set(ref) == {"path", "sha256"}, "legacy source lock reference missing")
    sha, _, raw = _read_regular(ref["path"], 8 << 20, keep=True)
    _need(sha == ref["sha256"], "legacy source lock changed")
    record["original_sources"] = json.loads(raw)["qualification"]["sources"]
    return record


def _replace_bed(template, arrays, xp):
    """Actual native dataclass template; exactly three non-array fields were lost."""
    used, scalars = set(), set()

    def visit(value, path):
        if hasattr(value, "shape") and hasattr(value, "dtype") and hasattr(value, "nbytes"):
            key = path.replace(".", "__")
            _need(key in arrays, "saved bed field missing: " + path)
            a = arrays[key]
            shape_ok = a.shape == value.shape
            if path == "bed.voxel_column.mass_kg":
                shape_ok = (a.ndim == 4 and a.shape[:2] == value.shape[:2]
                            and a.shape[3:] == value.shape[3:] and 0 < a.shape[2] <= 140)
            _need(shape_ok and a.dtype == value.dtype, "saved bed shape/dtype differs: " + path)
            used.add(key)
            return xp.asarray(a)
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return dataclasses.replace(value, **{f.name: visit(getattr(value, f.name), path + "." + f.name)
                for f in dataclasses.fields(value)})
        _need(path in _SCALARS, "unrecorded native scalar is not recoverable: " + path)
        scalars.add(path)
        return _SCALARS[path]

    bed = visit(template, "bed")
    _need(scalars == set(_SCALARS) and used | _EXTRA == set(arrays), "legacy array/scalar census differs")
    return bed


def recover_wind2(run, template_bed, config, *, manifest, initial_inventory):
    """Create native state from the saved wind2 arrays, never a fresh wind run."""
    import cupy as cp
    import numpy as np
    from maple.core.backend import to_host
    from maple.core.types.topographic_commit import committed_elevation_m
    from maple.surface.topographic_commit.commit import is_already_committed
    from maple_syrup import native_floating_soil as nfs
    from maple_syrup.floating_boundary_recovery_cuda import recover_accepted_boundary_cuda
    from maple_syrup.pond_bed import physical_full_source
    from maple_syrup.pond_event import PondDatum
    from maple_syrup.pond_network import build_pond_topology
    from masy.gpu_contract import leaves
    from masy.paired_terrain_runner import _read_regular, _write_json, _plain

    refs = manifest["files"]

    def verified_bytes(name):
        ref = refs[name]
        sha, _, raw = _read_regular(ref["path"], 8 << 20, keep=True)
        _need(sha == ref["sha256"], "legacy evidence changed before use: " + name)
        return raw

    old_setup = json.loads(verified_bytes("setup"))
    failure = json.loads(verified_bytes("failure"))
    prefix = failure["accepted_events"]
    _need([v["event_id"] for v in prefix] == ["wind_1", "water_1", "wind_2"]
          and failure["active_event"] == "water_2", "snapshot is not the accepted original wind2 boundary")
    _need(prefix[-1]["clocks"]["end_s_hex"] == END_HEX, "saved accepted wind2 clock differs")
    _need(old_setup["soil_config_sha256"] == config.sha256, "legacy soil law differs")
    _need(manifest["original_sources"]["maple"]["commit"] == run.facts["sources"]["maple"]["commit"],
          "legacy recovery must use the original MAPLE physics")
    all_closures = [json.loads(s) for s in verified_bytes("closures").splitlines()]
    _need(len(all_closures) == 2 and all_closures[1]["time_s_hex"] == END_HEX,
          "pre-water2 outlet evidence missing")
    prior, upcoming = all_closures
    _need(prior["topology_after"] == upcoming["topology_before"]
          and prior["source_after"] == upcoming["source_before"], "unrecorded intervening routing change")
    snapshot = refs["snapshot"]["path"]
    with zipfile.ZipFile(snapshot) as archive:
        size = sum(i.file_size for i in archive.infolist())
        _need(size <= MAX_ARRAY_BYTES and len(archive.infolist()) <= 64, "legacy snapshot exceeds cold-load layout")
    run.policy.admit(run.held_host() + 3 * size + (64 << 20), 2 * size + (64 << 20), "legacy wind2 recovery")
    with np.load(snapshot, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    _need(all(not a.dtype.hasobject and np.all(np.isfinite(a)) for a in arrays.values()), "nonfinite legacy state")
    _need(all(np.all(a == 0) for k, a in arrays.items() if k.startswith("bed__ledger__")),
          "legacy boundary ledger is not exactly empty")
    _need(np.all(arrays["bed__water__mobile_mass_by_cell_class_kg"] == 0), "legacy mobile sediment unresolved")
    _need(_same(np, arrays["bed__water__depth_m"], arrays["surface_depth_m"]), "duplicated surface depth differs")
    _need(config.supplied_final and config.layers.n_layers == 3 and config.bottom_drainage == "open",
          "legacy recovery is only qualified for the original complete supplied three-layer profile")
    bed = _replace_bed(template_bed, arrays, cp)
    _need(is_already_committed(bed.ledger, bed.committed_topography, bed.voxel_column, bed.active_layer,
          run.context.geometry, run.context.mass_resolution_kg, float.fromhex(END_HEX)),
          "native already-committed predicate refuses recovered bed")
    mask = run.mask
    original = run.original_topology
    fixed = np.load(io.BytesIO(verified_bytes("fixed_outlets")), allow_pickle=False)
    _need(fixed.shape == (len(original.outlets), 5), "legacy fixed-exterior census differs")
    for row, face, elevation in zip(fixed, original.outlets, original.exterior_face_elevation_m):
        _need(tuple(row[:4]) == face.as_tuple() and float(row[4]).hex() == float(elevation).hex(),
              "legacy exterior face differs from original case")
    closed = {tuple(v) for v in prior["closed_faces"]}
    _need(closed <= {o.as_tuple() for o in original.outlets}, "legacy closure contains a foreign face")
    keep = [o for o in original.outlets if o.as_tuple() not in closed]
    exterior = {o.as_tuple(): e for o, e in zip(original.outlets, original.exterior_face_elevation_m)
                if o.as_tuple() not in closed}
    datum = PondDatum(np.array(original.source_z_full, copy=True),
                      np.asarray(to_host(committed_elevation_m(template_bed.committed_topography))))
    held = arrays["routing_source_m"]
    full = physical_full_source(datum.initial_full_m, datum.initial_committed_m, held, mask)
    topology = build_pond_topology(full, mask, np.asarray(original.friction), original.dx_m, keep,
        nodata_value=original.nodata_value, allow_closed_components=True, exterior_face_elevation_m=exterior)
    # Restore the recorded CURRENT generation; it is never relabelled as original.
    topology = dataclasses.replace(topology, generation=upcoming["generation_before"])
    _need(topology.source_sha256 == upcoming["source_before"]
          and topology.topology_sha256 == upcoming["topology_before"]
          and len(topology.outlets) == upcoming["outlets_before"], "reconstructed routing differs from evidence")
    quota = dict(available_bytes_fn=run.policy.device_available_bytes_fn,
        reserve_bytes=run.policy.device_reserve_bytes, memory_budget_bytes=run.policy.max_device_bytes,
        host_available_bytes_fn=run.policy.host_available_bytes_fn, host_reserve_bytes=run.policy.host_reserve_bytes,
        host_memory_budget_bytes=run.policy.max_host_bytes)
    owner = nfs.initialize_native_floating_soil_from_saved_state(nfs.NativeBed(bed.voxel_column, bed.active_layer,
        run.context.geometry, run.context.grain_classes, run.context.mass_resolution_kg, mask), config,
        water_m=cp.asarray(arrays["soil_water_m"]), wetting_m=cp.asarray(arrays["wetting_m"]),
        cumulative_intake_m=cp.asarray(arrays["cumulative_intake_m"]), t_s=float.fromhex(END_HEX), **quota)
    _need(np.all(owner.depth_m[mask.reshape(-1)] > config.nominal_edges_m[-1]), "legacy modeled profile is incomplete")
    # A new externally authenticated migration attestation binds the native
    # accepted-role factory to the exact historical physical payload. Arbitrary
    # valid saved-state soil seeds alone do not authorize a completed boundary.
    from maple_syrup.legacy_boundary_evidence_cuda import SCHEMA as EVIDENCE_SCHEMA
    proof_arrays = {name.replace("__", ".") if name.startswith("bed__") else name: a
                    for name, a in arrays.items()}
    proof_arrays.update(datum_initial_full_m=datum.initial_full_m,
                        datum_initial_committed_m=datum.initial_committed_m)
    proof_table = {}
    for name, a in proof_arrays.items():
        a = np.ascontiguousarray(a)
        h = hashlib.sha256(b"legacy-accepted-boundary-v1")
        h.update(f"{name}|{a.dtype}|{tuple(a.shape)}\0".encode())
        h.update(memoryview(a).cast("B"))
        proof_table[name] = dict(dtype=a.dtype.str, shape=list(a.shape), sha256=h.hexdigest())
    proof = dict(schema=EVIDENCE_SCHEMA, accepted_time_hex=END_HEX, config_sha256=config.sha256,
        arrays=proof_table, bed_scalars={name: ({"float_hex": v.hex()} if type(v) is float else v)
                                      for name, v in _SCALARS.items()},
        routing=dict(topology_sha256=topology.topology_sha256, source_sha256=topology.source_sha256,
                     identity_sha256=topology.identity_sha256, generation=int(topology.generation)),
        source_evidence={**{name: ref["sha256"] for name, ref in refs.items()},
            "original_source_lock": manifest["source_lock"]["sha256"],
            "input_manifest": manifest["input_manifest_sha256"],
            "genesis_manifest": manifest["genesis_manifest_sha256"]})
    proof_path = run.out / "native_legacy_acceptance_attestation_LOCAL_ONLY.json"
    from masy.paired_restart import publish_bytes, digest
    proof_raw = (json.dumps(proof, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    publish_bytes(proof_path, proof_raw)
    lineage, head, wind_context = recover_accepted_boundary_cuda(owner, bed, run.checkpoint_factory,
        routing=(topology, cp.asarray(held), datum), qx_m2_s=cp.asarray(arrays["qx_m2_s"]),
        qy_m2_s=cp.asarray(arrays["qy_m2_s"]), bed_context=run.context, terrain_source=run.terrain_source,
        limits=run.handoff_limits, batch_cells=64, accepted_evidence_path=proof_path,
        accepted_evidence_sha256=digest(proof_raw), **quota)
    rows = leaves(head.bed, "bed") + [("soil_water_m", head.root.water_state.water_m),
        ("wetting_m", head.root.history.wetting_m), ("cumulative_intake_m", head.root.history.cumulative_intake_m),
        ("surface_depth_m", head.surface_depth_m), ("qx_m2_s", head.qx_m2_s), ("qy_m2_s", head.qy_m2_s),
        ("routing_source_m", head.routing[1])]
    _need(len(rows) == len(arrays), "native recovered field census differs")
    for name, a in rows:
        _need(_same(np, np.asarray(to_host(a)), arrays[name.replace(".", "__")]),
              "native recovery changed saved physical array: " + name)
    _need(_read_regular(snapshot, MAX_ARRAY_BYTES, keep=False)[0] == refs["snapshot"]["sha256"],
          "legacy snapshot changed during recovery")
    run.lineage, run.wind_context = lineage, wind_context
    run.native = run.footprint_of(head)
    run.accepted = prefix
    run.closure_history = [prior]
    (run.out / "outlet_closures_LOCAL_ONLY.jsonl").write_text(json.dumps(prior, sort_keys=True, allow_nan=False) + "\n")
    raw = json.dumps(prior, sort_keys=True, allow_nan=False)
    run.closures = [dict(event_id="water_1", receipt_sha256=hashlib.sha256(raw.encode()).hexdigest(),
        **{k: prior.get(k) for k in ("time_s_hex", "role", "outlets_before", "outlets_after", "topology_before",
        "topology_after", "generation_before", "generation_after", "removed_prior_unit_discharge_max_m2_s")},
        closed_faces=len(prior["closed_faces"]))]
    run.counters.update(outlet_closure_calls=1, outlet_closure_changes=1, outlet_faces_closed=len(prior["closed_faces"]))
    run.restart_epoch = dict(kind="legacy_wind2_recovery", prefix_accounting_complete=False,
        original_snapshot_sha256=refs["snapshot"]["sha256"], original_source_lock=manifest["source_lock"],
        missing_historical_commit_count=True, commit_counter_new_epoch=1,
        missing_prefix_native_audits=True, missing_prefix_exact_exports=True,
        physical_arrays_preserved_bitwise=True, next_event="water_2")
    run.restart_parent_outputs = dict(directory=str(Path(snapshot).parent), accepted_prefix_end_event="wind_2",
                                    accepted_prefix_frame_count=151, failed_water2_frames_excluded=True)
    _write_json(run.out / "legacy_recovery_LOCAL_ONLY.json", _plain(run.restart_epoch))
    return run.inventory(head.bed)
