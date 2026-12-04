"""Read-only native diagnostics join; no model, restart loading or physics."""
from pathlib import Path
import hashlib
import importlib.util
import json
import math
import shutil


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path, cap=8 << 20):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > cap:
        raise ValueError("plain bounded metadata required: " + str(path))
    raw = path.read_bytes()
    if len(raw) > cap:
        raise ValueError("metadata grew beyond bound")
    return json.loads(raw)


def load_plan(path, expected_sha256):
    if sha(path) != expected_sha256:
        raise ValueError("external movie plan changed")
    plan = read_json(path)
    required = {str(Path(plan[k]) / "manifest.json") for k in ("original_history", "recovery_history")}
    required.update(plan[k] for k in ("guard_exit", "result"))
    if not required.issubset({ref["path"] for ref in plan["evidence"]}):
        raise ValueError("hashed evidence must bind the exact history/result/guard files read")
    for ref in plan["evidence"] + plan["source_files"]:
        if sha(ref["path"]) != ref["sha256"]:
            raise ValueError("movie input/source changed: " + ref["path"])
    return plan


def load_codec(plan):
    path = Path(plan["codec"]["path"])
    if sha(path) != plan["codec"]["sha256"]:
        raise ValueError("frozen diagnostic codec changed")
    spec = importlib.util.spec_from_file_location("sealed_surface_codec", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def frame(root, row, np):
    p = root / row["file"]
    if (p.is_symlink() or p.stat().st_size != row["bytes"] or not 0 < row["bytes"] <= 4 << 20
            or sha(p) != row["sha256"]):
        raise ValueError("native frame changed: " + str(p))
    with np.load(p, allow_pickle=False) as f:
        if set(f.files) != {"elevation_m", "water_depth_m"}:
            raise ValueError("unexpected native frame fields")
        return f["elevation_m"], f["water_depth_m"]


def source_rows(root, manifest):
    index = root / "index.jsonl"
    if index.is_symlink() or index.stat().st_size > 8 << 20 or sha(index) != manifest["index_sha256"]:
        raise ValueError("native history index changed")
    rows = [json.loads(line) for line in index.read_text().splitlines()]
    if not 0 < len(rows) == manifest["frame_count"] <= 2048:
        raise ValueError("native history frame count differs")
    previous = -math.inf
    for i, row in enumerate(rows):
        t = row["physical_time_s"]
        if (row["index"] != i or row["file"] != f"frame_{i:06d}.npz"
                or not math.isfinite(t) or t < previous or float(t).hex() != row["physical_time_s_hex"]):
            raise ValueError("native history time/file order differs")
        previous = t
    return rows


def stitch(plan, codec):
    import numpy as np
    old, new = Path(plan["original_history"]), Path(plan["recovery_history"])
    manifests = [read_json(p / "manifest.json") for p in (old, new)]
    om, nm = manifests
    for root, m in zip((old, new), manifests):
        if (m["schema"] != "masy.sequential_surface_history.v1" or m["origin"] != "lower"
                or sha(root / "static.npz") != m["static_sha256"]):
            raise ValueError("native diagnostic geometry/static identity differs")
    if (om["shape"] != nm["shape"] or om["dx_m"] != nm["dx_m"]
            or nm.get("complete") is not True or om["provenance"]["source_lock_sha256"] != plan["original_lock_sha256"]
            or nm["provenance"]["source_lock_sha256"] != plan["recovery_lock_sha256"]
            or any(m["provenance"]["input_manifest_sha256"] != plan["input_manifest_sha256"]
                   or m["provenance"]["scenario_kind"] != "wind" for m in manifests)):
        raise ValueError("native histories are not the declared compatible source epochs")
    guard, result = read_json(plan["guard_exit"]), read_json(plan["result"], 64 << 20)
    ids = ["wind_1", "water_1", "wind_2", "water_2"]
    if (any(guard.get(k) is not True for k in ("success", "complete", "physical_completion_claimed", "sources_unchanged_at_exit"))
            or guard.get("model_exit_code") != 0 or guard.get("reaping", {}).get("verified") is not True
            or guard.get("violations") != [] or result.get("complete") is not True
            or result.get("physical_complete") is not True or result.get("movie_history_complete") is not True
            or [r["event_id"] for r in result["accepted_events"]] != ids
            or result["source_lock"]["lock_sha256"] != plan["recovery_lock_sha256"]
            or result["input_manifest_sha256"] != plan["input_manifest_sha256"]
            or result["sediment_budget"]["closes_within_native_bounds"] is not True):
        raise ValueError("genuine complete source-bound four-event result required")
    original_rows, recovered_rows = source_rows(old, om), source_rows(new, nm)
    cuts = [r["index"] for r in original_rows if r["phase"] == "boundary" and r["event_id"] == "wind_2"]
    if len(cuts) != 1:
        raise ValueError("one accepted original wind2 boundary required")
    prefix = original_rows[:cuts[0] + 1]
    if (prefix[0]["phase"] != "initial" or prefix[0]["physical_time_s_hex"] != "0x0.0p+0"
            or [r["event_id"] for r in prefix if r["phase"] == "boundary"] != ids[:3]
            or any(r["event_id"] not in (None, *ids[:3]) for r in prefix)
            or recovered_rows[0]["phase"] != "initial"
            or [r["event_id"] for r in recovered_rows if r["phase"] == "boundary"] != ids[3:]):
        raise ValueError("wrong accepted event prefix/recovery history")
    for event in result["accepted_events"]:
        rows = prefix if event["event_id"] != "water_2" else recovered_rows
        boundary = next(r for r in rows if r["phase"] == "boundary" and r["event_id"] == event["event_id"])
        if boundary["physical_time_s_hex"] != event["clocks"]["end_s_hex"]:
            raise ValueError("native event boundary clock differs")
    if (recovered_rows[0]["physical_time_s_hex"] != prefix[-1]["physical_time_s_hex"]
            or recovered_rows[-1]["phase"] != "final"
            or recovered_rows[-1]["physical_time_s_hex"] != result["accepted_events"][-1]["clocks"]["end_s_hex"]
            or any(r["event_id"] not in ("water_2", None) for r in recovered_rows)):
        raise ValueError("recovery clock or event scope differs")
    with np.load(old / "static.npz", allow_pickle=False) as f:
        mask, initial = f["active_mask"], f["initial_elevation_m"]
    with np.load(new / "static.npz", allow_pickle=False) as f:
        recovered_mask, recovered_initial = f["active_mask"], f["initial_elevation_m"]
    if (mask.dtype != np.bool_ or list(mask.shape) != om["shape"] or mask.size > 131072
            or initial.dtype != np.float64 or initial.shape != mask.shape
            or not np.array_equal(mask, recovered_mask)):
        raise ValueError("native static mask/shape/dtype differs")
    a, b = frame(old, prefix[-1], np), frame(new, recovered_rows[0], np)
    if (any(x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes() for x, y in zip(a, b))
            or b[0].tobytes() != recovered_initial.tobytes()):
        raise ValueError("saved wind2/recovery surfaces or water are not bitwise identical")
    selected = [(old, r, "original") for r in prefix] + [(new, r, "donor_recovery") for r in recovered_rows[1:]]
    if len(selected) > 1024 or sum(r["bytes"] for _, r, _ in selected) > 2 << 30:
        raise ValueError("joined history exceeds bounded diagnostic limits")
    archive = Path(plan["archive"])
    if any(archive.resolve().is_relative_to(p.resolve()) for p in (old, new)) or shutil.disk_usage(archive.parent).free < 2 << 30:
        raise ValueError("output overlaps native history or has insufficient disk budget")
    if plan.get("reuse_archive") is True:
        if sha(archive / "manifest.json") != plan["reuse_manifest_sha256"]:
            raise ValueError("previously verified joined archive changed")
    else:
        h = codec.SurfaceHistory(archive, mask, om["dx_m"], provenance=dict(
            scope="complete accepted wind-water-wind-water with donor-recovered water2",
            original_history=str(old), recovery_history=str(new), original_source_lock_sha256=plan["original_lock_sha256"],
            recovery_source_lock_sha256=plan["recovery_lock_sha256"],
            source_epoch_change="water1 donor off; water2 accepted donor backport; original failed water2 frames excluded",
            input_manifest_sha256=plan["input_manifest_sha256"], original_history_unmodified=True,
            original_manifest_sha256=sha(old / "manifest.json"), recovery_manifest_sha256=sha(new / "manifest.json")))
        for root, row, epoch in selected:
            z, w = frame(root, row, np)
            metadata = {k: v for k, v in row.items() if k not in ("index", "file", "bytes", "sha256", "physical_time_s_hex")}
            metadata.update(source_epoch=epoch, source_frame_index=row["index"])
            h.append(elevation_m=z, water_depth_m=w, metadata=metadata)
        h.close()
    root, manifest, joined, checked_mask, checked_initial = codec.open_history(archive)
    if (not np.array_equal(mask, checked_mask) or initial.tobytes() != checked_initial.tobytes()
            or len(joined) != len(selected)):
        raise ValueError("joined reference/geometry/frame count differs")
    for (source, row, _), copy in zip(selected, joined):
        original, derived = frame(source, row, np), frame(root, copy, np)
        if (any(x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes() for x, y in zip(original, derived))
                or any(copy[k] != row[k] for k in ("physical_time_s_hex", "event_id", "phase"))):
            raise ValueError("joined saved frame/time/event/phase differs")
    receipt = dict(complete=True,scope="all four accepted events",accepted_event_ids=ids,
        original_prefix_frames=len(prefix), excluded_original_failed_frames=len(original_rows)-len(prefix),
        recovered_frames_used=len(recovered_rows)-1, duplicate_recovery_initial_frames_skipped=1,
        frame_count=len(joined), bitwise_native_fields_preserved=True, initial_reference_preserved=True,
        source_event_clocks_preserved=True, interpolation=False, native_end_s_hex=joined[-1]["physical_time_s_hex"],
        joined_manifest_sha256=sha(root / "manifest.json"))
    return root, manifest, joined, mask, initial, receipt
