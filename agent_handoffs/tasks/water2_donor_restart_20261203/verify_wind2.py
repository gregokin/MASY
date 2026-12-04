"""Compare original wind2 bytes, complete native payloads, and cold donor restore."""
from pathlib import Path
import datetime
import hashlib
import json
import numpy as np

T = Path(__file__).resolve().parent
OLD = T.parent / "accepted_boundary_restart_20261202/fresh_restart_preflight_01_LOCAL_ONLY/model"
original = T.parent / "paired_rotated_crop_runs_20261201/full_wind_01_LOCAL_ONLY/model/boundary_wind_2_LOCAL_ONLY.npz"
assert hashlib.sha256(original.read_bytes()).hexdigest() == "40e8559b6ca17c1c41dbbd65e44acf4b9dec3db86054d4ee00855d118536d788"
outputs = [T / (kind + "_preflight_01_LOCAL_ONLY/model") for kind in ("legacy_wind2", "fresh_restart")]


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def differences(a, b, path=""):
    if type(a) is not type(b):
        return [path]
    if isinstance(a, dict):
        if set(a) != set(b):
            return [path + ".keys"]
        return [p for k in a for p in differences(a[k], b[k], path + "." + k)]
    if isinstance(a, list):
        if len(a) != len(b):
            return [path + ".length"]
        return [p for i, (x, y) in enumerate(zip(a, b)) for p in differences(x, y, path + f"[{i}]")]
    return [] if a == b else [path]


checks = []
for out in outputs:
    report = json.loads((out / "checkpoint_only.json").read_bytes())
    assert report["next_event_index"] == 3 and report["next_event"] == "water_2"
    assert report["physical_event_executed"] is False
    assert report["time_s_hex"] == "0x1.0b8e666666664p+14"
    progress = json.loads((out / "progress.json").read_bytes())
    assert [r["event_id"] for r in progress["accepted_events"]] == ["wind_1", "water_1", "wind_2"]
    assert progress["counters"]["wind_blocks"] == 0
    assert progress["counters"]["accepted_water_steps"] == 0
    with np.load(original, allow_pickle=False) as a, np.load(out / "boundary_initial_LOCAL_ONLY.npz", allow_pickle=False) as b:
        assert set(a.files) == set(b.files) and len(a.files) == 30
        for name in a.files:
            assert same(a[name], b[name]), (out, name)
    checks.append(dict(output=str(out), physical_arrays_bitwise_equal=30,
                       prefix_wind_blocks_executed=0, water_steps_executed=0,
                       next_event="water_2", native_clock_hex=report["time_s_hex"]))

native_dirs = [out / "restart/after_03_wind_2.native" for out in [OLD, *outputs]]
payload_counts = {}
for name in ("native_bed.npz", "boundary_state.npz"):
    with np.load(native_dirs[0] / name, allow_pickle=False) as old:
        payload_counts[name] = len(old.files)
        for directory in native_dirs[1:]:
            with np.load(directory / name, allow_pickle=False) as new:
                assert set(old.files) == set(new.files), (directory, name)
                for key in old.files:
                    assert same(old[key], new[key]), (directory, name, key)

metas = [json.loads((d / "accepted_boundary_checkpoint.json").read_bytes()) for d in native_dirs]
physical_keys = ("dims", "config", "root", "bed", "routing", "head", "wind_context")
old_new_differences = {key: differences(metas[0][key], metas[1][key], key) for key in physical_keys}
for key in physical_keys + ("identity", "source", "kernel", "runtime"):
    assert metas[1][key] == metas[2][key], ("cold donor restore changed metadata", key)
assert metas[1]["routing"]["current"]["generation"] == 1
assert len(metas[1]["routing"]["current"]["outlets"]) == 311

record = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    original_snapshot_unchanged=True, physical_arrays_equal=30,
    complete_native_payloads_bitwise_equal_to_old=True, native_payload_counts=payload_counts,
    fresh_process_native_metadata_equal=True, old_new_physical_metadata_differences=old_new_differences,
    checks=checks, passed=not any(old_new_differences.values()))
(T / "wind2_recovery_receipt_LOCAL_ONLY.json").write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps({k: v for k, v in record.items() if k != "checks"}), flush=True)
assert record["passed"], "new-epoch metadata differences require explicit independent disposition"
