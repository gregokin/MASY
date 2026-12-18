"""Independent local native byte/metadata readback; never transports or mutates."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import sys

import numpy as np

TASK = Path(__file__).resolve().parent.parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def need(value, why):
    if not value:
        raise RuntimeError(why)


def read_ref(ref):
    p = Path(ref["path"])
    need(sha(p) == ref["sha256"], "checkpoint SHA differs")
    return p, json.loads(p.read_text())


def native(path, envelope):
    root = path.parent / envelope["native"]["directory"]
    meta = json.loads((root / "accepted_boundary_checkpoint.json").read_text())
    need(meta["manifest_sha256"] == envelope["native"]["manifest_sha256"], "native manifest ref differs")
    for name, ref in meta["files"].items():
        need((root / name).stat().st_size == ref["size"] and sha(root / name) == ref["sha256"],
             "native payload file differs: " + name)
    return root, meta


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--stage", choices=("migration", "preflight"), required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--output", help="new task-owned proof filename; existing proofs are never overwritten")
    args = ap.parse_args()
    spec = json.loads(Path(args.spec).read_text())
    plan_ref = spec["plan"]
    need(sha(Path(plan_ref["path"])) == plan_ref["sha256"], "controller plan differs")
    plan = json.loads(Path(plan_ref["path"]).read_text())
    run = Path(spec["run_dir"])
    launch = json.loads((run / "launch_LOCAL_ONLY.json").read_text())
    need(launch.get("reaped") is True and launch.get("exit_code") == 0
         and launch.get("timed_out") is False, "genuine successful checkpoint-only child wait required")
    check = json.loads((run / "model/checkpoint_only.json").read_text())
    need(check.get("physical_event_executed") is False and check["next_event_index"] == 1
         and check["time_s_hex"] == float(7200).hex(), "checkpoint-only stage advanced an event")
    target_ref = check["checkpoint"]
    left_path, left = read_ref(spec["restart_checkpoint"])
    right_path, right = read_ref(target_ref)
    need(right["parent_envelope_sha256"] == spec["restart_checkpoint"]["sha256"],
         "native envelope does not reference the actual source checkpoint")
    need(right["epoch"] == left["epoch"], "restart epoch changed")
    setup = json.loads((run / "model/setup.json").read_text())
    need(setup["completion_policy_transition"]["parent_checkpoint_sha256"]
         == plan["parent_checkpoint"]["sha256"], "policy transition parent checkpoint differs")
    left_root, a = native(left_path, left)
    right_root, b = native(right_path, right)
    count = 0
    for name in ["native_bed.npz", "boundary_state.npz"]:
        with np.load(left_root / name, allow_pickle=False) as old, np.load(right_root / name, allow_pickle=False) as new:
            need(set(old.files) == set(new.files), "native array names differ")
            for key in old.files:
                x, y = old[key], new[key]
                need(x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes(),
                     "native array bytes differ: " + name + ":" + key)
                count += 1
    groups = ["dims", "config", "root", "bed", "routing", "head", "wind_context", "arrays"]
    for key in groups:
        need(a[key] == b[key], "physical native metadata differs: " + key)
    for key in ["source", "kernel", "runtime", "profile", "array_backend", "hydraulic_backend", "bed_storage"]:
        need(a[key] == b[key], "native source/kernel/backend identity differs: " + key)
    need(count == 49, "unexpected native array count")
    need(left["head"] == right["head"], "wrapper physical head differs")
    need(left["state"]["accepted"] == right["state"]["accepted"], "accepted event prefix differs")
    need(left["initial_inventory_hex"] == right["initial_inventory_hex"], "initial physical inventory differs")
    for key in left["state"]:
        if key == "counters" and args.stage == "preflight":
            expected = {**left["state"][key], "movie_frames": left["state"][key]["movie_frames"] + 1}
            need(right["state"][key] == expected, "preflight changed non-diagnostic counters")
        else:
            need(left["state"][key] == right["state"][key], "wrapper physical accounting differs: " + key)
    left_receipts = json.loads((left_path.parent / left["receipts"]["file"]).read_text())
    right_receipts = json.loads((right_path.parent / right["receipts"]["file"]).read_text())
    need(left_receipts == right_receipts, "native/wrapper event receipts differ")
    identity = right["identity"]
    revision = identity["completion_policy_revision"]
    need(identity["source_lock_sha256"] == plan["lock"]["sha256"]
         and revision["controller_plan_sha256"] == plan_ref["sha256"]
         and float.fromhex(revision["max_excess_depth_m"]["float_hex"]) == 1e-4
         and float.fromhex(revision["mean_excess_depth_m"]["float_hex"]) == 1e-4/300,
         "effective policy/runtime identity differs")
    if args.stage == "migration":
        expected = {**left["identity"], "source_lock_sha256": plan["lock"]["sha256"],
                    "completion_policy_revision": revision}
        need(identity == expected, "identity changed beyond explicit runtime/policy fields")
    else:
        need(left["identity"] == right["identity"], "ordinary cold identity changed")
    record = dict(verified=True, stage=args.stage,
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        source_checkpoint=spec["restart_checkpoint"], parent_checkpoint=plan["parent_checkpoint"],
        new_checkpoint={k:target_ref[k] for k in ["path", "sha256"]},
        bitwise_equal_native_arrays=count, equal_native_metadata_groups=len(groups),
        physical_metadata_groups=groups, source_kernel_runtime_unchanged=True,
        native_and_wrapper_receipts_unchanged=True,
        physical_events_executed=False, wind1_replayed=False,
        parent_envelope_and_epoch_verified=True, transition_parent_verified=True,
        source_lock_sha256=plan["lock"]["sha256"], controller_plan=plan_ref,
        original_source_commits_unchanged=True, interpreter_build_migration=plan["runtime_migration"])
    name = "transition_verification_LOCAL_ONLY.json" if args.stage == "migration" else "cold_restore_verification_LOCAL_ONLY.json"
    if args.output is not None:
        need(Path(args.output).name == args.output and args.output.endswith("_LOCAL_ONLY.json"),
             "new task-owned local proof filename required")
        name = args.output
    with (TASK / name).open("x") as f:
        json.dump(record, f, indent=2)
        f.write("\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
