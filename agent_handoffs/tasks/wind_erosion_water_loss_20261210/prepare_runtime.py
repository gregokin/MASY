"""Prepare a fresh immutable runtime from the reviewed committed shallow pair."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

T = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masy-repo", required=True)
    ap.add_argument("--masy-ref", required=True)
    ap.add_argument("--syrup-repo", required=True)
    ap.add_argument("--syrup-ref", required=True)
    ap.add_argument("--destination", required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.masy_repo) / "src"))
    from masy import triplet_current_terrain_runtime as runtime, triplet_lock as tl
    original = json.loads((T.parent / "west_east_scenario_20261205/runtime_01/code/triplet_lock.json").read_text())["qualification"]
    sources = {name: dict(repo=row["repo"], ref=row["ref"]) for name, row in original["sources"].items()}
    sources["masy"] = dict(repo=args.masy_repo, ref=args.masy_ref)
    sources["syrup"] = dict(repo=args.syrup_repo, ref=args.syrup_ref)
    draft = runtime.draft_qualification(sources, interpreter=original["interpreter"],
        maple_bundle=original["maple_bundle"], device=dict(physical_uuid="GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871", logical_ordinal=0),
        entrypoints=["masy.paired_shallow_wind_loss_wtw_runner:main"], limits=original["limits"])
    q = draft["qualification"]
    q["status"] = "qualified"  # source/API qualification; physical acceptance is a separate receipt
    dest = Path(args.destination)
    dest.mkdir(exist_ok=False)
    (dest / "excluded_active_work_LOCAL_ONLY.json").write_bytes(tl.canonical(draft["excluded_active_work"]))
    path = dest / "qualification.json"
    path.write_bytes(tl.canonical(q))
    prepared = runtime.prepare(path, expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), destination=dest / "code")
    (dest / "prepared.json").write_text(json.dumps(prepared, indent=2) + "\n")
    runtime.verify(prepared["lock"]["path"], expected_sha256=prepared["lock"]["sha256"])
    print(json.dumps(dict(prepared=prepared, source_commits={name: row["commit"] for name, row in q["sources"].items()},
                         physical_model_launched=False)))


if __name__ == "__main__":
    main()
