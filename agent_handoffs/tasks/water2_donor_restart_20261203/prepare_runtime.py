"""Freeze explicit original-pair donor compatibility for checkpoint qualification."""
from pathlib import Path
import hashlib
import json
import sys

T = Path(__file__).resolve().parent
sys.path.insert(0, "/home/okin/MASY/src")
from masy import triplet_terrain_runtime as rt
from masy import triplet_lock as locks

old_path = T.parent / "accepted_boundary_restart_20261202/native_runtime_02/code/triplet_lock.json"
old_raw = old_path.read_bytes()
assert hashlib.sha256(old_raw).hexdigest() == "c3e5e1bbdcc26b5edcd5b20732728242f7077a22b43a57ee24b48e656fbccc59"
old = json.loads(old_raw)["qualification"]
sources = {name: {k: v[k] for k in ("repo", "ref")} for name, v in old["sources"].items()}
sources["syrup"] = dict(repo=str(T / "syrup_worktree"), ref="refs/heads/integration/masy-water2-donor-20261203")
sources["masy"] = dict(repo=str(T / "masy_worktree"), ref="refs/heads/run/masy-water2-donor-candidate-20261203")
draft = rt.draft_qualification(sources, interpreter=old["interpreter"], maple_bundle=old["maple_bundle"],
    device=old["device"], entrypoints=["masy.paired_terrain_runner:main"])
q = draft["qualification"]
assert q["sources"]["maple"] == old["sources"]["maple"]
assert q["sources"]["leaf"] == old["sources"]["leaf"]
audit = json.loads((T / "candidate_source_audit.json").read_text())
assert q["sources"]["syrup"]["package_sha256"] == audit["package_sha256"]
base = T / "runtime_01"
base.mkdir()
(base / "excluded_active_work.json").write_bytes(locks.canonical(draft["excluded_active_work"]))
(base / "scope.json").write_text(json.dumps(dict(
    source_placement_only=True, original_pair_explicitly_selected_for_restart=True,
    checkpoint_only_qualification=True, production_acceptance_pending=True,
    permitted_next_event="water_2", prior_transport_forbidden=True), indent=2) + "\n")
q["status"] = "qualified"  # code/provenance placement only; no transport grant
path = base / "qualification.json"
path.write_bytes(locks.canonical(q))
prepared = rt.prepare(str(path), expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      destination=str(base / "code"))
(base / "prepared.json").write_text(json.dumps(prepared, indent=2) + "\n")
rt.verify(prepared["lock"]["path"], expected_sha256=prepared["lock"]["sha256"])
print(json.dumps(dict(lock=prepared["lock"], checkpoint_only=True, production_accepted=False)), flush=True)
