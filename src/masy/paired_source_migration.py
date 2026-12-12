"""Hash-bound numerical-source migration orchestration; no physical update law."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from masy import paired_restart as restart

SCHEMA = "masy.paired_numerical_source_migration.v1"
PATCH_ID = "tiny_soil_geometry_20261210"
TRANSPORT_PATCH_ID = "pond_transport_balance_20261211"
PURPOSE_KEY = "numerical_source_migration_purpose"
OLD_MASY_COMMIT = "d919ec3bcf631ed396c43c858aa63ec1060bdf91"
OLD_SYRUP_COMMIT = "800b1af6e95e3d762ebea21251928ff06203a7db"
SPEC_KEYS = frozenset({"schema", "patch_id", "purpose", "old_envelope", "old_source_lock",
    "new_source_lock", "native_contract", "destination_checkpoint_dir"})


def _need(value, why):
    if not value:
        raise restart.RestartError(why)


def _ref(value):
    _need(type(value) is dict and set(value) in ({"path", "sha256"}, {"path", "sha256", "bytes"},
                                              {"path", "sha256", "size"}), "closed migration reference required")
    restart._sha(value["sha256"])
    _need(type(value["path"]) is str, "reference path must be a string")
    p = Path(value["path"])
    _need(p.is_absolute() and str(p.resolve(strict=True)) == value["path"] and not p.is_symlink() and p.is_file(),
          "canonical migration reference required")
    for key in ("bytes", "size"):
        if key in value:
            _need(type(value[key]) is int and value[key] >= 0 and p.stat().st_size == value[key], "reference size differs")
    return value


def read_spec(path, digest, *, expected_patch_id=PATCH_ID):
    from masy.paired_terrain_runner import _read_regular
    _need(expected_patch_id in (PATCH_ID, TRANSPORT_PATCH_ID), "unknown numerical migration policy")
    restart._sha(digest)
    actual, _size, raw = _read_regular(path, restart.MAX_JSON_BYTES, keep=True)
    _need(actual == digest, "migration spec external SHA differs")
    def pairs(rows):
        out = {}
        for key, value in rows:
            _need(key not in out, "duplicate migration spec key")
            out[key] = value
        return out
    spec = json.loads(raw, object_pairs_hook=pairs,
        parse_constant=lambda x: (_ for _ in ()).throw(restart.RestartError("nonfinite migration spec")))
    _need(type(spec) is dict and set(spec) == SPEC_KEYS and spec["schema"] == SCHEMA and spec["patch_id"] == expected_patch_id,
          "closed numerical migration spec required")
    _need(spec["purpose"] in ("qualification", "production"), "explicit migration purpose required")
    _need(type(spec["destination_checkpoint_dir"]) is str, "explicit destination directory required")
    for key in ("old_envelope", "old_source_lock", "new_source_lock", "native_contract"):
        _ref(spec[key])
    return spec


def _patch_id_for_profile(profile):
    if profile == restart.TINY_SOIL_WIND_LOSS_WTW_PROFILE:
        return PATCH_ID
    if profile == restart.TRANSPORT_BALANCE_WTW_PROFILE:
        return TRANSPORT_PATCH_ID
    raise restart.RestartError("migration requires its explicitly named numerical-source profile")


def _source_locks(run, spec, contract):
    from masy import triplet_current_terrain_runtime as runtime
    from masy import triplet_runtime
    old_ref, new_ref = spec["old_source_lock"], spec["new_source_lock"]
    _need(new_ref["path"] == run.runtime.lock_path and new_ref["sha256"] == run.runtime.lock_sha256,
          "new lock differs from live cold runtime")
    old = runtime.verify(old_ref["path"], expected_sha256=old_ref["sha256"], current_refs=False)
    new = runtime.verify(new_ref["path"], expected_sha256=new_ref["sha256"], current_refs=False)
    a, b = old["qualification"], new["qualification"]
    _need(a["sources"]["masy"]["commit"] == OLD_MASY_COMMIT and a["sources"]["syrup"]["commit"] == OLD_SYRUP_COMMIT,
          "only the exact accepted original source prefix is supported")
    for name in ("maple", "leaf"):
        _need(all(a["sources"][name][key] == b["sources"][name][key]
                  for key in ("commit", "tree", "files", "package_sha256")), "MAPLE/LEAF source changed")
    _need(a["interpreter"] == b["interpreter"] and a["native_profile"] == b["native_profile"] and a["backend"] == b["backend"],
          "interpreter/backend/native MAPLE profile changed")
    _need(contract["old_source_root"] == str(triplet_runtime._roots(old)["maple_syrup"]) and
          contract["new_source_root"] == str(triplet_runtime._roots(new)["maple_syrup"]), "native source roots are not the exact locked roots")
    _need(contract["old_source_pair"]["maple_syrup_tree_sha256"] == a["sources"]["syrup"]["package_sha256"] and
          contract["new_source_pair"]["maple_syrup_tree_sha256"] == b["sources"]["syrup"]["package_sha256"],
          "native contract/source-lock package binding differs")
    mapping = contract["device_mapping"]
    _need(a["device"]["physical_uuid"] == mapping["source_physical_uuid"] and
          b["device"]["physical_uuid"] == mapping["destination_physical_uuid"], "source/destination device locks differ")


def _read_bound(run, path, digest):
    from maple_syrup import accepted_boundary_source_migration_cuda as native
    spec = read_spec(path, digest, expected_patch_id=_patch_id_for_profile(run.restart_identity.get("profile")))
    ref = spec["native_contract"]
    contract = native.read_source_migration_contract(ref["path"], ref["sha256"])
    _need(spec["purpose"] == contract["purpose"] == run.execution_purpose == run.restart_identity[PURPOSE_KEY],
          "qualification/production purpose mismatch")
    _need(run.policy.physical_uuid == run.physical_uuid == contract["device_mapping"]["destination_physical_uuid"],
          "live physical destination differs")
    _need(restart.canonical(run.restart_identity) == restart.canonical(contract["new_identity"]), "new identity differs from live run")
    _need(str(run.checkpoint_dir.resolve()) == spec["destination_checkpoint_dir"], "migration destination differs")
    _source_locks(run, spec, contract)
    old_ref = spec["old_envelope"]
    envelope, receipts, directory = restart.read_restart(old_ref["path"], old_ref["sha256"], expected_identity=contract["old_identity"])
    _need(envelope["identity"]["source_lock_sha256"] == spec["old_source_lock"]["sha256"], "old envelope/source lock differs")
    _need(envelope["next_event_index"] == 1 and [v["event_id"] for v in envelope["state"]["accepted"]] == ["wind_1"],
          "migration requires exactly the accepted wind-1 boundary")
    _need(str(directory.resolve(strict=True)) == contract["old_directory"] and
          envelope["native"]["manifest_sha256"] == contract["old_manifest_sha256"], "old wrapper/native SHA chain differs")
    _need(envelope["epoch"] == {"kind": "original", "prefix_accounting_complete": True}, "full-prefix accounting required")
    restart.check_schedule(envelope, run.sequence)
    return spec, contract, envelope, receipts


def prepare_migration(run):
    """Restore a genuine accepted head and exact prefix; execute no event/frame."""
    from maple_syrup import accepted_boundary_source_migration_cuda as native
    path, digest = run.args.migration, run.args.migration_sha256
    spec, contract, old, receipts = _read_bound(run, path, digest)
    root = run.checkpoint_dir
    root.mkdir(parents=True, exist_ok=True)
    destination = root / "after_01_wind_1.native"
    nr = spec["native_contract"]
    migrated = native.migrate_accepted_boundary_checkpoint_cuda(contract["old_directory"], destination,
        run.checkpoint_factory, contract_path=nr["path"], expected_contract_sha256=nr["sha256"],
        old_source_root=contract["old_source_root"], closure_history=receipts["closure_history"],
        original_topology=run.original_topology, bed_context=run.context, terrain_source=run.terrain_source,
        expected_device_id=run.policy.device_id, **run.quota())
    updated = copy.deepcopy(old)
    updated["identity"] = copy.deepcopy(run.restart_identity)
    updated["native"] = dict(directory=destination.name, manifest_sha256=migrated.checkpoint["manifest_sha256"])
    # No bookkeeping is reset and no water-loss/export receipt is applied again.
    restart.validate_envelope(updated)
    head = restart._install_loaded_restart(run, updated, receipts, migrated.restored)
    run.next_event_index = 1
    run.parent_restart_sha256 = spec["old_envelope"]["sha256"]
    run.prepared_migration_checkpoint = dict(checkpoint=migrated.checkpoint, receipt=migrated.receipt,
        spec_path=str(Path(path).resolve()), spec_sha256=digest, native_contract=nr,
        old_source_root=contract["old_source_root"], old_state=copy.deepcopy(old["state"]))
    setup = copy.deepcopy(old["setup"])
    setup.update(run.profile_record())
    setup["source_migration"] = dict(schema=SCHEMA, patch_id=spec["patch_id"], purpose=spec["purpose"],
        spec=dict(path=str(Path(path).resolve()), sha256=digest), old_envelope=spec["old_envelope"],
        old_identity=old["identity"], new_identity=run.restart_identity, native_receipt=migrated.receipt,
        source_prefix_end_s_hex=old["head"]["time_s_hex"], prefix_accounting_complete=True,
        earlier_events_reexecuted=False, native_events_executed=False)
    run.restart_parent_outputs = old["outputs"]
    return head, old, setup


def consume_prepared_checkpoint(run, destination, next_event_index):
    """Verify the exact already-saved native authority before envelope publish."""
    from maple_syrup import accepted_boundary_source_migration_cuda as native
    pending = run.prepared_migration_checkpoint
    _need(restart.numerical_wind_loss_profile(run.restart_identity.get("profile")) and
          getattr(run.args, "migration", None) is not None and run.args.checkpoint_only and next_event_index == 1,
          "prepared publication belongs only to explicit checkpoint-only migration")
    _need(str(Path(pending["checkpoint"]["path"]).resolve()) == str(destination.resolve()), "prepared native path differs")
    # Reauthenticate outer spec, source locks and the original prefix immediately
    # before publication, as well as the native contract checked below.
    _spec, _contract, fresh_old, _receipts = _read_bound(run, pending["spec_path"], pending["spec_sha256"])
    _need(restart.canonical(fresh_old["state"]) == restart.canonical(pending["old_state"]), "old prefix changed")
    current = {key: getattr(run, key) for key in restart._STATE_KEYS}
    current["wind_erosion_loss_m3"] = float(run.lineage.head.ledger["wind_erosion_loss_m3"])
    _need(restart.canonical(current) == restart.canonical(pending["old_state"]), "prefix counters/loss/exports changed during migration")
    ref = pending["native_contract"]
    native.verify_migrated_accepted_boundary_checkpoint(destination, pending["checkpoint"]["manifest_sha256"],
        contract_path=ref["path"], expected_contract_sha256=ref["sha256"], old_source_root=pending["old_source_root"])
    _need(hashlib.sha256(Path(pending["receipt"]["path"]).read_bytes()).hexdigest() == pending["receipt"]["sha256"],
          "native migration receipt changed")
    saved = pending["checkpoint"]
    run.prepared_migration_checkpoint = None
    return saved
