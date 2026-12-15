"""Hash-bound full-depth water-1 timing migration orchestration; no physical update law.

A separately named spec authenticates the exact old full-depth source locks, the
original four-event input/schedule and the accepted wind-1 prefix, then hands the
one accepted boundary to the owning native full-depth timing migrator. Nothing is
truncated, rescheduled, reset or re-executed, and no event or frame is produced.
The shared numerical-source migration module and its profiles are untouched.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re

from masy import paired_restart as restart
from masy import paired_water1_timing_result as scope

SCHEMA = scope.MIGRATION_SCHEMA
PATCH_ID = scope.MIGRATION_PATCH_ID
PROFILE = scope.PROFILE
PURPOSE_KEY = scope.PURPOSE_KEY
# The two actual recorded full-depth source commits, compared exactly. The sealed
# old lock itself is also bound by its external SHA-256 and by the old envelope.
OLD_MASY_COMMIT = "85e72476a49e6ca176499849aa24c7b70105d344"
OLD_SYRUP_COMMIT = "14e3c3e366a56395eaf59cd1336bad3ee77230e5"
OLD_SYRUP_PACKAGE_SHA256 = "555ba7405e7e237bd90ef68425001701f059f10489eeaea643eccdd71a0799f8"
# The original accepted wind-1 boundary clock of the one authorized source run.
ACCEPTED_WIND1_END_S_HEX = (7200.0).hex()
SPEC_KEYS = frozenset({"schema", "patch_id", "purpose", "old_envelope", "old_source_lock",
    "new_source_lock", "native_contract", "destination_checkpoint_dir"})
_COMMIT = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z")
# Original observations the shared coordinator and the scope record read back.
_OLD_SETUP_KEYS = ("sequence", "wind_executor_identity_sha256", "policy", "genesis", "scenario_kind",
                   "initial_inventory_hex", "fixed_outlets")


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


def read_spec(path, digest):
    from masy.paired_terrain_runner import _read_regular
    restart._sha(digest)
    actual, _size, raw = _read_regular(path, restart.MAX_JSON_BYTES, keep=True)
    _need(actual == digest, "timing migration spec external SHA differs")
    def pairs(rows):
        out = {}
        for key, value in rows:
            _need(key not in out, "duplicate timing migration spec key")
            out[key] = value
        return out
    spec = json.loads(raw, object_pairs_hook=pairs,
        parse_constant=lambda x: (_ for _ in ()).throw(restart.RestartError("nonfinite timing migration spec")))
    _need(type(spec) is dict and set(spec) == SPEC_KEYS and spec["schema"] == SCHEMA and spec["patch_id"] == PATCH_ID,
          "closed full-depth water-1 timing migration spec required")
    _need(type(spec["purpose"]) is str and spec["purpose"] in scope.PURPOSES, "explicit solver-timing purpose required")
    _need(type(spec["destination_checkpoint_dir"]) is str, "explicit destination directory required")
    for key in ("old_envelope", "old_source_lock", "new_source_lock", "native_contract"):
        _ref(spec[key])
    return spec


def _commit(value, expected):
    return type(value) is str and _COMMIT.fullmatch(value) is not None and value == expected


def _source_locks(run, spec, contract):
    """Exact old full-depth lock, the live new lock, and nothing else changed between them."""
    from masy import paired_full_depth_water1_timing_wind as wind
    from masy import triplet_current_terrain_runtime as runtime
    from masy import triplet_runtime
    old_ref, new_ref = spec["old_source_lock"], spec["new_source_lock"]
    _need(new_ref["path"] == run.runtime.lock_path and new_ref["sha256"] == run.runtime.lock_sha256,
          "new lock differs from live cold runtime")
    _need(old_ref["sha256"] != new_ref["sha256"] and old_ref["path"] != new_ref["path"], "old and new locks must be distinct")
    old = runtime.verify(old_ref["path"], expected_sha256=old_ref["sha256"], current_refs=False)
    new = runtime.verify(new_ref["path"], expected_sha256=new_ref["sha256"], current_refs=False)
    a, b = old["qualification"], new["qualification"]
    _need(_commit(a["sources"]["masy"]["commit"], OLD_MASY_COMMIT)
          and _commit(a["sources"]["syrup"]["commit"], OLD_SYRUP_COMMIT)
          and a["sources"]["syrup"]["package_sha256"] == OLD_SYRUP_PACKAGE_SHA256,
          "only the exact original full-depth source commits/package are supported")
    _need(b["sources"]["syrup"]["package_sha256"] == wind.require_release_pin(),
          "new lock does not seal the exact release-pinned timing solver package")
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


def _original_prefix(run, spec, contract, envelope, receipts, directory):
    """The exact accepted wind-1 boundary of the original four-event full-depth run."""
    _need(envelope["identity"]["source_lock_sha256"] == spec["old_source_lock"]["sha256"], "old envelope/source lock differs")
    _need(not ({"profile", "input_schema", "sequence_schema", "soil_policy", "hydraulic_limiter",
                "numerical_source_migration_purpose", "wind_soil_water_policy", PURPOSE_KEY} & envelope["identity"].keys()),
          "old identity is not the historical full-depth four-event identity")
    _need(envelope["next_event_index"] == 1
          and [(v["event_id"], v["event_type"]) for v in envelope["state"]["accepted"]] == [("wind_1", "wind")],
          "migration requires exactly the accepted wind-1 boundary")
    _need(envelope["head"]["time_s_hex"] == ACCEPTED_WIND1_END_S_HEX
          and envelope["state"]["accepted"][0]["clocks"]["end_s_hex"] == ACCEPTED_WIND1_END_S_HEX,
          "the accepted wind-1 boundary clock is not the authorized original clock")
    _need(str(directory.resolve(strict=True)) == contract["old_directory"] and
          envelope["native"]["manifest_sha256"] == contract["old_manifest_sha256"], "old wrapper/native SHA chain differs")
    _need(envelope["epoch"] == scope.ORIGINAL_EPOCH, "full-prefix accounting required")
    # The original four-event schedule and its digest are carried unchanged: the frozen
    # inputs of this run resolve to the very sequence the old envelope sealed.
    restart.check_schedule(envelope, run.sequence)
    setup = envelope["setup"]
    _need(tuple(restart.schedule_events(envelope)) == scope.DECLARED_EVENTS, "old envelope is not the four-event family")
    try:
        scope.require_schedule(run.sequence)
    except Exception as exc:  # noqa: BLE001 - one typed refusal for this wrapper
        raise restart.RestartError(str(exc)) from None
    _need(all(key in setup for key in _OLD_SETUP_KEYS), "old setup lacks a required original observation")
    _need(restart.canonical(setup["sequence"]) == restart.canonical(run.sequence)
          and envelope["identity"]["sequence_sha256"] == restart.digest(restart.canonical(run.sequence))
          == run.restart_identity["sequence_sha256"], "the original four-event schedule/hash is not preserved")
    _need("source_migration" not in setup and scope.SCOPE_KEY not in setup
          and not (scope.FORBIDDEN_SETUP_KEYS & setup.keys()),
          "old setup is not the unmigrated original full-depth setup")
    _need([row.get("event_id") for row in receipts["winds"]] == ["wind_1"]
          and all(row.get("event_id") == "wind_1" for row in receipts["occurrences"]),
          "old receipts name an event outside the accepted wind-1 prefix")
    try:
        scope.require_preserve_winds(receipts["winds"])
    except Exception as exc:  # noqa: BLE001
        raise restart.RestartError(str(exc)) from None


def _read_bound(run, path, digest):
    from maple_syrup import accepted_boundary_source_migration_cuda as native
    _need(run.profile == PROFILE and run.restart_identity.get("profile") == PROFILE,
          "this migration belongs only to the named full-depth water-1 timing profile")
    spec = read_spec(path, digest)
    ref = spec["native_contract"]
    contract = native.read_full_depth_timing_migration_contract(ref["path"], ref["sha256"])
    _need(spec["purpose"] == contract["purpose"] == run.execution_purpose == run.restart_identity[PURPOSE_KEY],
          "solver-timing purpose mismatch")
    _need(run.policy.physical_uuid == run.physical_uuid == contract["device_mapping"]["destination_physical_uuid"],
          "live physical destination differs")
    _need(restart.canonical(run.restart_identity) == restart.canonical(contract["new_identity"]), "new identity differs from live run")
    _need(str(run.checkpoint_dir.resolve()) == spec["destination_checkpoint_dir"], "migration destination differs")
    _source_locks(run, spec, contract)
    old_ref = spec["old_envelope"]
    envelope, receipts, directory = restart.read_restart(old_ref["path"], old_ref["sha256"], expected_identity=contract["old_identity"])
    _original_prefix(run, spec, contract, envelope, receipts, directory)
    return spec, contract, envelope, receipts


def prepare_migration(run):
    """Restore a genuine accepted head and exact prefix; execute no event/frame."""
    from maple_syrup import accepted_boundary_source_migration_cuda as native
    path, digest = run.args.migration, run.args.migration_sha256
    _need(run.args.checkpoint_only is True and run.args.restart_from is None, "timing migration is checkpoint-only")
    spec, contract, old, receipts = _read_bound(run, path, digest)
    root = run.checkpoint_dir
    root.mkdir(parents=True, exist_ok=True)
    destination = root / "after_01_wind_1.native"
    nr = spec["native_contract"]
    migrated = native.migrate_full_depth_timing_accepted_boundary_checkpoint_cuda(contract["old_directory"], destination,
        run.checkpoint_factory, contract_path=nr["path"], expected_contract_sha256=nr["sha256"],
        old_source_root=contract["old_source_root"], closure_history=receipts["closure_history"],
        original_topology=run.original_topology, bed_context=run.context, terrain_source=run.terrain_source,
        expected_device_id=run.policy.device_id, **run.quota())
    updated = copy.deepcopy(old)
    updated["identity"] = copy.deepcopy(run.restart_identity)
    updated["native"] = dict(directory=destination.name, manifest_sha256=migrated.checkpoint["manifest_sha256"])
    # No bookkeeping is reset: counters, ledgers, exports and receipts are the old prefix.
    restart.validate_envelope(updated)
    head = restart._install_loaded_restart(run, updated, receipts, migrated.restored)
    _need("wind_erosion_loss_m3" not in head.ledger, "a wind-loss ledger appeared in the full-depth lineage")
    run.next_event_index = 1
    run.parent_restart_sha256 = spec["old_envelope"]["sha256"]
    run.prepared_migration_checkpoint = dict(checkpoint=migrated.checkpoint, receipt=migrated.receipt,
        spec_path=str(Path(path).resolve()), spec_sha256=digest, native_contract=nr,
        old_source_root=contract["old_source_root"], old_state=copy.deepcopy(old["state"]))
    setup = copy.deepcopy(old["setup"])
    setup.update(run.profile_record())
    setup["source_migration"] = dict(schema=SCHEMA, patch_id=spec["patch_id"], purpose=spec["purpose"],
        spec=dict(path=str(Path(path).resolve()), sha256=digest), old_envelope=spec["old_envelope"],
        old_source_lock=spec["old_source_lock"], new_source_lock=spec["new_source_lock"],
        old_identity=old["identity"], new_identity=run.restart_identity, native_receipt=migrated.receipt,
        source_prefix_end_s_hex=old["head"]["time_s_hex"], prefix_accounting_complete=True,
        earlier_events_reexecuted=False, native_events_executed=False)
    run.restart_parent_outputs = old["outputs"]
    return head, old, setup


def consume_prepared_checkpoint(run, destination, next_event_index):
    """Verify the exact already-saved native authority before envelope publish."""
    from maple_syrup import accepted_boundary_source_migration_cuda as native
    pending = run.prepared_migration_checkpoint
    _need(run.profile == PROFILE and run.restart_identity.get("profile") == PROFILE
          and getattr(run.args, "migration", None) is not None and run.args.checkpoint_only is True
          and next_event_index == 1 and type(pending) is dict,
          "prepared publication belongs only to the explicit checkpoint-only timing migration")
    _need(str(Path(pending["checkpoint"]["path"]).resolve()) == str(destination.resolve()), "prepared native path differs")
    # Reauthenticate outer spec, source locks and the original prefix immediately
    # before publication, as well as the native contract checked below.
    _spec, _contract, fresh_old, _receipts = _read_bound(run, pending["spec_path"], pending["spec_sha256"])
    _need(restart.canonical(fresh_old["state"]) == restart.canonical(pending["old_state"]), "old prefix changed")
    current = {key: getattr(run, key) for key in restart._STATE_KEYS}
    _need(restart.canonical(current) == restart.canonical(pending["old_state"]), "prefix counters/exports changed during migration")
    _need("wind_erosion_loss_m3" not in run.lineage.head.ledger, "a wind-loss ledger appeared in the full-depth lineage")
    ref = pending["native_contract"]
    native.verify_full_depth_timing_migrated_accepted_boundary_checkpoint(destination, pending["checkpoint"]["manifest_sha256"],
        contract_path=ref["path"], expected_contract_sha256=ref["sha256"], old_source_root=pending["old_source_root"])
    _need(hashlib.sha256(Path(pending["receipt"]["path"]).read_bytes()).hexdigest() == pending["receipt"]["sha256"],
          "native migration receipt changed")
    saved = pending["checkpoint"]
    run.prepared_migration_checkpoint = None
    return saved
