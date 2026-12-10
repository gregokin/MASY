"""Synthetic CPU scalar/control tests; native APIs are explicit mocks here.

These checks do not mint production capabilities or qualify a native restart.
Root separately owns real CUDA restore/save and all 49-array comparisons.
"""
from fractions import Fraction
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from masy import paired_restart as r
from masy import paired_source_migration as m
from masy import paired_tiny_soil_wind_loss_wtw_runner as runner
from masy import paired_tiny_soil_wind_loss_wtw_wind as wind
from masy import paired_shallow_wind_loss_wtw_wind as old_wind
from masy import paired_terrain_runner as paired
from masy import triplet_runtime as runtime
from masy import triplet_lock as lock
from test_paired_shallow_wind_loss_wtw import envelope, receipts_for, policy_fields


def numerical(cursor=1, purpose="production"):
    value = envelope(cursor)
    value["identity"].update(profile=runner.PROFILE, numerical_source_migration_purpose=purpose)
    value["state"]["wind_erosion_loss_m3"] = .125 if cursor else 0.
    return value


def metadata_head(value, loss=.125):
    Boundary = type("Boundary", (), {})
    head = Boundary(); head.role = "boundary"
    head.t_s = float.fromhex(value["head"]["time_s_hex"])
    head.routing = (SimpleNamespace(topology_sha256=value["head"]["topology_sha256"]),)
    head.ledger = dict(rain_m3=value["state"]["rain_m3"], drainage_m3=value["state"]["drainage_m3"],
        outlet_export_m3=value["state"]["export_m3"], n_occurrences=value["state"]["counters"]["water_occurrences"],
        wind_erosion_loss_m3=loss)
    context = SimpleNamespace(record=lambda: {"soil_water_policy": "remove_net_erosion"})
    return SimpleNamespace(lineage=SimpleNamespace(head=head), head=head, wind_context=context)


def fixture(root, purpose="production"):
    root = Path(root)
    refs = {}
    for key in ("old_source_lock", "new_source_lock", "native_contract"):
        path = root / (key + ".json"); path.write_text(json.dumps({"CPU_FIXTURE_ONLY": key}))
        refs[key] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    old = envelope(1)
    old["identity"].update(source_lock_sha256=refs["old_source_lock"]["sha256"], device_uuid=runner.PRODUCTION_UUID,
                           input_manifest_sha256="b" * 64)
    old["state"]["wind_erosion_loss_m3"] = .125
    old["state"]["wind_export_exact"] = [Fraction(2**70 + 1, 17)]
    old["state"]["counters"]["movie_frames"] = 29
    old["native"]["directory"] = "after_01_wind_1.native"
    old["receipts"]["file"] = "after_01_wind_1.receipts.json"
    (root / old["native"]["directory"]).mkdir()
    receipts = dict(schema=r.RECEIPTS_SCHEMA, winds=receipts_for(old, "remove_net_erosion", (.125,)),
                    occurrences=[], closures=[], closure_history=[])
    rr = r.publish_record(root / old["receipts"]["file"], receipts)
    old["receipts"]["sha256"] = rr["sha256"]
    ref = r.publish_record(root / "old.json", old)
    dest_uuid = runner.PRODUCTION_UUID if purpose == "production" else runner.QUALIFICATION_UUID
    identity = {**old["identity"], "profile": runner.PROFILE, "source_lock_sha256": refs["new_source_lock"]["sha256"],
                "device_uuid": dest_uuid, "numerical_source_migration_purpose": purpose}
    contract = dict(purpose=purpose, old_identity=old["identity"], new_identity=identity,
        old_directory=str(root / old["native"]["directory"]), old_manifest_sha256=old["native"]["manifest_sha256"],
        old_source_root="/CPU_FIXTURE_SOURCE_ONLY", device_mapping=dict(destination_physical_uuid=dest_uuid))
    destination = root / "new_checkpoints"
    spec = dict(schema=m.SCHEMA, patch_id=m.PATCH_ID, purpose=purpose, old_envelope=ref,
                destination_checkpoint_dir=str(destination), **refs)
    path = root / "migration.json"; path.write_text(json.dumps(spec, indent=2))
    spec_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    loaded = metadata_head(old)
    run = SimpleNamespace(args=SimpleNamespace(migration=str(path), migration_sha256=spec_sha, checkpoint_only=True),
        restart_identity=identity, execution_purpose=purpose, physical_uuid=dest_uuid,
        policy=SimpleNamespace(physical_uuid=dest_uuid, device_id=0), checkpoint_dir=destination,
        sequence=old["setup"]["sequence"], checkpoint_factory=object(), original_topology=object(),
        context=object(), terrain_source=object(), quota=lambda: {}, check_boundary=Mock(),
        footprint_of=Mock(return_value=(0, 0)), profile_record=lambda: dict(policy_fields("remove_net_erosion")),
        out=root / "new_output")
    native = ModuleType("maple_syrup.accepted_boundary_source_migration_cuda")
    native.read_source_migration_contract = Mock(return_value=contract)
    def migrate(_old, output, _factory, **kw):
        output.mkdir()
        receipt = root / "native_migration_receipt.json"; receipt.write_text("CPU_MOCK_ONLY")
        return SimpleNamespace(restored=loaded, checkpoint=dict(path=str(output), manifest_sha256="f" * 64),
            receipt=dict(path=str(receipt), sha256=hashlib.sha256(receipt.read_bytes()).hexdigest()))
    native.migrate_accepted_boundary_checkpoint_cuda = Mock(side_effect=migrate)
    native.verify_migrated_accepted_boundary_checkpoint = Mock(return_value={"verified": True})
    return run, old, receipts, ref, spec, contract, native, loaded


class ClosedFamilyTests(unittest.TestCase):
    def test_new_family_uses_same_input_and_all_accepted_cursors(self):
        self.assertEqual(runner.INPUT_SCHEMA, r.SHALLOW_WIND_LOSS_WTW_INPUT_SCHEMA)
        for cursor in range(4):
            value = numerical(cursor)
            r.validate_envelope(value)
            self.assertEqual(r.schedule_events(value), runner.EVENT_IDS)
        for bad in (None, "other", [], False):
            value = numerical(); value["identity"][m.PURPOSE_KEY] = bad
            with self.assertRaises(r.RestartError): r.validate_envelope(value)

    def test_old_serialization_and_old_adapter_pin_unchanged(self):
        value = envelope(1); before = r.canonical(value)
        r.validate_envelope(value)
        self.assertEqual(r.canonical(value), before)
        self.assertEqual(old_wind.SYRUP_PACKAGE_SHA256,
            "39b04d8aaa829c9f8c72394540085f7927a17f646b6a5e1f58801c5af0396726")
        self.assertNotEqual(old_wind.PROFILE, wind.PROFILE)
        self.assertEqual(r.canonical({"x": -0., "f": Fraction(1, 7)}),
                         b'{"f":{"fraction":"1/7"},"x":{"float_hex":"-0x0.0p+0"}}\n')

    def test_read_new_family_refuses_wrong_loss_and_context_policy_receipt(self):
        for bad in ("loss", "policy"):
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); value = numerical()
                winds = receipts_for(value, "remove_net_erosion", (.125,))
                if bad == "loss": value["state"]["wind_erosion_loss_m3"] = .25
                else: winds[0]["handoff_receipt"]["water"]["soil_water_policy"] = "preserve"
                rr = r.publish_record(root / value["receipts"]["file"], dict(schema=r.RECEIPTS_SCHEMA,
                    winds=winds, occurrences=[], closures=[], closure_history=[]))
                value["receipts"]["sha256"] = rr["sha256"]
                ref = r.publish_record(root / "new.json", value)
                with self.assertRaises(r.RestartError): r.read_restart(ref["path"], ref["sha256"])

    def test_restore_new_family_refuses_loss_or_policy_mismatch(self):
        import maple_syrup
        value = numerical(); receipts = dict(winds=receipts_for(value, "remove_net_erosion", (.125,)),
                                             occurrences=[], closures=[], closure_history=[])
        for bad in ("loss", "policy"):
            loaded = metadata_head(value, loss=.25 if bad == "loss" else .125)
            if bad == "policy": loaded.wind_context = SimpleNamespace(record=lambda: {})
            native = ModuleType("maple_syrup.floating_boundary_checkpoint_cuda")
            native.load_accepted_boundary_checkpoint_cuda = Mock(return_value=loaded)
            run = SimpleNamespace(restart_identity=value["identity"], checkpoint_factory=object(),
                original_topology=object(), context=object(), terrain_source=object(), policy=SimpleNamespace(device_id=0),
                quota=lambda: {}, check_boundary=Mock(), footprint_of=Mock(return_value=(0, 0)))
            with patch.object(maple_syrup, "floating_boundary_checkpoint_cuda", native, create=True):
                with self.assertRaises(r.RestartError): r.restore_restart(run, value, receipts, "/CPU_FIXTURE_ONLY")


class MigrationControlTests(unittest.TestCase):
    def test_prefix_preserved_parent_exact_and_prepared_save_never_resaves_native(self):
        import maple_syrup
        with tempfile.TemporaryDirectory() as tmp:
            run, old, receipts, ref, spec, contract, native, loaded = fixture(tmp)
            state_before = r.canonical(old["state"]); ledger_before = dict(loaded.head.ledger)
            normal = ModuleType("maple_syrup.floating_boundary_checkpoint_cuda")
            normal.save_accepted_boundary_checkpoint_cuda = Mock(side_effect=AssertionError("must not save twice"))
            with patch.object(maple_syrup, "accepted_boundary_source_migration_cuda", native, create=True), \
                 patch.object(maple_syrup, "floating_boundary_checkpoint_cuda", normal, create=True), \
                 patch.object(m, "_source_locks"):
                head, source, setup = m.prepare_migration(run)
                saved_ref = r.save_restart(run, run.checkpoint_dir, next_event_index=1,
                                           initial_inventory=[5.], setup=setup)
                saved, carried, _ = r.read_restart(saved_ref["path"], saved_ref["sha256"], expected_identity=run.restart_identity)
            self.assertEqual(r.canonical(saved["state"]), state_before)
            self.assertEqual(carried, receipts)
            self.assertEqual(saved["parent_envelope_sha256"], ref["sha256"])
            self.assertEqual(saved["outputs"]["parent"], old["outputs"])
            self.assertEqual(saved["epoch"], old["epoch"])
            self.assertEqual(saved["setup"]["source_migration"]["old_envelope"], ref)
            self.assertEqual(saved["state"]["wind_erosion_loss_m3"].hex(), (.125).hex())
            self.assertEqual(loaded.head.ledger, ledger_before)
            self.assertEqual(paired.remaining_events(run.sequence, 1), run.sequence["events"][1:])
            self.assertEqual([x["event_id"] for x in paired.remaining_events(run.sequence, 1)], ["water_1", "wind_2"])
            normal.save_accepted_boundary_checkpoint_cuda.assert_not_called()
            native.migrate_accepted_boundary_checkpoint_cuda.assert_called_once()
            native.verify_migrated_accepted_boundary_checkpoint.assert_called_once()

    def test_bad_purpose_live_uuid_identity_or_spec_sha_refuses_before_native_restore(self):
        import maple_syrup
        for defect in ("purpose", "device", "identity", "sha"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as tmp:
                run, old, receipts, ref, spec, contract, native, loaded = fixture(tmp)
                if defect == "purpose": run.execution_purpose = "qualification"
                elif defect == "device": run.policy.physical_uuid = runner.QUALIFICATION_UUID
                elif defect == "identity": run.restart_identity = {**run.restart_identity, "input_manifest_sha256": "0" * 64}
                else: run.args.migration_sha256 = "0" * 64
                with patch.object(maple_syrup, "accepted_boundary_source_migration_cuda", native, create=True), patch.object(m, "_source_locks"):
                    with self.assertRaises(r.RestartError): m.prepare_migration(run)
                native.migrate_accepted_boundary_checkpoint_cuda.assert_not_called()

    def test_save_prepared_path_still_audits_loss_and_policy(self):
        import maple_syrup
        for defect in ("loss", "policy", "counter"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as tmp:
                run, old, receipts, ref, spec, contract, native, loaded = fixture(tmp)
                normal = ModuleType("maple_syrup.floating_boundary_checkpoint_cuda")
                normal.save_accepted_boundary_checkpoint_cuda = Mock()
                with patch.object(maple_syrup, "accepted_boundary_source_migration_cuda", native, create=True), \
                     patch.object(maple_syrup, "floating_boundary_checkpoint_cuda", normal, create=True), patch.object(m, "_source_locks"):
                    _, _, setup = m.prepare_migration(run)
                    if defect == "loss": loaded.head.ledger["wind_erosion_loss_m3"] = .5
                    elif defect == "policy": run.wind_context = SimpleNamespace(record=lambda: {})
                    else: run.counters["movie_frames"] += 1
                    with self.assertRaises(r.RestartError):
                        r.save_restart(run, run.checkpoint_dir, next_event_index=1, initial_inventory=[5.], setup=setup)
                self.assertFalse((run.checkpoint_dir / "after_01_wind_1.json").exists())
                normal.save_accepted_boundary_checkpoint_cuda.assert_not_called()

    def test_new_profile_purpose_device_and_mutually_exclusive_flags(self):
        p = argparse.ArgumentParser()
        runner.TinySoilWindLossWtwRun.configure_parser(p)
        args = p.parse_args(["--migration", "/CPU_FIXTURE", "--migration-sha256", "a" * 64])
        args.checkpoint_only = True; args.restart_from = args.legacy_wind2_evidence = args.replay_reference = None
        runner.TinySoilWindLossWtwRun.validate_arguments(args)
        for key in ("restart_from", "legacy_wind2_evidence", "replay_reference"):
            bad = copy.copy(args); setattr(bad, key, "/CPU_FIXTURE")
            with self.assertRaises(ValueError): runner.TinySoilWindLossWtwRun.validate_arguments(bad)
        bad = copy.copy(args); bad.checkpoint_only = False
        with self.assertRaises(ValueError): runner.TinySoilWindLossWtwRun.validate_arguments(bad)
        with patch.object(wind, "SYRUP_PACKAGE_SHA256", "a" * 64):
            runner.TinySoilWindLossWtwRun.validate_live({"device": {"physical_uuid": runner.PRODUCTION_UUID}}, args)
            with self.assertRaises(ValueError):
                runner.TinySoilWindLossWtwRun.validate_live({"device": {"physical_uuid": runner.QUALIFICATION_UUID}}, args)
            runner.QualificationTinySoilWindLossWtwRun.validate_live({"device": {"physical_uuid": runner.QUALIFICATION_UUID}}, args)
        self.assertEqual(runner.TinySoilWindLossWtwRun.execution_purpose, "production")
        self.assertEqual(runner.QualificationTinySoilWindLossWtwRun.execution_purpose, "qualification")

    def test_actual_worker_dispatches_both_new_externally_qualified_entries(self):
        for name in ("main", "qualification_main"):
            entry = "masy.paired_tiny_soil_wind_loss_wtw_runner:" + name
            self.assertIsNotNone(lock.ENTRY.fullmatch(entry))
            marker = SimpleNamespace(recheck=Mock())
            policy = SimpleNamespace(verify=Mock(return_value={"qualification": {"entrypoints": [entry]}}),
                context=Mock(return_value=marker), refused_families=(), refused_detail="CPU_FIXTURE_ONLY")
            with tempfile.TemporaryDirectory() as tmp, patch.object(sys, "pycache_prefix", tmp), \
                 patch.object(runtime, "install_prefix"), patch.object(lock, "import_prefix", return_value=[]), \
                 patch.object(runtime, "_verify_imports", return_value=(object(), {})), \
                 patch.object(runtime, "_check_import_sources"), patch.object(runner, name, return_value=0) as call:
                self.assertEqual(runtime._worker_main(["/CPU_LOCK", "a" * 64, entry, '["--checkpoint-only"]', tmp], policy), 0)
            call.assert_called_once_with(["--checkpoint-only"], runtime=marker)

    def test_migration_execute_stops_before_frame_or_any_event(self):
        # Genuine file/scalar checks are tested above; this isolates the early
        # control branch with mocked preparation/save and a CPU-only cupy stand-in.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); value = numerical(); loaded = metadata_head(value)
            args = SimpleNamespace(migration="CPU_FIXTURE_ONLY", checkpoint_only=True, hydraulic_limiter=None)
            run = SimpleNamespace(args=args, out=root, facts={"lock_sha256": "a" * 64},
                stage="setup", active_event=None, wind_api=Mock(), progress=Mock(), check_boundary=Mock(),
                recheck_sources=Mock(), checkpoint_dir=root / "restart", next_event_index=1,
                lineage=loaded.lineage, frame=Mock(), boundary_diagnostic=Mock(),
                storm=Mock(), wind_event=Mock(), restart_epoch=value["epoch"],
                sequence=value["setup"]["sequence"])
            setup = {**value["setup"], "source_migration": {"CPU_FIXTURE_ONLY": True}}
            cp = ModuleType("cupy")
            with patch.dict(sys.modules, cupy=cp), patch.object(paired, "_prepare", return_value=(setup, [5.])), \
                 patch.object(r, "save_restart", return_value={"path": "CPU_FIXTURE_ONLY", "sha256": "b" * 64}), \
                 patch("masy.sequential_movies.SurfaceHistory", side_effect=AssertionError("must not create diagnostic history")):
                self.assertEqual(paired._execute(run, root), 0)
            run.frame.assert_not_called(); run.boundary_diagnostic.assert_not_called()
            run.storm.assert_not_called(); run.wind_event.assert_not_called()
            proof = json.loads((root / "checkpoint_only.json").read_text())
            self.assertFalse(proof["physical_event_executed"])
            self.assertFalse(proof["diagnostic_frame_appended"])
            self.assertEqual(proof["next_event"], "water_1")


if __name__ == "__main__":
    unittest.main()
