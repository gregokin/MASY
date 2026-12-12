"""Synthetic CPU contracts for the new named transport continuation family.

Native transport/migration calls are mocks here. Real CUDA/49-array evidence is
separate and belongs to Root; these tests cannot mint a native capability.
"""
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
from masy import paired_transport_balance_wtw_runner as runner
from masy import paired_transport_balance_wtw_wind as wind
from masy import paired_tiny_soil_wind_loss_wtw_runner as tiny
from masy import paired_tiny_soil_wind_loss_wtw_wind as tiny_wind
from masy import paired_terrain_runner as paired
from masy import triplet_runtime as runtime
from masy import triplet_lock as lock
from test_paired_source_migration import fixture as tiny_fixture, numerical


def transport_envelope(cursor=1, purpose="production"):
    value = numerical(cursor, purpose)
    value["identity"]["profile"] = runner.PROFILE
    return value


def fixture(root, purpose="production"):
    result = tiny_fixture(root, purpose)
    run, old, receipts, ref, spec, contract, native, loaded = result
    run.restart_identity.update(profile=runner.PROFILE, device_uuid=runner.PRODUCTION_UUID)
    run.physical_uuid = run.policy.physical_uuid = runner.PRODUCTION_UUID
    contract["new_identity"] = copy.deepcopy(run.restart_identity)
    contract["device_mapping"]["destination_physical_uuid"] = runner.PRODUCTION_UUID
    spec["patch_id"] = m.TRANSPORT_PATCH_ID
    path = Path(run.args.migration)
    path.write_text(json.dumps(spec, indent=2))
    run.args.migration_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


class FamilyTests(unittest.TestCase):
    def test_named_family_shares_exact_input_schedule_controls_and_preserves_old_pins(self):
        self.assertNotEqual(runner.PROFILE, tiny.PROFILE)
        self.assertEqual((runner.INPUT_SCHEMA, runner.SEQUENCE_SCHEMA, runner.EVENT_IDS),
                         (tiny.INPUT_SCHEMA, tiny.SEQUENCE_SCHEMA, tiny.EVENT_IDS))
        self.assertEqual(tiny_wind.SYRUP_PACKAGE_SHA256,
                         "1f799d71b740e27d2247fb1aa29bfd924d02d2de4575d5d8ad6e75642e912f8d")
        for name in ("soil_configuration", "validate_initial_soil_depth", "validate_water_soil_depth",
                     "wind_boundary_kwargs", "wind_handoff_kwargs", "water_cumulative", "validate_arguments"):
            new = getattr(runner.TransportBalanceWtwRun, name)
            old = getattr(tiny.TinySoilWindLossWtwRun, name)
            self.assertEqual(getattr(new, "__func__", new), getattr(old, "__func__", old))
        for cursor in range(4):
            value = transport_envelope(cursor)
            r.validate_envelope(value)
            self.assertEqual(r.schedule_events(value), runner.EVENT_IDS)
        before = r.canonical(numerical(1))
        value = numerical(1); r.validate_envelope(value)
        self.assertEqual(r.canonical(value), before)

    def test_purpose_is_required_even_when_both_static_devices_are_gpu0(self):
        self.assertEqual(runner.PRODUCTION_UUID, runner.QUALIFICATION_UUID)
        for purpose in ("production", "qualification"):
            r.validate_envelope(transport_envelope(purpose=purpose))
        for invalid in (None, "automatic", False, []):
            value = transport_envelope(); value["identity"][m.PURPOSE_KEY] = invalid
            with self.assertRaises(r.RestartError): r.validate_envelope(value)
        parser = argparse.ArgumentParser(); runner.TransportBalanceWtwRun.configure_parser(parser)
        args = parser.parse_args([])
        for bad in (None, "0" * 64, "not-a-source-pin"):
            with patch.object(wind, "SYRUP_PACKAGE_SHA256", bad), self.assertRaises(RuntimeError):
                runner.TransportBalanceWtwRun.validate_live({"device": {"physical_uuid": runner.PRODUCTION_UUID}}, args)
        with patch.object(wind, "SYRUP_PACKAGE_SHA256", "a" * 64):
            for cls in (runner.TransportBalanceWtwRun, runner.QualificationTransportBalanceWtwRun):
                cls.validate_live({"device": {"physical_uuid": runner.PRODUCTION_UUID}}, args)
                with self.assertRaises(ValueError): cls.validate_live({"device": {"physical_uuid": tiny.QUALIFICATION_UUID}}, args)

    def test_profile_record_binds_new_patch_sources_and_same_science(self):
        obj = object.__new__(runner.QualificationTransportBalanceWtwRun)
        obj.sequence = transport_envelope()["setup"]["sequence"]
        obj.wind_soil_water_policy = "remove_net_erosion"
        record = obj.profile_record()
        self.assertEqual(record["numerical_source_patch"], m.TRANSPORT_PATCH_ID)
        self.assertEqual(record["numerical_source_migration_purpose"], "qualification")
        self.assertEqual(record["wind_soil_water_policy"], "remove_net_erosion")
        self.assertEqual(record["soil_policy"], paired.SHALLOW_SOIL_CONTROLS)
        for name in ("paired_transport_balance_wtw_runner.py", "paired_transport_balance_wtw_wind.py"):
            self.assertIn(name, record["profile_sources"])


class MigrationTests(unittest.TestCase):
    def test_default_spec_reader_stays_tiny_and_named_selector_refuses_mixed_unknown_policies(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, _, _, _, spec, _, _, _ = fixture(tmp)
            with self.assertRaises(r.RestartError): m.read_spec(run.args.migration, run.args.migration_sha256)
            self.assertEqual(m.read_spec(run.args.migration, run.args.migration_sha256,
                expected_patch_id=m.TRANSPORT_PATCH_ID), spec)
            with self.assertRaises(r.RestartError): m.read_spec(run.args.migration, run.args.migration_sha256,
                expected_patch_id="unreviewed-source")
        self.assertEqual(m._patch_id_for_profile(tiny.PROFILE), m.PATCH_ID)
        self.assertEqual(m._patch_id_for_profile(runner.PROFILE), m.TRANSPORT_PATCH_ID)
        with self.assertRaises(r.RestartError): m._patch_id_for_profile(r.SHALLOW_WIND_LOSS_WTW_PROFILE)

    def test_full_prefix_and_loss_preserved_native_saved_once_under_new_named_family(self):
        import maple_syrup
        for purpose in ("production", "qualification"):
            with self.subTest(purpose=purpose), tempfile.TemporaryDirectory() as tmp:
                run, old, receipts, ref, spec, contract, native, loaded = fixture(tmp, purpose)
                state = r.canonical(old["state"]); ledger = copy.deepcopy(loaded.head.ledger)
                normal = ModuleType("maple_syrup.floating_boundary_checkpoint_cuda")
                normal.save_accepted_boundary_checkpoint_cuda = Mock(side_effect=AssertionError("second native save"))
                with patch.object(maple_syrup, "accepted_boundary_source_migration_cuda", native, create=True), \
                     patch.object(maple_syrup, "floating_boundary_checkpoint_cuda", normal, create=True), patch.object(m, "_source_locks"):
                    _, _, setup = m.prepare_migration(run)
                    output = r.save_restart(run, run.checkpoint_dir, next_event_index=1, initial_inventory=[5.], setup=setup)
                    saved, carried, _ = r.read_restart(output["path"], output["sha256"], expected_identity=run.restart_identity)
                self.assertEqual(r.canonical(saved["state"]), state)
                self.assertEqual(carried, receipts)
                self.assertEqual(saved["setup"]["source_migration"]["patch_id"], m.TRANSPORT_PATCH_ID)
                self.assertEqual(saved["setup"]["source_migration"]["old_envelope"], ref)
                self.assertEqual(saved["parent_envelope_sha256"], ref["sha256"])
                self.assertEqual(saved["outputs"]["parent"], old["outputs"])
                self.assertEqual(loaded.head.ledger, ledger)
                self.assertEqual(saved["state"]["wind_erosion_loss_m3"].hex(), (.125).hex())
                native.migrate_accepted_boundary_checkpoint_cuda.assert_called_once()
                native.verify_migrated_accepted_boundary_checkpoint.assert_called_once()
                normal.save_accepted_boundary_checkpoint_cuda.assert_not_called()

    def test_bad_patch_purpose_or_contract_identity_refuses_before_native_restore(self):
        import maple_syrup
        for defect in ("patch", "purpose", "contract"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as tmp:
                run, _, _, _, spec, contract, native, _ = fixture(tmp)
                if defect == "patch":
                    spec["patch_id"] = m.PATCH_ID
                    path = Path(run.args.migration); path.write_text(json.dumps(spec))
                    run.args.migration_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
                elif defect == "purpose": run.execution_purpose = "qualification"
                else: contract["new_identity"]["profile"] = tiny.PROFILE
                with patch.object(maple_syrup, "accepted_boundary_source_migration_cuda", native, create=True), patch.object(m, "_source_locks"):
                    with self.assertRaises(r.RestartError): m.prepare_migration(run)
                native.migrate_accepted_boundary_checkpoint_cuda.assert_not_called()

    def test_prepared_publish_still_refuses_modified_loss_or_native_context(self):
        import maple_syrup
        for defect in ("loss", "context"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as tmp:
                run, _, _, _, _, _, native, loaded = fixture(tmp)
                normal = ModuleType("maple_syrup.floating_boundary_checkpoint_cuda")
                normal.save_accepted_boundary_checkpoint_cuda = Mock()
                with patch.object(maple_syrup, "accepted_boundary_source_migration_cuda", native, create=True), \
                     patch.object(maple_syrup, "floating_boundary_checkpoint_cuda", normal, create=True), patch.object(m, "_source_locks"):
                    _, _, setup = m.prepare_migration(run)
                    if defect == "loss": loaded.head.ledger["wind_erosion_loss_m3"] = .5
                    else: run.wind_context = SimpleNamespace(record=lambda: {})
                    with self.assertRaises(r.RestartError):
                        r.save_restart(run, run.checkpoint_dir, next_event_index=1, initial_inventory=[5.], setup=setup)
                self.assertFalse((run.checkpoint_dir / "after_01_wind_1.json").exists())
                normal.save_accepted_boundary_checkpoint_cuda.assert_not_called()

    def test_ordinary_restart_cannot_retag_old_tiny_envelope_as_new_transport(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, old, _, old_ref, _, _, _, _ = fixture(tmp)
            with self.assertRaises(r.RestartError): r.read_restart(old_ref["path"], old_ref["sha256"], expected_identity=run.restart_identity)

    def test_cold_worker_dispatches_only_explicitly_qualified_new_entries(self):
        for name in ("main", "qualification_main"):
            entry = "masy.paired_transport_balance_wtw_runner:" + name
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


if __name__ == "__main__":
    unittest.main()
