"""CPU-only input/accounting/restart/dispatch contracts; no native/GPU execution.

Native checkpoint calls in the scalar orchestration fixture are explicit mocks,
not native restart qualification or manufactured production capabilities.
"""
from fractions import Fraction
import copy
import hashlib
import inspect
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from masy import paired_restart as restart
from masy import paired_shallow_wind_loss_wtw_runner as runner
from masy import paired_shallow_wind_loss_wtw_wind as wind
from masy import paired_shallow_wtw_runner as old_shallow
from masy import paired_shallow_wtw_wind as old_wind
from masy import paired_terrain_runner as paired
from masy import triplet_current_terrain_runtime as terrain_runtime
from masy import triplet_runtime as runtime
from masy import triplet_lock as lock
from test_paired_wtw import write_inputs, wtw_envelope, WTW

ENTRY = "masy.paired_shallow_wind_loss_wtw_runner:main"


def inputs(root, mode="remove_net_erosion"):
    root, _ = write_inputs(root, schema=runner.INPUT_SCHEMA)
    path = root / "input_manifest.json"
    value = json.loads(path.read_text())
    value["controls"].update(soil=dict(paired.SHALLOW_SOIL_CONTROLS), wind_soil_water_policy=mode)
    raw = json.dumps(value).encode(); path.write_bytes(raw)
    return root, hashlib.sha256(raw).hexdigest()


def policy_fields(mode):
    record = paired.wind_soil_water_policy_record(mode)
    return dict(wind_soil_water_policy=mode, wind_soil_water_policy_record=record,
                wind_soil_water_policy_sha256=restart.digest(restart.canonical(record)))


def envelope(cursor=3, mode="remove_net_erosion"):
    value = wtw_envelope(cursor)
    fields = policy_fields(mode)
    value["identity"].update(profile=runner.PROFILE, input_schema=runner.INPUT_SCHEMA,
        soil_policy=dict(paired.SHALLOW_SOIL_CONTROLS), **fields)
    value["setup"].update(fields)
    value["state"]["wind_erosion_loss_m3"] = 0.0
    return value


def receipts_for(value, mode, losses=(.1, .2)):
    rows = []
    for accepted, loss in zip((a for a in value["state"]["accepted"] if a["event_type"] == "wind"), losses):
        water = {} if mode == "preserve" else dict(soil_water_policy=mode, wind_erosion_loss=dict(loss_m3=float(loss)))
        rows.append(dict(event_id=accepted["event_id"], handoff_receipt=dict(water=water)))
    return rows


class InputAndProfileTests(unittest.TestCase):
    def test_both_policies_are_explicit_and_only_new_schema_admits_them(self):
        for mode in paired.WIND_SOIL_WATER_POLICIES:
            with self.subTest(mode=mode), TemporaryDirectory() as tmp:
                root, sha = inputs(tmp, mode)
                selected = runner.validate_inputs(root, sha)
                self.assertEqual(selected[1]["controls"]["wind_soil_water_policy"], mode)
                with self.assertRaises(paired.PairedRunError): old_shallow.validate_inputs(root, sha)
                record = json.loads((root / "input_manifest.json").read_text())
                del record["controls"]["wind_soil_water_policy"]
                raw = json.dumps(record).encode(); (root / "input_manifest.json").write_bytes(raw)
                with self.assertRaises(paired.PairedRunError): runner.validate_inputs(root, hashlib.sha256(raw).hexdigest())

    def test_unknown_nonstring_and_undeclared_policy_values_refused(self):
        for mode in (None, True, False, 0, 1, [], {}, "off", "carry_with_sediment", "REMOVE_NET_EROSION"):
            with self.subTest(mode=mode), TemporaryDirectory() as tmp:
                root, sha = inputs(tmp, mode)
                with self.assertRaises(paired.PairedRunError): runner.validate_inputs(root, sha)

    def test_default_hooks_and_old_source_pin_remain_unchanged(self):
        self.assertEqual(paired._Run.wind_boundary_kwargs(None, {}), {})
        self.assertEqual(paired._Run.wind_handoff_kwargs(None), {})
        self.assertEqual(old_shallow.PROFILE, "masy.paired_shallow_wtw_runner.cuda.v1")
        self.assertEqual(old_shallow.INPUT_SCHEMA, "masy.paired_bare_inputs.shallow_wtw.v1")
        self.assertEqual(old_wind.SYRUP_PACKAGE_SHA256, "440c4444dcc8f6f715771a00871ade44c9d68d182df1c482ff30a5bec2db29a4")
        self.assertNotEqual(wind.PROFILE, old_wind.PROFILE)
        self.assertEqual(wind.SequentialWindOccurrence, old_wind.SequentialWindOccurrence)
        self.assertEqual(runner.EVENT_IDS, ("wind_1", "water_1", "wind_2"))
        self.assertEqual(set(restart._STATE_KEYS), {"accepted", "counters", "rain_m3", "drainage_m3", "export_m3",
            "water_export_exact", "sediment_export_exact", "wind_export_exact", "wind_input_exact"})

    def test_new_profile_supplies_same_selected_native_keyword_at_both_boundaries(self):
        run = object.__new__(runner.ShallowWindLossWtwRun)
        for mode in paired.WIND_SOIL_WATER_POLICIES:
            self.assertEqual(run.wind_boundary_kwargs(dict(wind_soil_water_policy=mode)), dict(soil_water_policy=mode))
            self.assertEqual(run.wind_handoff_kwargs(), dict(soil_water_policy=mode))
        run.sequence = paired.parse_sequence(WTW, "wind", input_schema=runner.INPUT_SCHEMA,
            files={"wind_1.yaml": "1" * 64, "wind_2.yaml": "2" * 64})
        record = run.profile_record()
        self.assertEqual(record["input_schema"], runner.INPUT_SCHEMA)
        self.assertEqual(record["wind_soil_water_policy_sha256"], restart.digest(restart.canonical(record["wind_soil_water_policy_record"])))
        self.assertEqual(record["wind_soil_water_policy_record"]["water_carried_with_sediment"], "deferred")
        self.assertIs(runner.ShallowWindLossWtwRun.wind_event, paired._Run.wind_event)
        self.assertIs(runner.ShallowWindLossWtwRun.soil_configuration, old_shallow.ShallowWtwRun.soil_configuration)


class LossAccountingTests(unittest.TestCase):
    def test_native_total_matches_accepted_order_float_exactly_without_mutation(self):
        v = envelope(); winds = receipts_for(v, "remove_net_erosion")
        ledger = dict(wind_erosion_loss_m3=.1 + .2)
        before = copy.deepcopy((ledger, winds))
        self.assertEqual(restart.audit_wind_erosion_loss(ledger, "remove_net_erosion", winds, v["state"]["accepted"]), .1 + .2)
        self.assertEqual((ledger, winds), before)
        with self.assertRaises(restart.RestartError):
            restart.audit_wind_erosion_loss(dict(wind_erosion_loss_m3=.3), "remove_net_erosion", winds, v["state"]["accepted"])

    def test_preserve_accepts_old_native_vocabulary_but_never_a_loss(self):
        v = envelope(mode="preserve"); winds = receipts_for(v, "preserve")
        self.assertEqual(restart.audit_wind_erosion_loss({}, "preserve", winds, v["state"]["accepted"]), 0.)
        with self.assertRaises(restart.RestartError):
            restart.audit_wind_erosion_loss(dict(wind_erosion_loss_m3=0.), "preserve", winds, v["state"]["accepted"])

    def test_missing_duplicate_wrong_policy_or_bad_loss_receipts_refused(self):
        for defect in ("missing", "duplicate", "policy", "negative", "nonfinite", "missing_ledger"):
            with self.subTest(defect=defect):
                v = envelope(); winds = receipts_for(v, "remove_net_erosion"); ledger = dict(wind_erosion_loss_m3=.1 + .2)
                if defect == "missing": winds.pop()
                elif defect == "duplicate": winds[1] = copy.deepcopy(winds[0])
                elif defect == "policy": winds[0]["handoff_receipt"]["water"]["soil_water_policy"] = "preserve"
                elif defect == "negative": winds[0]["handoff_receipt"]["water"]["wind_erosion_loss"]["loss_m3"] = -1.
                elif defect == "nonfinite": ledger["wind_erosion_loss_m3"] = float("nan")
                else: ledger = {}
                with self.assertRaises(restart.RestartError):
                    restart.audit_wind_erosion_loss(ledger, "remove_net_erosion", winds, v["state"]["accepted"])

    def test_separate_water_loss_reporting_never_changes_drainage_or_reapplies_debit(self):
        run = object.__new__(runner.ShallowWindLossWtwRun); v = envelope()
        run.wind_boundary_kwargs(dict(wind_soil_water_policy="remove_net_erosion"))
        run.accepted, run.winds = v["state"]["accepted"], receipts_for(v, "remove_net_erosion")
        run.rain_m3, run.drainage_m3, run.export_m3 = 4., .5, .25
        run.water_export_exact, run.sediment_export_exact = Fraction(1, 4), [Fraction(1, 8)]
        ledger = dict(drainage_m3=.5, bottom_export_m3=.125, wind_erosion_loss_m3=.1 + .2)
        before = dict(ledger); result = run.water_cumulative(ledger)
        self.assertEqual((result["wind_erosion_loss_m3"], result["drainage_m3"], result["geometry_change_bottom_export_m3"],
            result["total_bottom_water_export_m3"]), (.1 + .2, .5, .125, .625))
        self.assertEqual(run.water_cumulative(ledger), result); self.assertEqual(ledger, before)


class RestartPolicyTests(unittest.TestCase):
    def test_exact_family_policy_and_state_at_each_accepted_cursor(self):
        for mode in paired.WIND_SOIL_WATER_POLICIES:
            for cursor in range(4):
                with self.subTest(mode=mode, cursor=cursor):
                    v = envelope(cursor, mode)
                    restart.validate_envelope(v)
                    self.assertEqual(restart.schedule_events(v), runner.EVENT_IDS)

    def test_mixed_family_policy_hash_setup_or_missing_total_refused(self):
        for defect in ("profile", "schema", "policy", "hash", "setup", "missing_total", "negative", "nonfinite"):
            with self.subTest(defect=defect):
                v = envelope()
                if defect == "profile": v["identity"]["profile"] = old_shallow.PROFILE
                elif defect == "schema": v["identity"]["input_schema"] = old_shallow.INPUT_SCHEMA
                elif defect == "policy": v["identity"]["wind_soil_water_policy"] = "preserve"
                elif defect == "hash": v["identity"]["wind_soil_water_policy_sha256"] = "0" * 64
                elif defect == "setup": v["setup"]["wind_soil_water_policy"] = "preserve"
                elif defect == "missing_total": v["state"].pop("wind_erosion_loss_m3")
                else: v["state"]["wind_erosion_loss_m3"] = -1. if defect == "negative" else float("inf")
                with self.assertRaises(restart.RestartError): restart.validate_envelope(v)

    def test_native_context_mode_is_bound_and_old_missing_field_means_preserve(self):
        restart.check_wind_policy_context(SimpleNamespace(record=lambda: {}), "preserve")
        with self.assertRaises(restart.RestartError): restart.check_wind_policy_context(SimpleNamespace(record=lambda: {}), "remove_net_erosion")
        context = SimpleNamespace(record=lambda: dict(soil_water_policy="remove_net_erosion"))
        restart.check_wind_policy_context(context, "remove_net_erosion")
        with self.assertRaises(restart.RestartError): restart.check_wind_policy_context(context, "preserve")

    def test_record_roundtrip_retains_total_and_refuses_mode_rebinding_or_lost_receipt(self):
        v = envelope(); winds = receipts_for(v, "remove_net_erosion")
        v["state"]["wind_erosion_loss_m3"] = .1 + .2
        receipts = dict(schema=restart.RECEIPTS_SCHEMA, occurrences=[], winds=winds, closures=[], closure_history=[])
        with TemporaryDirectory() as tmp:
            root = Path(tmp); rr = restart.publish_record(root / v["receipts"]["file"], receipts)
            v["receipts"]["sha256"] = rr["sha256"]; ref = restart.publish_record(root / "boundary.json", v)
            restored, loaded, _ = restart.read_restart(ref["path"], ref["sha256"], expected_identity=v["identity"])
            self.assertEqual(restored["state"]["wind_erosion_loss_m3"].hex(), (.1 + .2).hex())
            self.assertEqual(loaded["winds"], winds)
            wrong = {**v["identity"], **policy_fields("preserve")}
            with self.assertRaises(restart.RestartError): restart.read_restart(ref["path"], ref["sha256"], expected_identity=wrong)
            bad = dict(receipts, winds=winds[:1]); br = restart.publish_record(root / "bad.receipts.json", bad)
            v["receipts"] = dict(file="bad.receipts.json", sha256=br["sha256"])
            bad_ref = restart.publish_record(root / "bad.json", v)
            with self.assertRaises(restart.RestartError): restart.read_restart(bad_ref["path"], bad_ref["sha256"])

    def test_checkpoint_api_snapshot_and_restore_match_native_total_without_applying_loss(self):
        import maple_syrup
        value = envelope(); winds = receipts_for(value, "remove_net_erosion")
        total = .1 + .2
        Boundary = type("Boundary", (), {})
        head = Boundary(); head.role = "boundary"; head.t_s = float.fromhex(value["head"]["time_s_hex"])
        head.routing = (SimpleNamespace(topology_sha256=value["head"]["topology_sha256"]),)
        head.ledger = dict(rain_m3=1., drainage_m3=.25, outlet_export_m3=.5, n_occurrences=1, wind_erosion_loss_m3=total)
        context = SimpleNamespace(record=lambda: dict(soil_water_policy="remove_net_erosion"))
        native = ModuleType("maple_syrup.floating_boundary_checkpoint_cuda")
        native.save_accepted_boundary_checkpoint_cuda = Mock(return_value=dict(manifest_sha256="b" * 64))
        loaded = SimpleNamespace(lineage=SimpleNamespace(head=head), head=head, wind_context=context)
        native.load_accepted_boundary_checkpoint_cuda = Mock(return_value=loaded)
        with TemporaryDirectory() as tmp, patch.object(maple_syrup, "floating_boundary_checkpoint_cuda", native, create=True):
            root = Path(tmp)
            run = SimpleNamespace(**{key: copy.deepcopy(value["state"][key]) for key in restart._STATE_KEYS})
            run.counters["movie_frames"] = 0
            run.lineage, run.wind_context, run.winds = SimpleNamespace(head=head), context, winds
            run.occurrences, run.closures, run.closure_history = [], [], []
            run.restart_identity, run.out = value["identity"], root / "output"
            run.checkpoint_factory, run.original_topology, run.terrain_source = object(), object(), object()
            run.quota = lambda: {}
            before = dict(head.ledger)
            ref = restart.save_restart(run, root / "checkpoints", next_event_index=3,
                initial_inventory=[5.], setup=value["setup"])
            saved, receipts, child = restart.read_restart(ref["path"], ref["sha256"], expected_identity=run.restart_identity)
            self.assertEqual(saved["state"]["wind_erosion_loss_m3"].hex(), total.hex())
            def fresh():
                return SimpleNamespace(restart_identity=run.restart_identity, checkpoint_factory=object(),
                    original_topology=run.original_topology, context=object(), terrain_source=run.terrain_source,
                    policy=SimpleNamespace(device_id=0), quota=lambda: {}, check_boundary=Mock(), footprint_of=Mock(return_value=(0, 0)))
            restored = fresh(); restart.restore_restart(restored, saved, receipts, child)
            self.assertEqual(restored.winds, winds)
            self.assertEqual(head.ledger, before, "scalar restore must never apply the physical loss again")
            native.save_accepted_boundary_checkpoint_cuda.assert_called_once()
            native.load_accepted_boundary_checkpoint_cuda.assert_called_once()
            loaded.wind_context = SimpleNamespace(record=lambda: {})
            with self.assertRaises(restart.RestartError): restart.restore_restart(fresh(), saved, receipts, child)
            loaded.wind_context = context; head.ledger["wind_erosion_loss_m3"] = .7
            with self.assertRaises(restart.RestartError): restart.restore_restart(fresh(), saved, receipts, child)


class PublicRuntimeEntryTests(unittest.TestCase):
    def test_new_target_fits_qualified_syntax_and_real_bootstrap_rejects_unlisted_target(self):
        self.assertIsNotNone(lock.ENTRY.fullmatch(ENTRY))
        inspect.signature(runner.main).bind([], runtime=object())
        self.assertIn("src", lock.SCOPES["masy"])
        self.assertIs(terrain_runtime.worker_main.__globals__["tr"], runtime)
        policy = SimpleNamespace(python=sys.executable, caches=(), environment=lambda _: {}, bootstrap="CPU_FIXTURE_ONLY")
        with TemporaryDirectory() as tmp:
            root = Path(tmp); child = root / "listed"; child.mkdir()
            spec = runtime._bootstrap_spec(dict(qualification=dict(entrypoints=[ENTRY])), "/CPU_FIXTURE_LOCK", "a" * 64,
                run_dir=str(child), entrypoint=ENTRY, argv=[], policy=policy)
            self.assertIn(ENTRY, spec["argv"])
            refused = root / "refused"; refused.mkdir()
            with self.assertRaises(lock.TripletLockError):
                runtime._bootstrap_spec(dict(qualification=dict(entrypoints=[])), "/CPU_FIXTURE_LOCK", "a" * 64,
                    run_dir=str(refused), entrypoint=ENTRY, argv=[], policy=policy)
            self.assertFalse((refused / "pycache").exists())

    def test_public_worker_dispatches_selected_real_module_with_runtime_keyword(self):
        marker = SimpleNamespace(recheck=Mock())
        policy = SimpleNamespace(verify=Mock(return_value=dict(qualification=dict(entrypoints=[ENTRY]))),
            context=Mock(return_value=marker), refused_families=(), refused_detail="CPU_FIXTURE_ONLY")
        with TemporaryDirectory() as tmp:
            cache = Path(tmp)
            with patch.object(sys, "pycache_prefix", str(cache)), patch.object(runtime, "install_prefix"), \
                 patch.object(lock, "import_prefix", return_value=[]), patch.object(runtime, "_verify_imports", return_value=(object(), {})), \
                 patch.object(runtime, "_check_import_sources"), patch.object(runner, "main", return_value=0) as call:
                result = runtime._worker_main(["/CPU_FIXTURE_LOCK", "a" * 64, ENTRY, '["--checkpoint-only"]', str(cache)], policy)
            self.assertEqual(result, 0)
            call.assert_called_once_with(["--checkpoint-only"], runtime=marker)
            marker.recheck.assert_called_once()


if __name__ == "__main__":
    unittest.main()
