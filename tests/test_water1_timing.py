"""Synthetic CPU scalar/control tests of the full-depth water-1 timing scope.

Native APIs, the device provider and every physical call are explicit stubs. No
model is executed, and nothing here qualifies a native restart, a migration or a
timing: Root separately owns real CUDA restore/save, the 49-array comparison and
the guarded run.
"""
import argparse
import contextlib
import copy
from fractions import Fraction
import hashlib
import inspect
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from masy import paired_current_runner as current
from masy import paired_full_depth_water1_timing_runner as runner
from masy import paired_full_depth_water1_timing_wind as wind
from masy import paired_restart as r
from masy import paired_source_migration as shared_migration
from masy import paired_terrain_runner as paired
from masy import paired_water1_timing_migration as m
from masy import paired_water1_timing_result as scope
from masy import triplet_current_terrain_runtime as terrain_runtime
from masy import triplet_lock as lock
from masy import triplet_runtime as runtime

GPU1, GPU0 = runner.PHYSICAL_GPU1_UUID, runner.RUNNING_GPU0_UUID
NEW_LOCK = "9" * 64
WIND_END = 7200.0
SEQUENCE = dict(water_duration_s=600.0, water_intensity_mm_h=1080.0, event_chunk_s=10.0, water_movie_interval_s=10.0,
    recession_movie_interval_s=10.0, max_event_calls=1000, max_recession_occurrences=8,
    events=[dict(event_id=a, event_type=b, event_file="wind.yaml" if b == "wind" else "") for a, b in scope.DECLARED_ROWS])
HOOKS = ("prepare_source_migration", "consume_prepared_migration_checkpoint", "admit_restored_restart",
         "finish_selected_boundary")


def old_identity(source_lock="a" * 64):
    return dict(schema="masy.paired_restart_identity.v1", source_lock_sha256=source_lock, device_uuid=GPU1,
        input_manifest_sha256="b" * 64, genesis_manifest_sha256="c" * 64, case_identity_sha256="d" * 64,
        prepared_case_fingerprint="e" * 64, soil_config_sha256="1" * 64, original_topology_sha256="2" * 64,
        original_identity_sha256="3" * 64, sequence_sha256=r.digest(r.canonical(SEQUENCE)),
        hydraulics={"class": "CPU_FIXTURE_ONLY", "theta": 0.9})


def new_identity(purpose="timing", source_lock=NEW_LOCK):
    return {**old_identity(source_lock), "profile": runner.PROFILE, runner.PURPOSE_KEY: purpose}


def expected_scope(purpose="timing"):
    return runner.FullDepthWater1TimingRun.profile_record(SimpleNamespace(execution_purpose=purpose))[scope.SCOPE_KEY]


def chain(identity, purpose="timing"):
    return dict(schema=scope.MIGRATION_SCHEMA, patch_id=scope.MIGRATION_PATCH_ID, purpose=purpose,
        prefix_accounting_complete=True, earlier_events_reexecuted=False, native_events_executed=False,
        new_identity=identity, source_prefix_end_s_hex=WIND_END.hex())


def occurrence(start, rain_end, end, *, kind="storm", cause="declared_storm", rain=3.0, event_id="water_1"):
    return dict(event_id=event_id, kind=kind, cause=cause, clocks=paired._clock(start, end),
        rain_end_s_hex=None if rain_end is None else float(rain_end).hex(), event_calls=2, accepted_steps=40,
        role_after="boundary", water_export_m3=0.0, rain_m3=rain, drainage_m3=0.0, sediment_export_by_class_kg=[0.0],
        native_audit=dict(water=dict(closes=True, inactive_unchanged=True),
                          sediment=dict(closes=True, class_closure_bound_kg=1e-9)))


def wind_receipt():
    return dict(event_id="wind_1", wind_receipt=dict(classes=dict(inventory_bound_kg=1e-9)), handoff_receipt=dict(water={}))


def envelope(identity, cursor=1, *, timing=True, purpose="timing"):
    ends = [0.0, WIND_END, WIND_END + 720.0, WIND_END + 7920.0, WIND_END + 8640.0]
    accepted = [dict(event_id=a, event_type=b, clocks=paired._clock(ends[i], ends[i + 1]))
                for i, (a, b) in enumerate(scope.DECLARED_ROWS[:cursor])]
    water = int(cursor >= 2)
    state = dict(accepted=accepted, rain_m3=3.0 * water, drainage_m3=0.0, export_m3=0.0,
        counters=dict(wind_blocks=3, evolve_calls=2 * water, accepted_water_steps=40 * water, water_occurrences=water,
                      recession_occurrences=0, outlet_closure_calls=0, outlet_closure_changes=0, outlet_faces_closed=0,
                      movie_frames=5),
        water_export_exact=Fraction(0), sediment_export_exact=[Fraction(0)], wind_export_exact=[Fraction(0)],
        wind_input_exact=[Fraction(0)])
    setup = dict(sequence=copy.deepcopy(SEQUENCE), wind_executor_identity_sha256="4" * 64, policy={"CPU_FIXTURE_ONLY": True},
        genesis=dict(directory="/CPU_FIXTURE_ONLY", manifest_sha256="c" * 64, artifacts={}), scenario_kind="wind",
        initial_inventory_hex=[(5.0).hex()], fixed_outlets=dict(rule="CPU_FIXTURE_ONLY"))
    if timing:
        setup.update({scope.SCOPE_KEY: expected_scope(purpose), "source_migration": chain(identity, purpose)})
    label = "initial" if cursor == 0 else scope.DECLARED_EVENTS[cursor - 1]
    return dict(schema=r.SCHEMA, identity=identity,
        native=dict(directory=f"after_{cursor:02d}_{label}.native", manifest_sha256="f" * 64),
        receipts=dict(file=f"after_{cursor:02d}_{label}.receipts.json", sha256="0" * 64), next_event_index=cursor,
        head=dict(role="boundary", time_s_hex=ends[cursor].hex(), topology_sha256="5" * 64), state=state, setup=setup,
        initial_inventory_hex=[(5.0).hex()], epoch=dict(scope.ORIGINAL_EPOCH),
        outputs=dict(current_directory="/CPU_FIXTURE_ONLY", parent=None, movie_frames=5), parent_envelope_sha256=None)


def receipts_for(value):
    cursor = value["next_event_index"]
    rows = [occurrence(WIND_END, WIND_END + 600.0, WIND_END + 720.0)] if cursor >= 2 else []
    return dict(schema=r.RECEIPTS_SCHEMA, winds=[wind_receipt()] if cursor else [], occurrences=rows, closures=[],
                closure_history=[])


def publish(root, value, receipts=None):
    """Sealed synthetic envelope + receipts in ``root``; returns the envelope reference."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    receipts = receipts_for(value) if receipts is None else receipts
    value["receipts"]["sha256"] = r.publish_record(root / value["receipts"]["file"], receipts)["sha256"]
    stem = value["native"]["directory"][:-len(".native")]
    return r.publish_record(root / (stem + ".json"), value), receipts


def fake_head(t, ledger, role="boundary"):
    Boundary = type("Boundary", (), {"eligible_for_interevent": property(lambda self: self.role == "boundary")})
    head = Boundary()
    head.role, head.t_s, head.ledger, head.bed, head.surface_depth_m = role, float(t), dict(ledger), None, None
    head.routing = (SimpleNamespace(topology_sha256="5" * 64, outlets=(1, 2)),)
    return head


def fake_cupy():
    cp = ModuleType("cupy")
    cp.__version__ = "CPU_FIXTURE_ONLY"
    cp.cuda = SimpleNamespace(runtime=SimpleNamespace(runtimeGetVersion=lambda: 0, driverGetVersion=lambda: 0))
    return cp


def run_args(**changes):
    values = dict(migration=None, migration_sha256=None, checkpoint_only=False, restart_from=None, restart_sha256=None,
        hydraulic_limiter=None, replay_reference=None, replay_reference_sha256=None, legacy_wind2_evidence=None,
        no_boundary_diagnostics=True, failure_diagnostics=False, detailed_water_diagnostics=False,
        inputs="/CPU_FIXTURE_ONLY", inputs_sha256="b" * 64)
    values.update(changes)
    return SimpleNamespace(**values)


class Harness:
    """A real timing runner driven through the real coordinator loop with stubbed native calls."""

    def __init__(self, test, *, purpose="timing", end_role="boundary", extra_wind_block=False):
        self.test, self.purpose, self.end_role, self.extra_wind_block = test, purpose, end_role, extra_wind_block
        tmp = tempfile.TemporaryDirectory()
        test.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.identity = new_identity(purpose)
        self.source_ref, _ = publish(self.root / "migrated", envelope(self.identity, 1, purpose=purpose))
        self.storms, self.native_saves, self.count = [], Mock(side_effect=lambda path, *a, **k: dict(path=path, manifest_sha256="f" * 64)), 0
        stack = contextlib.ExitStack()
        test.addCleanup(stack.close)
        import maple_syrup
        normal = ModuleType("maple_syrup.floating_boundary_checkpoint_cuda")
        normal.save_accepted_boundary_checkpoint_cuda = self.native_saves
        harness = self

        def storm(run, event_id):
            harness.storms.append(event_id)
            start = float(run.lineage.head.t_s)
            run.water(event_id, "storm", None, start + run.sequence["water_duration_s"], "declared_storm")

        def water(run, event_id, kind, schedule, rain_end_s, cause):
            start, end = float(run.lineage.head.t_s), rain_end_s + 120.0
            run.counters["evolve_calls"] += 2
            run.counters["accepted_water_steps"] += 40
            if harness.extra_wind_block:
                run.counters["wind_blocks"] += 1
            run.frame(None, None, start + 10.0, "rain", event_id)
            run.progress(native_time_s_hex=end.hex(), event_calls=2, quiet_ready=True, reached_target=False,
                         stop_reason="quiet", raining=False)
            run.rain_m3 += 3.0
            run.counters["water_occurrences"] += 1
            ledger = dict(rain_m3=run.rain_m3, drainage_m3=run.drainage_m3, outlet_export_m3=run.export_m3,
                          n_occurrences=run.counters["water_occurrences"])
            run.lineage.head = fake_head(end, ledger, harness.end_role)
            run.occurrences.append(occurrence(start, rain_end_s, end))
            return run.lineage.head

        def frame(run, bed, depth, time_s, phase, event_id):
            shape = run.mask.shape
            run.movie.append(elevation_m=np.zeros(shape), water_depth_m=np.zeros(shape),
                             metadata=dict(physical_time_s=float(time_s), phase=phase, event_id=event_id))
            run.counters["movie_frames"] += 1

        for name, value in (("storm", storm), ("water", water), ("frame", frame),
                            ("inventory", lambda run, bed: np.array([5.0])), ("recheck_sources", lambda run: None),
                            ("check_boundary", lambda run, head: None), ("footprint_of", lambda run, head: (0, 0)),
                            ("quota", lambda run, device_held=None: {}),
                            ("wind_event", Mock(side_effect=AssertionError("native wind must never be reached")))):
            stack.enter_context(patch.object(paired._Run, name, value))
        stack.enter_context(patch.object(paired, "_prepare", self.prepare))
        stack.enter_context(patch.object(paired, "verify_genesis", lambda genesis: dict(manifest=dict(artifacts={}))))
        stack.enter_context(patch("masy.runtime_binary_inventory.inventory", lambda run_dir: {"CPU_FIXTURE_ONLY": True}))
        stack.enter_context(patch.object(maple_syrup, "floating_boundary_checkpoint_cuda", normal, create=True))
        stack.enter_context(patch.dict(sys.modules, cupy=fake_cupy()))

    def prepare(self, run):
        """The coordinator's restart branch in the same order, with a stubbed native restore."""
        args = run.args
        run.sequence, run.restart_identity = copy.deepcopy(SEQUENCE), self.identity
        run.mask, run.n_classes = np.ones((2, 2), dtype=np.bool_), 1
        run.context = SimpleNamespace(geometry=SimpleNamespace(dx_m=1.0))
        run.policy = SimpleNamespace(device_id=0, physical_uuid=GPU1)
        run.checkpoint_factory = run.original_topology = run.terrain_source = object()
        value, receipts, _child = r.read_restart(args.restart_from, args.restart_sha256, expected_identity=run.restart_identity)
        r.check_schedule(value, run.sequence)
        run.admit_restored_restart(value, receipts)
        state = value["state"]
        head = fake_head(float.fromhex(value["head"]["time_s_hex"]), dict(rain_m3=state["rain_m3"],
            drainage_m3=state["drainage_m3"], outlet_export_m3=state["export_m3"],
            n_occurrences=state["counters"]["water_occurrences"]))
        r._install_loaded_restart(run, value, receipts, SimpleNamespace(lineage=SimpleNamespace(head=head), head=head,
                                                                         wind_context=object()))
        run.next_event_index, run.parent_restart_sha256 = value["next_event_index"], args.restart_sha256
        run.wind = SimpleNamespace(identity=lambda: {"profile": "CPU_FIXTURE_ONLY"}, identity_sha256="4" * 64)
        return {**value["setup"], "restart_epoch": run.restart_epoch}, np.array([5.0])

    def make(self, ref=None, *, run_type=None, **arg_changes):
        ref = self.source_ref if ref is None else ref
        self.count += 1
        out = self.root / f"out_{self.count}"
        (out / "inputs").mkdir(parents=True)
        (out / "inputs/input_manifest.json").write_text(json.dumps({"genesis": {}}))
        facts = dict(lock_sha256=NEW_LOCK, device=dict(physical_uuid=GPU1))
        rt = SimpleNamespace(recheck=lambda: {}, lock_path="/CPU_FIXTURE_ONLY", lock_sha256=NEW_LOCK)
        cls = run_type or (runner.FullDepthWater1TimingRun if self.purpose == "timing"
                           else runner.QualificationFullDepthWater1TimingRun)
        run = cls(out, run_args(restart_from=ref["path"], restart_sha256=ref["sha256"], **arg_changes), facts, rt)
        run.checkpoint_dir = out / "restart"
        return run


class SelectedStopLifecycleTests(unittest.TestCase):
    def test_stops_after_accepted_water_1_and_never_dispatches_wind_2_or_water_2(self):
        h = Harness(self)
        run = h.make()
        self.assertEqual(paired._execute(run, h.root), 0)
        self.assertEqual(h.storms, ["water_1"])
        self.assertEqual(run.executed_events, ["water_1"])
        paired._Run.wind_event.assert_not_called()
        self.assertEqual([row["event_id"] for row in run.accepted], ["wind_1", "water_1"])
        self.assertEqual(run.counters["wind_blocks"], 3)                       # only the carried prefix count
        self.assertEqual(sorted(p.name for p in run.checkpoint_dir.glob("after_*.json") if "receipts" not in p.name),
                         ["after_01_wind_1.json", "after_02_water_1.json"])
        self.assertEqual(h.native_saves.call_count, 2)                         # restored boundary, accepted water_1
        result = json.loads((run.out / scope.RESULT_NAME).read_text())
        for flag in ("complete", "physical_complete", "full_scenario_complete"):
            self.assertIs(result[flag], False)
        self.assertIs(result["water1_scope_complete"], True)
        es = result["execution_scope"]
        self.assertEqual((es["accepted_prefix"], es["executed_events"], es["unexecuted_declared_events"]),
                         (["wind_1", "water_1"], ["water_1"], ["wind_2", "water_2"]))
        self.assertEqual((es["declared_schedule"], es["wind_blocks_executed"], es["schedule_truncated"],
                          es["forcing_rescheduled"], es["full_scenario_complete"]),
                         (list(scope.DECLARED_EVENTS), 0, False, False, False))
        native = result["native_completion"]
        self.assertTrue(native["native_boundary"] and native["rain_off_reached"] and native["native_recession_complete"])
        self.assertIs(native["completion_by_cap_or_time_limit"], False)
        self.assertEqual(native["last_native_guard"]["quiet_ready"], True)
        self.assertEqual(native["rain_end_s_hex"], (WIND_END + 600.0).hex())
        self.assertEqual(Path(result["checkpoints"]["accepted_water_1"]["path"]).name, "after_02_water_1.json")
        self.assertIs(result["sediment_budget"]["closes_within_native_bounds"], True)
        self.assertIs(result["sediment_budget"]["covers_full_scenario"], False)
        self.assertEqual(result["input_manifest_sha256"], "b" * 64)
        self.assertEqual(result["source_lock"]["lock_sha256"], NEW_LOCK)
        # No four-event scenario record of any name is produced, and the schedule is not "fully accepted".
        self.assertFalse((run.out / "result.json").exists() or (run.out / "physical_result.json").exists())
        self.assertFalse(paired.schedule_fully_accepted(run.sequence, run.accepted))
        progress = json.loads((run.out / "progress.json").read_text())
        self.assertEqual((progress["stage"], progress["complete"], progress["full_scenario_complete"],
                          progress["water1_scope_complete"]), ("water1_scope_complete", False, False, True))
        # The original four-event schedule and scope are still sealed in the accepted checkpoint.
        ref = json.loads((run.out / "last_checkpoint.json").read_text())
        saved, _receipts, _ = r.read_restart(ref["path"], ref["sha256"], expected_identity=h.identity)
        self.assertEqual(r.schedule_events(saved), scope.DECLARED_EVENTS)
        self.assertEqual(saved["setup"]["sequence"], SEQUENCE)
        self.assertEqual(saved["setup"][scope.SCOPE_KEY], expected_scope())
        self.assertEqual(saved["identity"]["sequence_sha256"], old_identity()["sequence_sha256"])

    def test_timings_are_host_scalars_separating_cold_bootstrap_from_the_event(self):
        h = Harness(self)
        run = h.make()
        paired._execute(run, h.root)
        timing = json.loads((run.out / scope.RESULT_NAME).read_text())["timing"]
        names = [row["name"] for row in timing["marks"]]
        for a, b in zip(("run_constructed", "restart_admitted", "water_1_dispatch", "water_1_native_complete",
                         "accepted_checkpoint_published"), names):
            self.assertEqual(a, b)
        self.assertEqual((timing["device_transfers_added"], timing["device_synchronisations_added"],
                          timing["replayed_physical_calls"]), (0, 0, 0))
        for key in ("cold_bootstrap_restore_wall_ns", "water_1_storm_and_recession_wall_ns"):
            self.assertIs(type(timing[key]), int)
            self.assertGreaterEqual(timing[key], 0)
        (occ,) = timing["occurrences"]
        self.assertEqual((occ["kind"], occ["accepted_steps"], occ["event_calls"]), ("storm", 40, 2))
        self.assertRegex(occ["start"]["utc"], r"\A\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{9}Z\Z")
        phases = [row["phase"] for row in timing["frames"]]
        self.assertEqual(phases, ["initial", "rain", "boundary"])              # the unchanged movie cadence, no extra frame
        self.assertEqual(timing["frames"][1]["native_time_s"], WIND_END + 10.0)
        lines = (run.out / scope.CALL_SAMPLES_NAME).read_text().splitlines()
        self.assertEqual((len(lines), timing["evolve_calls_sampled"], timing["evolve_call_samples_dropped"]), (1, 1, 0))

        def scalar(value):
            if type(value) is dict:
                return all(scalar(v) for v in value.values())
            if type(value) is list:
                return all(scalar(v) for v in value)
            return value is None or type(value) in (str, int, bool, float)
        self.assertTrue(scalar(timing) and scalar(json.loads(lines[0])))

    def test_ordinary_restart_persists_scope_cursor_2_reloads_only_and_nothing_reexecutes(self):
        h = Harness(self)
        first = h.make()
        paired._execute(first, h.root)
        accepted = json.loads((first.out / "last_checkpoint.json").read_text())
        again = h.make(accepted)                                               # ordinary restart at the water_1 boundary
        with self.assertRaises(paired.PairedRunError) as caught:
            paired._execute(again, h.root)
        self.assertEqual(caught.exception.code, "scope")
        self.assertEqual((h.storms, again.executed_events), (["water_1"], []))
        self.assertFalse((again.out / scope.RESULT_NAME).exists())
        reload = h.make(accepted, checkpoint_only=True)                        # checkpoint-only reload is the one use
        self.assertEqual(paired._execute(reload, h.root), 0)
        self.assertEqual(h.storms, ["water_1"])
        proof = json.loads((reload.out / "checkpoint_only.json").read_text())
        self.assertIs(proof["physical_event_executed"], False)
        self.assertFalse((reload.out / scope.RESULT_NAME).exists())
        paired._Run.wind_event.assert_not_called()

    def test_checkpoint_only_reload_at_cursor_1_executes_nothing(self):
        h = Harness(self)
        run = h.make(checkpoint_only=True)
        self.assertEqual(paired._execute(run, h.root), 0)
        self.assertEqual((h.storms, run.executed_events), ([], []))
        self.assertEqual(json.loads((run.out / "checkpoint_only.json").read_text())["next_event_index"], 1)

    def test_uncompleted_boundary_or_wind_work_never_becomes_a_scope_completion(self):
        for kwargs, code in ((dict(end_role="pending_recession"), "incomplete"), (dict(extra_wind_block=True), "scope")):
            with self.subTest(**kwargs):
                h = Harness(self, **kwargs)
                run = h.make()
                with self.assertRaises(paired.PairedRunError) as caught:
                    paired._execute(run, h.root)
                self.assertEqual(caught.exception.code, code)
                self.assertFalse((run.out / scope.RESULT_NAME).exists())
                self.assertFalse(json.loads((run.out / "progress.json").read_text())["complete"])

    def test_wrong_purpose_source_lock_or_changed_inputs_refuse_before_any_event(self):
        h = Harness(self)
        cases = dict(purpose=dict(run_type=runner.QualificationFullDepthWater1TimingRun),
                     source=dict(identity=new_identity(source_lock="8" * 64)),
                     inputs=dict(identity={**new_identity(), "input_manifest_sha256": "7" * 64}),
                     forcing=dict(identity={**new_identity(), "sequence_sha256": "7" * 64}),
                     device=dict(identity={**new_identity(), "device_uuid": GPU0}))
        for name, case in cases.items():
            with self.subTest(case=name):
                run = h.make(run_type=case.get("run_type"))
                h.identity = case.get("identity", new_identity())
                if name == "purpose":
                    h.identity = new_identity("qualification")
                try:
                    with self.assertRaises((r.RestartError, paired.PairedRunError)):
                        paired._execute(run, h.root)
                finally:
                    h.identity = new_identity()
                self.assertEqual(h.storms, [])

    def test_dispatch_and_finish_guards_reject_stale_or_foreign_state(self):
        h = Harness(self)
        run = h.make()
        with self.assertRaises(paired.PairedRunError):                         # cold: no admitted restart
            run.storm("water_1")
        with self.assertRaises(paired.PairedRunError):
            run.wind_event("wind_2", object())
        with self.assertRaises(paired.PairedRunError):
            run.observe_block(object(), 0)
        with self.assertRaises(paired.PairedRunError):
            run.water("water_1", "storm", None, 1.0, "declared_storm")
        with self.assertRaises(paired.PairedRunError):
            run.finish_selected_boundary("water_1", {}, {}, [5.0], h.root)
        h.prepare(run)
        for event_id in ("water_2", "wind_2", "wind_1"):
            with self.assertRaises(paired.PairedRunError):
                run.storm(event_id)
        run.next_event_index = 2                                               # stale cursor
        with self.assertRaises(paired.PairedRunError):
            run.storm("water_1")
        run.next_event_index = 1
        run.lineage.head.role = "pending_recession"
        with self.assertRaises(paired.PairedRunError):
            run.storm("water_1")
        self.assertEqual((h.storms, run.executed_events), ([], []))
        with self.assertRaises(paired.PairedRunError):                         # admission is single-use
            run.admit_restored_restart(envelope(h.identity), receipts_for(envelope(h.identity)))
        done = h.make()
        paired._execute(done, h.root)
        with self.assertRaises(paired.PairedRunError):                         # never a second event or a second finish
            done.storm("water_1")
        with self.assertRaises(paired.PairedRunError):
            done.finish_selected_boundary("water_1", {}, {}, [5.0], h.root)
        self.assertEqual(h.storms, ["water_1"])


class ScopeHelperTests(unittest.TestCase):
    def admit(self, value, receipts=None, **changes):
        kwargs = dict(sequence=SEQUENCE, identity=value["identity"], purpose="timing", expected_scope=expected_scope(),
                      checkpoint_only=False)
        kwargs.update(changes)
        return scope.require_restart_envelope(value, receipts_for(value) if receipts is None else receipts, **kwargs)

    def test_restart_cursor_1_runs_and_cursor_2_is_checkpoint_only(self):
        self.assertEqual(self.admit(envelope(new_identity(), 1)), 1)
        self.assertEqual(self.admit(envelope(new_identity(), 2), checkpoint_only=True), 2)
        with self.assertRaises(paired.PairedRunError):
            self.admit(envelope(new_identity(), 2))
        for cursor in (0, 3, 4):
            for only in (False, True):
                with self.subTest(cursor=cursor, checkpoint_only=only), self.assertRaises(paired.PairedRunError):
                    self.admit(envelope(new_identity(), cursor), checkpoint_only=only)

    def test_restart_requires_the_persisted_scope_chain_identity_and_forcing(self):
        def no_scope(v): del v["setup"][scope.SCOPE_KEY]
        def other_scope(v): v["setup"][scope.SCOPE_KEY] = expected_scope("qualification")
        def edited_scope(v): v["setup"][scope.SCOPE_KEY]["execution_scope"]["never_executed_events"] = []
        def no_chain(v): del v["setup"]["source_migration"]
        def shared_chain(v): v["setup"]["source_migration"]["schema"] = shared_migration.SCHEMA
        def reexecuted(v): v["setup"]["source_migration"]["earlier_events_reexecuted"] = True
        def chain_identity(v): v["setup"]["source_migration"]["new_identity"] = new_identity(source_lock="8" * 64)
        def prefix_clock(v): v["setup"]["source_migration"]["source_prefix_end_s_hex"] = (7199.0).hex()
        def forcing(v): v["setup"]["sequence"]["water_intensity_mm_h"] = 360.0
        def duration(v): v["setup"]["sequence"]["water_duration_s"] = 300.0
        def epoch(v): v["epoch"] = dict(kind="recovered", prefix_accounting_complete=False)
        def shallow(v): v["setup"]["soil_policy"] = dict(paired.SHALLOW_SOIL_CONTROLS)
        def wind_policy(v): v["setup"]["wind_soil_water_policy"] = "remove_net_erosion"
        for defect in (no_scope, other_scope, edited_scope, no_chain, shared_chain, reexecuted, chain_identity,
                       prefix_clock, forcing, duration, epoch, shallow, wind_policy):
            with self.subTest(defect=defect.__name__):
                value = envelope(new_identity(), 1)
                defect(value)
                with self.assertRaises((paired.PairedRunError, r.RestartError)):
                    self.admit(value)
        value = envelope(new_identity(), 1)
        for name, kwargs in (("purpose", dict(purpose="qualification")), ("unknown_purpose", dict(purpose="production")),
                             ("identity", dict(identity=new_identity(source_lock="8" * 64))),
                             ("legacy_identity", dict(identity=old_identity())),
                             ("truncated", dict(sequence={**SEQUENCE, "events": SEQUENCE["events"][:2]})),
                             ("forcing", dict(sequence={**SEQUENCE, "water_intensity_mm_h": 360.0}))):
            with self.subTest(defect=name), self.assertRaises((paired.PairedRunError, r.RestartError)):
                self.admit(value, **kwargs)
        loss = receipts_for(value)
        loss["winds"][0]["handoff_receipt"]["water"] = dict(soil_water_policy="remove_net_erosion",
                                                             wind_erosion_loss=dict(loss_m3=0.0))
        foreign = receipts_for(value)
        foreign["occurrences"] = [occurrence(WIND_END, WIND_END + 600.0, WIND_END + 720.0)]
        for name, receipts in (("wind_loss", loss), ("unaccepted_water", foreign)):
            with self.subTest(receipts=name), self.assertRaises(paired.PairedRunError):
                self.admit(value, receipts)

    def selected(self, **changes):
        value = envelope(new_identity(), 2)
        end = float.fromhex(value["head"]["time_s_hex"])
        kwargs = dict(sequence=SEQUENCE, accepted=value["state"]["accepted"], next_event_index=2,
            epoch=dict(scope.ORIGINAL_EPOCH), executed_events=["water_1"], head_kind="Boundary", head_role="boundary",
            head_eligible=True, head_time_hex=end.hex(), prefix_end_hex=WIND_END.hex(),
            occurrences=[occurrence(WIND_END, WIND_END + 600.0, end)], first_new_occurrence=0, winds=[wind_receipt()],
            wind_blocks_before=3, wind_blocks_after=3)
        kwargs.update(changes)
        return scope.require_selected_boundary(**kwargs)

    def test_selected_stop_accepts_only_the_real_complete_water_1_boundary(self):
        facts = self.selected()
        self.assertEqual((facts["water_1_occurrences"], facts["water_1_accepted_steps"], facts["boundary_s_hex"]),
                         (1, 40, (WIND_END + 720.0).hex()))
        end = WIND_END + 720.0
        storm = occurrence(WIND_END, WIND_END + 600.0, WIND_END + 650.0)
        tail = occurrence(WIND_END + 650.0, None, end, kind="recession", cause="post_storm_surface_return", rain=0.0)
        self.assertEqual(self.selected(occurrences=[storm, tail])["water_1_recession_occurrences"], 1)
        four = envelope(new_identity(), 4)["state"]["accepted"]
        open_audit = occurrence(WIND_END, WIND_END + 600.0, end)
        open_audit["native_audit"]["water"]["closes"] = False
        pending = occurrence(WIND_END, WIND_END + 600.0, end)
        pending["role_after"] = "pending_recession"
        defects = dict(
            occurrence_head=dict(head_kind="Occurrence"), pending_recession=dict(head_role="pending_recession"),
            ineligible=dict(head_eligible=False), eligible_not_bool=dict(head_eligible=1),
            stale_cursor=dict(next_event_index=1), later_cursor=dict(next_event_index=3),
            prefix_only=dict(accepted=four[:1]), three_events=dict(accepted=four[:3]), all_events=dict(accepted=four),
            nothing_executed=dict(executed_events=[]), wind_2_executed=dict(executed_events=["water_1", "wind_2"]),
            water_2_executed=dict(executed_events=["water_2"]), recovered_epoch=dict(epoch=dict(kind="recovered")),
            head_clock=dict(head_time_hex=(end + 1.0).hex()), prefix_clock=dict(prefix_end_hex=(7199.0).hex()),
            wind_block=dict(wind_blocks_after=4), wind_receipt=dict(winds=[wind_receipt(), {**wind_receipt(), "event_id": "wind_2"}]),
            no_occurrence=dict(occurrences=[], first_new_occurrence=0), no_new_occurrence=dict(first_new_occurrence=1),
            recession_only=dict(occurrences=[occurrence(WIND_END, None, end, kind="recession", cause="x", rain=0.0)]),
            two_storms=dict(occurrences=[storm, occurrence(WIND_END + 650.0, WIND_END + 1250.0, end)]),
            rain_cut_short=dict(occurrences=[occurrence(WIND_END, WIND_END + 300.0, end)]),
            closed_before_rain_off=dict(occurrences=[occurrence(WIND_END, WIND_END + 600.0, WIND_END + 500.0)],
                                        head_time_hex=(WIND_END + 500.0).hex()),
            no_rain=dict(occurrences=[occurrence(WIND_END, WIND_END + 600.0, end, rain=0.0)]),
            rain_in_recession=dict(occurrences=[storm, {**tail, "rain_m3": 1.0}]),
            gap=dict(occurrences=[storm, {**tail, "clocks": paired._clock(WIND_END + 660.0, end)}]),
            audit_open=dict(occurrences=[open_audit]), last_not_boundary=dict(occurrences=[pending]),
            foreign_event=dict(occurrences=[occurrence(WIND_END, WIND_END + 600.0, end, event_id="water_2")]),
            truncated_schedule=dict(sequence={**SEQUENCE, "events": SEQUENCE["events"][:2]}),
            changed_duration=dict(sequence={**SEQUENCE, "water_duration_s": 300.0}))
        for name, changes in defects.items():
            with self.subTest(defect=name), self.assertRaises(paired.PairedRunError):
                self.selected(**changes)

    def test_scope_record_and_identity_never_claim_the_full_scenario(self):
        record = scope.scope_record()
        self.assertEqual((record["target_event"], record["events_executed_by_scope"], record["never_executed_events"]),
                         ("water_1", ["water_1"], ["wind_2", "water_2"]))
        self.assertIs(record["full_scenario_complete"], False)
        self.assertEqual(record["declared_schedule"], list(r._EVENTS))
        self.assertNotIn(scope.RESULT_NAME, ("result.json", "physical_result.json"))
        scope.require_identity(new_identity(), "timing")
        for identity, purpose in ((old_identity(), "timing"), (new_identity(), "qualification"),
                                  ({**new_identity(), "soil_policy": {}}, "timing"),
                                  ({**new_identity(), "wind_soil_water_policy": "preserve"}, "timing"),
                                  ({**new_identity(), "profile": current.PROFILE}, "timing")):
            with self.assertRaises(paired.PairedRunError):
                scope.require_identity(identity, purpose)

    def test_prefix_budget_and_ledger_audits_fail_closed(self):
        occ = [occurrence(WIND_END, WIND_END + 600.0, WIND_END + 720.0)]
        zero = [Fraction(0)]
        budget = scope.sediment_budget([5.0], [5.0], [wind_receipt()], occ, zero, zero, zero)
        self.assertEqual((budget["covers"], budget["covers_full_scenario"]), (["wind_1", "water_1"], False))
        with self.assertRaises(paired.PairedRunError):
            scope.sediment_budget([5.0], [4.0], [wind_receipt()], occ, zero, zero, zero)
        with self.assertRaises(paired.PairedRunError):
            scope.sediment_budget([5.0], [float("nan")], [wind_receipt()], occ, zero, zero, zero)
        ledger = dict(rain_m3=3.0, drainage_m3=0.0, outlet_export_m3=0.0, n_occurrences=1)
        scope.require_ledger(ledger, rain_m3=3.0, drainage_m3=0.0, export_m3=0.0, water_occurrences=1)
        for bad in ({**ledger, "rain_m3": 3.5}, {**ledger, "n_occurrences": 2}, {**ledger, "wind_erosion_loss_m3": 0.0}):
            with self.assertRaises(paired.PairedRunError):
                scope.require_ledger(bad, rain_m3=3.0, drainage_m3=0.0, export_m3=0.0, water_occurrences=1)

    def test_timing_recorder_uses_only_injected_host_clocks(self):
        ticks = iter(range(1_000, 100_000, 1_000))
        rec = scope.TimingRecorder(wall_ns=lambda: 1_700_000_000_123_456_789, monotonic_ns=lambda: next(ticks))
        rec.mark("run_constructed")
        rec.mark("water_1_dispatch")
        started = rec.stamp()
        rec.call(event_calls=1, quiet_ready=False)                             # no journal is open: retained, not written
        rec.occurrence(started, kind="storm")
        rec.frame(rec.stamp(), phase="rain")
        rec.mark("water_1_native_complete")
        out = rec.record()
        self.assertEqual(out["marks"][0]["utc"], "2023-11-14T22:13:20.123456789Z")
        self.assertEqual(out["cold_bootstrap_restore_wall_ns"], 1_000)
        self.assertEqual(out["water_1_storm_and_recession_wall_ns"], 6_000)
        self.assertEqual((out["occurrences"][0]["wall_elapsed_ns"], out["frames"][0]["frame_io_ns"]), (2_000, 1_000))
        self.assertEqual((out["evolve_calls_sampled"], out["evolve_call_samples_dropped"]), (1, 1))
        self.assertEqual(out["last_native_guard"]["quiet_ready"], False)
        self.assertIsNone(out["accepted_boundary_publication_wall_ns"])
        json.dumps(out, allow_nan=False)


class EntryAndPinTests(unittest.TestCase):
    def test_fresh_bed_replay_and_mixed_modes_are_refused_at_the_cli(self):
        parser = argparse.ArgumentParser()
        runner.FullDepthWater1TimingRun.configure_parser(parser)
        parsed = parser.parse_args(["--migration", "/CPU_FIXTURE", "--migration-sha256", "a" * 64])
        validate = runner.FullDepthWater1TimingRun.validate_arguments
        validate(run_args(migration=parsed.migration, migration_sha256=parsed.migration_sha256, checkpoint_only=True))
        validate(run_args(restart_from="/CPU_FIXTURE", restart_sha256="a" * 64))
        validate(run_args(restart_from="/CPU_FIXTURE", restart_sha256="a" * 64, checkpoint_only=True))
        for bad in (run_args(), run_args(checkpoint_only=True),
                    run_args(migration="/CPU_FIXTURE", migration_sha256="a" * 64),
                    run_args(migration="/CPU_FIXTURE", checkpoint_only=True),
                    run_args(migration="/CPU_FIXTURE", migration_sha256="a" * 64, checkpoint_only=True, restart_from="/X"),
                    run_args(restart_from="/CPU_FIXTURE", replay_reference="/X"),
                    run_args(restart_from="/CPU_FIXTURE", legacy_wind2_evidence="/X")):
            with self.assertRaises(ValueError):
                validate(bad)

    def test_device_and_exact_release_pin(self):
        self.assertEqual(wind.SYRUP_PACKAGE_SHA256, "69f184c5c6a3dd3f0f2edc4d5fdeb688ab36bcf60221f71446153674b4ee91bf")
        self.assertEqual(wind.require_release_pin(), wind.SYRUP_PACKAGE_SHA256)
        self.assertEqual(wind.OLD_FULL_DEPTH_SYRUP_PACKAGE_SHA256, m.OLD_SYRUP_PACKAGE_SHA256)
        live = runner.FullDepthWater1TimingRun.validate_live
        live({"device": {"physical_uuid": GPU1}}, None)
        runner.QualificationFullDepthWater1TimingRun.validate_live({"device": {"physical_uuid": GPU1}}, None)
        for facts in ({"device": {"physical_uuid": GPU0}}, {"device": {}}, {}):
            with self.assertRaises(ValueError):
                live(facts, None)
        for pin in ("0" * 64, wind.OLD_FULL_DEPTH_SYRUP_PACKAGE_SHA256, wind.ACCEPTED_SOLVER_SYRUP_PACKAGE_SHA256,
                    "A" * 64, "a" * 63, None):
            with self.subTest(pin=pin), patch.object(wind, "SYRUP_PACKAGE_SHA256", pin), self.assertRaises(RuntimeError):
                live({"device": {"physical_uuid": GPU1}}, None)
        with patch.object(runner.FullDepthWater1TimingRun, "physical_uuid", GPU0), self.assertRaises(ValueError):
            live({"device": {"physical_uuid": GPU0}}, None)                    # never the running device, even if re-pinned

    def test_wind_adapter_authenticates_only_and_never_executes(self):
        executor = wind.FullDepthWater1TimingWindExecutor
        self.assertNotEqual(executor.profile, wind.current.PROFILE)
        for method in (executor.execute, executor.execute_finalized):
            with self.assertRaises(wind.dw.DailyWindError):
                method(None, object(), object(), 0.0)
        self.assertIn(Path(wind.__file__).name, wind._sources())

    def test_actual_worker_dispatches_both_externally_qualified_entries(self):
        for name in ("main", "qualification_main"):
            entry = "masy.paired_full_depth_water1_timing_runner:" + name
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
        with patch.object(paired, "_main", return_value=0) as shared:
            runner.main(["--x"], runtime="CPU_FIXTURE_ONLY")
            runner.qualification_main(["--x"], runtime="CPU_FIXTURE_ONLY")
        kinds = [call.kwargs["run_type"] for call in shared.call_args_list]
        self.assertEqual(kinds, [runner.FullDepthWater1TimingRun, runner.QualificationFullDepthWater1TimingRun])
        self.assertTrue(all(call.kwargs["runtime_type"] is terrain_runtime.CurrentTerrainCudaRuntimeContext
                            and call.kwargs["hydraulic_limiter_default"] is None for call in shared.call_args_list))

    def test_profile_keeps_the_current_full_soil_meanings_and_native_water_path(self):
        cls, base = runner.FullDepthWater1TimingRun, current.CurrentRun
        for name in ("soil_configuration", "validate_initial_soil_depth", "validate_water_soil_depth", "hydraulic_control",
                     "wind_boundary_kwargs", "wind_handoff_kwargs", "water_cumulative", "_accept_water", "recession",
                     "close_outlets", "check_boundary", "inventory", "validate_inputs"):
            self.assertIs(inspect.getattr_static(cls, name), inspect.getattr_static(base, name), name)
        self.assertEqual(runner.INPUT_SCHEMA, paired.CURRENT_INPUT_SCHEMA)
        self.assertEqual(cls(Path("."), run_args(), {}, None).restart_identity_fields(),
                         {"profile": runner.PROFILE, runner.PURPOSE_KEY: "timing"})
        self.assertEqual((runner.QualificationFullDepthWater1TimingRun.execution_purpose,
                          runner.QualificationFullDepthWater1TimingRun.physical_uuid), ("qualification", GPU1))
        source = inspect.getsource(runner)
        for forbidden in ("max_event_calls", "open_through_base", "remove_net_erosion", "initialize_native_floating_soil",
                          "start_wind_boundary", "os.kill"):
            self.assertNotIn(forbidden, source)
        self.assertEqual(inspect.getsource(cls.storm).count("super().storm(event_id)"), 1)
        self.assertEqual(inspect.getsource(cls.water).count("super().water("), 1)


class LegacyDefaultTests(unittest.TestCase):
    def test_existing_profiles_have_no_opt_in_hook_and_shared_migrator_refuses_timing(self):
        from masy import paired_transport_balance_wtw_runner as transport
        for cls in (paired._Run, current.CurrentRun, transport.TransportBalanceWtwRun):
            for hook in HOOKS:
                self.assertFalse(hasattr(cls, hook), (cls.__name__, hook))
        for hook in HOOKS:
            self.assertTrue(callable(getattr(runner.FullDepthWater1TimingRun, hook)))
        with self.assertRaises(r.RestartError):
            shared_migration._patch_id_for_profile(runner.PROFILE)
        self.assertFalse(r.wind_loss_profile(runner.PROFILE) or r.numerical_wind_loss_profile(runner.PROFILE))
        self.assertNotIn(runner.PROFILE, (paired.PROFILE, current.PROFILE, r.WTW_PROFILE, r.TRANSPORT_BALANCE_WTW_PROFILE))

    def test_old_envelope_serialization_and_four_event_family_are_unchanged(self):
        value = envelope(old_identity(), 1, timing=False)
        before = r.canonical(value)
        r.validate_envelope(value)
        self.assertEqual(r.canonical(value), before)
        self.assertEqual(r.schedule_events(value), ("wind_1", "water_1", "wind_2", "water_2"))
        self.assertEqual(r.schedule_events(envelope(new_identity(), 1)), r.schedule_events(value))
        self.assertEqual(r.canonical({"x": -0., "f": Fraction(1, 7)}),
                         b'{"f":{"fraction":"1/7"},"x":{"float_hex":"-0x0.0p+0"}}\n')
        with self.assertRaises(r.RestartError):                                # the timing profile opens no policy field
            r.validate_envelope(envelope({**new_identity(), "wind_soil_water_policy": "preserve"}, 1))

    def test_default_coordinator_still_continues_to_wind_2_after_water_1(self):
        class Reached(Exception):
            pass
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            value = envelope(old_identity(), 1, timing=False)
            head = fake_head(WIND_END, {})
            run = SimpleNamespace(args=run_args(), out=root, facts=dict(lock_sha256="a" * 64, device=dict(physical_uuid=GPU1)),
                profile=current.PROFILE, stage="setup", active_event=None, wind_api=Mock(), progress=Mock(),
                recheck_sources=Mock(), checkpoint_dir=root / "restart", next_event_index=1,
                lineage=SimpleNamespace(head=head), frame=Mock(), boundary_diagnostic=Mock(), check_replay_boundary=Mock(),
                storm=Mock(), wind_event=Mock(side_effect=Reached), sequence=SEQUENCE, mask=None,
                context=SimpleNamespace(geometry=SimpleNamespace(dx_m=1.0)), profile_record=lambda: {},
                accepted=list(value["state"]["accepted"]), wind_occurrences={"wind_2": "CPU_FIXTURE_ONLY"})
            with patch.dict(sys.modules, cupy=fake_cupy()), patch.object(paired, "_prepare", return_value=(value["setup"], [5.])), \
                 patch.object(r, "save_restart", return_value={"path": "CPU_FIXTURE_ONLY", "sha256": "b" * 64}), \
                 patch("masy.sequential_movies.SurfaceHistory", Mock()):
                with self.assertRaises(Reached):
                    paired._execute(run, root)
            run.storm.assert_called_once_with("water_1")
            run.wind_event.assert_called_once_with("wind_2", "CPU_FIXTURE_ONLY")

    def test_hooks_sit_where_the_contract_says(self):
        prepare, execute, save = (inspect.getsource(f) for f in (paired._prepare, paired._execute, r.save_restart))
        self.assertLess(prepare.index("check_schedule(envelope, run.sequence)"), prepare.index("admit_restart(envelope, receipts)"))
        self.assertLess(prepare.index("admit_restart(envelope, receipts)"),
                        prepare.index("boundary = restore_restart(run, envelope, receipts, child)"))
        self.assertIn('getattr(run, "prepare_source_migration", None)', prepare)
        self.assertIn("from masy.paired_source_migration import prepare_migration", prepare)
        loop = execute[execute.index("for row in remaining_events"):execute.index('run.stage = "final_accounting"')]
        self.assertLess(loop.index("ref = save_restart("), loop.index("run.progress()"))
        self.assertLess(loop.index("run.progress()"), loop.index('getattr(run, "finish_selected_boundary", None)'))
        self.assertIn("is True:\n            return 0", loop)
        self.assertIn('getattr(run, "consume_prepared_migration_checkpoint", None)', save)
        self.assertIn("from masy.paired_source_migration import consume_prepared_checkpoint", save)


def migration_fixture(root, purpose="timing"):
    root = Path(root).resolve()
    refs = {}
    for key in ("old_source_lock", "new_source_lock", "native_contract"):
        path = root / (key + ".json")
        path.write_text(json.dumps({"CPU_FIXTURE_ONLY": key}))
        refs[key] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    old = envelope(old_identity(refs["old_source_lock"]["sha256"]), 1, timing=False)
    (root / "old").mkdir()
    (root / "old" / old["native"]["directory"]).mkdir()
    ref, receipts = publish(root / "old", old)
    identity = new_identity(purpose, refs["new_source_lock"]["sha256"])
    contract = dict(purpose=purpose, old_identity=old["identity"], new_identity=identity,
        old_directory=str(root / "old" / old["native"]["directory"]), old_manifest_sha256=old["native"]["manifest_sha256"],
        old_source_root="/CPU_FIXTURE_SOURCE_ONLY/old", new_source_root="/CPU_FIXTURE_SOURCE_ONLY/new",
        old_source_pair=dict(maple_syrup_tree_sha256=m.OLD_SYRUP_PACKAGE_SHA256),
        new_source_pair=dict(maple_syrup_tree_sha256=wind.SYRUP_PACKAGE_SHA256),
        device_mapping=dict(source_physical_uuid=GPU1, destination_physical_uuid=GPU1))
    destination = root / "new_checkpoints"
    spec = dict(schema=m.SCHEMA, patch_id=m.PATCH_ID, purpose=purpose, old_envelope=ref,
                destination_checkpoint_dir=str(destination), **refs)
    path = root / "migration.json"
    path.write_text(json.dumps(spec, indent=2))
    head = fake_head(WIND_END, dict(rain_m3=0.0, drainage_m3=0.0, outlet_export_m3=0.0, n_occurrences=0))
    loaded = SimpleNamespace(lineage=SimpleNamespace(head=head), head=head, wind_context=object())
    run = SimpleNamespace(profile=runner.PROFILE, restart_identity=identity, execution_purpose=purpose, physical_uuid=GPU1,
        args=SimpleNamespace(migration=str(path), migration_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             checkpoint_only=True, restart_from=None),
        policy=SimpleNamespace(physical_uuid=GPU1, device_id=0), checkpoint_dir=destination, sequence=copy.deepcopy(SEQUENCE),
        checkpoint_factory=object(), original_topology=object(), context=object(), terrain_source=object(),
        quota=lambda: {}, check_boundary=Mock(), footprint_of=Mock(return_value=(0, 0)),
        profile_record=lambda: {scope.SCOPE_KEY: expected_scope(purpose)}, out=root / "new_output",
        runtime=SimpleNamespace(lock_path=refs["new_source_lock"]["path"], lock_sha256=refs["new_source_lock"]["sha256"]))
    run.consume_prepared_migration_checkpoint = lambda destination, index: m.consume_prepared_checkpoint(run, destination, index)
    native = ModuleType("maple_syrup.accepted_boundary_source_migration_cuda")
    native.read_full_depth_timing_migration_contract = Mock(return_value=contract)
    native.read_source_migration_contract = Mock(side_effect=AssertionError("the shallow reader is another family"))
    native.migrate_accepted_boundary_checkpoint_cuda = Mock(side_effect=AssertionError("the shallow migrator is another family"))
    native.verify_migrated_accepted_boundary_checkpoint = Mock(side_effect=AssertionError("another family"))

    def migrate(_old, output, _factory, **kw):
        output.mkdir()
        receipt = root / "native_migration_receipt.json"
        receipt.write_text("CPU_MOCK_ONLY")
        return SimpleNamespace(restored=loaded, checkpoint=dict(path=str(output), manifest_sha256="f" * 64),
            receipt=dict(path=str(receipt), sha256=hashlib.sha256(receipt.read_bytes()).hexdigest()))
    native.migrate_full_depth_timing_accepted_boundary_checkpoint_cuda = Mock(side_effect=migrate)
    native.verify_full_depth_timing_migrated_accepted_boundary_checkpoint = Mock(return_value={"verified": True})
    return SimpleNamespace(run=run, old=old, receipts=receipts, ref=ref, spec=spec, spec_path=path, contract=contract,
                           native=native, loaded=loaded, root=root)


@contextlib.contextmanager
def mocked_native(fx, *, locks=True):
    import maple_syrup
    normal = ModuleType("maple_syrup.floating_boundary_checkpoint_cuda")
    normal.save_accepted_boundary_checkpoint_cuda = Mock(side_effect=AssertionError("must not save twice"))
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(maple_syrup, "accepted_boundary_source_migration_cuda", fx.native, create=True))
        stack.enter_context(patch.object(maple_syrup, "floating_boundary_checkpoint_cuda", normal, create=True))
        if locks:
            stack.enter_context(patch.object(m, "_source_locks"))
        yield normal


class MigrationControlTests(unittest.TestCase):
    def test_prefix_schedule_and_scope_are_preserved_and_native_is_never_resaved(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = migration_fixture(tmp)
            run, state_before = fx.run, r.canonical(fx.old["state"])
            with mocked_native(fx) as normal:
                head, source, setup = m.prepare_migration(run)
                saved_ref = r.save_restart(run, run.checkpoint_dir, next_event_index=1, initial_inventory=[5.], setup=setup)
                saved, carried, _ = r.read_restart(saved_ref["path"], saved_ref["sha256"], expected_identity=run.restart_identity)
            self.assertIs(head, fx.loaded.head)
            self.assertEqual(Path(saved_ref["path"]).name, "after_01_wind_1.json")
            self.assertEqual(r.canonical(saved["state"]), state_before)
            self.assertEqual(carried, fx.receipts)
            self.assertEqual((saved["parent_envelope_sha256"], saved["epoch"], saved["next_event_index"]),
                             (fx.ref["sha256"], fx.old["epoch"], 1))
            self.assertEqual(saved["setup"]["sequence"], SEQUENCE)             # four events, forcing and hash unchanged
            self.assertEqual(saved["identity"]["sequence_sha256"], fx.old["identity"]["sequence_sha256"])
            self.assertEqual(r.schedule_events(saved), scope.DECLARED_EVENTS)
            self.assertEqual([x["event_id"] for x in paired.remaining_events(run.sequence, 1)], ["water_1", "wind_2", "water_2"])
            chain_record = saved["setup"]["source_migration"]
            self.assertEqual((chain_record["schema"], chain_record["old_envelope"], chain_record["native_events_executed"]),
                             (m.SCHEMA, fx.ref, False))
            self.assertEqual(saved["setup"][scope.SCOPE_KEY], expected_scope())
            # The published boundary is exactly what an ordinary fresh restart of this profile admits.
            self.assertEqual(scope.require_restart_envelope(saved, carried, sequence=SEQUENCE, identity=run.restart_identity,
                purpose="timing", expected_scope=expected_scope(), checkpoint_only=False), 1)
            normal.save_accepted_boundary_checkpoint_cuda.assert_not_called()
            fx.native.migrate_full_depth_timing_accepted_boundary_checkpoint_cuda.assert_called_once()
            fx.native.verify_full_depth_timing_migrated_accepted_boundary_checkpoint.assert_called_once()
            self.assertIsNone(run.prepared_migration_checkpoint)

    def test_wrong_purpose_device_identity_inputs_spec_or_prefix_refuse_before_native_restore(self):
        def purpose(fx): fx.run.execution_purpose = "qualification"
        def device(fx): fx.run.policy.physical_uuid = GPU0
        def identity(fx): fx.run.restart_identity = {**fx.run.restart_identity, "input_manifest_sha256": "0" * 64}
        def profile(fx): fx.run.profile = current.PROFILE
        def spec_sha(fx): fx.run.args.migration_sha256 = "0" * 64
        def destination(fx): fx.run.checkpoint_dir = fx.root / "elsewhere"
        def not_checkpoint_only(fx): fx.run.args.checkpoint_only = False
        def forcing(fx): fx.run.sequence["water_intensity_mm_h"] = 360.0
        def truncated(fx): fx.run.sequence["events"] = fx.run.sequence["events"][:2]
        def old_manifest(fx): fx.contract["old_manifest_sha256"] = "0" * 64
        def old_directory(fx): fx.contract["old_directory"] = str(fx.root)
        def old_lock(fx): fx.contract["old_identity"] = {**fx.contract["old_identity"], "source_lock_sha256": "0" * 64}

        def respec(fx, **changes):
            fx.spec_path.write_text(json.dumps({**fx.spec, **changes}))
            fx.run.args.migration_sha256 = hashlib.sha256(fx.spec_path.read_bytes()).hexdigest()
        def shared_schema(fx): respec(fx, schema=shared_migration.SCHEMA, patch_id=shared_migration.TRANSPORT_PATCH_ID)
        def spec_purpose(fx): respec(fx, purpose="qualification")
        def open_spec(fx): respec(fx, allow_any_source=True)

        def reenvelope(fx, value):
            ref, _ = publish(fx.root / "other", value)
            (fx.root / "other" / value["native"]["directory"]).mkdir()
            fx.contract.update(old_identity=value["identity"], old_directory=str(fx.root / "other" / value["native"]["directory"]))
            respec(fx, old_envelope=ref)
        def cursor_2(fx): reenvelope(fx, envelope(fx.old["identity"], 2, timing=False))
        def cursor_0(fx): reenvelope(fx, envelope(fx.old["identity"], 0, timing=False))
        def already_migrated(fx): reenvelope(fx, envelope(fx.old["identity"], 1, timing=True))
        def other_clock(fx):
            value = envelope(fx.old["identity"], 1, timing=False)
            value["state"]["accepted"][0]["clocks"] = paired._clock(0.0, 3600.0)
            value["head"]["time_s_hex"] = (3600.0).hex()
            reenvelope(fx, value)
        for defect in (purpose, device, identity, profile, spec_sha, destination, not_checkpoint_only, forcing, truncated,
                       old_manifest, old_directory, old_lock, shared_schema, spec_purpose, open_spec, cursor_2, cursor_0,
                       already_migrated, other_clock):
            with self.subTest(defect=defect.__name__), tempfile.TemporaryDirectory() as tmp:
                fx = migration_fixture(tmp)
                defect(fx)
                with mocked_native(fx), self.assertRaises(r.RestartError):
                    m.prepare_migration(fx.run)
                fx.native.migrate_full_depth_timing_accepted_boundary_checkpoint_cuda.assert_not_called()

    def test_prepared_publication_reaudits_prefix_and_refuses_change(self):
        for defect in ("counter", "loss", "cursor", "restart"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as tmp:
                fx = migration_fixture(tmp)
                run = fx.run
                with mocked_native(fx) as normal:
                    _, _, setup = m.prepare_migration(run)
                    if defect == "counter":
                        run.counters["movie_frames"] += 1
                    elif defect == "loss":
                        fx.loaded.head.ledger["wind_erosion_loss_m3"] = 0.0
                    elif defect == "restart":
                        run.args.checkpoint_only = False
                    with self.assertRaises(r.RestartError):
                        if defect == "cursor":
                            m.consume_prepared_checkpoint(run, run.checkpoint_dir / "after_01_wind_1.native", 2)
                        else:
                            r.save_restart(run, run.checkpoint_dir, next_event_index=1, initial_inventory=[5.], setup=setup)
                self.assertFalse((run.checkpoint_dir / "after_01_wind_1.json").exists())
                normal.save_accepted_boundary_checkpoint_cuda.assert_not_called()

    def lock(self, masy_commit, syrup_commit, package, root, device=GPU1, maple="1" * 40):
        source = lambda commit, pkg: dict(commit=commit, tree="2" * 40, files=[], package_sha256=pkg)
        return dict(root=root, qualification=dict(sources=dict(masy=source(masy_commit, "3" * 64),
            syrup=source(syrup_commit, package), maple=source(maple, "4" * 64), leaf=source("5" * 40, "6" * 64)),
            interpreter="CPU_FIXTURE_ONLY", native_profile="CPU_FIXTURE_ONLY", backend=dict(name="cuda"),
            device=dict(physical_uuid=device)))

    def source_locks(self, fx, old=None, new=None):
        refs = fx.spec
        locks = {refs["old_source_lock"]["path"]: old or self.lock(m.OLD_MASY_COMMIT, m.OLD_SYRUP_COMMIT,
                     m.OLD_SYRUP_PACKAGE_SHA256, "/CPU_FIXTURE_SOURCE_ONLY/old"),
                 refs["new_source_lock"]["path"]: new or self.lock("7" * 40, "8" * 40, wind.SYRUP_PACKAGE_SHA256,
                     "/CPU_FIXTURE_SOURCE_ONLY/new")}
        verify = Mock(side_effect=lambda path, *, expected_sha256, current_refs: locks[path])
        with patch.object(terrain_runtime, "verify", verify), \
             patch.object(runtime, "_roots", lambda value: {"maple_syrup": Path(value["root"])}):
            m._source_locks(fx.run, fx.spec, fx.contract)
        self.assertTrue(all(call.kwargs["current_refs"] is False for call in verify.call_args_list))

    def test_old_source_commits_are_exact_not_prefixes(self):
        self.assertEqual((m.OLD_MASY_COMMIT, m.OLD_SYRUP_COMMIT), ("85e72476a49e6ca176499849aa24c7b70105d344",
                                                                 "14e3c3e366a56395eaf59cd1336bad3ee77230e5"))
        self.assertFalse(hasattr(m, "OLD_MASY_COMMIT_PREFIX") or hasattr(m, "OLD_SYRUP_COMMIT_PREFIX"))
        old_root, new_root = "/CPU_FIXTURE_SOURCE_ONLY/old", "/CPU_FIXTURE_SOURCE_ONLY/new"
        good = lambda **kw: self.lock(kw.get("masy", m.OLD_MASY_COMMIT), kw.get("syrup", m.OLD_SYRUP_COMMIT),
                                      kw.get("package", m.OLD_SYRUP_PACKAGE_SHA256), old_root, kw.get("device", GPU1))
        with tempfile.TemporaryDirectory() as tmp:
            fx = migration_fixture(tmp)
            self.source_locks(fx)                                              # the exact recorded pair is admitted
            same_prefix_masy = m.OLD_MASY_COMMIT[:7] + "0" * 33
            same_prefix_syrup = m.OLD_SYRUP_COMMIT[:7] + "f" * 33
            self.assertTrue(same_prefix_masy.startswith("85e7247") and same_prefix_syrup.startswith("14e3c3e"))
            refused = dict(
                masy_same_prefix=dict(old=good(masy=same_prefix_masy)), syrup_same_prefix=dict(old=good(syrup=same_prefix_syrup)),
                masy_prefix_only=dict(old=good(masy="85e7247")), syrup_upper=dict(old=good(syrup=m.OLD_SYRUP_COMMIT.upper())),
                old_package=dict(old=good(package=wind.ACCEPTED_SOLVER_SYRUP_PACKAGE_SHA256)),
                old_device=dict(old=good(device=GPU0)),
                new_package_unpinned=dict(new=self.lock("7" * 40, "8" * 40, wind.ACCEPTED_SOLVER_SYRUP_PACKAGE_SHA256, new_root)),
                new_device=dict(new=self.lock("7" * 40, "8" * 40, wind.SYRUP_PACKAGE_SHA256, new_root, GPU0)),
                maple_changed=dict(new=self.lock("7" * 40, "8" * 40, wind.SYRUP_PACKAGE_SHA256, new_root, maple="9" * 40)),
                new_root=dict(new=self.lock("7" * 40, "8" * 40, wind.SYRUP_PACKAGE_SHA256, "/CPU_FIXTURE_SOURCE_ONLY/else")))
            for name, locks in refused.items():
                with self.subTest(defect=name), self.assertRaises(r.RestartError):
                    self.source_locks(fx, **locks)
            fx.run.runtime.lock_sha256 = "0" * 64                              # not the live cold runtime lock
            with self.assertRaises(r.RestartError):
                self.source_locks(fx)


if __name__ == "__main__":
    unittest.main()
