"""Full-depth water-1 solver-timing continuation of the original four-event case.

Scope: from the accepted wind-1 boundary of the existing full-depth run, execute
EXACTLY water_1 (declared storm, rain-off and the genuine native recession to a
complete accepted boundary) with the current solver source, then stop. The
original four-event schedule, inputs, hydraulics, soil mapping and controls are
unchanged and stay sealed in the restart identity; wind_2 and water_2 remain
declared and are never executed, so the original scenario stays INCOMPLETE.

This profile reuses the current-source coordinator, its full-soil initializer
meanings, native water lifecycle, accounting and convergence checks unchanged.
It adds only: an exact source pin, an owning checkpoint-only source migration,
scalar scope admission, an opt-in selected-boundary finish, and local host
wall-clock samples. It never starts a fresh bed and never runs a wind block.
"""
from __future__ import annotations

import json
from pathlib import Path

from masy import paired_current_runner as current
from masy import paired_restart as restart
from masy import paired_terrain_runner as paired
from masy import paired_water1_timing_result as scope

PROFILE = scope.PROFILE
INPUT_SCHEMA = current.INPUT_SCHEMA
PURPOSE_KEY = scope.PURPOSE_KEY
TARGET_EVENT = scope.TARGET_EVENT
# Physical GPU1, the free device of this timing run. Logical device 0 maps to it on
# both the old and the new side. It is never the device of the running 5 cm job.
PHYSICAL_GPU1_UUID = "GPU-b02858c1-29c3-9ea9-33b1-831c33f8cf75"
RUNNING_GPU0_UUID = "GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871"
_SOURCES = ("paired_full_depth_water1_timing_runner.py", "paired_full_depth_water1_timing_wind.py",
            "paired_water1_timing_migration.py", "paired_water1_timing_result.py", "paired_current_runner.py",
            "paired_restart.py", "paired_terrain_runner.py")

if PHYSICAL_GPU1_UUID == RUNNING_GPU0_UUID or current.PROFILE == PROFILE or paired.PROFILE == PROFILE:
    raise ImportError("the water-1 timing profile must be separate from every existing profile and device")


class FullDepthWater1TimingRun(current.CurrentRun):
    profile = PROFILE
    execution_purpose = "timing"
    physical_uuid = PHYSICAL_GPU1_UUID

    @staticmethod
    def wind_api(_legacy_limiter):
        from masy import paired_full_depth_water1_timing_wind
        return paired_full_depth_water1_timing_wind

    # -- cold entry checks -------------------------------------------------------------------
    @staticmethod
    def configure_parser(parser):
        parser.add_argument("--migration")
        parser.add_argument("--migration-sha256")

    @classmethod
    def validate_arguments(cls, args):
        if (args.migration is None) != (args.migration_sha256 is None):
            raise ValueError("migration path requires its external SHA256")
        if args.replay_reference is not None or args.legacy_wind2_evidence is not None:
            raise ValueError("the water-1 timing scope has no replay or legacy recovery; nothing is re-executed")
        if args.migration is not None:
            if not args.checkpoint_only or args.restart_from is not None:
                raise ValueError("explicit timing migration is checkpoint-only and excludes an ordinary restart")
        elif args.restart_from is None:
            raise ValueError("the water-1 timing scope never starts a fresh bed or runs wind_1: supply the explicit "
                             "checkpoint-only migration, or an ordinary restart from its migrated accepted boundary")

    @classmethod
    def validate_live(cls, facts, args):
        device = facts.get("device", {}).get("physical_uuid")
        if device != cls.physical_uuid or device == RUNNING_GPU0_UUID:
            raise ValueError("the water-1 timing purpose requires its explicitly selected free physical device")
        from masy import paired_full_depth_water1_timing_wind
        paired_full_depth_water1_timing_wind.require_release_pin()

    def __init__(self, out, args, facts, runtime):
        super().__init__(out, args, facts, runtime)
        self.timing = scope.TimingRecorder()
        self.timing.mark("run_constructed", purpose=self.execution_purpose)
        self.executed_events = []
        self._scope_state = "cold"            # cold -> admitted -> executing -> executed -> finished
        self._prefix_end_hex = None
        self._first_new_occurrence = None
        self._wind_blocks_at_start = None

    # -- identity ----------------------------------------------------------------------------
    def restart_identity_fields(self):
        return {"profile": PROFILE, PURPOSE_KEY: self.execution_purpose}

    def profile_record(self):
        here = Path(__file__).resolve().parent
        return {scope.SCOPE_KEY: dict(profile=PROFILE, purpose=self.execution_purpose, execution_scope=scope.scope_record(),
            profile_sources={name: paired._read_regular(here / name, paired.MAX_INPUT_FILE_BYTES, keep=False)[0]
                             for name in _SOURCES})}

    # -- owning migration (checkpoint-only) --------------------------------------------------
    def prepare_source_migration(self):
        from masy import paired_water1_timing_migration as migration
        try:
            scope.require_schedule(self.sequence)
            scope.require_identity(self.restart_identity, self.execution_purpose)
        except paired.PairedRunError as exc:
            raise restart.RestartError(str(exc)) from None
        result = migration.prepare_migration(self)
        self.timing.mark("source_migration_restored", native_events_executed=False)
        return result

    def consume_prepared_migration_checkpoint(self, destination, next_event_index):
        from masy import paired_water1_timing_migration as migration
        return migration.consume_prepared_checkpoint(self, destination, next_event_index)

    # -- ordinary restart: persisted scope, before any native restore -------------------------
    def admit_restored_restart(self, envelope, receipts):
        if self._scope_state != "cold" or getattr(self.args, "migration", None) is not None:
            raise paired.PairedRunError("scope", "restart admission is a single cold step of an ordinary restart")
        cursor = scope.require_restart_envelope(envelope, receipts, sequence=self.sequence,
            identity=self.restart_identity, purpose=self.execution_purpose,
            expected_scope=self.profile_record()[scope.SCOPE_KEY], checkpoint_only=self.args.checkpoint_only is True)
        self._scope_state = "admitted"
        self.timing.mark("restart_admitted", restart_cursor=cursor)

    # -- wind is outside the scope, at every layer ---------------------------------------------
    def wind_event(self, event_id, occurrence):
        raise paired.PairedRunError("scope", f"the water-1 timing scope never executes a wind event ({event_id})")

    def observe_block(self, physical, index):
        raise paired.PairedRunError("scope", "a native wind block ran inside the water-1 timing scope")

    # -- the one event -------------------------------------------------------------------------
    def storm(self, event_id):
        if (event_id != TARGET_EVENT or self._scope_state != "admitted" or self.executed_events
                or self.args.restart_from is None or self.args.checkpoint_only
                or getattr(self.args, "migration", None) is not None):
            raise paired.PairedRunError("scope", f"only water_1 of an admitted ordinary restart may execute, once ({event_id})")
        if self.lineage is None:
            raise paired.PairedRunError("scope", "the admitted water_1 scope has no accepted native lineage")
        head = self.lineage.head
        self._prefix_end_hex = scope.require_start(sequence=self.sequence, accepted=self.accepted,
            next_event_index=self.next_event_index, epoch=self.restart_epoch, head_kind=type(head).__name__,
            head_role=getattr(head, "role", None), head_eligible=getattr(head, "eligible_for_interevent", None),
            head_time_hex=float(head.t_s).hex())
        self._first_new_occurrence = len(self.occurrences)
        self._wind_blocks_at_start = self.counters["wind_blocks"]
        self._scope_state = "executing"
        self.executed_events.append(event_id)
        self.timing.open_calls(self.out / scope.CALL_SAMPLES_NAME)
        self.timing.mark("water_1_dispatch", native_start_s_hex=self._prefix_end_hex,
            accepted_water_steps=self.counters["accepted_water_steps"], evolve_calls=self.counters["evolve_calls"],
            movie_frames=self.counters["movie_frames"])
        super().storm(event_id)   # the unchanged native storm, rain-off and recession lifecycle
        self.timing.mark("water_1_native_complete", native_end_s_hex=float(self.lineage.head.t_s).hex(),
            accepted_water_steps=self.counters["accepted_water_steps"], evolve_calls=self.counters["evolve_calls"],
            movie_frames=self.counters["movie_frames"])
        self._scope_state = "executed"

    def water(self, event_id, kind, schedule, rain_end_s, cause):
        if event_id != TARGET_EVENT or self._scope_state != "executing":
            raise paired.PairedRunError("scope", "a native water occurrence was requested outside the water_1 scope")
        count, started = len(self.occurrences), self.timing.stamp()
        steps, calls = self.counters["accepted_water_steps"], self.counters["evolve_calls"]
        boundary = super().water(event_id, kind, schedule, rain_end_s, cause)   # accounting exactly once, unchanged
        if len(self.occurrences) != count + 1:
            raise paired.PairedRunError("accounting", "a native occurrence was not accepted exactly once")
        accepted = self.occurrences[-1]
        self.timing.occurrence(started, event_id=event_id, kind=kind, cause=cause,
            native_start_s_hex=accepted["clocks"]["start_s_hex"], native_end_s_hex=accepted["clocks"]["end_s_hex"],
            accepted_steps=self.counters["accepted_water_steps"] - steps, event_calls=self.counters["evolve_calls"] - calls)
        return boundary

    # -- local scalar wall-clock samples; no device read is added ------------------------------
    def frame(self, bed, depth, time_s, phase, event_id):
        before, started = self.counters["movie_frames"], self.timing.stamp()
        super().frame(bed, depth, time_s, phase, event_id)
        if self.counters["movie_frames"] != before:
            self.timing.frame(started, movie_frame_index=before, phase=phase, event_id=event_id,
                native_time_s_hex=float(time_s).hex(), native_time_s=float(time_s),
                accepted_water_steps=self.counters["accepted_water_steps"], evolve_calls=self.counters["evolve_calls"])

    def progress(self, **extra):
        if self._scope_state == "executing" and "event_calls" in extra and "native_time_s_hex" in extra:
            # One sample per completed native evolve call, from scalars the coordinator already holds.
            self.timing.call(event_id=self.active_event, native_time_s_hex=extra["native_time_s_hex"],
                event_calls=extra["event_calls"], quiet_ready=extra.get("quiet_ready"),
                reached_target=extra.get("reached_target"), stop_reason=extra.get("stop_reason"),
                raining=extra.get("raining"), accepted_water_steps=self.counters["accepted_water_steps"],
                evolve_calls=self.counters["evolve_calls"])
        super().progress(**extra)

    def failure(self, exc):
        try:
            self.timing.mark("failure", error_type=type(exc).__name__)
            self.timing.close()
            paired._write_json(self.out / "water1_timing_failure_clock_LOCAL_ONLY.json",
                dict(profile=self.profile, complete=False, water1_scope_complete=False, full_scenario_complete=False,
                     scope_state=self._scope_state, executed_events=list(self.executed_events),
                     timing=self.timing.record()))
        except Exception:  # noqa: BLE001 - evidence only; the original failure stays authoritative
            pass
        super().failure(exc)

    # -- selected-boundary finish ----------------------------------------------------------------
    def finish_selected_boundary(self, event_id, ref, setup, initial_inventory, run_dir):
        """Stop after the accepted water_1 boundary. Returns True or raises; never continues.

        Called by the shared coordinator only after the event's native accounting, the
        accepted checkpoint and the progress publication. Everything is re-proven from
        the live native head and a genuine readback of the published envelope before a
        water-1-only scope record is written. No four-event scenario result is written.
        """
        if event_id != TARGET_EVENT or self._scope_state != "executed":
            raise paired.PairedRunError("scope", "the selected stop exists only after the executed water_1 event")
        self._scope_state = "finishing"
        self.stage = "water1_scope_accounting"
        self.timing.mark("accepted_checkpoint_published")
        head = self.lineage.head
        head_hex = float(head.t_s).hex()
        expected_scope = self.profile_record()[scope.SCOPE_KEY]
        completion = scope.require_selected_boundary(sequence=self.sequence, accepted=self.accepted,
            next_event_index=self.next_event_index, epoch=self.restart_epoch, executed_events=self.executed_events,
            head_kind=type(head).__name__, head_role=getattr(head, "role", None),
            head_eligible=getattr(head, "eligible_for_interevent", None), head_time_hex=head_hex,
            prefix_end_hex=self._prefix_end_hex, occurrences=self.occurrences,
            first_new_occurrence=self._first_new_occurrence, winds=self.winds,
            wind_blocks_before=self._wind_blocks_at_start, wind_blocks_after=self.counters["wind_blocks"])
        if type(ref) is not dict or Path(ref["path"]).name != "after_02_water_1.json":
            raise paired.PairedRunError("scope", "the accepted checkpoint is not the water_1 boundary checkpoint")
        try:
            envelope, receipts, _native_dir = restart.read_restart(ref["path"], ref["sha256"],
                                                                   expected_identity=self.restart_identity)
        except restart.RestartError as exc:
            raise paired.PairedRunError("scope", f"accepted water_1 checkpoint readback refused: {exc}") from None
        scope.require_checkpoint(envelope, receipts, sequence=self.sequence, identity=self.restart_identity,
            accepted=self.accepted, head_time_hex=head_hex, expected_scope=expected_scope, occurrences=self.occurrences)
        scope.require_ledger(head.ledger, rain_m3=self.rain_m3, drainage_m3=self.drainage_m3, export_m3=self.export_m3,
                             water_occurrences=self.counters["water_occurrences"])
        final_inventory = self.inventory(head.bed)
        budget = scope.sediment_budget(initial_inventory, final_inventory, self.winds, self.occurrences,
            self.wind_input_exact, self.wind_export_exact, self.sediment_export_exact)
        again = paired.verify_genesis(json.loads((self.out / "inputs/input_manifest.json").read_text())["genesis"])
        if again["manifest"]["artifacts"] != setup["genesis"]["artifacts"]:
            raise paired.PairedRunError("genesis", "the genesis changed during the run")
        self.recheck_sources()

        new = self.occurrences[self._first_new_occurrence:]
        seq = self.wind_api(self.args.hydraulic_limiter)
        module_sha = paired._read_regular(Path(paired.__file__).resolve(), paired.MAX_INPUT_FILE_BYTES, keep=False)[0]
        result = dict(schema=scope.RESULT_SCHEMA, profile=self.profile, purpose=self.execution_purpose,
            record_kind="water_1_only_execution_scope_record; NOT a four-event scenario result",
            # The original scenario is not complete and this record never says so.
            complete=False, physical_complete=False, full_scenario_complete=False, water1_scope_complete=False,
            execution_scope=dict(**scope.scope_record(), accepted_prefix=[row["event_id"] for row in self.accepted],
                executed_events=list(self.executed_events), unexecuted_declared_events=list(scope.NEVER_EXECUTED),
                next_event_index=self.next_event_index, next_declared_event_not_executed=scope.NEVER_EXECUTED[0],
                wind_blocks_executed=self.counters["wind_blocks"] - self._wind_blocks_at_start,
                fresh_bed_initialized=False, earlier_events_reexecuted=False),
            scenario_kind=setup["scenario_kind"], accepted_events=self.accepted,
            realized_native_clocks=dict(accepted_prefix_end_s_hex=self._prefix_end_hex,
                water_1=self.accepted[-1]["clocks"], end_s_hex=head_hex, end_s=float(head.t_s)),
            native_completion=dict(**completion, last_native_guard=self.timing.last_guard),
            water=dict(per_event=scope.per_event(new, self.n_classes), occurrences=new,
                carried_prefix_occurrences=self._first_new_occurrence,
                cumulative=self.water_cumulative(head.ledger),
                native_lifecycle_ledger=paired._plain(dict(head.ledger))),
            wind=dict(executed_in_this_process=False, carried_prefix_receipts=[w["event_id"] for w in self.winds],
                cumulative=dict(boundary_export_by_class_kg_exact=[paired._plain(v) for v in self.wind_export_exact],
                                boundary_input_by_class_kg_exact=[paired._plain(v) for v in self.wind_input_exact])),
            sediment_budget=dict(**budget, covers_full_prefix=self.restart_epoch["prefix_accounting_complete"]),
            fixed_outlets=dict(**setup["fixed_outlets"], closure_calls=self.counters["outlet_closure_calls"],
                closure_changes=self.counters["outlet_closure_changes"], faces_closed=self.counters["outlet_faces_closed"],
                closures=self.closures, final_topology_sha256=head.routing[0].topology_sha256,
                final_outlets=len(head.routing[0].outlets), policy="fixed exterior elevations; close only; never reopened"),
            checkpoints=dict(accepted_water_1=ref,
                restarted_from=dict(path=str(Path(self.args.restart_from).resolve()), sha256=self.args.restart_sha256),
                parent_envelope_sha256=envelope["parent_envelope_sha256"], native=envelope["native"],
                source_migration=setup.get("source_migration")),
            genesis=setup["genesis"], initial_full_holder_digest=setup.get("initial_full_holder_digest"),
            setup_sha256=paired._read_regular(self.out / "setup.json", paired.MAX_INPUT_FILE_BYTES, keep=False)[0],
            input_manifest_sha256=self.args.inputs_sha256, source_lock=self.facts,
            wrapper_sources={**seq._sources(), "paired_terrain_runner.py": module_sha},
            wind_executor_identity=self.wind.identity(), counters=dict(self.counters),
            detailed_water_diagnostics=self.water_debug is not None,
            boundary_diagnostics=self.diagnostics,
            boundary_diagnostics_complete=bool(self.diagnostics) and all("error" not in d for d in self.diagnostics),
            plants=False, evapotranspiration=False, daily_hydrology=False, calendar=False, water_reset=False,
            combined_restart_supported=True, json_is_restart=False, diagnostic_arrays_are_restart=False,
            restart_epoch=self.restart_epoch, prefix_accounting_complete=self.restart_epoch["prefix_accounting_complete"],
            scientific_validation_claimed=False, tests_claimed=False, movie_history_complete=False,
            timing=self.timing.record())
        result.update(self.profile_record())
        # Preserve the truthful native scope evidence even if a later diagnostic write refuses.
        paired._write_json(self.out / scope.RESULT_NAME, result)
        self.stage = "water1_scope_diagnostics"
        result["movie_history"] = paired._plain(self.movie.close())
        result["movie_history_complete"] = result["movie_history"].get("complete") is True
        self.timing.close()
        self.stage = "runtime_inventory"
        from masy.runtime_binary_inventory import inventory
        try:
            paired._write_json(self.out / "compiled_runtime.json", inventory(run_dir))
            result["compiled_runtime_sha256"] = paired._read_regular(self.out / "compiled_runtime.json",
                                                                     paired.MAX_INPUT_FILE_BYTES, keep=False)[0]
            origins = self.runtime.recheck()
            paired._write_json(self.out / "runtime_origins.json", paired._plain(origins))
            result["runtime_origins_sha256"] = paired._read_regular(self.out / "runtime_origins.json",
                                                                    paired.MAX_INPUT_FILE_BYTES, keep=False)[0]
            self.recheck_sources()
        except BaseException as exc:
            result.update(water1_scope_complete=False, verification_failure=f"{type(exc).__name__}: {exc}"[:500])
            paired._write_json(self.out / scope.RESULT_NAME, result)
            raise
        import cupy as cp
        import numpy as np
        result["versions"] = dict(numpy=np.__version__, cupy=cp.__version__,
            cuda_runtime=int(cp.cuda.runtime.runtimeGetVersion()), cuda_driver=int(cp.cuda.runtime.driverGetVersion()))
        self.timing.mark("scope_record_published")
        result["timing"] = self.timing.record()
        result["counters"] = dict(self.counters)
        # Scope completion only. ``complete``/``full_scenario_complete`` stay False forever.
        result["water1_scope_complete"] = bool(result["movie_history_complete"])
        paired._write_json(self.out / scope.RESULT_NAME, result)
        self.stage = "water1_scope_complete"
        self._scope_state = "finished"
        paired._write_json(self.out / "progress.json", dict(profile=self.profile, stage=self.stage, active_event=None,
            accepted_events=self.accepted, counters=dict(self.counters), head_role=head.role, head_time_s_hex=head_hex,
            complete=False, full_scenario_complete=False, water1_scope_complete=result["water1_scope_complete"],
            unexecuted_declared_events=list(scope.NEVER_EXECUTED), scope_record=scope.RESULT_NAME, failure=None))
        return True


class QualificationFullDepthWater1TimingRun(FullDepthWater1TimingRun):
    """Same device and physics; a distinct sealed purpose for Root's preflight chain."""
    execution_purpose = "qualification"


def _main(argv, runtime, run_type):
    from masy.triplet_current_terrain_runtime import CurrentTerrainCudaRuntimeContext
    return paired._main(argv, runtime=runtime, runtime_type=CurrentTerrainCudaRuntimeContext,
                        run_type=run_type, hydraulic_limiter_default=None)


def main(argv=None, *, runtime):
    return _main(argv, runtime, FullDepthWater1TimingRun)


def qualification_main(argv=None, *, runtime):
    return _main(argv, runtime, QualificationFullDepthWater1TimingRun)


def run(runtime, argv):
    return main(argv, runtime=runtime)
