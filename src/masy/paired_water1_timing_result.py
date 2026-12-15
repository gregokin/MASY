"""Scope, acceptance and local wall-clock records of the full-depth water-1 timing run.

Host bookkeeping only: no physics, native call, device array or restart codec.
Every check reads scalar records that the shared coordinator and the owning
native audits already produced; nothing here accepts, converges or completes
an event. A water-1 scope record is never a four-event scenario completion.
"""
from __future__ import annotations

import datetime
from fractions import Fraction
import json
import math
import time

from masy import paired_restart as restart
from masy import paired_terrain_runner as paired

PROFILE = "masy.paired_full_depth_water1_timing_runner.cuda.v1"
PURPOSE_KEY = "solver_timing_benchmark_purpose"
PURPOSES = ("qualification", "timing")
MIGRATION_SCHEMA = "masy.paired_full_depth_water1_timing_migration.v1"
MIGRATION_PATCH_ID = "full_depth_water1_timing_20261215"
SCOPE_SCHEMA = "masy.paired_full_depth_water1_timing_scope.v1"
RESULT_SCHEMA = "masy.paired_full_depth_water1_timing_result.v1"
TIMING_SCHEMA = "masy.paired_full_depth_water1_timing_clock.v1"
SCOPE_KEY = "water1_timing"
RESULT_NAME = "water1_only_scope_result.json"
CALL_SAMPLES_NAME = "water1_timing_calls_LOCAL_ONLY.jsonl"
DECLARED_ROWS = (("wind_1", "wind"), ("water_1", "water"), ("wind_2", "wind"), ("water_2", "water"))
DECLARED_EVENTS = tuple(row[0] for row in DECLARED_ROWS)
REQUIRED_PREFIX = DECLARED_ROWS[:1]
TARGET_EVENT = "water_1"
ACCEPTED_ROWS = DECLARED_ROWS[:2]
NEVER_EXECUTED = DECLARED_EVENTS[2:]
ORIGINAL_EPOCH = {"kind": "original", "prefix_accounting_complete": True}
MAX_CALL_SAMPLES = 1 << 20
MAX_FRAME_SAMPLES = paired.MOVIE_MAX_FRAMES
FORBIDDEN_SETUP_KEYS = frozenset({"soil_policy", "wind_soil_water_policy", "wind_soil_water_policy_record",
    "wind_soil_water_policy_sha256", "numerical_source_patch", "numerical_source_migration_purpose"})


def _need(ok, detail, code="scope"):
    if not ok:
        raise paired.PairedRunError(code, detail)


def scope_record():
    """The closed, purpose-independent execution scope sealed into setup and results."""
    return dict(schema=SCOPE_SCHEMA, kind="water_1_only_from_accepted_wind_1",
        declared_schedule=list(DECLARED_EVENTS), required_accepted_prefix=[row[0] for row in REQUIRED_PREFIX],
        target_event=TARGET_EVENT, events_executed_by_scope=[TARGET_EVENT], never_executed_events=list(NEVER_EXECUTED),
        stop="after the genuine accepted water_1 native boundary and its accepted checkpoint",
        wind_blocks_executed_by_scope=0, schedule_truncated=False, forcing_rescheduled=False,
        full_scenario_complete=False)


def _rows(items):
    return [(row["event_id"], row["event_type"]) for row in items]


def require_schedule(sequence):
    """The unchanged original four-event schedule; never a truncated or padded one."""
    listed = sequence.get("events") if type(sequence) is dict else None
    _need(type(listed) is list and all(type(row) is dict and {"event_id", "event_type", "event_file"} <= row.keys()
                                       for row in listed) and tuple(_rows(listed)) == DECLARED_ROWS,
          "the timing scope requires the original four-event schedule, never a truncated or rescheduled one")
    _need(sequence.get("schema") != paired.WTW_SEQUENCE_SCHEMA, "a three-event schedule is another restart family")


def require_identity(identity, purpose):
    _need(type(identity) is dict and identity.get("profile") == PROFILE and type(purpose) is str
          and purpose in PURPOSES and identity.get(PURPOSE_KEY) == purpose,
          "restart identity does not bind the named timing profile and its explicit purpose")
    _need(not ({"input_schema", "sequence_schema", "soil_policy", "hydraulic_limiter",
                "numerical_source_migration_purpose", "wind_soil_water_policy"} & identity.keys()),
          "the full-depth timing identity carries no shallow, wind-loss or other family field")


def _boundary(kind, role, eligible):
    return kind == "Boundary" and role == "boundary" and eligible is True


def require_start(*, sequence, accepted, next_event_index, epoch, head_kind, head_role, head_eligible, head_time_hex):
    """The only state from which water_1 may be dispatched: the exact accepted wind_1 boundary."""
    require_schedule(sequence)
    _need(type(next_event_index) is int and next_event_index == 1 and type(accepted) is list
          and tuple(_rows(accepted)) == REQUIRED_PREFIX,
          "water_1 may start only from the accepted prefix [wind_1] at cursor 1 (stale or foreign cursor)")
    _need(epoch == ORIGINAL_EPOCH, "the timing scope requires the original full-prefix accounting epoch")
    _need(_boundary(head_kind, head_role, head_eligible), "water_1 requires a complete accepted native boundary")
    _need(type(head_time_hex) is str and accepted[0]["clocks"]["end_s_hex"] == head_time_hex,
          "the native head clock is not the accepted wind_1 boundary clock")
    return head_time_hex


def require_restart_envelope(envelope, receipts, *, sequence, identity, purpose, expected_scope, checkpoint_only):
    """Scalar admission of an ordinary restart, before any native restore.

    The scope is persisted in the envelope: its identity names this profile and
    purpose, and its setup carries the sealed scope record and migration chain.
    Cursor 1 is the migrated accepted wind_1 boundary. Cursor 2 is the accepted
    water_1 boundary: nothing may be executed from it, so only a checkpoint-only
    reload is admitted. Every other cursor is refused.
    """
    require_schedule(sequence)
    require_identity(identity, purpose)
    _need(restart.canonical(envelope["identity"]) == restart.canonical(identity), "restart identity differs")
    _need(tuple(restart.schedule_events(envelope)) == DECLARED_EVENTS, "restart envelope is not the four-event family")
    setup = envelope["setup"]
    _need(restart.canonical(setup.get("sequence")) == restart.canonical(sequence),
          "the sealed four-event sequence differs from the frozen inputs")
    _need(not (FORBIDDEN_SETUP_KEYS & setup.keys()), "restart setup carries another family's policy")
    _need(SCOPE_KEY in setup and restart.canonical(setup[SCOPE_KEY]) == restart.canonical(expected_scope),
          "the persisted water-1 timing scope is missing or differs from this exact profile/source")
    chain = setup.get("source_migration")
    _need(type(chain) is dict and chain.get("schema") == MIGRATION_SCHEMA and chain.get("patch_id") == MIGRATION_PATCH_ID
          and chain.get("purpose") == purpose and chain.get("prefix_accounting_complete") is True
          and chain.get("earlier_events_reexecuted") is False and chain.get("native_events_executed") is False
          and type(chain.get("new_identity")) is dict
          and restart.canonical(chain["new_identity"]) == restart.canonical(identity),
          "restart does not descend from this profile's explicit full-depth timing migration")
    _need(envelope["epoch"] == ORIGINAL_EPOCH, "the timing scope requires the original full-prefix accounting epoch")
    cursor, accepted = envelope["next_event_index"], envelope["state"]["accepted"]
    _need(cursor in (1, 2), "the timing scope restarts only at the accepted wind_1 or water_1 boundary")
    _need(tuple(_rows(accepted)) == DECLARED_ROWS[:cursor], "restart accepted prefix differs from the timing scope")
    _need(cursor == 1 or checkpoint_only is True,
          "water_1 is already accepted: the scope is complete and wind_2/water_2 are never executed")
    _need(type(receipts) is dict and [row.get("event_id") for row in receipts["winds"]] == ["wind_1"]
          and all(row.get("event_id") in ("wind_1", TARGET_EVENT)[:cursor] for row in receipts["occurrences"]),
          "restart receipts name an event outside the accepted timing prefix")
    require_preserve_winds(receipts["winds"])
    _need(chain.get("source_prefix_end_s_hex") == accepted[0]["clocks"]["end_s_hex"],
          "the accepted wind_1 clock differs from the migrated source prefix")
    return cursor


def require_preserve_winds(winds):
    """No wind-loss policy or debit may appear in the carried wind_1 receipt."""
    for row in winds:
        handoff = row.get("handoff_receipt") if type(row) is dict else None
        water = handoff.get("water") if type(handoff) is dict else None
        if type(water) is dict:
            _need(water.get("soil_water_policy", "preserve") == "preserve" and "wind_erosion_loss" not in water,
                  "the full-depth timing prefix carries no wind soil-water loss policy or debit")


def require_selected_boundary(*, sequence, accepted, next_event_index, epoch, executed_events, head_kind, head_role,
                              head_eligible, head_time_hex, prefix_end_hex, occurrences, first_new_occurrence,
                              winds, wind_blocks_before, wind_blocks_after):
    """Accept the selected stop only at the real, complete, accepted water_1 boundary.

    Returns scalar completion facts for the scope record. A cap, a pending
    recession, an open occurrence, a foreign cursor or any wind work refuses.
    """
    require_schedule(sequence)
    _need(type(accepted) is list and tuple(_rows(accepted)) == ACCEPTED_ROWS and next_event_index == 2,
          "the selected stop requires exactly the accepted prefix [wind_1, water_1] at cursor 2")
    _need(list(executed_events) == [TARGET_EVENT], "this process must have executed exactly water_1")
    _need(epoch == ORIGINAL_EPOCH, "the timing scope requires the original full-prefix accounting epoch")
    _need(_boundary(head_kind, head_role, head_eligible),
          "the selected stop requires a complete native boundary (no open occurrence or pending recession)")
    wind_clock, water_clock = accepted[0]["clocks"], accepted[1]["clocks"]
    _need(wind_clock["end_s_hex"] == prefix_end_hex == water_clock["start_s_hex"]
          and water_clock["end_s_hex"] == head_time_hex, "accepted water_1 clocks are not contiguous with the native head")
    _need([row.get("event_id") for row in winds] == ["wind_1"] and wind_blocks_before == wind_blocks_after,
          "wind work or a wind receipt appeared inside the water-1 timing scope")
    _need(type(first_new_occurrence) is int and 0 <= first_new_occurrence < len(occurrences)
          and all(row["event_id"] == "wind_1" for row in occurrences[:first_new_occurrence]),
          "no native water_1 occurrence was accepted, or the carried prefix occurrences are foreign")
    new = occurrences[first_new_occurrence:]
    _need(all(row["event_id"] == TARGET_EVENT and row["kind"] in ("storm", "recession") for row in new),
          "an occurrence outside water_1 was accepted inside the timing scope")
    storms = [row for row in new if row["kind"] == "storm"]
    _need(len(storms) == 1 and storms[0]["cause"] == "declared_storm" and storms[0]["rain_end_s_hex"] is not None,
          "exactly one declared native water_1 storm occurrence is required")
    storm = storms[0]
    start, rain_end = float.fromhex(storm["clocks"]["start_s_hex"]), float.fromhex(storm["rain_end_s_hex"])
    _need(rain_end.hex() == (start + sequence["water_duration_s"]).hex() and float(storm["rain_m3"]) > 0.0
          and float.fromhex(storm["clocks"]["end_s_hex"]) >= rain_end,
          "the storm occurrence is not the complete declared rainfall of the original schedule")
    previous = prefix_end_hex
    for row in new:
        audit = row["native_audit"]
        _need(row["clocks"]["start_s_hex"] == previous, "water_1 occurrence clocks are not contiguous")
        _need(audit["water"]["closes"] is True and audit["sediment"]["closes"] is True
              and audit["water"]["inactive_unchanged"] is True, "a native water/sediment audit does not close", "accounting")
        _need(row["kind"] == "storm" or float(row["rain_m3"]) == 0.0, "a recession occurrence integrated rain", "accounting")
        previous = row["clocks"]["end_s_hex"]
    _need(previous == head_time_hex and new[-1]["role_after"] == "boundary",
          "the last native occurrence did not end at the complete accepted boundary")
    return dict(native_boundary=True, head_role=head_role, eligible_for_interevent=True,
        rain_off_reached=True, native_recession_complete=True,
        completion_by_native_quiet_and_retained_settle=True, completion_by_cap_or_time_limit=False,
        storm_start_s_hex=storm["clocks"]["start_s_hex"], rain_end_s_hex=storm["rain_end_s_hex"],
        boundary_s_hex=head_time_hex, water_1_occurrences=len(new),
        water_1_recession_occurrences=sum(row["kind"] == "recession" for row in new),
        water_1_event_calls=sum(int(row["event_calls"]) for row in new),
        water_1_accepted_steps=sum(int(row["accepted_steps"]) for row in new),
        native_water_audits_close=True, native_sediment_audits_close=True)


def require_checkpoint(envelope, receipts, *, sequence, identity, accepted, head_time_hex, expected_scope, occurrences):
    """Genuine readback of the accepted water_1 checkpoint envelope just published."""
    _need(restart.canonical(envelope["identity"]) == restart.canonical(identity), "checkpoint identity differs")
    restart.check_schedule(envelope, sequence)
    _need(envelope["next_event_index"] == 2 and tuple(_rows(envelope["state"]["accepted"])) == ACCEPTED_ROWS
          and restart.canonical(envelope["state"]["accepted"]) == restart.canonical(accepted)
          and envelope["head"] == dict(role="boundary", time_s_hex=head_time_hex,
                                       topology_sha256=envelope["head"]["topology_sha256"])
          and envelope["epoch"] == ORIGINAL_EPOCH,
          "the published checkpoint is not the accepted water_1 boundary of this run")
    _need(restart.canonical(envelope["setup"].get(SCOPE_KEY)) == restart.canonical(expected_scope),
          "the published checkpoint does not persist the water-1 timing scope")
    _need(restart.canonical(receipts["occurrences"]) == restart.canonical(occurrences)
          and [row.get("event_id") for row in receipts["winds"]] == ["wind_1"],
          "the published receipts differ from the accepted native occurrences")


def sediment_budget(initial_inventory, final_inventory, winds, occurrences, wind_input_exact, wind_export_exact,
                    sediment_export_exact):
    """The coordinator's per-class bed/export identity over the accepted prefix; same bound terms."""
    bound = sum(float(w["wind_receipt"]["classes"]["inventory_bound_kg"]) for w in winds) + sum(
        float(o["native_audit"]["sediment"]["class_closure_bound_kg"]) for o in occurrences)
    finite = (all(math.isfinite(float(v)) for v in initial_inventory)
              and all(math.isfinite(float(v)) for v in final_inventory) and math.isfinite(bound))
    _need(finite, "the accepted-prefix inventory or native bound is nonfinite", "accounting")
    expected = [Fraction(float(a)) + i - e - w for a, i, e, w in zip(initial_inventory, wind_input_exact,
                                                                    wind_export_exact, sediment_export_exact)]
    residual = [float(Fraction(float(v)) - x) for v, x in zip(final_inventory, expected)]
    _need(finite and len(residual) == len(list(initial_inventory)) and all(abs(r) <= bound for r in residual),
          "the accepted-prefix per-class bed/export identity exceeds the summed native bounds", "accounting")
    return dict(initial_inventory_hex=[float(v).hex() for v in initial_inventory],
        final_inventory_hex=[float(v).hex() for v in final_inventory], residual_by_class_kg=residual,
        summed_native_bound_kg=bound, closes_within_native_bounds=True,
        covers=[row[0] for row in ACCEPTED_ROWS], covers_full_scenario=False)


def require_ledger(ledger, *, rain_m3, drainage_m3, export_m3, water_occurrences):
    """The native lifetime ledger equals the accepted occurrence audits (read only)."""
    _need(float(ledger["rain_m3"]).hex() == float(rain_m3).hex()
          and float(ledger["drainage_m3"]).hex() == float(drainage_m3).hex()
          and float(ledger["outlet_export_m3"]).hex() == float(export_m3).hex()
          and int(ledger["n_occurrences"]) == water_occurrences and "wind_erosion_loss_m3" not in ledger,
          "the native cumulative water ledger differs from the accepted occurrence audits", "accounting")


def per_event(occurrences, n_classes):
    out = {}
    for occ in occurrences:
        row = out.setdefault(occ["event_id"], dict(occurrences=0, recession_occurrences=0, rain_m3=0.0, drainage_m3=0.0,
            water_export_m3=0.0, sediment_export_by_class_kg=[0.0] * n_classes))
        row["occurrences"] += 1
        row["recession_occurrences"] += int(occ["kind"] == "recession")
        for key in ("rain_m3", "drainage_m3", "water_export_m3"):
            row[key] += occ[key]
        row["sediment_export_by_class_kg"] = [a + b for a, b in zip(row["sediment_export_by_class_kg"],
                                                                    occ["sediment_export_by_class_kg"])]
    return out


class TimingRecorder:
    """Local host wall-clock samples at event/call/frame granularity only.

    Reads the host UTC and monotonic clocks; never a device array, a device
    synchronisation or a native step. Samples never decide anything physical.
    """

    def __init__(self, *, wall_ns=time.time_ns, monotonic_ns=time.monotonic_ns):
        self._wall_ns, self._monotonic_ns = wall_ns, monotonic_ns
        self.marks, self.occurrences, self.frames = [], [], []
        self.frames_dropped = 0
        self.calls = self.calls_dropped = 0
        self.call_error = None
        self.last_guard = None
        self._stream = self._path = None

    def stamp(self):
        wall, mono = int(self._wall_ns()), int(self._monotonic_ns())
        utc = datetime.datetime.fromtimestamp(wall // 1_000_000_000, tz=datetime.timezone.utc)
        return dict(utc=utc.strftime("%Y-%m-%dT%H:%M:%S") + f".{wall % 1_000_000_000:09d}Z",
                    unix_ns=wall, monotonic_ns=mono)

    def mark(self, name, **scalars):
        row = dict(name=name, **self.stamp(), **scalars)
        self.marks.append(row)
        return row

    def first(self, name):
        return next((row for row in self.marks if row["name"] == name), None)

    def open_calls(self, path):
        """Exclusive local journal of scalar per-call samples (one line per native evolve call)."""
        self._path = path
        self._stream = open(path, "x", buffering=1 << 16)

    def call(self, **scalars):
        """One accepted native evolve call. The last guard booleans are always retained."""
        row = dict(**self.stamp(), **scalars)
        self.last_guard = row
        self.calls += 1
        if self._stream is None or self.call_error is not None or self.calls > MAX_CALL_SAMPLES:
            self.calls_dropped += 1
            return
        try:
            self._stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        except (OSError, ValueError) as exc:  # a local diagnostic journal never stops the native event
            self.call_error = f"{type(exc).__name__}: {exc}"[:500]
            self.calls_dropped += 1

    def occurrence(self, started, **scalars):
        ended = self.stamp()
        self.occurrences.append(dict(start=started, end=ended,
            wall_elapsed_ns=ended["monotonic_ns"] - started["monotonic_ns"], **scalars))

    def frame(self, started, **scalars):
        ended = self.stamp()
        if len(self.frames) >= MAX_FRAME_SAMPLES:
            self.frames_dropped += 1
            return
        self.frames.append(dict(**ended, frame_io_ns=ended["monotonic_ns"] - started["monotonic_ns"], **scalars))

    def close(self):
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.flush()
                stream.close()
            except OSError as exc:
                self.call_error = self.call_error or f"{type(exc).__name__}: {exc}"[:500]

    def _between(self, first, second):
        a, b = self.first(first), self.first(second)
        return None if a is None or b is None else b["monotonic_ns"] - a["monotonic_ns"]

    def record(self):
        return dict(schema=TIMING_SCHEMA, clock="host time.time_ns (UTC) and time.monotonic_ns; elapsed values use monotonic_ns",
            granularity="event, occurrence, native evolve call and existing movie frame; never per native step",
            device_transfers_added=0, device_synchronisations_added=0, replayed_physical_calls=0,
            marks=list(self.marks), occurrences=list(self.occurrences), frames=list(self.frames),
            frames_dropped=self.frames_dropped,
            cold_bootstrap_restore_wall_ns=self._between("run_constructed", "water_1_dispatch"),
            cold_bootstrap_scope="entry-point construction through cold setup, native restore, movie initial frame and "
                                 "the restored-boundary checkpoint; worker lock/import verification precedes it",
            water_1_storm_and_recession_wall_ns=self._between("water_1_dispatch", "water_1_native_complete"),
            accepted_boundary_publication_wall_ns=self._between("water_1_native_complete", "accepted_checkpoint_published"),
            first_calls_include_cold_kernel_compilation=True,
            evolve_calls_sampled=self.calls, evolve_call_samples_dropped=self.calls_dropped,
            evolve_call_samples_file=None if self._path is None else str(getattr(self._path, "name", self._path)),
            evolve_call_samples_error=self.call_error, last_native_guard=self.last_guard)
