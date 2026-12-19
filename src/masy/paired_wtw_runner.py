"""Explicit three-event bare-terrain profile: wind_1 -> water_1 -> wind_2.

A separate profile, input schema and sequence schema. The coordinator, the native
hydraulic parameter adapter and the native wind adapter are those of the current
paired profile, unchanged; this module only selects the three-event schedule.
There is no fourth event: nothing is truncated, padded or run with zero forcing,
and a four-event profile, input or restart record is never read as this one.

The second wind is the terminal event. It is closed by the coordinator's own
``wind_event``: the genuine native finalization, the native handoff and any
zero-rain surface-return occurrence, then the same accepted-boundary checkpoint
as every other event. Completion is claimed only when exactly the three declared
events were accepted.

The existing soil-depth guards are inherited unchanged. This module selects no
soil or diffusion law and makes no test, qualification or scientific claim.
"""
from __future__ import annotations

from pathlib import Path

from masy import paired_current_runner as current
from masy import paired_restart as restart
from masy import paired_terrain_runner as paired

PROFILE = "masy.paired_wtw_runner.cuda.v1"
INPUT_SCHEMA = paired.WTW_INPUT_SCHEMA
SEQUENCE_SCHEMA = paired.WTW_SEQUENCE_SCHEMA
EVENT_ROWS = paired.WTW_EVENT_ROWS
EVENT_IDS = tuple(row[0] for row in EVENT_ROWS)
_PROFILE_SOURCES = ("paired_wtw_runner.py", "paired_current_runner.py", "paired_restart.py")
# The only other schedule contract a subclass may declare (``schedule_contract``):
# the separately named, closed four-event appended-water family. Absent that class
# attribute, every profile keeps exactly the three-event contract above.
_APPENDED_CONTRACT = (paired.WTWW_SEQUENCE_SCHEMA, paired.SHALLOW_WIND_LOSS_WTWW_INPUT_SCHEMA,
                      tuple(row[0] for row in paired.WTWW_EVENT_ROWS))

if ((restart.WTW_PROFILE, restart.WTW_INPUT_SCHEMA, restart.WTW_SEQUENCE_SCHEMA) != (PROFILE, INPUT_SCHEMA, SEQUENCE_SCHEMA)
        or restart._WTW_EVENTS != EVENT_IDS or len(EVENT_IDS) != 3):
    raise ImportError("the three-event runner and restart modules name different schedules")


def validate_inputs(root, expected_sha256):
    """Only ``masy.paired_bare_inputs.wtw.v1``; the hydraulic parameters are checked as in the current profile."""
    selected = paired.validate_inputs(root, expected_sha256, schema=INPUT_SCHEMA)
    current.hydraulic_parameters(selected[1]["controls"]["hydraulics"])
    return selected


def profile_sources():
    """SHA-256 of this profile's own wrapper modules, beside the wind adapter's own source record."""
    here = Path(__file__).resolve().parent
    return {name: paired._read_regular(here / name, paired.MAX_INPUT_FILE_BYTES, keep=False)[0]
            for name in _PROFILE_SOURCES}


class WtwRun(current.CurrentRun):
    """The current run with the three-event schedule. No physics, soil or wind override."""

    profile = PROFILE
    validate_inputs = staticmethod(validate_inputs)

    def __init__(self, out, args, facts, runtime):
        if getattr(args, "replay_reference", None) is not None:
            # The replay manifest is a four-event diagnostic layout; it has no three-event form.
            raise paired.PairedRunError("unsupported", "prefix replay references exist only for four-event profiles")
        super().__init__(out, args, facts, runtime)

    def profile_record(self):
        contract = getattr(self, "schedule_contract", None)
        if contract is None:
            sequence_schema, input_schema, event_ids = SEQUENCE_SCHEMA, INPUT_SCHEMA, EVENT_IDS
        elif type(contract) is tuple and contract == _APPENDED_CONTRACT:
            sequence_schema, input_schema, event_ids = contract
        else:
            raise paired.PairedRunError("schedule", "a profile declared an undeclared schedule contract")
        sequence = getattr(self, "sequence", None)
        if type(sequence) is not dict or sequence.get("schema") != sequence_schema:
            raise paired.PairedRunError("schedule", "the three-event profile resolved another sequence")
        declared = [row["event_id"] for row in sequence["events"]]
        if tuple(declared) != event_ids:
            raise paired.PairedRunError("schedule", "the resolved rows are not wind_1, water_1, wind_2")
        return dict(input_schema=input_schema, sequence_schema=sequence_schema, declared_event_ids=declared,
                    declared_event_count=len(declared), terminal_event_id=declared[-1],
                    profile_sources=profile_sources())


def main(argv=None, *, runtime):
    """Worker entry point ``masy.paired_wtw_runner:main``; requires the genuine current terrain CUDA runtime."""
    from masy.triplet_current_terrain_runtime import CurrentTerrainCudaRuntimeContext
    return paired._main(argv, runtime=runtime, runtime_type=CurrentTerrainCudaRuntimeContext,
        run_type=WtwRun, hydraulic_limiter_default=None)


def run(runtime, argv):
    """Entry point ``run(runtime, argv)``; identical to :func:`main`."""
    return main(argv, runtime=runtime)
