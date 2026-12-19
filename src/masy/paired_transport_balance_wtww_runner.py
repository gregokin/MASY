"""Explicit four-event appended-water family: wind_1 -> water_1 -> wind_2 -> water_2.

A separately named profile, input schema and sequence schema over the unchanged
transport-balance shallow wind-loss science. Every physical authority is the
inherited one: the native SYRUP water lifecycle, the transport-balance native
wind adapter and its release pin, the shallow soil configuration and partial-depth
guards, the wind-loss boundary/handoff keywords and the native-ledger water
accounting. This module only selects the four-row schedule and binds its caller
identity; it implements no physical update law and no completion policy.

The three-event family is not relabelled. A three-event source, input, result or
restart record is never read as this family, and this family is never read as
the three-event or a historical four-event layout. Any continuation of an
accepted three-event boundary into this family is a separate, explicit
orchestration step owned outside this module. No test, native qualification or
scientific claim is made here.
"""
from __future__ import annotations

from pathlib import Path

from masy import paired_current_runner as current
from masy import paired_restart as restart
from masy import paired_terrain_runner as paired
from masy import paired_transport_balance_wtw_runner as transport

PROFILE = "masy.paired_transport_balance_wtww_runner.cuda.v1"
INPUT_SCHEMA = paired.SHALLOW_WIND_LOSS_WTWW_INPUT_SCHEMA
SEQUENCE_SCHEMA = paired.WTWW_SEQUENCE_SCHEMA
EVENT_ROWS = paired.WTWW_EVENT_ROWS
EVENT_IDS = tuple(row[0] for row in EVENT_ROWS)
PREFIX_EVENT_IDS = transport.EVENT_IDS
APPENDED_EVENT_IDS = EVENT_IDS[len(PREFIX_EVENT_IDS):]
PRODUCTION_UUID = transport.PRODUCTION_UUID
QUALIFICATION_UUID = transport.QUALIFICATION_UUID
PURPOSE_KEY = transport.PURPOSE_KEY
_SOURCES = (*transport._SOURCES, "paired_transport_balance_wtww_runner.py")

if ((restart.TRANSPORT_BALANCE_WTWW_PROFILE, restart.SHALLOW_WIND_LOSS_WTWW_INPUT_SCHEMA, restart.WTWW_SEQUENCE_SCHEMA)
        != (PROFILE, INPUT_SCHEMA, SEQUENCE_SCHEMA)
        or restart._WTWW_EVENTS != EVENT_IDS or tuple((a, b) for a, b, _ in restart._WTWW_ROWS) != EVENT_ROWS
        or len(EVENT_IDS) != 4 or EVENT_IDS[:len(PREFIX_EVENT_IDS)] != PREFIX_EVENT_IDS
        or APPENDED_EVENT_IDS != ("water_2",)
        or PROFILE in (transport.PROFILE, restart.TRANSPORT_BALANCE_WTW_PROFILE)
        or INPUT_SCHEMA in paired.WTW_INPUT_SCHEMAS or SEQUENCE_SCHEMA == paired.WTW_SEQUENCE_SCHEMA):
    raise ImportError("the appended-water runner, terrain runner and restart family name different schedules")


def validate_inputs(root, expected_sha256):
    """Only ``masy.paired_bare_inputs.shallow_wind_loss_wtww.v1``; hydraulics checked as in the current profile."""
    selected = paired.validate_inputs(root, expected_sha256, schema=INPUT_SCHEMA)
    current.hydraulic_parameters(selected[1]["controls"]["hydraulics"])
    return selected


class TransportBalanceWtwwRun(transport.TransportBalanceWtwRun):
    """The transport-balance run with the four-event schedule. No physics, soil or wind override."""

    profile = PROFILE
    validate_inputs = staticmethod(validate_inputs)
    # Consumed by the inherited three-event profile record, which admits exactly this contract.
    schedule_contract = (SEQUENCE_SCHEMA, INPUT_SCHEMA, EVENT_IDS)

    def __init__(self, out, args, facts, runtime):
        if getattr(args, "replay_reference", None) is not None:
            raise paired.PairedRunError("unsupported", "the appended-water family has no qualified prefix replay reference")
        super().__init__(out, args, facts, runtime)

    @classmethod
    def validate_arguments(cls, args):
        super().validate_arguments(args)
        if getattr(args, "migration", None) is not None or getattr(args, "migration_sha256", None) is not None:
            raise ValueError("the appended-water family has no numerical-source migration; "
                             "only the ordinary strict --restart-from is admitted")

    def _check_schedule(self):
        """The resolved sequence is exactly this family's four rows, or a refusal."""
        sequence = getattr(self, "sequence", None)
        if type(sequence) is not dict or sequence.get("schema") != SEQUENCE_SCHEMA:
            raise paired.PairedRunError("schedule", "the appended-water profile resolved another sequence")
        if sequence.get("events") != [dict(event_id=a, event_type=b, event_file=c) for a, b, c in restart._WTWW_ROWS]:
            raise paired.PairedRunError("schedule", "the resolved rows are not wind_1, water_1, wind_2, water_2")
        return sequence

    def restart_identity_fields(self):
        """The inherited purpose binding plus this family's explicit schedule, soil and wind-loss binding.

        Native ``_prepare`` seals profile/schemas/soil/policy automatically only for the
        three-event sequence; this family supplies its own, from its validated input
        record and the policy already selected for the native wind boundary.
        """
        self._check_schedule()
        selected = getattr(self, "selected", None)
        record = selected[1] if type(selected) is tuple and len(selected) == 3 else None
        if type(record) is not dict or record.get("schema") != INPUT_SCHEMA or type(record.get("controls")) is not dict:
            raise paired.PairedRunError("schedule", "the appended-water identity requires its own validated input record")
        controls = record["controls"]
        mode = getattr(self, "wind_soil_water_policy", None)
        if controls.get("soil") != paired.SHALLOW_SOIL_CONTROLS or controls.get("wind_soil_water_policy") != mode:
            raise paired.PairedRunError("schedule", "the appended-water identity differs from its input soil/wind-loss controls")
        policy = paired.wind_soil_water_policy_record(mode)
        fields = super().restart_identity_fields()
        fields.update(profile=PROFILE, input_schema=INPUT_SCHEMA, sequence_schema=SEQUENCE_SCHEMA,
                      soil_policy=dict(paired.SHALLOW_SOIL_CONTROLS), wind_soil_water_policy=mode,
                      wind_soil_water_policy_record=policy,
                      wind_soil_water_policy_sha256=restart.digest(restart.canonical(policy)))
        return fields

    def profile_record(self):
        self._check_schedule()
        record = super().profile_record()
        here = Path(__file__).resolve().parent
        record.update(input_schema=INPUT_SCHEMA, sequence_schema=SEQUENCE_SCHEMA,
            profile_sources={name: paired._read_regular(here / name, paired.MAX_INPUT_FILE_BYTES, keep=False)[0]
                             for name in _SOURCES})
        return record


class QualificationTransportBalanceWtwwRun(TransportBalanceWtwwRun):
    execution_purpose = "qualification"
    physical_uuid = QUALIFICATION_UUID


def _main(argv, runtime, run_type):
    from masy.triplet_current_terrain_runtime import CurrentTerrainCudaRuntimeContext
    return paired._main(argv, runtime=runtime, runtime_type=CurrentTerrainCudaRuntimeContext,
                        run_type=run_type, hydraulic_limiter_default=None)


def main(argv=None, *, runtime):
    return _main(argv, runtime, TransportBalanceWtwwRun)


def qualification_main(argv=None, *, runtime):
    return _main(argv, runtime, QualificationTransportBalanceWtwwRun)


def run(runtime, argv):
    return main(argv, runtime=runtime)
