"""Explicit transport-balance continuation with the unchanged shallow physics.

This named family retains the original inputs and accepted wind-1 prefix. Both
purposes use the authorized GPU0, and remain distinct in checkpoint identity.
"""
from __future__ import annotations

from pathlib import Path

from masy import paired_restart as restart
from masy import paired_source_migration as migration
from masy import paired_terrain_runner as paired
from masy import paired_tiny_soil_wind_loss_wtw_runner as tiny

PROFILE = "masy.paired_transport_balance_wtw_runner.cuda.v1"
INPUT_SCHEMA = tiny.INPUT_SCHEMA
SEQUENCE_SCHEMA = tiny.SEQUENCE_SCHEMA
EVENT_IDS = tiny.EVENT_IDS
PRODUCTION_UUID = tiny.PRODUCTION_UUID
QUALIFICATION_UUID = PRODUCTION_UUID
PURPOSE_KEY = tiny.PURPOSE_KEY
_SOURCES = (*tiny._SOURCES, "paired_transport_balance_wtw_runner.py", "paired_transport_balance_wtw_wind.py")

if restart.TRANSPORT_BALANCE_WTW_PROFILE != PROFILE:
    raise ImportError("transport-balance runner and closed restart family differ")


class TransportBalanceWtwRun(tiny.TinySoilWindLossWtwRun):
    profile = PROFILE
    execution_purpose = "production"
    physical_uuid = PRODUCTION_UUID

    @staticmethod
    def wind_api(_legacy_limiter):
        from masy import paired_transport_balance_wtw_wind
        return paired_transport_balance_wtw_wind

    @classmethod
    def validate_live(cls, facts, args):
        if facts.get("device", {}).get("physical_uuid") != cls.physical_uuid:
            raise ValueError("transport-balance purpose requires its explicitly selected physical device")
        from masy import paired_transport_balance_wtw_wind
        paired_transport_balance_wtw_wind.require_release_pin()

    def profile_record(self):
        record = super().profile_record()
        here = Path(__file__).resolve().parent
        record.update(numerical_source_patch=migration.TRANSPORT_PATCH_ID,
            profile_sources={name: paired._read_regular(here / name, paired.MAX_INPUT_FILE_BYTES, keep=False)[0]
                             for name in _SOURCES})
        return record


class QualificationTransportBalanceWtwRun(TransportBalanceWtwRun):
    execution_purpose = "qualification"
    physical_uuid = QUALIFICATION_UUID


def _main(argv, runtime, run_type):
    from masy.triplet_current_terrain_runtime import CurrentTerrainCudaRuntimeContext
    return paired._main(argv, runtime=runtime, runtime_type=CurrentTerrainCudaRuntimeContext,
                        run_type=run_type, hydraulic_limiter_default=None)


def main(argv=None, *, runtime):
    return _main(argv, runtime, TransportBalanceWtwRun)


def qualification_main(argv=None, *, runtime):
    return _main(argv, runtime, QualificationTransportBalanceWtwRun)


def run(runtime, argv):
    return main(argv, runtime=runtime)
