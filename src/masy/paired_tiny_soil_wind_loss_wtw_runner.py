"""Explicit numerical continuation of the unchanged shallow wind-loss science.

Production and qualification have separate entrypoints and bound identities.
Migration is checkpoint-only; ordinary --restart-from remains exactly strict.
"""
from __future__ import annotations

from pathlib import Path

from masy import paired_restart as restart
from masy import paired_shallow_wind_loss_wtw_runner as original
from masy import paired_terrain_runner as paired

PROFILE = "masy.paired_tiny_soil_wind_loss_wtw_runner.cuda.v1"
INPUT_SCHEMA = original.INPUT_SCHEMA
SEQUENCE_SCHEMA = original.SEQUENCE_SCHEMA
EVENT_IDS = original.EVENT_IDS
PURPOSE_KEY = "numerical_source_migration_purpose"
PRODUCTION_UUID = "GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871"
QUALIFICATION_UUID = "GPU-b02858c1-29c3-9ea9-33b1-831c33f8cf75"
_SOURCES = (*original._SOURCES, "paired_tiny_soil_wind_loss_wtw_runner.py",
    "paired_tiny_soil_wind_loss_wtw_wind.py", "paired_source_migration.py")

if (restart.TINY_SOIL_WIND_LOSS_WTW_PROFILE, restart.SHALLOW_WIND_LOSS_WTW_INPUT_SCHEMA) != (PROFILE, INPUT_SCHEMA):
    raise ImportError("numerical runner and explicit restart family differ")


class TinySoilWindLossWtwRun(original.ShallowWindLossWtwRun):
    profile = PROFILE
    execution_purpose = "production"
    physical_uuid = PRODUCTION_UUID

    @staticmethod
    def wind_api(_legacy_limiter):
        from masy import paired_tiny_soil_wind_loss_wtw_wind
        return paired_tiny_soil_wind_loss_wtw_wind

    @staticmethod
    def configure_parser(parser):
        parser.add_argument("--migration")
        parser.add_argument("--migration-sha256")

    @classmethod
    def validate_arguments(cls, args):
        if (args.migration is None) != (args.migration_sha256 is None):
            raise ValueError("migration path requires its external SHA256")
        if args.migration is not None:
            if not args.checkpoint_only or any((args.restart_from, args.legacy_wind2_evidence, args.replay_reference)):
                raise ValueError("explicit migration is checkpoint-only and excludes restart/replay/legacy recovery")

    @classmethod
    def validate_live(cls, facts, args):
        if facts.get("device", {}).get("physical_uuid") != cls.physical_uuid:
            raise ValueError("numerical purpose requires its explicitly selected physical device")
        from masy.paired_tiny_soil_wind_loss_wtw_wind import SYRUP_PACKAGE_SHA256
        if type(SYRUP_PACKAGE_SHA256) is not str or len(SYRUP_PACKAGE_SHA256) != 64:
            raise RuntimeError("numerical-source release pin is not yet qualified")

    def restart_identity_fields(self):
        return {PURPOSE_KEY: self.execution_purpose}

    def profile_record(self):
        record = super().profile_record()
        here = Path(__file__).resolve().parent
        record.update(numerical_source_patch="tiny_soil_geometry_20261210",
            numerical_source_migration_purpose=self.execution_purpose,
            profile_sources={name: paired._read_regular(here / name, paired.MAX_INPUT_FILE_BYTES, keep=False)[0]
                             for name in _SOURCES})
        return record


class QualificationTinySoilWindLossWtwRun(TinySoilWindLossWtwRun):
    execution_purpose = "qualification"
    physical_uuid = QUALIFICATION_UUID


def _main(argv, runtime, run_type):
    from masy.triplet_current_terrain_runtime import CurrentTerrainCudaRuntimeContext
    return paired._main(argv, runtime=runtime, runtime_type=CurrentTerrainCudaRuntimeContext,
                        run_type=run_type, hydraulic_limiter_default=None)


def main(argv=None, *, runtime):
    return _main(argv, runtime, TinySoilWindLossWtwRun)


def qualification_main(argv=None, *, runtime):
    return _main(argv, runtime, QualificationTinySoilWindLossWtwRun)


def run(runtime, argv):
    return main(argv, runtime=runtime)
