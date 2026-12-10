"""Explicit shallow WTW policy for native NET wind-erosion water loss.

SYRUP integrates pre-wind layer moisture and owns every debit, receipt and
lifetime ledger update. Deposition adds no water. Existing floating survivor
semantics remain selected; water carried with sediment is DEFERRED.
"""
from __future__ import annotations

from pathlib import Path

from masy import paired_current_runner as current
from masy import paired_restart as restart
from masy import paired_shallow_wtw_runner as shallow
from masy import paired_terrain_runner as paired

PROFILE = "masy.paired_shallow_wind_loss_wtw_runner.cuda.v1"
INPUT_SCHEMA = paired.SHALLOW_WIND_LOSS_WTW_INPUT_SCHEMA
SEQUENCE_SCHEMA = paired.WTW_SEQUENCE_SCHEMA
EVENT_IDS = shallow.EVENT_IDS
_SOURCES = (*shallow._SOURCES, "paired_shallow_wind_loss_wtw_runner.py", "paired_shallow_wind_loss_wtw_wind.py")

if (restart.SHALLOW_WIND_LOSS_WTW_PROFILE, restart.SHALLOW_WIND_LOSS_WTW_INPUT_SCHEMA) != (PROFILE, INPUT_SCHEMA):
    raise ImportError("wind soil-water runner and restart family differ")


def validate_inputs(root, expected_sha256):
    selected = paired.validate_inputs(root, expected_sha256, schema=INPUT_SCHEMA)
    current.hydraulic_parameters(selected[1]["controls"]["hydraulics"])
    return selected


class ShallowWindLossWtwRun(shallow.ShallowWtwRun):
    profile = PROFILE
    validate_inputs = staticmethod(validate_inputs)

    @staticmethod
    def wind_api(_legacy_limiter):
        from masy import paired_shallow_wind_loss_wtw_wind
        return paired_shallow_wind_loss_wtw_wind

    def wind_boundary_kwargs(self, controls):
        mode = controls["wind_soil_water_policy"]
        paired.wind_soil_water_policy_record(mode)
        self.wind_soil_water_policy = mode
        return dict(soil_water_policy=mode)

    def wind_handoff_kwargs(self):
        mode = self.wind_soil_water_policy
        paired.wind_soil_water_policy_record(mode)
        return dict(soil_water_policy=mode)

    def water_cumulative(self, native_ledger):
        result = super().water_cumulative(native_ledger)
        try:
            loss = restart.audit_wind_erosion_loss(native_ledger, self.wind_soil_water_policy, self.winds, self.accepted)
        except restart.RestartError as exc:
            raise paired.PairedRunError("accounting", str(exc)) from None
        result.update(wind_erosion_loss_m3=loss, wind_soil_water_policy=self.wind_soil_water_policy)
        return result

    def profile_record(self):
        record = super().profile_record()
        mode = self.wind_soil_water_policy
        policy = paired.wind_soil_water_policy_record(mode)
        here = Path(__file__).resolve().parent
        record.update(input_schema=INPUT_SCHEMA,
            profile_sources={name: paired._read_regular(here / name, paired.MAX_INPUT_FILE_BYTES, keep=False)[0]
                             for name in _SOURCES},
            wind_soil_water_policy=mode, wind_soil_water_policy_record=policy,
            wind_soil_water_policy_sha256=restart.digest(restart.canonical(policy)))
        return record


def main(argv=None, *, runtime):
    from masy.triplet_current_terrain_runtime import CurrentTerrainCudaRuntimeContext
    return paired._main(argv, runtime=runtime, runtime_type=CurrentTerrainCudaRuntimeContext,
                        run_type=ShallowWindLossWtwRun, hydraulic_limiter_default=None)


def run(runtime, argv):
    return main(argv, runtime=runtime)
