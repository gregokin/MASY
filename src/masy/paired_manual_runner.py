"""Native manual/calibrated wind parameters on the separately qualified source pair.

The unchanged coordinator binds complete native case/configuration identity into
accepted-boundary restart; manual values never acquire fitted provenance.
"""
from masy import paired_current_runner as current
from masy import paired_terrain_runner as paired

PROFILE = "masy.paired_terrain_runner.manual_20261205.cuda.v1"
INPUT_SCHEMA = current.INPUT_SCHEMA
hydraulic_parameters = current.hydraulic_parameters
validate_inputs = current.validate_inputs


def wind_api(_legacy_limiter):
    from masy import paired_manual_wind
    return paired_manual_wind


class ManualRun(current.CurrentRun):
    profile = PROFILE
    wind_api = staticmethod(wind_api)

    def parameter_identity(self, config):
        from masy.paired_manual_wind import parameter_identity
        return parameter_identity(config)


def main(argv=None, *, runtime):
    from masy.triplet_manual_terrain_runtime import ManualTerrainCudaRuntimeContext
    return paired._main(argv, runtime=runtime, runtime_type=ManualTerrainCudaRuntimeContext,
        run_type=ManualRun, hydraulic_limiter_default=None)
