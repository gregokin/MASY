"""Explicit current-source paired runner with native hydraulic parameter controls.

Historical paired profiles keep their source pins, input schema and limiter.
This profile reuses the same coordinator and native wind/water authorities.
"""
from __future__ import annotations

from masy import paired_terrain_runner as paired

PROFILE = "masy.paired_terrain_runner.current_20261203.cuda.v1"
INPUT_SCHEMA = paired.CURRENT_INPUT_SCHEMA


def hydraulic_parameters(raw):
    if raw.get("kind") == "method5":
        raise paired.PairedRunError("unsupported_hydraulics",
            "Method 5's native D4 graph does not consume this profile's frozen per-face exterior elevations; "
            "use its upstream verified-Plot-1 runner. This paired profile supports local_inertial and implicit_pressure.")
    from maple_syrup.pond_experiment import hydraulic_from_parameters
    return hydraulic_from_parameters(raw)


def validate_inputs(root, expected_sha256):
    selected = paired.validate_inputs(root, expected_sha256, schema=INPUT_SCHEMA)
    hydraulic_parameters(selected[1]["controls"]["hydraulics"])
    return selected


def wind_api(_legacy_limiter):
    from masy import paired_current_wind
    return paired_current_wind


class CurrentRun(paired._Run):
    profile = PROFILE
    validate_inputs = staticmethod(validate_inputs)
    wind_api = staticmethod(wind_api)

    def hydraulic_control(self, controls):
        control, self.hydraulic_parameters = hydraulic_parameters(controls["hydraulics"])
        return control


def main(argv=None, *, runtime):
    from masy.triplet_current_terrain_runtime import CurrentTerrainCudaRuntimeContext
    return paired._main(argv, runtime=runtime, runtime_type=CurrentTerrainCudaRuntimeContext,
        run_type=CurrentRun, hydraulic_limiter_default=None)
