"""Explicit current committed-source execution; historical profiles stay pinned.

The physical event coordinators, native accounting and completion rules are
reused. This module selects the new source pair and preserves native reduced
parameter identities alongside optional native wind soil-water policy.
"""
from __future__ import annotations

from pathlib import Path

from masy import paired_current_runner as current
from masy import paired_manual_wind as manual
from masy import paired_restart as restart
from masy import paired_shallow_wind_loss_wtw_runner as loss
from masy import paired_terrain_runner as paired
from masy import paired_wtw_runner as wtw

PROFILE = "masy.paired_latest_runner.cuda.v1"
WTW_PROFILE = "masy.paired_latest_wtw_runner.cuda.v1"
SHALLOW_PROFILE = "masy.paired_latest_shallow_wtw_runner.cuda.v1"


def _validate(root, expected_sha256, schema):
    selected = paired.validate_inputs(root, expected_sha256, schema=schema)
    folder, manifest, _digest = selected
    current.hydraulic_parameters(manifest["controls"]["hydraulics"])
    # Optional exported MSL controls are real hashed wrapper inputs, never a
    # silently ignored override of the separately authored runtime manifest.
    reference = "case/coupling.yaml"
    if reference in manifest["files"]:
        from masy.coupling_controls import CouplingControlsError, parse_coupling_controls_text
        _sha, _size, raw = paired._read_regular(folder / reference, paired.MAX_INPUT_FILE_BYTES, keep=True)
        if _sha != manifest["files"][reference]:
            raise paired.PairedRunError("input", "MSL coupling settings changed during admission")
        try:
            controls = parse_coupling_controls_text(raw.decode("utf-8"))
        except (CouplingControlsError, UnicodeError) as exc:
            raise paired.PairedRunError("input", str(exc)) from None
        mode = controls.wind_soil_water_policy
        if mode != manifest["controls"].get("wind_soil_water_policy", "preserve"):
            raise paired.PairedRunError("input", "MSL and runtime wind soil-water policies differ")
        if mode != "preserve" and schema != paired.SHALLOW_WIND_LOSS_WTW_INPUT_SCHEMA:
            raise paired.PairedRunError("input", "wind erosion water loss requires the explicit shallow WTW profile")
    elif (folder / reference).exists() or (folder / reference).is_symlink():
        raise paired.PairedRunError("input", "MSL coupling settings must be declared and hashed")
    return selected


class _LatestParameters:
    @staticmethod
    def wind_api(_legacy_limiter):
        from masy import paired_latest_wind
        return paired_latest_wind

    def parameter_identity(self, config):
        return manual.parameter_identity(config)

    def profile_record(self):
        parent = getattr(super(), "profile_record", None)
        record = parent() if parent is not None else {"profile": self.profile}
        here = Path(__file__).resolve().parent
        record["latest_source_files"] = {
            name: paired._read_regular(here / name, paired.MAX_INPUT_FILE_BYTES, keep=False)[0]
            for name in ("paired_latest_runner.py", "paired_latest_wind.py", "coupling_controls.py")}
        record["inherited_profile_sources_role"] = "Base coordinator dependencies; active wind adapter is paired_latest_wind.py in latest_source_files."
        return record

    def supplemental_profile_record(self):
        return self.profile_record()


class LatestRun(_LatestParameters, current.CurrentRun):
    profile = PROFILE
    validate_inputs = staticmethod(lambda root, sha: _validate(root, sha, paired.CURRENT_INPUT_SCHEMA))


class LatestWtwRun(_LatestParameters, wtw.WtwRun):
    profile = WTW_PROFILE
    validate_inputs = staticmethod(lambda root, sha: _validate(root, sha, paired.WTW_INPUT_SCHEMA))


class LatestShallowWtwRun(_LatestParameters, loss.ShallowWindLossWtwRun):
    profile = SHALLOW_PROFILE
    validate_inputs = staticmethod(lambda root, sha: _validate(root, sha, paired.SHALLOW_WIND_LOSS_WTW_INPUT_SCHEMA))


def _main(argv, runtime, run_type):
    from masy.triplet_latest_terrain_runtime import LatestTerrainCudaRuntimeContext
    return paired._main(argv, runtime=runtime, runtime_type=LatestTerrainCudaRuntimeContext,
                        run_type=run_type, hydraulic_limiter_default=None)


def main(argv=None, *, runtime):
    return _main(argv, runtime, LatestRun)


def main_wtw(argv=None, *, runtime):
    return _main(argv, runtime, LatestWtwRun)


def main_shallow(argv=None, *, runtime):
    return _main(argv, runtime, LatestShallowWtwRun)
