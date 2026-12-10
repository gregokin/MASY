"""Explicit shallow-cover wind -> water -> wind experiment.

Native SYRUP owns actual porous storage, zero infiltration on exposed base and
gravity drainage through covered base. The fixed diffusion coefficients are the
same nominal equal-layer mapping as the full-soil profile, an explicitly selected
experimental approximation for partial layers. No hydrology is implemented here.
"""
from __future__ import annotations

import math
from pathlib import Path

from masy import paired_current_runner as current
from masy import paired_restart as restart
from masy import paired_terrain_runner as paired
from masy import paired_wtw_runner as wtw

PROFILE = "masy.paired_shallow_wtw_runner.cuda.v1"
INPUT_SCHEMA = paired.SHALLOW_WTW_INPUT_SCHEMA
SEQUENCE_SCHEMA = paired.WTW_SEQUENCE_SCHEMA
EVENT_IDS = wtw.EVENT_IDS
_SOURCES = ("paired_shallow_wtw_runner.py", "paired_shallow_wtw_wind.py", "paired_wtw_runner.py", "paired_current_runner.py",
            "paired_restart.py", "paired_terrain_runner.py")

if (restart.SHALLOW_WTW_PROFILE, restart.SHALLOW_WTW_INPUT_SCHEMA) != (PROFILE, INPUT_SCHEMA):
    raise ImportError("shallow-cover runner and restart family differ")


def validate_inputs(root, expected_sha256):
    selected = paired.validate_inputs(root, expected_sha256, schema=INPUT_SCHEMA)
    current.hydraulic_parameters(selected[1]["controls"]["hydraulics"])
    return selected


class ShallowWtwRun(wtw.WtwRun):
    profile = PROFILE
    validate_inputs = staticmethod(validate_inputs)

    @staticmethod
    def wind_api(_legacy_limiter):
        from masy import paired_shallow_wtw_wind
        return paired_shallow_wtw_wind

    def soil_configuration(self, root, context, n_cells):
        config, reference_law, reference = paired.native_soil_config(
            root, context, n_cells, bottom_drainage=paired.SHALLOW_SOIL_CONTROLS["bottom_drainage"])
        if config.bottom_drainage != "open_through_base":
            raise paired.PairedRunError("soil", "native shallow basal drainage was not selected")
        # The source law calculates fixed coefficients; it does not describe the
        # actual partial-column diffusion mode. Record both without equating them.
        law = dict(native_diffusion_mode="constant", coefficient_mapping=reference_law,
                   partial_layer_equivalence=False, actual_storage="native_actual_porous_thickness",
                   policy=dict(paired.SHALLOW_SOIL_CONTROLS))
        return config, law, reference

    @staticmethod
    def _check_depth(depth, mask):
        import numpy as np
        if (type(depth) is not np.ndarray or depth.shape != (mask.size,)
                or depth.dtype.kind != "f" or not np.all(np.isfinite(depth[mask.reshape(-1)]))
                or np.any(depth[mask.reshape(-1)] < 0.0)):
            raise paired.PairedRunError("soil", "native shallow soil depth must be finite and nonnegative on active cells")

    def validate_initial_soil_depth(self, owner, mask):
        self._check_depth(owner.depth_m, mask)
        if (owner.config.bottom_drainage != "open_through_base"
                or owner.column.bottom_drainage != "open_through_base" or owner.column.diffusion_mode != "constant"):
            raise paired.PairedRunError("soil", "native shallow soil owner does not implement the declared policy")

    def validate_water_soil_depth(self, depth):
        self._check_depth(depth, self.mask)

    def inspect_finalized_wind(self, finalized, event_id):
        """Retain the actual postwind bed before soil reconciliation can refuse.

        These bounded native holders are for local diagnosis, never a portable
        combined restart. The native irregular/fixed-base codec is not bypassed.
        """
        import json
        import numpy as np
        from maple.core.backend import to_host
        from masy.gpu_contract import leaves
        rows = leaves(finalized.candidate.state, "bed")
        need = sum(int(a.nbytes) for _, a in rows)
        if self.diagnostic_bytes + need > paired.MAX_DIAGNOSTIC_BYTES:
            raise paired.PairedRunError("diagnostic", "finalized wind inspection exceeds its explicit byte budget")
        self.policy.admit(self.held_host() + 2 * need + (16 << 20), 1 << 20,
                          "bounded finalized shallow wind inspection")
        path = self.out / f"wind_candidate_{event_id}_LOCAL_ONLY.npz"
        arrays = {name.replace(".", "__"): np.asarray(to_host(a)) for name, a in rows}
        with path.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
        del arrays
        self.diagnostic_bytes += need
        sha, size, _ = paired._read_regular(path, paired.MAX_DIAGNOSTIC_BYTES, keep=False)
        record = dict(file=path.name, sha256=sha, bytes=size, event_id=event_id,
            time_s_hex=float(finalized.candidate.end_s).hex(), combined_restart=False,
            inspection_only=True, scope="actual finalized native wind bed before water handoff; no codec/restart claim",
            previous_accepted_checkpoint=json.loads((self.out / "last_checkpoint.json").read_text()),
            profile=self.profile, profile_record=self.profile_record())
        paired._write_json(path.with_suffix(".json"), record)
        self.diagnostics.append(dict(label=f"finalized_{event_id}", **record))

    def water_cumulative(self, native_ledger):
        result = super().water_cumulative(native_ledger)
        # The native lifecycle owns geometry-change exports, including wind
        # handoffs. Read its persisted total; never debit it or replay receipts.
        geometry = float(native_ledger["bottom_export_m3"])
        drainage = float(native_ledger["drainage_m3"])
        if (not math.isfinite(geometry) or geometry < 0.0 or not math.isfinite(drainage) or drainage < 0.0
                or drainage.hex() != self.drainage_m3.hex()):
            raise paired.PairedRunError("accounting", "native basal water accounting differs from the accepted ledger")
        result.update(geometry_change_bottom_export_m3=geometry,
                      total_bottom_water_export_m3=drainage + geometry)
        return result

    def profile_record(self):
        record = super().profile_record()
        here = Path(__file__).resolve().parent
        record["profile_sources"] = {
            name: paired._read_regular(here / name, paired.MAX_INPUT_FILE_BYTES, keep=False)[0] for name in _SOURCES}
        record["soil_policy"] = dict(paired.SHALLOW_SOIL_CONTROLS)
        record["partial_layer_diffusion_equivalence"] = False
        return record


def main(argv=None, *, runtime):
    from masy.triplet_current_terrain_runtime import CurrentTerrainCudaRuntimeContext
    return paired._main(argv, runtime=runtime, runtime_type=CurrentTerrainCudaRuntimeContext,
                        run_type=ShallowWtwRun, hydraulic_limiter_default=None)


def run(runtime, argv):
    return main(argv, runtime=runtime)
