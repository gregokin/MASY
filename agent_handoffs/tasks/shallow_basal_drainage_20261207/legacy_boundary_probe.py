"""Synthetic legacy-boundary fingerprint, run unchanged against both sources."""
from dataclasses import fields
import hashlib
import json

import numpy as np
from maple_syrup import floating_soil_layers as fl
from maple_syrup import native_floating_soil as nfs


def digest(a):
    a = np.ascontiguousarray(a)
    return dict(dtype=str(a.dtype), shape=list(a.shape), sha256=hashlib.sha256(a.tobytes()).hexdigest())


def main():
    result = {}
    edges = np.array([0., .1, .2, .3])
    depth = np.array([0., .05, .15, .3, .31, .05])
    active = np.array([True, True, True, True, True, False])
    for backend in ("numpy", "numba"):
        for mode in ("constant", "tietjen_donor_depth"):
            for bottom in ("open", "closed"):
                extra = dict(diffusivity_m2_s=np.array([1e-7, 2e-7])) if mode == "constant" else dict(
                    interface_conductivity_m_s=np.array([1e-5, 2e-5]), diffusion_coefficient=.001)
                col = fl.prepare_floating_column(edges, theta_residual=.05, theta_field_capacity=.2,
                    theta_saturation=.4, theta_evaporation_stress=.25, diffusion_mode=mode,
                    bottom_drainage=bottom, soil_depth_m=depth, active_mask=active,
                    cell_area_m2=.0625, backend=backend, **extra)
                h = np.stack([fl.porous_thickness(col, k) for k in range(3)])
                water = h * np.random.default_rng(731).uniform(.06, .39, h.shape)
                water[:, ~active] = 9.
                state = fl.floating_continued_state(col, water, 17.)
                steps = []
                for dt in (0., 1., 86400.):
                    step = fl.floating_step(col, state, dt, added_water_m=np.zeros_like(water),
                        potential_evaporation_m_s=np.array([0., 1e-8, 2e-8, 1e-8, 0., 0.]))
                    steps.append({name: digest(getattr(step, name)) for name in (
                        "surface_return_m", "drainage_m", "evaporation_m", "evaporation_unmet_m", "percolation_m", "diffusion_m")}
                        | {"water": digest(step.state.water_m), "time": step.state.t_s.hex()})
                view = fl.floating_geometry_view(col, depth * .5)
                rec = fl.reconcile_floating(col, state, view)
                result[f"{backend}/{mode}/{bottom}"] = dict(column_sha256=col.sha256, steps=steps,
                    reconcile={name: digest(getattr(rec, name)) for name in (
                        "surface_return_m", "bottom_export_m", "percolation_m")}
                        | {"water": digest(rec.state.water_m), "time": rec.state.t_s.hex()})
    for bottom in ("open", "closed"):
        cfg = nfs.native_floating_config(layer_thickness_m=(.1, .1, .1),
            grain_texture=np.tile([1., 0., 0.], (4, 1)), organic_matter_percent=np.zeros(3),
            bulk_density_kg_m3=1250., latent_theta_field_capacity=np.full(3, .2),
            latent_theta_saturation=np.full(3, .4), theta_residual=.05, theta_evaporation_stress=.25,
            diffusivity_m2_s=np.zeros(2), bottom_drainage=bottom, matrix_conductivity_m_s=1e-5,
            matrix_suction_m=.1, matrix_vegetation_factor=1., initial_wetting_m=0., initial_cumulative_intake_m=0.)
        result["native_config/" + bottom] = cfg.sha256
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
