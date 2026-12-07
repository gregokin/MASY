"""Bounded synthetic shallow-boundary CUDA check; no user landscape or forcing."""
from pathlib import Path
import argparse
import hashlib
import importlib
import json
import os
import sys

UUID = "GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capsule", required=True)
    ap.add_argument("--capsule-sha256", required=True)
    ap.add_argument("--lock", required=True)
    ap.add_argument("--lock-sha256", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    root = Path(args.capsule)
    body = (root / "manifest.json").read_bytes()
    assert hashlib.sha256(body).hexdigest() == args.capsule_sha256
    capsule = json.loads(body)
    for name, row in capsule["files"].items():
        p = root / "source" / name
        assert p.is_file() and not p.is_symlink() and not p.stat().st_mode & 0o222
        assert hashlib.sha256(p.read_bytes()).hexdigest() == row["sha256"]
    raw = Path(args.lock).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == args.lock_sha256
    lock = json.loads(raw)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == UUID
    sys.path[:0] = [str(root / "source/src"), *lock["sys_path_prefix"]]
    import numpy as np
    import cupy as cp
    from maple_syrup import floating_matrix_infiltration as fm
    from maple_syrup import floating_soil_layers as fl
    from maple_syrup import floating_soil_layers_cuda as fcu
    from maple_syrup import subsurface_cuda_floating as cf
    assert Path(fl.__file__).resolve().is_relative_to(root / "source/src")
    assert cp.cuda.runtime.getDeviceCount() == 1 and cp.cuda.Device().id == 0
    cp.get_default_memory_pool().set_limit(size=512 << 20)
    edges = np.array([0., .1, .2, .3])
    depth = np.resize(np.array([0., .05, .15, .3, .31]), 257)
    active = np.arange(depth.size) % 13 != 0
    count = 0
    for mode in ("constant", "tietjen_donor_depth"):
        for bottom in ("open", "closed", "open_through_base"):
            for theta in (.1, .35):
                def build(backend):
                    conv = cp.asarray if backend == "cuda" else np.asarray
                    extra = dict(diffusivity_m2_s=conv(np.array([1e-7, 2e-7]))) if mode == "constant" else dict(
                        diffusion_coefficient=.001, interface_conductivity_m_s=conv(np.array([1e-5, 2e-5])))
                    return fl.prepare_floating_column(edges, theta_residual=.05, theta_field_capacity=.2,
                        theta_saturation=.4, theta_evaporation_stress=.25, diffusion_mode=mode,
                        bottom_drainage=bottom, soil_depth_m=conv(depth), active_mask=conv(active),
                        cell_area_m2=.0625, backend=backend, **extra)
                cpu, gpu = build("numpy"), build("cuda")
                h = np.stack([fl.porous_thickness(cpu, k) for k in range(3)])
                water = theta * h
                water[:, ~active] = 9.
                states = [fl.floating_continued_state(cpu, water, 17.),
                          fl.floating_continued_state(gpu, cp.asarray(water), 17.)]
                a = fl.floating_step(cpu, states[0], 1., added_water_m=np.zeros_like(water),
                                     potential_evaporation_m_s=np.zeros(depth.size))
                b = fl.floating_step(gpu, states[1], 1., added_water_m=cp.zeros_like(states[1].water_m),
                                     potential_evaporation_m_s=cp.zeros(depth.size))
                for name in ("surface_return_m", "drainage_m", "percolation_m", "diffusion_m"):
                    np.testing.assert_allclose(cp.asnumpy(getattr(b, name)), getattr(a, name), rtol=2e-12, atol=1e-14)
                np.testing.assert_allclose(cp.asnumpy(b.state.water_m), a.state.water_m, rtol=2e-12, atol=1e-14)
                assert abs(b.budget.residual_m3) <= b.budget.bound_m3
                np.testing.assert_array_equal(cp.asnumpy(b.state.water_m)[:, ~active], water[:, ~active])
                for backend, col, state in (("numpy", cpu, states[0]), ("cuda", gpu, states[1])):
                    conv = cp.asarray if backend == "cuda" else np.asarray
                    op = fm.prepare_floating_matrix(col, conductivity_m_s=1e-5, suction_m=.1, vegetation_factor=1.)
                    history = fm.floating_matrix_history(op, wetting_m=.01, cumulative_intake_m=.02)
                    pool = np.full(depth.size, .01)
                    intake = fm.floating_matrix_step(op, conv(pool), conv(pool), conv(np.where(active, .001, 0.)), state, history, 1.)
                    host = cp.asnumpy if backend == "cuda" else np.asarray
                    bare = active & (depth == 0)
                    assert np.all(host(intake.intake_m)[bare] == 0)
                    np.testing.assert_array_equal(host(intake.surface_pool_m)[bare], pool[bare])
                new_depth = depth * .5
                new_depth[1::7] = 0.
                cpu2 = fl.floating_geometry_view(cpu, new_depth)
                gpu2 = fl.floating_geometry_view(gpu, cp.asarray(new_depth))
                a = fl.reconcile_floating(cpu, states[0], cpu2)
                b = fl.reconcile_floating(gpu, states[1], gpu2)
                for name in ("surface_return_m", "bottom_export_m", "percolation_m"):
                    np.testing.assert_allclose(cp.asnumpy(getattr(b, name)), getattr(a, name), rtol=0, atol=1e-15)
                np.testing.assert_allclose(cp.asnumpy(b.state.water_m), a.state.water_m, rtol=0, atol=1e-15)
                assert abs(b.receipt.residual_m3) <= b.receipt.bound_m3
                count += 1
    cp.cuda.Stream.null.synchronize()
    record = dict(complete=True, scope="synthetic component only; not a full coupled experiment or restart",
        cases=count, physical_uuid=UUID, visible_devices=1, cells=257,
        cpu_cuda_rtol=2e-12, cpu_cuda_atol=1e-14, reconciliation_atol=1e-15,
        exposed_bed_zero_infiltration=True, native_closure=True, kernel=cf.resident_provenance(),
        syrup_origin=str(fl.__file__), capsule_sha256=args.capsule_sha256,
        compiled_attributes={name: getattr(fcu.load_kernels(cp, 0), name).attributes
                             for name in ("resident_step", "resident_reconcile", "prepare")})
    Path(args.output).write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({k: record[k] for k in ("complete", "cases", "physical_uuid", "scope")}), flush=True)


if __name__ == "__main__":
    main()
