"""Native parameter and restart-identity checks; no physical model run."""
from pathlib import Path
from dataclasses import asdict
from types import SimpleNamespace
import importlib.util
import unittest

import numpy as np
from maple_syrup.pond_event import PondCompletionPolicy


def source(name):
    path = Path(__file__).with_name(name + ".py")
    spec = importlib.util.spec_from_file_location(name + "_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


policy = source("completion_policy")
worker = source("worker")
launcher = source("launch_case")
PLAN = "1" * 64


class Base:
    def restart_identity_fields(self):
        return {"numerical_source_migration_purpose": "production"}

    def profile_record(self):
        return {"base": True}

    def progress(self, **extra):
        return extra


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.array([[True, False, True], [True, True, False]])
        self.geometry = SimpleNamespace(nx=3, ny=2, dx_m=0.25, dy_m=0.25)
        self.base = PondCompletionPolicy(hold_s=1.0, max_depth_change_m=1e-4,
            max_unit_discharge_m2_s=1e-3, deposit_mobile_at_flow_end=True)

    def test_actual_native_policy_and_active_area_preserve_other_fields(self):
        new, record = policy.build(self.base, self.mask, self.geometry, plan_sha256=PLAN)
        self.assertEqual(record["n_active"], 4)
        self.assertEqual(record["active_area_m2"], 0.25)
        self.assertEqual(new.max_depth_m, 1e-4)
        self.assertAlmostEqual(new.surface_volume_m3 / 0.25, 1e-4 / 300, places=20)
        for name, value in asdict(self.base).items():
            if name not in ("max_depth_m", "surface_volume_m3"):
                self.assertEqual(getattr(new, name), value)
        self.assertEqual(self.base.max_depth_m, 1e-8)

    def test_zero_excess_dry_cells_still_belong_to_active_area(self):
        # No water payload is consulted: all active cells enter the denominator.
        _, first = policy.build(self.base, self.mask, self.geometry, plan_sha256=PLAN)
        _, second = policy.build(self.base, np.ones_like(self.mask), self.geometry, plan_sha256=PLAN)
        self.assertEqual(second["n_active"], 6)
        self.assertEqual(second["active_area_m2"] / first["active_area_m2"], 1.5)

    def test_non_square_and_non_native_footprints_fail_closed(self):
        g = SimpleNamespace(nx=3, ny=2, dx_m=0.25, dy_m=0.5)
        for mask, geometry in [(self.mask, g), (self.mask.astype(float), self.geometry),
                               (np.zeros_like(self.mask), self.geometry)]:
            with self.subTest(mask=mask.dtype, geometry=geometry), self.assertRaises(ValueError):
                policy.build(self.base, mask, geometry, plan_sha256=PLAN)

    def test_reapplication_is_refused(self):
        new, _ = policy.build(self.base, self.mask, self.geometry, plan_sha256=PLAN)
        with self.assertRaises(ValueError):
            policy.build(new, self.mask, self.geometry, plan_sha256=PLAN)

    def instance(self, stage):
        cls = worker.run_type(Base, policy, PLAN, stage)
        run = object.__new__(cls)
        run.completion_revision = None
        run.mask, run.context = self.mask, SimpleNamespace(geometry=self.geometry)
        run.completion = self.base
        return run

    def test_transition_loads_original_policy_before_explicit_rekey(self):
        run = self.instance("migration")
        self.assertIs(run.completion, self.base)
        self.assertNotIn(worker.IDENTITY_KEY, run.restart_identity_fields())
        policy.apply(run, PLAN)
        self.assertEqual(run.completion.max_depth_m, 1e-4)

    def test_ordinary_restore_binds_new_policy_before_identity_check(self):
        run = self.instance("run")
        fields = run.restart_identity_fields()
        self.assertEqual(fields[worker.IDENTITY_KEY], run.completion_revision)
        self.assertEqual(run.completion.max_depth_m, 1e-4)
        self.assertEqual(fields["numerical_source_migration_purpose"], "production")
        self.assertEqual(run.profile_record()[worker.IDENTITY_KEY], fields[worker.IDENTITY_KEY])
        self.assertEqual(run.progress(quiet_ready=False)[worker.IDENTITY_KEY], fields[worker.IDENTITY_KEY])

    def test_actual_topology_area_must_match(self):
        run = self.instance("run")
        run.original_topology = SimpleNamespace(active=self.mask.copy(), dx_m=0.25)
        policy.check_topology(run)
        run.original_topology.active[0, 1] = True
        with self.assertRaises(ValueError):
            policy.check_topology(run)

    def test_transport_refuses_unprepared_or_checkpoint_only_stages(self):
        for stage in ["migration", "preflight", "run"]:
            run = self.instance(stage)
            run.completion_prepare_verified = False
            with self.subTest(stage=stage), self.assertRaises(ValueError):
                run.water("water_1")
            with self.subTest(stage=stage), self.assertRaises(ValueError):
                run.wind_event("wind_2")

    def test_native_scope_has_exact_checkpoint_only_flag(self):
        plan = dict(inputs=dict(path="/inputs", sha256="2" * 64))
        spec = dict(run_dir="/output", restart_checkpoint=dict(path="/old", sha256="3" * 64), stage="migration")
        self.assertEqual(launcher.native_args(spec, plan).count("--checkpoint-only"), 1)
        spec["stage"] = "preflight"
        self.assertEqual(launcher.native_args(spec, plan).count("--checkpoint-only"), 1)
        spec["stage"] = "run"
        self.assertNotIn("--checkpoint-only", launcher.native_args(spec, plan))

    def test_encoded_policy_thresholds_are_read_without_relaxing_native_codec(self):
        self.assertEqual(launcher.encoded_real({"float_hex": (1e-4).hex()}), 1e-4)
        self.assertEqual(launcher.encoded_real({"float_hex": (1e-4 / 300).hex()}), 1e-4 / 300)
        for invalid in [1e-4, {"float_hex": "nan"}, {"float_hex": "0.0001"}]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                launcher.encoded_real(invalid)


if __name__ == "__main__":
    unittest.main()
