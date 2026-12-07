"""Shallow-cover input/restart isolation. Native hydrology is qualified separately."""
import hashlib
from fractions import Fraction
import json
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from masy import paired_restart as restart
from masy import paired_shallow_wtw_runner as shallow
from masy import paired_terrain_runner as paired
from masy import paired_wtw_runner as full
from test_paired_wtw import write_inputs, wtw_envelope


def inputs(root, policy=None):
    root, _ = write_inputs(root, schema=shallow.INPUT_SCHEMA)
    path = root / "input_manifest.json"
    value = json.loads(path.read_text())
    value["controls"]["soil"] = dict(paired.SHALLOW_SOIL_CONTROLS) if policy is None else policy
    raw = json.dumps(value).encode()
    path.write_bytes(raw)
    return root, hashlib.sha256(raw).hexdigest()


class ShallowInputTests(unittest.TestCase):
    def test_shallow_policy_is_required_and_full_soil_profile_refuses_it(self):
        with TemporaryDirectory() as tmp:
            root, sha = inputs(tmp)
            selected = shallow.validate_inputs(root, sha)
            self.assertEqual(selected[1]["controls"]["soil"], paired.SHALLOW_SOIL_CONTROLS)
            with self.assertRaises(paired.PairedRunError):
                full.validate_inputs(root, sha)
            raw = json.loads((root / "input_manifest.json").read_text())
            del raw["controls"]["soil"]
            body = json.dumps(raw).encode()
            (root / "input_manifest.json").write_bytes(body)
            with self.assertRaises(paired.PairedRunError):
                shallow.validate_inputs(root, hashlib.sha256(body).hexdigest())

    def test_changed_or_undeclared_laws_are_refused(self):
        for field, wrong in (("diffusion_mode", "tietjen_donor_depth"),
                             ("bottom_drainage", "open"), ("exposed_bed_infiltration", "positive")):
            with self.subTest(field=field), TemporaryDirectory() as tmp:
                policy = dict(paired.SHALLOW_SOIL_CONTROLS, **{field: wrong})
                root, sha = inputs(tmp, policy)
                with self.assertRaises(paired.PairedRunError):
                    shallow.validate_inputs(root, sha)


class ShallowRestartTests(unittest.TestCase):
    def envelope(self, cursor):
        value = wtw_envelope(cursor)
        value["identity"].update(profile=shallow.PROFILE, input_schema=shallow.INPUT_SCHEMA,
                                 soil_policy=dict(paired.SHALLOW_SOIL_CONTROLS))
        return value

    def test_all_three_accepted_prefixes_and_final_cursor(self):
        for cursor in range(4):
            value = self.envelope(cursor)
            self.assertEqual(restart.schedule_events(value), shallow.EVENT_IDS)
            restart.check_schedule(value, value["setup"]["sequence"])
        self.assertEqual(self.envelope(3)["next_event_index"], len(shallow.EVENT_IDS))

    def test_cross_family_and_missing_policy_are_refused(self):
        for key, wrong in (("profile", full.PROFILE), ("input_schema", full.INPUT_SCHEMA), ("soil_policy", {})):
            with self.subTest(key=key):
                value = self.envelope(2)
                value["identity"][key] = wrong
                with self.assertRaises(restart.RestartError):
                    restart.schedule_events(value)


class ShallowDepthAdmissionTests(unittest.TestCase):
    def test_actual_partial_and_bare_depths_are_accepted_only_by_shallow_profile(self):
        run = object.__new__(shallow.ShallowWtwRun)
        run.mask = np.array([[True, True, True, False]])
        depth = np.array([0.0, 0.05, 0.15, -9999.0])
        run.validate_water_soil_depth(depth)
        historical = object.__new__(paired._Run)
        historical.mask = run.mask
        with self.assertRaises(paired.PairedRunError):
            historical.validate_water_soil_depth(depth)
        for wrong in (np.array([0.0, -0.01, 0.15, 0.0]), np.array([0.0, float("nan"), 0.15, 0.0])):
            with self.assertRaises(paired.PairedRunError):
                run.validate_water_soil_depth(wrong)

    def test_initial_owner_must_carry_the_new_native_policy(self):
        run = object.__new__(shallow.ShallowWtwRun)
        mask = np.array([[True, True]])
        owner = SimpleNamespace(depth_m=np.array([0.05, 0.0]),
            config=SimpleNamespace(bottom_drainage="open_through_base"),
            column=SimpleNamespace(bottom_drainage="open_through_base", diffusion_mode="constant"))
        run.validate_initial_soil_depth(owner, mask)
        owner.column.bottom_drainage = "open"
        with self.assertRaises(paired.PairedRunError):
            run.validate_initial_soil_depth(owner, mask)


class BasalWaterReportingTests(unittest.TestCase):
    def test_native_geometry_loss_is_reported_once_without_becoming_storm_drainage(self):
        run = object.__new__(shallow.ShallowWtwRun)
        run.rain_m3, run.drainage_m3, run.export_m3 = 4.0, .5, .25
        run.water_export_exact, run.sediment_export_exact = Fraction(1, 4), [Fraction(1, 8)]
        ledger = dict(drainage_m3=.5, bottom_export_m3=.125)
        result = run.water_cumulative(ledger)
        self.assertEqual((result["drainage_m3"], result["geometry_change_bottom_export_m3"],
                          result["total_bottom_water_export_m3"]), (.5, .125, .625))
        self.assertEqual(run.water_cumulative(ledger), result)
        self.assertEqual(ledger, dict(drainage_m3=.5, bottom_export_m3=.125))
        old = paired._Run.water_cumulative(run, ledger)
        self.assertNotIn("total_bottom_water_export_m3", old)
        self.assertEqual(old["drainage_m3"], .5)
        with self.assertRaises(paired.PairedRunError):
            run.water_cumulative(dict(drainage_m3=.25, bottom_export_m3=.125))


if __name__ == "__main__":
    unittest.main()
