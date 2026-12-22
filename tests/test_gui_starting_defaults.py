"""Ready starting cases, draft-only profile changes and honest diagnostics."""
from pathlib import Path
import copy
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from masy.gui.documents import GuiError, MODES, parse, template
from masy.gui.native_child import explained_finding, native_error_fields
from masy.gui.service import Service
from masy.gui.starting_defaults import soil_defaults


class StartingInputsTests(unittest.TestCase):
    def test_each_mode_has_complete_compatible_input_sections(self):
        for mode in MODES:
            with self.subTest(mode=mode["id"]):
                docs = {name: parse(text) for name, text in template("New", mode["id"]).items()}
                case, water, plants = docs["case.yaml"], docs["water.yaml"], docs["leaf.yaml"]
                self.assertEqual(case["geometry"]["surface_edge_policy"], "closed")
                self.assertIsInstance(case["location"]["latitude_deg"], (int, float))
                layers = len(water["soil_layers"]["depth_edges_m"]) - 1
                self.assertEqual(plants["species_catalog"]["root_layers"], layers)
                self.assertEqual(len(water["initial_theta"]), layers)
                self.assertTrue(plants["population"]["species"])
                for species in plants["species_catalog"]["species"].values():
                    fractions = species["roots"]["layer_fractions"]
                    self.assertEqual(len(fractions), layers)
                    self.assertTrue(all(x > 0 for x in fractions))
                    self.assertAlmostEqual(sum(fractions), 1)
                if mode["id"] == "maple_syrup":
                    self.assertEqual(case["vegetation"]["source"], "none")

    def test_profiles_keep_distinct_properties_and_native_diffusion_units(self):
        jorn, moab = soil_defaults("jorn"), soil_defaults("moab")
        self.assertEqual(jorn["soil_layers"]["theta_field_capacity"], [0.1] * 3)
        self.assertNotEqual(moab["soil_layers"]["theta_field_capacity"], [0.1] * 3)
        self.assertEqual(jorn["soil_layers"]["theta_evaporation_stress"], 0.30255)
        self.assertEqual(moab["soil_layers"]["theta_evaporation_stress"], 0.2017)
        for profile in (jorn, moab):
            self.assertEqual(profile["soil_layers"]["diffusion_mode"], "tietjen_donor_depth")
            self.assertEqual(len(profile["soil_layers"]["interface_conductivity_m_s"]), 2)
            self.assertNotIn("diffusivity_m2_s", profile["soil_layers"])
            self.assertEqual(profile["initial_theta"], profile["soil_layers"]["theta_field_capacity"])
        jorn["soil_layers"]["theta_field_capacity"][0] = 0.9
        self.assertEqual(soil_defaults("jorn")["soil_layers"]["theta_field_capacity"][0], 0.1)


class ProfileWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.service = Service(Path(self.temp.name) / "library", {}, [self.temp.name])

    def test_profile_changes_only_the_draft_water_settings(self):
        c = self.service.store.create("Saved", "msl")
        before = copy.deepcopy(c)
        files = dict(c["files"])
        files["model.yaml"] += "# keep this exact comment\n"
        answer = self.service.dispatch("POST", "/api/editor/soil-preset", {"files": files, "preset": "moab"})
        self.assertEqual(self.service.store.get(c["id"]), before)
        self.assertEqual(answer["files"]["model.yaml"], files["model.yaml"])
        for name in set(files) - {"water.yaml"}:
            self.assertEqual(answer["files"][name], files[name])
        self.assertEqual(parse(answer["files"]["water.yaml"]), soil_defaults("moab"))
        self.assertEqual(files["water.yaml"], c["files"]["water.yaml"])

    def test_profile_choices_need_no_source_labels_or_wizard(self):
        choices = self.service.dispatch("GET", "/api/starter-soils", {})
        self.assertEqual(choices, {"profiles": [{"id": "jorn", "label": "Jornada"}, {"id": "moab", "label": "Moab"}]})

    def test_bad_profile_and_bad_yaml_refuse_without_mutation(self):
        c = self.service.store.create("Untouched", "msl")
        for value in ("unknown", None, ["jorn"]):
            with self.subTest(preset=value), self.assertRaises(GuiError):
                self.service.dispatch("POST", "/api/editor/soil-preset", {"files": c["files"], "preset": value})
        files = dict(c["files"], **{"water.yaml": "soil_layers: {}\nsoil_layers: {}\n"})
        with self.assertRaises(GuiError):
            self.service.dispatch("POST", "/api/editor/soil-preset", {"files": files, "preset": "jorn"})
        self.assertEqual(self.service.store.get(c["id"]), c)


class NativeFindingTests(unittest.TestCase):
    def test_boundary_refusal_points_to_both_conflicting_controls(self):
        message = "fixed_base.planar: boundary_y is periodic but the planar base's elevation changes along y"
        f = explained_finding("error", "case.yaml", message)
        self.assertEqual(f["message"], message)
        self.assertIn("case.yaml.geometry.boundary_y", f["related_fields"])
        self.assertIn("case.yaml.fixed_base.planar.angle_deg", f["related_fields"])
        self.assertIn("terrain_preview", f["blocking_for"])

    def test_growth_latitude_and_soil_errors_do_not_claim_to_block_terrain(self):
        for field, message in [("case.yaml.location.latitude_deg", "Growing-plant cases require explicit MAPLE case latitude."),
                               ("water.yaml", "soil_layers() missing 1 required positional argument: 'depth_edges_m'")]:
            f = explained_finding("error", field, message)
            self.assertEqual(f["blocking_for"], ["case_validation"])
            self.assertTrue(f["explanation"])
            if field == "water.yaml":
                self.assertEqual(f["field"], "water.yaml.soil_layers.depth_edges_m")

    def test_geometry_and_wind_paths_are_routed_from_native_messages(self):
        self.assertEqual(native_error_fields("geometry.nx must be positive"), ["case.yaml.geometry.nx"])
        self.assertEqual(native_error_fields("wind_forcing.blocks[0].shear_velocity_m_s must be nonnegative"),
                         ["wind.yaml.wind_forcing.blocks.0.shear_velocity_m_s"])
        self.assertEqual(native_error_fields("numerics.mass_resolution_kg must be positive"),
                         ["model.yaml.numerics.mass_resolution_kg"])
        self.assertEqual(native_error_fields("seed_seconds must be positive"), [])
        self.assertEqual(native_error_fields("particle_transport.hop_distance_by_class has unknown grain classes"),
                         ["model.yaml.particle_transport.hop_distance_by_class"])

    def test_both_axes_and_initial_water_are_identified(self):
        f = explained_finding("error", "case.yaml", "fixed_base.planar: boundary_x is periodic; boundary_y is periodic")
        self.assertIn("case.yaml.geometry.boundary_x", f["related_fields"])
        self.assertIn("case.yaml.geometry.boundary_y", f["related_fields"])
        f = explained_finding("error", "water.yaml", "theta_by_layer must lie within [0, theta_saturation]")
        self.assertEqual(f["field"], "water.yaml.initial_theta")
        f = explained_finding("error", "case.yaml", "location.latitude_deg must lie in [-90, 90]")
        self.assertNotIn("Growing", f["explanation"])

    def test_unknown_native_error_keeps_the_native_text(self):
        f = explained_finding("error", "case.yaml", "new upstream refusal")
        self.assertEqual(f["message"], "new upstream refusal")
        self.assertNotIn("suggestions", f)


if __name__ == "__main__":
    unittest.main()
