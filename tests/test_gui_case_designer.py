"""Persistence, API boundaries and native authoring integration (no transport)."""
from pathlib import Path
import base64
import concurrent.futures
import copy
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from masy.gui.documents import GuiError, MODES, parse, render_edits
from masy.gui.service import Service

ROOTS = {"maple": os.environ.get("MSL_TEST_MAPLE_ROOT", "/home/okin/MAPLE"), "syrup": os.environ.get("MSL_TEST_SYRUP_ROOT", "/home/okin/SYRUP"), "leaf": os.environ.get("MSL_TEST_LEAF_ROOT", "/home/okin/LEAF")}

# Fixture native capabilities (metadata only) so library tests stay hermetic.
ACTIVATION_CAPS = {"manual_parameters": True, "native_validation": True, "details": ["fixture"],
                   "reduced_activation": {"available": True, "policies": ["block_initiation_continuation", "impact_only"],
                                          "production_default": "block_initiation_continuation",
                                          "production_default_verified": True, "direct_construction_default": "impact_only",
                                          "source": "test fixture"}}


def capabilities_only(caps=ACTIVATION_CAPS, other=None):
    def call(operation, **kw):
        if operation == "capabilities":
            return copy.deepcopy(caps)
        if other is None:
            raise AssertionError(f"unexpected native operation {operation}")
        return other(operation, **kw)
    return call


class LibraryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.service = Service(Path(self.temp.name) / "library", ROOTS, [self.temp.name])
        patcher = mock.patch.object(self.service.native, "call", side_effect=capabilities_only(other=self.service.native.call))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.case = self.service.dispatch("POST", "/api/cases", {"name": "Experiment", "mode": "maple"})

    def save(self, case, **changes):
        return self.service.put(case["id"], {"base_revision": case["revision"], **changes})

    def test_five_modes_round_trip_and_duplicate_preserve_inputs(self):
        for mode in MODES:
            case = self.service.store.create(mode["label"], mode["id"])
            reopened = self.service.store.get(case["id"])
            self.assertEqual(case, reopened)
            changed = self.save(case, mode="msl" if mode["id"] != "msl" else "maple")
            self.assertEqual(changed["files"], case["files"])
            self.assertEqual(self.service.store.get(case["id"], revision=1), case)
            other = self.service.dispatch("POST", f"/api/cases/{case['id']}/duplicate", {})
            self.assertNotEqual(other["id"], case["id"])
            self.assertEqual(other["files"], changed["files"])

    def test_concurrent_saves_cannot_overwrite_another_revision(self):
        def update(name):
            try:
                return self.save(self.case, name=name)["revision"]
            except GuiError as exc:
                return exc.code
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            result = list(pool.map(update, ["A", "B"]))
        self.assertCountEqual(result, [2, "revision_conflict"])
        self.assertEqual(self.service.store.get(self.case["id"], 1), self.case)

    def test_unedited_bytes_and_advanced_fields_survive_structured_edits(self):
        files = self.case["files"]
        files["model.yaml"] += "# preserve this unedited comment\n"
        files["case.yaml"] += "requested_diagnostics:\n  all_optional: false\n"
        result = render_edits(files, [{"file": "case.yaml", "path": ["geometry", "nx"], "value": 17}], 2_097_152)
        self.assertEqual(result["model.yaml"], files["model.yaml"])
        self.assertEqual(parse(result["case.yaml"])["geometry"]["nx"], 17)
        self.assertIn("requested_diagnostics", parse(result["case.yaml"]))

    def test_duplicate_yaml_keys_aliases_and_nonfinite_values_are_refused(self):
        for text in ("x: 1\nx: 2\n", "x: &a [1]\ny: *a\n", "x: .nan", "x: .inf", "x: !!python/object/apply:os.system ['touch /tmp/unwanted']"):
            with self.subTest(text=text), self.assertRaises(GuiError):
                parse(text)

    def test_native_references_cannot_escape_case_sources(self):
        for path in ("../../secret", "/etc/passwd", "source/../../secret", "source/x\\y", "source//x"):
            case = copy.deepcopy(self.case)
            case["files"]["case.yaml"] += "import:\n  elevation:\n    source:\n      path: " + json.dumps(path) + "\n"
            with self.subTest(path=path), self.assertRaises(GuiError):
                self.service.check_refs(case)

    def test_upload_and_export_preserve_exact_bytes_and_identity(self):
        raw = b"ncols 2\nnrows 2\n1 2\n3 4\n"
        case = self.service.dispatch("POST", f"/api/cases/{self.case['id']}/assets", {"base_revision": 1, "name": "source/terrain.asc", "data_base64": base64.b64encode(raw).decode()})
        archive = zipfile.ZipFile(io.BytesIO(self.service.export(case["id"])))
        self.assertEqual(archive.read("source/terrain.asc"), raw)
        for name, text in case["files"].items():
            self.assertEqual(archive.read(name), text.encode())
        meta = json.loads(archive.read("msl_case.json"))
        self.assertEqual(meta["case"]["revision_id"], case["revision_id"])

    def test_import_root_fence_and_native_source_capture(self):
        root = Path(self.temp.name) / "external"
        root.mkdir()
        for name, text in self.case["files"].items():
            (root / name).write_text(text)
        imported = self.service.import_case({"path": str(root), "name": "Copy", "mode": "maple"})
        self.assertEqual(imported["files"], self.case["files"])
        with self.assertRaises(GuiError):
            self.service.import_case({"path": "/etc", "name": "Escape", "mode": "maple"})

    def test_windows_input_bytes_survive_import_and_export(self):
        root = Path(self.temp.name) / "windows"
        root.mkdir()
        original = {}
        for name, text in self.case["files"].items():
            original[name] = b'\xef\xbb\xbf' + text.replace('\n', '\r\n').encode()
            (root / name).write_bytes(original[name])
        case = self.service.import_case({"path": str(root), "name": "Windows", "mode": "maple"})
        z = zipfile.ZipFile(io.BytesIO(self.service.export(case["id"])))
        for name, raw in original.items():
            self.assertEqual(z.read(name), raw)

    def test_manual_sets_keep_entered_precision_and_never_inherit_calibration_evidence(self):
        p = self.service.add_parameters({"name": "Manual", "coefficient_c": "7.281731240955140", "impact_threshold_m_s": "0.22166666666666668"})
        self.assertEqual(p["entered_values"]["coefficient_c"], "7.281731240955140")
        case = self.service.apply_parameters(self.case["id"], {"base_revision": 1, "parameter_set_id": p["id"]})
        block = parse(case["files"]["model.yaml"])["reduced_detachment"]
        self.assertEqual(set(block), {"parameter_source", "coefficient_c", "impact_threshold_m_s", "activation_policy"})
        self.assertEqual(block["parameter_source"], "manual")
        # Omitted choice -> the verified native production default, written explicitly.
        self.assertEqual(block["activation_policy"], "block_initiation_continuation")
        self.assertEqual(p["activation_policy_basis"]["selection"], "native_production_default")
        self.assertNotIn("calibration_id", p)
        self.assertEqual(self.service.store.get(case["id"])["parameter_set_id"], p["id"])

    def test_manual_raw_edit_does_not_keep_false_parameter_binding(self):
        p = self.service.add_parameters({"name": "Manual", "coefficient_c": 3., "impact_threshold_m_s": .2})
        c = self.service.apply_parameters(self.case["id"], {"base_revision": 1, "parameter_set_id": p["id"]})
        files = render_edits(c["files"], [{"file": "model.yaml", "path": ["reduced_detachment", "coefficient_c"], "value": 4.}], 2_097_152)
        changed = self.save(c, files=files)
        self.assertIsNone(changed["parameter_set_id"])
        self.assertEqual(changed["parent_parameter_set_id"], p["id"])

    def test_manual_attachment_preserves_physics_selection_and_rejects_windless_mode(self):
        p = self.service.add_parameters({"name":"Manual","coefficient_c":3.,"impact_threshold_m_s":.2})
        model_before = parse(self.case["files"]["model.yaml"])
        c = self.service.apply_parameters(self.case["id"], {"base_revision":1,"parameter_set_id":p["id"]})
        model_after = parse(c["files"]["model.yaml"])
        model_after.pop("reduced_detachment")
        self.assertEqual(model_before,model_after)
        c = self.service.store.create("Water only", "syrup")
        with self.assertRaises(GuiError):
            self.service.apply_parameters(c["id"], {"base_revision":1,"parameter_set_id":p["id"]})

    def test_put_cannot_forge_a_calibration_binding(self):
        with self.assertRaises(GuiError):
            self.save(self.case, calibration_id='a'*64)

    def test_ordinary_case_editing_cannot_call_calibration_or_native_physics(self):
        # Only the native capabilities METADATA (activation policies) may be read.
        with mock.patch.object(self.service.native, "call", side_effect=capabilities_only()):
            self.save(self.case, name="Changed")
            self.service.store.get(self.case["id"])
            self.service.add_parameters({"name": "User parameters", "coefficient_c": 2., "impact_threshold_m_s": .3})

    def test_invalid_manual_values_are_rejected(self):
        for value in (None, True, float("nan"), float("inf"), "NaN", 0, -1, [], "1e999"):
            with self.subTest(value=value), self.assertRaises(GuiError):
                self.service.add_parameters({"name": "Invalid", "coefficient_c": value, "impact_threshold_m_s": .2})

    def test_calibration_deduplicates_report_bytes_not_family_labels(self):
        result = dict(native_supported=False, status="retained-unverified", reason="Old schema", family_id="same-family")
        with mock.patch.object(self.service.native, "call", return_value=result):
            a = self.service.add_calibration({"name": "A", "report_text": '{"calibration_id":"same-family","attempt":1}'})
            b = self.service.add_calibration({"name": "Other location", "report_text": '{"calibration_id":"same-family","attempt":1}'})
            c = self.service.add_calibration({"name": "C", "report_text": '{"calibration_id":"same-family","attempt":2}'})
        self.assertEqual(a["id"], b["id"])
        self.assertNotEqual(a["id"], c["id"])
        self.assertEqual(len(self.service.store.records("calibration")), 2)
        self.assertIsNone(a["request_fingerprint"])

    def test_library_survives_new_service_process_object(self):
        other = Service(self.service.store.root, ROOTS)
        self.assertEqual(other.store.get(self.case["id"]), self.case)

    def test_revision_tampering_is_detected(self):
        with self.service.store.connect() as db:
            db.execute("UPDATE revisions SET payload=replace(payload, 'Experiment','Tampered')")
        with self.assertRaises(GuiError):
            self.service.store.get(self.case["id"])


@unittest.skipUnless(all(Path(p).is_dir() for p in ROOTS.values()), "Configured native source trees not present")
class NativeAuthoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="msl-native-design-")
        cls.service = Service(cls.temp.name, ROOTS)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_real_maple_validation_and_preview_are_pure(self):
        c = self.service.store.create("Native terrain", "maple")
        check = self.service.validate(c["id"], {})
        self.assertTrue(check["valid"], check["findings"])
        self.assertFalse(check["execution_ready"])
        preview = self.service.native_case("preview", c)
        self.assertTrue(preview["available"], preview)
        self.assertEqual(len(preview["elevation_m"]), 32)
        self.assertEqual(self.service.store.get(c["id"]), c)

    def test_native_bad_geometry_is_refused_without_case_mutation(self):
        c = self.service.store.create("Invalid geometry", "maple")
        files = render_edits(c["files"], [{"file": "case.yaml", "path": ["geometry", "dx_m"], "value": -1}], 2_097_152)
        result = self.service.validate(c["id"], {"files": files})
        self.assertFalse(result["valid"])
        self.assertEqual(self.service.store.get(c["id"]), c)

    def test_imported_terrain_uses_native_orientation_and_values(self):
        import numpy as np
        c = self.service.store.create("Imported synthetic terrain", "maple")
        surface = np.broadcast_to(.4 + np.arange(32)[:, None]*.001, (32,32)).copy()
        data = io.BytesIO();np.save(data, surface, allow_pickle=False)
        c = self.service.dispatch("POST",f"/api/cases/{c['id']}/assets",{"base_revision":1,"name":"source/dem.npy","data_base64":base64.b64encode(data.getvalue()).decode()})
        raw = parse(c["files"]["case.yaml"])
        raw["topography"]["base"] = "imported"
        raw["import"] = {"elevation":{"source":{"path":"source/dem.npy","format":"npy","row_order":"south_to_north","value_kind":"length","value_units":"m","horizontal_units":"m"},"transforms":[]}}
        c["files"]["case.yaml"] = yaml.safe_dump(raw)
        preview = self.service.native_case("preview",c)
        self.assertTrue(preview["available"],preview)
        self.assertEqual(preview["elevation_m"][0][0],surface[0,0])
        self.assertEqual(preview["elevation_m"][-1][0],surface[-1,0])

    def test_native_manual_capability_matches_real_reduced_case_validation(self):
        caps = self.service.native.call("capabilities")
        p = self.service.add_parameters({"name": "Prescribed", "coefficient_c": 3., "impact_threshold_m_s": .2})
        c = self.service.store.create("Native manual parameters", "maple")
        c = self.service.apply_parameters(c["id"], {"base_revision": 1, "parameter_set_id": p["id"]})
        model = parse(c["files"]["model.yaml"])
        model["detachment_source"] = {"mode": "reduced"}
        model["particle_transport"] = {"quantile_bins": 6, "max_active_cohorts": 4000,
            "hop_distance_by_class": {"sand": {"median_hop_distance_m": .2, "geometric_stddev": 2.,
                "representative_flight_speed_m_s": 2.5, "representative_impact_speed_m_s": 3.,
                "representative_impact_angle_from_horizontal_deg": 30.}}}
        c["files"]["model.yaml"] = yaml.safe_dump(model, sort_keys=False)
        c = self.service.put(c["id"], {"base_revision": c["revision"], "files": c["files"]})
        check = self.service.validate(c["id"], {})
        if not caps["manual_parameters"]:
            self.assertFalse(check["valid"])
            self.assertIn("parameter_source", str(check["findings"]))
        else:
            self.assertTrue(check["valid"], check["findings"])
            block = check["resolved_config"]["reduced_detachment"]
            self.assertEqual(block["parameter_source"], "manual")
            activation = caps["reduced_activation"]
            if activation.get("production_default_verified"):
                self.assertEqual(block["activation_policy"], activation["production_default"])
                self.assertEqual(p["activation_policy"], activation["production_default"])
            self.assertEqual(block["coefficient_c"], 3.)
            self.assertEqual(block["impact_threshold_m_s"], .2)
            self.assertEqual(block["calibration_applicability"], "not_assessed_user_prescribed")
            self.assertFalse(check["execution_ready"])
            self.assertEqual(self.service.store.get(c["id"]), c)

    def test_snapshot_manifest_cannot_relabel_modified_code_as_committed(self):
        import hashlib
        from masy.gui.documents import canonical
        source = self.service.native.snapshot("maple")
        root = Path(source["path"]).parent
        identity_path = root / "identity.json"
        old_identity = identity_path.read_bytes()
        identity = json.loads(old_identity)
        relative = next(name for name in identity["files"] if name.endswith("core/parameters/location.py"))
        target = root / relative
        original = target.read_bytes()
        try:
            edited = original + b'\n# changed cache\n'
            target.write_bytes(edited)
            identity["files"][relative] = hashlib.sha256(edited).hexdigest()
            identity["package_sha256"] = hashlib.sha256(canonical(identity["files"])).hexdigest()
            identity_path.write_bytes(canonical(identity))
            with self.assertRaises(GuiError):
                self.service.native.snapshot("maple")
        finally:
            target.write_bytes(original)
            identity_path.write_bytes(old_identity)

    def test_all_five_modes_use_actual_component_validators(self):
        catalog = json.loads((Path(ROOTS["leaf"]) / "examples/phase0/species.json").read_text())
        population = json.loads((Path(ROOTS["leaf"]) / "examples/phase0/generation.json").read_text())
        population["domain"] = {"nx":32,"ny":32,"dx_m":.25,"dy_m":.25,"periodic":[True,True]}
        water = {"soil_layers": {"depth_edges_m":[0,.1,.5], "theta_residual":[.05,.05], "theta_field_capacity":[.2,.2],
                 "theta_saturation":[.4,.4], "diffusivity_m2_s":1e-7, "theta_evaporation_stress":.15}, "initial_theta":[.1,.1]}
        for mode in MODES:
            with self.subTest(mode=mode["id"]):
                c = self.service.store.create(mode["label"], mode["id"])
                files = dict(c["files"])
                if mode["water"]:
                    files["water.yaml"] = yaml.safe_dump(water)
                if mode["growth"]:
                    files["leaf.yaml"] = yaml.safe_dump({"species_catalog":catalog,"population":population})
                    files = render_edits(files, [{"file":"case.yaml","path":["location","latitude_deg"],"value":35.}],2_097_152)
                checked = self.service.validate(c["id"], {"files":files})
                self.assertTrue(checked["valid"], checked["findings"])
                self.assertIn("package_sha256", checked["source_identity"]["maple"])
                self.assertFalse(checked["validation_environment"]["transport_executed"])

    def test_bare_mode_does_not_silently_drop_imported_plants(self):
        c = self.service.store.create("Existing plants", "maple")
        check = self.service.validate(c["id"], {"mode":"maple_syrup"})
        self.assertFalse(check["valid"])
        self.assertEqual(self.service.store.get(c["id"])["mode"], "maple")


if __name__ == "__main__":
    unittest.main()
