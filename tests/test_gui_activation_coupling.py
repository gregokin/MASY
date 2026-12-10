"""Reduced activation-policy authoring and MASY coupling.yaml controls (no runs).

Native capabilities are fixture metadata here; the native-backed check in
test_gui_case_designer covers the real snapshot. Nothing is executed.
"""
from pathlib import Path
import copy
import dataclasses
import importlib
import io
import sys
import tempfile
import types
import unittest
from unittest import mock
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from masy.gui import native_child
from masy.gui.documents import GuiError, canonical, files_checked, parse, render_edits
from masy.gui.service import Service
from masy.gui.store import digest

ROOTS = {"maple": "/missing-maple", "syrup": "/missing-syrup", "leaf": "/missing-leaf"}
BIC, IMPACT = "block_initiation_continuation", "impact_only"


def caps(*, default=BIC, verified=True, policies=(BIC, IMPACT), available=True):
    return {"manual_parameters": True, "native_validation": True, "details": ["fixture"],
            "reduced_activation": {"available": available, "policies": list(policies), "production_default": default,
                                   "production_default_verified": verified, "source": "fixture"}}


NATIVE_VALID = {"valid": True, "findings": [], "native": {}, "resolved_config": {}, "source_identity": {}, "execution_ready": False}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.service = Service(self.root / "library", ROOTS, [self.tmp.name])
        self.caps = caps()

        def call(operation, **kw):
            if operation == "capabilities":
                return copy.deepcopy(self.caps)
            if operation == "validate":
                return copy.deepcopy(NATIVE_VALID)
            raise AssertionError(f"unexpected native operation {operation}")
        patcher = mock.patch.object(self.service.native, "call", side_effect=call)
        patcher.start()
        self.addCleanup(patcher.stop)

    def case(self, mode="maple"):
        return self.service.store.create("Case", mode)

    def add(self, **extra):
        return self.service.add_parameters({"name": "Manual", "coefficient_c": "3.0", "impact_threshold_m_s": "0.2", **extra})


class ActivationPolicyTests(Base):
    def test_default_is_verified_native_production_default_and_written_explicitly(self):
        p = self.add()
        self.assertEqual(p["activation_policy"], BIC)
        self.assertEqual(p["activation_policy_basis"], {"selection": "native_production_default", "native_production_default": BIC,
                                                        "native_policies": [BIC, IMPACT], "source": "fixture"})
        c = self.service.apply_parameters(self.case()["id"], {"base_revision": 1, "parameter_set_id": p["id"]})
        self.assertEqual(parse(c["files"]["model.yaml"])["reduced_detachment"]["activation_policy"], BIC)

    def test_policy_is_part_of_identity_and_selected_record_policy_is_applied(self):
        a, b = self.add(), self.add(activation_policy=IMPACT)
        self.assertNotEqual(a["id"], b["id"])
        self.assertEqual(b["activation_policy_basis"]["selection"], "explicit")
        c = self.service.apply_parameters(self.case()["id"], {"base_revision": 1, "parameter_set_id": b["id"]})
        self.assertEqual(parse(c["files"]["model.yaml"])["reduced_detachment"]["activation_policy"], IMPACT)
        self.assertEqual(c["parameter_set_id"], b["id"])
        self.assertIsNone(c["calibration_id"])

    def test_existing_impact_only_record_stays_exact(self):
        # Shape written by the previous GUI: content identity already carried impact_only.
        old = dict(parameter_source="manual", activation_policy=IMPACT, entered_values={"coefficient_c": "3.0", "impact_threshold_m_s": "0.2"},
                   units={"coefficient_c": "dimensionless", "impact_threshold_m_s": "m/s"}, parent_calibration_id=None,
                   coefficient_c=3.0, impact_threshold_m_s=0.2)
        old["id"] = digest(canonical(old))
        old.update(name="Old", created_at="2026-01-01T00:00:00Z", evidence="User-prescribed. No fitted uncertainty, envelope or measured acceptance is claimed.")
        stored = self.service.store.record("parameters", copy.deepcopy(old))
        again = self.add(activation_policy=IMPACT)
        self.assertEqual(again, stored)
        self.assertEqual(self.service.store.get_record("parameters", old["id"]), old)
        self.assertNotIn("activation_policy_basis", self.service.store.get_record("parameters", old["id"]))

    def test_legacy_record_without_policy_applies_impact_only_and_keeps_binding(self):
        legacy = dict(id="f" * 64, parameter_source="manual", coefficient_c=3.0, impact_threshold_m_s=0.2, name="Legacy")
        self.service.store.record("parameters", legacy)
        c = self.service.apply_parameters(self.case()["id"], {"base_revision": 1, "parameter_set_id": legacy["id"]})
        self.assertEqual(parse(c["files"]["model.yaml"])["reduced_detachment"]["activation_policy"], IMPACT)
        saved = self.service.put(c["id"], {"base_revision": c["revision"], "name": "Renamed"})
        self.assertEqual(saved["parameter_set_id"], legacy["id"])
        self.assertEqual(self.service.store.get_record("parameters", legacy["id"]), legacy)

    def test_editing_policy_unbinds_set_as_parent(self):
        p = self.add()
        c = self.service.apply_parameters(self.case()["id"], {"base_revision": 1, "parameter_set_id": p["id"]})
        files = render_edits(c["files"], [{"file": "model.yaml", "path": ["reduced_detachment", "activation_policy"], "value": IMPACT}], 2_097_152)
        changed = self.service.put(c["id"], {"base_revision": c["revision"], "files": files})
        self.assertIsNone(changed["parameter_set_id"])
        self.assertEqual(changed["parent_parameter_set_id"], p["id"])

    def test_unavailable_or_unverified_metadata_never_guesses(self):
        self.caps = caps(available=False)
        with self.assertRaises(GuiError) as err:
            self.add(activation_policy=IMPACT)
        self.assertEqual(err.exception.code, "activation_policy_unavailable")
        self.caps = {"manual_parameters": False, "native_validation": False}
        with self.assertRaises(GuiError):
            self.add()
        self.caps = caps(default=None, verified=False)
        with self.assertRaises(GuiError) as err:
            self.add()
        self.assertEqual(err.exception.code, "activation_policy")
        p = self.add(activation_policy=IMPACT)
        self.assertIsNone(p["activation_policy_basis"]["native_production_default"])
        # A reported but unverified default is not used either.
        self.caps = caps(default=BIC, verified=False)
        with self.assertRaises(GuiError):
            self.add()
        self.assertEqual(len(self.service.store.records("parameters")), 1)

    def test_non_native_policy_is_refused(self):
        for value in ("full_rule", "", None, True, "Impact_Only"):
            with self.subTest(value=value), self.assertRaises(GuiError):
                self.add(activation_policy=value)
        self.caps = caps(policies=(IMPACT,), default=IMPACT)
        with self.assertRaises(GuiError):
            self.add(activation_policy=BIC)


class NativeActivationMetadataTests(unittest.TestCase):
    def modules(self, *, production=BIC, resolve_config_error=None, declared=BIC):
        @dataclasses.dataclass(frozen=True)
        class Spec:
            coefficient_c: float = None
            parameter_source: str = "calibration"
            impact_threshold_m_s: float = None
            activation_policy: str = IMPACT

        def resolve(raw, **kw):
            return Spec(**raw)

        def validate(spec):
            if spec.activation_policy not in (BIC, IMPACT):
                raise ValueError("bad policy")

        rd = types.SimpleNamespace(_VALID_ACTIVATION_POLICIES=frozenset({BIC, IMPACT}), ReducedDetachmentSpec=Spec,
                                   resolve_reduced_detachment=resolve, validate_reduced_detachment=validate,
                                   RESOLVED_DEFAULT_ACTIVATION_POLICY=declared)

        def resolve_config(raw):
            if resolve_config_error:
                raise resolve_config_error
            block = dict(raw["reduced_detachment"])
            block.setdefault("activation_policy", production)
            return types.SimpleNamespace(reduced_detachment=Spec(**block))
        params = types.SimpleNamespace(resolve_config=resolve_config)
        return {"maple.core.parameters.reduced_detachment": rd, "maple.core.parameters": params}

    def run_meta(self, mods):
        real = importlib.import_module
        with mock.patch("importlib.import_module", side_effect=lambda name, *a, **k: mods[name] if name in mods else real(name, *a, **k)):
            return native_child.reduced_activation_metadata()

    def test_production_default_comes_from_production_resolver_not_constant(self):
        meta = self.run_meta(self.modules(production=IMPACT, declared=BIC))
        self.assertEqual(meta["policies"], [BIC, IMPACT])
        self.assertEqual(meta["production_default"], IMPACT)
        self.assertTrue(meta["production_default_verified"])
        self.assertEqual(meta["direct_construction_default"], IMPACT)
        self.assertEqual(meta["direct_resolver_default"], IMPACT)

    def test_current_native_reports_block_default(self):
        meta = self.run_meta(self.modules())
        self.assertEqual(meta["production_default"], BIC)
        self.assertTrue(meta["production_default_verified"])

    def test_probe_failure_reports_unknown_default(self):
        meta = self.run_meta(self.modules(resolve_config_error=ValueError("geometry")))
        self.assertTrue(meta["available"])
        self.assertIsNone(meta["production_default"])
        self.assertFalse(meta["production_default_verified"])
        self.assertIn("geometry", meta["production_default_reason"])


class CouplingControlsGuiTests(Base):
    def set_policy(self, case, policy):
        files = render_edits(case["files"], [{"file": "coupling.yaml", "path": ["schema"], "value": "masy.coupling_controls.v1"},
                                             {"file": "coupling.yaml", "path": ["wind_soil_water_policy"], "value": policy}], 2_097_152)
        return self.service.put(case["id"], {"base_revision": case["revision"], "files": files})

    def test_absent_file_means_preserve_and_template_authors_nothing(self):
        c = self.case("maple_syrup")
        self.assertNotIn("coupling.yaml", c["files"])
        status = self.service.coupling_status(c)
        self.assertEqual(status["controls"], {"schema": "masy.coupling_controls.v1", "wind_soil_water_policy": "preserve"})
        self.assertFalse(status["authored"])
        self.assertIsNone(status["file_sha256"])
        self.assertEqual(status["findings"], [])

    def test_strict_schema_on_every_accepted_file_set(self):
        base = self.case("maple_syrup")["files"]
        bad = ["", "schema: masy.coupling_controls.v1\n", "wind_soil_water_policy: preserve\n",
               "schema: masy.coupling_controls.v2\nwind_soil_water_policy: preserve\n",
               "schema: masy.coupling_controls.v1\nwind_soil_water_policy: Preserve\n",
               "schema: masy.coupling_controls.v1\nwind_soil_water_policy: true\n",
               "schema: masy.coupling_controls.v1\nwind_soil_water_policy: preserve\nextra: 1\n",
               "- schema\n"]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(GuiError):
                files_checked({**base, "coupling.yaml": text}, 2_097_152)
        ok = files_checked({**base, "coupling.yaml": "schema: masy.coupling_controls.v1\nwind_soil_water_policy: remove_net_erosion\n"}, 2_097_152)
        self.assertIn("coupling.yaml", ok)

    def test_save_reopen_revision_and_native_water_unchanged(self):
        c = self.case("maple_syrup")
        water = c["files"]["water.yaml"]
        saved = self.set_policy(c, "remove_net_erosion")
        self.assertEqual(saved["files"]["water.yaml"], water)
        self.assertEqual(parse(saved["files"]["coupling.yaml"]), {"schema": "masy.coupling_controls.v1", "wind_soil_water_policy": "remove_net_erosion"})
        self.assertEqual(self.service.store.get(c["id"]), saved)
        self.assertNotIn("coupling.yaml", self.service.store.get(c["id"], 1)["files"])

    def test_validation_limits_remove_net_erosion_to_bare_maple_syrup(self):
        ok = self.set_policy(self.case("maple_syrup"), "remove_net_erosion")
        result = self.service.validate(ok["id"], {})
        self.assertTrue(result["valid"], result["findings"])
        self.assertEqual(result["coupling_controls"]["controls"]["wind_soil_water_policy"], "remove_net_erosion")
        self.assertEqual(result["coupling_controls"]["file_sha256"], digest(ok["files"]["coupling.yaml"].encode()))
        self.assertTrue(any(f["severity"] == "warning" for f in result["findings"]))
        for mode in ("maple", "syrup", "syrup_leaf", "msl"):
            with self.subTest(mode=mode):
                c = self.set_policy(self.case(mode), "remove_net_erosion")
                result = self.service.validate(c["id"], {})
                self.assertFalse(result["valid"])
                self.assertTrue(any(f["field"] == "coupling.yaml.wind_soil_water_policy" and f["severity"] == "error" for f in result["findings"]))
                # Never silently migrated.
                self.assertEqual(parse(self.service.store.get(c["id"])["files"]["coupling.yaml"])["wind_soil_water_policy"], "remove_net_erosion")
        preserve = self.set_policy(self.case("msl"), "preserve")
        self.assertTrue(self.service.validate(preserve["id"], {})["valid"])

    def test_export_and_import_retain_exact_bytes(self):
        c = self.set_policy(self.case("maple_syrup"), "remove_net_erosion")
        archive = zipfile.ZipFile(io.BytesIO(self.service.export(c["id"])))
        self.assertEqual(archive.read("coupling.yaml"), c["files"]["coupling.yaml"].encode())
        folder = self.root / "exported"
        folder.mkdir()
        for name in c["files"]:
            (folder / name).write_bytes(archive.read(name))
        imported = self.service.import_case({"path": str(folder), "name": "Imported", "mode": "maple_syrup"})
        self.assertEqual(imported["files"]["coupling.yaml"], c["files"]["coupling.yaml"])
        uploaded = self.service.import_case({"name": "Uploaded", "mode": "maple_syrup", "files": c["files"]})
        self.assertEqual(uploaded["files"], c["files"])
        dup = self.service.dispatch("POST", f"/api/cases/{c['id']}/duplicate", {})
        self.assertEqual(dup["files"]["coupling.yaml"], c["files"]["coupling.yaml"])

    def test_bootstrap_reports_capability_and_limits(self):
        boot = self.service.bootstrap()
        cap = boot["coupling_controls"]
        self.assertEqual(cap["policies"], ["preserve", "remove_net_erosion"])
        self.assertEqual(cap["default"], "preserve")
        self.assertEqual(cap["remove_net_erosion_modes"], ["maple_syrup"])
        self.assertIn("NumPy", cap["limits"])


if __name__ == "__main__":
    unittest.main()
