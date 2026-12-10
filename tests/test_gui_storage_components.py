"""Library selection and version-bound component imports; no model runs."""
from pathlib import Path
import base64
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from masy.gui.documents import GuiError, parse, render_edits
from masy.gui.service import Service


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.service = Service(self.root / "original", {"maple": "/missing-maple", "syrup": "/missing-syrup", "leaf": "/missing-leaf"})
        # Fixture capabilities: manual-set creation needs native activation-policy metadata.
        patch = mock.patch("masy.gui.native.Native.call", return_value={"native_validation": False, "manual_parameters": False,
            "reduced_activation": {"available": True, "policies": ["block_initiation_continuation", "impact_only"],
                                   "production_default": "block_initiation_continuation", "production_default_verified": True,
                                   "source": "test fixture"}})
        patch.start()
        self.addCleanup(patch.stop)

    def test_open_new_directory_keeps_original_and_refuses_old_scope(self):
        c = self.service.store.create("Original", "maple")
        scope = self.service.library_scope
        opened = self.service.dispatch("POST", "/api/libraries/open", {"path": str(self.root / "second"), "create": True})
        self.assertEqual(opened["bootstrap"]["cases"], [])
        with self.assertRaises(GuiError) as err:
            self.service.check_library_scope(scope, required=True)
        self.assertEqual(err.exception.code, "library_changed")
        back = self.service.dispatch("POST", "/api/libraries/open", {"path": str(self.root / "original")})
        self.assertEqual(back["bootstrap"]["cases"][0]["revision_id"], c["revision_id"])

    def test_copy_case_includes_assets_and_manual_binding_without_moving_source(self):
        c = self.service.store.create("Copy me", "maple")
        c = self.service.dispatch("POST", f"/api/cases/{c['id']}/assets",
                                  {"name": "source/a.txt", "data_base64": base64.b64encode(b"illustrative source").decode(), "base_revision": 1})
        parent = self.service.add_calibration({"name": "Illustrative historical parent", "report_text": '{"calibration_id":"fixture-parent"}'})
        p = self.service.add_parameters({"name": "Manual", "coefficient_c": "3.0", "impact_threshold_m_s": "0.2", "parent_calibration_id": parent["id"]})
        c = self.service.apply_parameters(c["id"], {"base_revision": c["revision"], "parameter_set_id": p["id"]})
        source = self.service.store
        opened = self.service.open_library({"path": str(self.root / "copy"), "create": True,
                                            "copy_case_id": c["id"], "base_revision": c["revision"]})
        other = opened["case"]
        self.assertNotEqual(other["id"], c["id"])
        self.assertEqual(other["files"], c["files"])
        self.assertEqual(other["parameter_set_id"], p["id"])
        self.assertEqual(self.service.store.get_record("parameters", p["id"]), p)
        self.assertEqual(self.service.store.get_record("calibration", parent["id"])["report_sha256"], parent["id"])
        self.assertEqual(self.service.store.records("calibration_check"), source.records("calibration_check"))
        self.assertEqual(source.get(c["id"]), c)
        a = other["assets"][0]
        self.assertEqual((self.service.store.root / "blobs" / a["sha256"]).read_bytes(), b"illustrative source")

    def test_copy_case_keeps_invalidated_parameter_and_calibration_history(self):
        c = self.service.store.create("Historical bindings", "maple")
        report = self.service.add_calibration({"name": "Illustrative history", "report_text": '{"calibration_id":"history-fixture"}'})
        parameters = self.service.add_parameters({"name": "Historical manual", "coefficient_c": "3", "impact_threshold_m_s": ".2", "parent_calibration_id": report["id"]})
        c.update(parent_calibration_id=report["id"], parent_parameter_set_id=parameters["id"],
                 previous_calibration_application={"report_id": report["id"], "reason": "inputs changed"})
        c = self.service.store.save(c, c["revision"])
        source = self.service.store
        opened = self.service.open_library({"path": str(self.root / "history-copy"), "create": True,
                                            "copy_case_id": c["id"], "base_revision": c["revision"]})
        copied = opened["case"]
        self.assertEqual(copied["parent"]["lineage"], {k: c[k] for k in self.service.VARIANT_LINEAGE_KEYS if c.get(k) is not None})
        self.assertEqual(self.service.store.get_record("parameters", parameters["id"]), parameters)
        self.assertEqual(self.service.store.get_record("calibration", report["id"]), report)
        self.assertEqual(self.service.store.records("calibration_check"), source.records("calibration_check"))
        self.assertEqual((self.service.store.root / "blobs" / report["report_sha256"]).read_bytes(),
                         (source.root / "blobs" / report["report_sha256"]).read_bytes())
        self.assertEqual(source.get(c["id"]), c)

    def test_directory_boundaries_source_overlap_and_existing_data_preserved(self):
        occupied = self.root / "occupied"
        occupied.mkdir()
        (occupied / "keep.txt").write_text("keep")
        with self.assertRaises(GuiError):
            self.service.open_library({"path": str(occupied), "create": True})
        self.assertEqual((occupied / "keep.txt").read_text(), "keep")
        for path in [self.root.parent / "outside", self.root / ".git" / "new", self.root / "native" / "new"]:
            with self.subTest(path=path), self.assertRaises(GuiError):
                self.service.open_library({"path": str(path), "create": True})
        link = self.root / "link"
        link.symlink_to(self.root / "original", target_is_directory=True)
        with self.assertRaises(GuiError):
            self.service.open_library({"path": str(link)})
        bad = self.root / "bad"
        bad.mkdir()
        (bad / "library.sqlite3").write_bytes(b"not a database")
        with self.assertRaises(GuiError):
            self.service.open_library({"path": str(bad)})

    def test_browse_is_bounded_and_never_lists_private_or_link_directories(self):
        for i in range(55):
            (self.root / f"folder{i:03}").mkdir()
        (self.root / ".git").mkdir()
        (self.root / "alias").symlink_to(self.root / "original", target_is_directory=True)
        p = self.service.libraries.browse({"path": str(self.root)})
        self.assertEqual(len(p["items"]), 40)
        self.assertTrue(p["has_more"])
        self.assertFalse(any(x["name"] in (".git", "alias") for x in p["items"]))

    def test_hardlinked_database_cannot_make_a_new_library_modify_the_original(self):
        other = self.root / "hardlinked-library"
        other.mkdir()
        os.link(self.service.store.db, other / "library.sqlite3")
        with self.assertRaises(GuiError):
            self.service.open_library({"path": str(other)})
        self.assertEqual(self.service.store.root, self.root / "original")

    def test_library_cache_symlink_cannot_redirect_writes(self):
        from masy.gui.store import Store
        other = self.root / "unsafe-library"
        Store(other, self.service.limits)
        (other / "scratch").rmdir()
        (other / "scratch").symlink_to(self.service.store.root / "scratch", target_is_directory=True)
        with self.assertRaises(GuiError):
            self.service.open_library({"path": str(other)})
        self.assertEqual(self.service.store.root, self.root / "original")


class ComponentTests(StorageTests):
    def setUp(self):
        super().setUp()
        self.target = self.service.store.create("Target", "maple")
        self.donor = self.service.store.create("Donor", "maple")
        patch = mock.patch.object(self.service, "native_case", return_value={"valid": False, "source_identity": {},
                                         "findings": [{"severity": "error", "field": "water.yaml", "message": "Incomplete draft"}]})
        patch.start()
        self.addCleanup(patch.stop)

    def test_importing_plants_without_biology_does_not_keep_target_biology_or_current_origin(self):
        donor = self.service.store.get(self.donor["id"])
        donor["files"].pop("leaf.yaml")
        donor = self.service.store.save(donor, donor["revision"])
        target = self.service.store.get(self.target["id"])
        target["plant_generation"] = {"generation_id": "previous origin"}
        target = self.service.store.save(target, target["revision"])
        plan = self.service.dispatch("POST", f"/api/cases/{target['id']}/components/preview",
                                     {"base_revision": target["revision"], "donor_case_id": donor["id"],
                                      "donor_revision": donor["revision"], "components": ["plants"]})
        result = self.service.dispatch("POST", f"/api/cases/{target['id']}/components/apply", {"preview_id": plan["preview_id"]})
        self.assertNotIn("leaf.yaml", result["files"])
        self.assertNotIn("plant_generation", result)
        self.assertEqual(result["previous_plant_generation"], target["plant_generation"])
        self.assertEqual(result["files"]["water.yaml"], target["files"]["water.yaml"])

    def preview(self, selected, **extra):
        return self.service.dispatch("POST", f"/api/cases/{self.target['id']}/components/preview",
               {"base_revision": self.target["revision"], "donor_case_id": self.donor["id"],
                "donor_revision": self.donor["revision"], "components": selected, **extra})

    def apply(self, plan):
        return self.service.dispatch("POST", f"/api/cases/{self.target['id']}/components/apply", {"preview_id": plan["preview_id"]})

    def edit_donor(self, edits):
        self.donor = self.service.put(self.donor["id"], {"base_revision": self.donor["revision"],
                "files": render_edits(self.donor["files"], edits, 2_097_152)})

    def test_soil_only_import_preserves_every_other_document_and_original_revisions(self):
        self.edit_donor([{"file": "water.yaml", "path": ["initial_theta"], "value": [0.2, 0.3]}])
        p = self.preview(["soil"])
        self.assertFalse(p["validation"]["valid"])
        self.assertEqual(self.service.store.get(self.target["id"]), self.target)
        c = self.apply(p)
        self.assertEqual(parse(c["files"]["water.yaml"])["initial_theta"], [0.2, 0.3])
        for f in self.target["files"]:
            if f != "water.yaml":
                self.assertEqual(c["files"][f], self.target["files"][f])
        self.assertEqual(self.service.store.get(self.target["id"], 1), self.target)
        self.assertEqual(c["component_origins"]["soil"]["donor_revision_id"], self.donor["revision_id"])

    def test_incomplete_unselected_source_is_a_preview_finding(self):
        self.target["files"] = render_edits(self.target["files"], [{"file": "case.yaml", "path": ["import", "elevation"],
                           "value": {"path": "source/not-uploaded.npy"}}], 2_097_152)
        self.target = self.service.store.save(self.target, self.target["revision"])
        with mock.patch.object(self.service, "native_case", side_effect=GuiError("source_missing", "Upload the missing source.", 422)):
            plan = self.preview(["soil"])
        self.assertFalse(plan["validation"]["valid"])
        self.assertFalse(plan["validation"]["execution_ready"])
        self.assertIn("Upload", plan["validation"]["findings"][0]["message"])
        saved = self.apply(plan)
        self.assertEqual(saved["files"]["case.yaml"], self.target["files"]["case.yaml"])

    def test_apply_refuses_changed_target_and_replaying_old_plan(self):
        p = self.preview(["soil"])
        self.service.put(self.target["id"], {"base_revision": 1, "name": "Changed elsewhere"})
        with self.assertRaises(GuiError) as err:
            self.apply(p)
        self.assertEqual(err.exception.code, "component_preview")

    def test_asset_namespace_preserves_original_target_references(self):
        for attr, payload in [("target", b"target"), ("donor", b"donor")]:
            c = getattr(self, attr)
            c = self.service.dispatch("POST", f"/api/cases/{c['id']}/assets", {"base_revision": 1,
                 "name": "source/layout.csv", "data_base64": base64.b64encode(payload).decode()})
            setattr(self, attr, c)
        self.edit_donor([{"file": "case.yaml", "path": ["import", "vegetation"],
                          "value": {"objects": {"path": "source/layout.csv"}}}])
        p = self.preview(["plants"])
        c = self.apply(p)
        source = parse(c["files"]["case.yaml"])["import"]["vegetation"]["objects"]["path"]
        self.assertTrue(source.startswith("source/imports/"))
        self.assertEqual({a["name"] for a in c["assets"]}, {"source/layout.csv", source})
        self.assertEqual(self.service.store.get(self.donor["id"]), self.donor)

    def test_landscape_seed_policy_is_explicit_and_wind_subset_order_is_preserved(self):
        self.edit_donor([{"file": "case.yaml", "path": ["seed"], "value": 77},
                         {"file": "wind.yaml", "path": ["wind_forcing", "blocks"],
                          "value": [{"duration_s": i + 1, "shear_velocity_m_s": .6, "direction_deg": 90.} for i in range(3)]}])
        with self.assertRaises(GuiError) as err:
            self.preview(["landscape"])
        self.assertEqual(err.exception.code, "component_seed")
        c = self.apply(self.preview(["landscape", "wind_blocks"], seed_policy="target", wind_indices=[2, 0], wind_strategy="replace"))
        self.assertEqual(parse(c["files"]["case.yaml"])["seed"], 42)
        self.assertEqual([x["duration_s"] for x in parse(c["files"]["wind.yaml"])["wind_forcing"]["blocks"]], [3, 1])


if __name__ == "__main__":
    unittest.main()
