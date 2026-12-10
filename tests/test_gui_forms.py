"""Form controls backend: structured edit ops, native metadata, versions, preview seeds.

Native-backed tests use the committed MAPLE/SYRUP snapshots exactly as the
GUI does and skip (not pass) when those sources are unavailable.
"""
from pathlib import Path
import base64
import dataclasses
import importlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from masy.gui.documents import GuiError, parse, render_edits
from masy.gui.service import Service

ROOTS = {"maple": os.environ.get("MSL_TEST_MAPLE_ROOT", "/home/okin/MAPLE"), "syrup": os.environ.get("MSL_TEST_SYRUP_ROOT", "/home/okin/SYRUP"), "leaf": os.environ.get("MSL_TEST_LEAF_ROOT", "/home/okin/LEAF")}
STATIC = Path(__file__).resolve().parents[1] / "src" / "masy" / "gui" / "static"


def edit(files, *edits):
    return render_edits(files, list(edits), 2_097_152)


# Fixture native capabilities for manual-set creation (metadata only).
ACTIVATION_CAPS = {"manual_parameters": True, "native_validation": True, "details": ["fixture"],
                   "reduced_activation": {"available": True, "policies": ["block_initiation_continuation", "impact_only"],
                                          "production_default": "block_initiation_continuation",
                                          "production_default_verified": True, "direct_construction_default": "impact_only",
                                          "source": "test fixture"}}


def patch_capabilities(test, service):
    original = service.native.call
    def call(operation, **kw):
        return json.loads(json.dumps(ACTIVATION_CAPS)) if operation == "capabilities" else original(operation, **kw)
    patcher = mock.patch.object(service.native, "call", side_effect=call)
    patcher.start()
    test.addCleanup(patcher.stop)


class StructuredEditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.service = Service(Path(self.temp.name) / "library", ROOTS, [self.temp.name])
        self.case = self.service.dispatch("POST", "/api/cases", {"name": "Forms", "mode": "msl"})
        self.files = dict(self.case["files"])
        self.files["case.yaml"] += "unknown_imported_block:\n  keep: [1, 2.50, {deep: true}]\n"

    def doc(self, files, name="case.yaml"):
        return parse(files[name])

    def test_legacy_set_edit_is_unchanged(self):
        out = edit(self.files, {"file": "case.yaml", "path": ["geometry", "nx"], "value": 40})
        self.assertEqual(self.doc(out)["geometry"]["nx"], 40)
        self.assertEqual(out["water.yaml"], self.files["water.yaml"])
        self.assertEqual(self.doc(out)["unknown_imported_block"], {"keep": [1, 2.5, {"deep": True}]})

    def test_remove_preserves_unrelated_keys_and_documents(self):
        out = edit(self.files, {"file": "case.yaml", "path": ["topography", "perturbation", "relief_m"], "op": "remove"})
        doc = self.doc(out)
        self.assertNotIn("relief_m", doc["topography"]["perturbation"])
        self.assertIn("correlation_length_m", doc["topography"]["perturbation"])
        self.assertEqual(doc["unknown_imported_block"], self.doc(self.files)["unknown_imported_block"])
        for name in ("model.yaml", "wind.yaml", "water.yaml", "leaf.yaml"):
            self.assertEqual(out[name], self.files[name])
        # Removing an absent optional key is an idempotent "use native default".
        again = edit(out, {"file": "case.yaml", "path": ["topography", "perturbation", "relief_m"], "op": "remove"})
        self.assertEqual(self.doc(again), doc)

    def test_boundary_periodic_removes_inflow_only(self):
        files = edit(self.files, {"file": "case.yaml", "path": ["geometry", "boundary_x"],
                                  "value": {"kind": "prescribed", "inflow_flux_kg_m_s": {"sand": 0.001}, "note": "kept"}})
        out = edit(files, {"file": "case.yaml", "path": ["geometry", "boundary_x", "inflow_flux_kg_m_s"], "op": "remove",
                           "expect": {"sand": 0.001}},
                   {"file": "case.yaml", "path": ["geometry", "boundary_x", "kind"], "value": "periodic"})
        self.assertEqual(self.doc(out)["geometry"]["boundary_x"], {"kind": "periodic", "note": "kept"})
        self.assertEqual(self.doc(out)["geometry"]["boundary_y"], "periodic")

    def test_nested_list_insert_move_delete_with_stale_guard(self):
        p = ["grain_classes"]
        out = edit(self.files, {"file": "case.yaml", "path": p + [1], "op": "insert", "value": {"class_id": "silt"}})
        out = edit(out, {"file": "case.yaml", "path": p + [2], "op": "insert", "value": {}})
        ids = [c.get("class_id") for c in self.doc(out)["grain_classes"]]
        self.assertEqual(ids, ["sand", "silt", None])
        moved = edit(out, {"file": "case.yaml", "path": p + [0], "op": "move", "to": 1, "expect": self.doc(out)["grain_classes"][0]})
        self.assertEqual([c.get("class_id") for c in self.doc(moved)["grain_classes"]], ["silt", "sand", None])
        # A delete prepared against the old order must not remove another row.
        with self.assertRaises(GuiError) as err:
            edit(moved, {"file": "case.yaml", "path": p + [0], "op": "remove", "expect": self.doc(out)["grain_classes"][0]})
        self.assertEqual(err.exception.code, "edit_stale")
        # Failed batches change nothing (render is atomic).
        with self.assertRaises(GuiError):
            edit(moved, {"file": "case.yaml", "path": ["seed"], "value": 7},
                 {"file": "case.yaml", "path": p + [9], "op": "remove"})
        # Insert creates a missing list only at index 0.
        made = edit(self.files, {"file": "case.yaml", "path": ["stratigraphy", "layers", 0], "op": "insert", "value": {}})
        self.assertEqual(self.doc(made)["stratigraphy"], {"layers": [{}]})
        with self.assertRaises(GuiError):
            edit(self.files, {"file": "case.yaml", "path": ["stratigraphy", "layers", 1], "op": "insert", "value": {}})

    def test_stale_scalar_set_after_a_list_index_shift_is_refused(self):
        files = edit(self.files, {"file": "water.yaml", "path": ["initial_theta"], "value": [0.1, 0.2, 0.3]})
        shifted = edit(files, {"file": "water.yaml", "path": ["initial_theta", 0], "op": "remove", "expect": 0.1})
        with self.assertRaises(GuiError) as err:
            edit(shifted, {"file": "water.yaml", "path": ["initial_theta", 1], "value": 0.25, "expect": 0.2})
        self.assertEqual(err.exception.code, "edit_stale")
        self.assertEqual(parse(shifted["water.yaml"])["initial_theta"], [0.2, 0.3])

    def test_browser_guards_accept_integral_floats_but_keep_booleans_distinct(self):
        files = edit(self.files, {"file": "water.yaml", "path": ["initial_theta"], "value": [0.0, 1.0]})
        updated = edit(files, {"file": "water.yaml", "path": ["initial_theta", 0], "value": 0.2, "expect": 0})
        self.assertEqual(parse(updated["water.yaml"])["initial_theta"], [0.2, 1.0])
        row = {"diameter_m": 0.00025, "particle_density_kg_m3": 2650.0, "is_aggregate": False}
        files = edit(files, {"file": "case.yaml", "path": ["grain_classes"], "value": [row]})
        browser_row = {**row, "particle_density_kg_m3": 2650}
        moved = edit(files, {"file": "case.yaml", "path": ["grain_classes", 0], "op": "remove", "expect": browser_row})
        self.assertEqual(self.doc(moved)["grain_classes"], [])
        with self.assertRaises(GuiError) as err:
            edit(files, {"file": "case.yaml", "path": ["grain_classes", 0], "op": "remove", "expect": {**browser_row, "is_aggregate": 0}})
        self.assertEqual(err.exception.code, "edit_stale")

    def test_malformed_paths_and_ops_rejected(self):
        bad = [
            {"file": "case.yaml", "path": [], "value": 1},
            {"file": "other.yaml", "path": ["a"], "value": 1},
            {"file": "case.yaml", "path": ["a", -1], "value": 1},
            {"file": "case.yaml", "path": ["geometry", "nx", "deeper"], "value": 1},
            {"file": "case.yaml", "path": ["geometry", "nx", "deeper"], "op": "remove"},
            {"file": "case.yaml", "path": ["grain_classes", 7, "x"], "op": "remove"},
            {"file": "case.yaml", "path": ["grain_classes", 0], "op": "move", "to": 5},
            {"file": "case.yaml", "path": ["a"] * 36, "value": 1},
            {"file": "case.yaml", "path": ["grain_classes", 0], "op": "explode"},
            {"file": "case.yaml", "path": ["seed"], "value": 1, "extra": True},
            {"file": "case.yaml", "path": ["seed"], "op": "remove", "value": 1},
            {"file": "case.yaml", "path": ["seed"], "value": float("nan")},
        ]
        for item in bad:
            with self.subTest(item=item), self.assertRaises(GuiError):
                edit(self.files, item)

    def test_remove_under_absent_parent_is_noop(self):
        out = edit(self.files, {"file": "case.yaml", "path": ["missing", "x"], "op": "remove"},
                   {"file": "case.yaml", "path": ["import", "elevation", "transforms", 0, "parameters", "k"], "op": "remove"})
        self.assertEqual({k: v for k, v in self.doc(out).items()}, self.doc(self.files))

    def test_deep_paths_reachable_to_document_limit(self):
        path = ["deep"] + [f"k{i}" for i in range(34)]
        self.assertEqual(len(path), 35)
        out = edit(self.files, {"file": "case.yaml", "path": path, "value": 1.25})
        node = self.doc(out)
        for k in path:
            node = node[k]
        self.assertEqual(node, 1.25)

    def test_flat_and_resolved_transform_steps_edit_effective_value(self):
        base = ["import", "elevation", "transforms"]
        files = edit(self.files, {"file": "case.yaml", "path": base, "value": [
            {"name": "crop", "row_start": 0, "row_stop": 10, "col_start": 0, "col_stop": 10, "extra_flat": "kept"},
            {"name": "gap_fill", "method": "idw", "parameters": {"method": "laplace", "extra_nested": 1}}]})
        # Flat step: edit lives at step level (no shadowing parameters key created).
        out = edit(files, {"file": "case.yaml", "path": base + [0, "row_stop"], "value": 12, "expect": 10})
        step = self.doc(out)["import"]["elevation"]["transforms"][0]
        self.assertEqual(step["row_stop"], 12)
        self.assertNotIn("parameters", step)
        self.assertEqual(step["extra_flat"], "kept")
        # "Use native default" removes BOTH locations atomically, with guards.
        out = edit(out, {"file": "case.yaml", "path": base + [1, "parameters", "method"], "op": "remove", "expect": "laplace"},
                   {"file": "case.yaml", "path": base + [1, "method"], "op": "remove", "expect": "idw"})
        step = self.doc(out)["import"]["elevation"]["transforms"][1]
        self.assertEqual(step, {"name": "gap_fill", "parameters": {"extra_nested": 1}})
        # A stale guard on either location refuses the whole batch.
        with self.assertRaises(GuiError):
            edit(files, {"file": "case.yaml", "path": base + [1, "parameters", "method"], "op": "remove", "expect": "laplace"},
                 {"file": "case.yaml", "path": base + [1, "method"], "op": "remove", "expect": "nearest"})

    def test_unset_string_list_created_and_appended_without_coercion(self):
        src = ["import", "elevation", "source"]
        out = edit(self.files, {"file": "case.yaml", "path": src + ["columns"], "value": [], "expect": None})
        for i, name in enumerate(["x", "y", "007"]):
            out = edit(out, {"file": "case.yaml", "path": src + ["columns", i], "op": "insert", "value": name})
        out = edit(out, {"file": "case.yaml", "path": src + ["columns", 2], "op": "move", "to": 0, "expect": "007"})
        self.assertEqual(self.doc(out)["import"]["elevation"]["source"]["columns"], ["007", "x", "y"])
        # Booleans and nested coordinate arrays keep their types.
        out = edit(out, {"file": "case.yaml", "path": src + ["has_header"], "value": False, "expect": None},
                   {"file": "case.yaml", "path": ["mask_points"], "value": [[0.0, 1.5], [2, "label", True]]})
        doc = self.doc(out)
        self.assertIs(doc["import"]["elevation"]["source"]["has_header"], False)
        self.assertEqual(doc["mask_points"], [[0.0, 1.5], [2, "label", True]])

    def test_client_has_no_lossy_or_unbounded_paths(self):
        text = (STATIC / "app.js").read_text()
        # Source assertions only (Root verifies real browser behaviour).
        self.assertNotIn("rows.slice(0, 20)", text)
        self.assertNotIn("slice(0, 50)", text)
        self.assertNotIn("use the YAML view for the rest", text)
        self.assertNotIn("val.value.trim().toLowerCase() === 'true'", text)
        self.assertIn("parseStrictNumber", text)
        self.assertIn("not set (native default", text)

    def test_static_client_inserts_no_dynamic_html(self):
        text = (STATIC / "app.js").read_text()
        for token in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
            self.assertNotIn(token, text)
        self.assertIn("/api/metadata", text)


class VersionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.service = Service(Path(self.temp.name) / "library", ROOTS, [self.temp.name])
        self.case = self.service.dispatch("POST", "/api/cases", {"name": "History", "mode": "maple"})

    def test_paginated_history_exact_load_and_variant_lineage(self):
        case = self.case
        for i in range(25):
            files = edit(case["files"], {"file": "case.yaml", "path": ["seed"], "value": 100 + i})
            case = self.service.put(case["id"], {"base_revision": case["revision"], "files": files})
        cid = case["id"]
        page0 = self.service.dispatch("GET", f"/api/cases/{cid}/revisions/page/0", {})
        page1 = self.service.dispatch("GET", f"/api/cases/{cid}/revisions/page/1", {})
        self.assertEqual(page0["total"], 26)
        self.assertEqual(len(page0["items"]), 20)
        self.assertEqual(len(page1["items"]), 6)
        self.assertTrue(page0["items"][0]["is_head"])
        self.assertNotIn("files", page0["items"][0])
        old = self.service.dispatch("GET", f"/api/cases/{cid}/revisions/3", {})
        self.assertFalse(old["is_head"])
        self.assertEqual(old["case"], self.service.store.get(cid, 3))
        self.assertEqual(parse(old["case"]["files"]["case.yaml"])["seed"], 101)
        variant = self.service.dispatch("POST", f"/api/cases/{cid}/revisions/3/variant", {})
        self.assertNotEqual(variant["id"], cid)
        self.assertEqual(variant["revision"], 1)
        self.assertEqual(variant["files"], old["case"]["files"])
        self.assertEqual(variant["parent"]["case_id"], cid)
        self.assertEqual(variant["parent"]["revision"], 3)
        self.assertEqual(variant["parent"]["revision_id"], old["case"]["revision_id"])
        # The original head is untouched and an old base revision cannot publish over it.
        self.assertEqual(self.service.store.get(cid)["revision"], 26)
        with self.assertRaises(GuiError) as err:
            self.service.put(cid, {"base_revision": 3, "files": old["case"]["files"]})
        self.assertEqual(err.exception.code, "revision_conflict")
        with self.assertRaises(GuiError):
            self.service.dispatch("GET", f"/api/cases/{cid}/revisions/99", {})

    def add_asset(self, case, name="source/dem.asc", data=b"ncols 1\n"):
        return self.service.dispatch("POST", f"/api/cases/{case['id']}/assets",
                                     {"name": name, "data_base64": base64.b64encode(data).decode(), "base_revision": case["revision"]})

    def test_history_lists_and_recovers_when_head_asset_missing(self):
        intact = self.case
        head = self.add_asset(intact)
        self.assertEqual(head["revision"], 2)
        (self.service.store.root / "blobs" / head["assets"][0]["sha256"]).unlink()
        with self.assertRaises(GuiError) as err:
            self.service.store.get(head["id"])
        self.assertEqual(err.exception.code, "asset_missing")
        listing = self.service.dispatch("GET", f"/api/cases/{head['id']}/revisions/page/0", {})
        by_rev = {i["revision"]: i for i in listing["items"]}
        self.assertEqual(by_rev[2]["integrity"], "asset_missing")
        self.assertTrue(by_rev[2]["is_head"])
        self.assertEqual(by_rev[1]["integrity"], "ok")
        old = self.service.dispatch("GET", f"/api/cases/{head['id']}/revisions/1", {})
        self.assertEqual(old["head_revision"], 2)
        self.assertFalse(old["is_head"])
        # Exact loading of the damaged head still refuses.
        with self.assertRaises(GuiError):
            self.service.dispatch("GET", f"/api/cases/{head['id']}/revisions/2", {})
        variant = self.service.dispatch("POST", f"/api/cases/{head['id']}/revisions/1/variant", {})
        self.assertEqual(variant["files"], intact["files"])
        self.assertEqual(variant["parent"]["revision_id"], intact["revision_id"])

    def test_history_never_reports_unverified_digest_as_ok(self):
        case = self.service.put(self.case["id"], {"base_revision": 1, "files": edit(self.case["files"], {"file": "case.yaml", "path": ["seed"], "value": 5})})
        with sqlite3.connect(self.service.store.db) as db:
            payload = json.loads(db.execute("SELECT payload FROM revisions WHERE case_id=? AND revision=2", (case["id"],)).fetchone()[0])
            payload["name"] = "tampered"
            db.execute("UPDATE revisions SET payload=? WHERE case_id=? AND revision=2", (json.dumps(payload), case["id"]))
        listing = self.service.store.list_revisions(case["id"], 0)
        by_rev = {i["revision"]: i for i in listing["items"]}
        self.assertEqual(by_rev[2]["integrity"], "digest_mismatch")
        self.assertEqual(by_rev[1]["integrity"], "ok")

    def test_default_variant_name_fits_name_limit(self):
        long_case = self.service.dispatch("POST", "/api/cases", {"name": "N" * 160, "mode": "maple"})
        variant = self.service.dispatch("POST", f"/api/cases/{long_case['id']}/revisions/1/variant", {})
        self.assertLessEqual(len(variant["name"]), 160)
        self.assertTrue(variant["name"].endswith("(from revision 1)"))

    def test_variant_copies_source_lineage_under_parent(self):
        patch_capabilities(self, self.service)
        record = self.service.add_parameters({"name": "manual", "coefficient_c": "2.50", "impact_threshold_m_s": "0.21"})
        bound = self.service.apply_parameters(self.case["id"], {"parameter_set_id": record["id"], "base_revision": self.case["revision"]})
        files = edit(bound["files"], {"file": "model.yaml", "path": ["reduced_detachment", "coefficient_c"], "value": 3.0})
        changed = self.service.put(bound["id"], {"base_revision": bound["revision"], "files": files})
        self.assertEqual(changed["parent_parameter_set_id"], record["id"])
        variant = self.service.dispatch("POST", f"/api/cases/{changed['id']}/revisions/{changed['revision']}/variant", {})
        self.assertEqual(variant["parent"]["lineage"]["parent_parameter_set_id"], record["id"])
        self.assertEqual(variant["parent"]["revision"], changed["revision"])
        # The source revision record is unchanged.
        self.assertEqual(self.service.store.get(changed["id"], changed["revision"]), changed)

    def test_variant_keeps_manual_binding_until_inputs_change(self):
        patch_capabilities(self, self.service)
        record = self.service.add_parameters({"name": "manual", "coefficient_c": "2.50", "impact_threshold_m_s": "0.21"})
        bound = self.service.apply_parameters(self.case["id"], {"parameter_set_id": record["id"], "base_revision": self.case["revision"]})
        variant = self.service.dispatch("POST", f"/api/cases/{bound['id']}/revisions/{bound['revision']}/variant", {"name": "Variant"})
        self.assertEqual(variant["parameter_set_id"], record["id"])
        self.assertIsNone(variant["calibration_id"])
        self.assertEqual(self.service.store.get_record("parameters", record["id"])["entered_values"]["coefficient_c"], "2.50")
        files = edit(variant["files"], {"file": "model.yaml", "path": ["reduced_detachment", "coefficient_c"], "value": 3.0})
        changed = self.service.put(variant["id"], {"base_revision": 1, "files": files})
        self.assertIsNone(changed["parameter_set_id"])
        self.assertEqual(changed["parent_parameter_set_id"], record["id"])
        self.assertEqual(self.service.store.get(bound["id"])["parameter_set_id"], record["id"])


class MetadataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.service = Service(Path(self.temp.name) / "library", ROOTS, [self.temp.name])

    def test_unavailable_metadata_is_explicit_not_stale(self):
        with mock.patch.object(self.service.native, "call", side_effect=GuiError("native_source_dirty", "dirty", 409)):
            result = self.service.dispatch("GET", "/api/metadata", {})
        self.assertFalse(result["available"])
        self.assertEqual(result["choices"], [])
        self.assertEqual(result["reason"], "dirty")

    def native_metadata(self):
        result = self.service.metadata()
        if not result["available"]:
            self.skipTest(f"native MAPLE snapshot unavailable: {result['reason']}")
        return result

    def snapshot_imports(self, path):
        from _gui_native_imports import snapshot_imports
        snapshot_imports(self, path)

    def test_choices_equal_owning_native_definitions(self):
        result = self.native_metadata()
        path = self.service.native.snapshot("maple")["path"]
        self.snapshot_imports(path)
        try:
            boundaries = importlib.import_module("maple.core.boundaries")
            ci = importlib.import_module("maple.core.parameters.case_initialization")
            tw = importlib.import_module("maple.core.parameters.topographic_wind")
            apm = importlib.import_module("maple.core.parameters.aeolian_process_mode")
            ds = importlib.import_module("maple.core.parameters.detachment_source")
        except Exception as exc:  # pragma: no cover - environment dependent
            self.fail(f"available native snapshot cannot be imported here: {exc}")
        choices = {(c["file"], c["path"]): c["choices"] for c in result["choices"]}
        self.assertEqual(choices[("case.yaml", "geometry.boundary_x")], [k.value for k in boundaries.BoundaryKind])
        self.assertEqual(set(choices[("case.yaml", "topography.base")]), set(ci._VALID_TOPOGRAPHY_BASES))
        self.assertEqual(set(choices[("model.yaml", "topographic_wind.update_policy.mode")]), set(tw._VALID_UPDATE_POLICY_MODES))
        self.assertEqual(set(choices[("model.yaml", "aeolian_process_mode.mode")]), set(apm._VALID_MODES))
        self.assertEqual(set(choices[("model.yaml", "detachment_source.mode")]), set(ds._VALID_MODES))
        self.assertEqual(set(result["topography_bases"]), set(ci._TOPOGRAPHY_BASE_SECTION_NAMES))
        hill = {f["name"]: f for f in result["topography_bases"]["hill"]["fields"]}
        self.assertTrue(hill["height_m"]["required"])
        self.assertIn("maple", result["source_identity"])

    def test_activation_policies_and_fluid_threshold_match_native(self):
        result = self.native_metadata()
        path = self.service.native.snapshot("maple")["path"]
        self.snapshot_imports(path)
        try:
            rd = importlib.import_module("maple.core.parameters.reduced_detachment")
            ft = importlib.import_module("maple.core.parameters.fluid_threshold")
        except Exception as exc:  # pragma: no cover - environment dependent
            self.fail(f"available native snapshot cannot be imported here: {exc}")
        choices = {(c["file"], c["path"]): c["choices"] for c in result["choices"]}
        self.assertEqual(set(choices[("model.yaml", "reduced_detachment.activation_policy")]), set(rd._VALID_ACTIVATION_POLICIES))
        self.assertEqual(set(choices[("model.yaml", "fluid_threshold.law")]), set(ft._VALID_THRESHOLD_LAWS))
        activation = result["wind"]["reduced_activation"]
        self.assertEqual(set(activation["policies"]), set(rd._VALID_ACTIVATION_POLICIES))
        self.assertEqual(activation["direct_construction_default"], rd.ReducedDetachmentSpec().activation_policy)
        if activation["production_default_verified"] and hasattr(rd, "RESOLVED_DEFAULT_ACTIVATION_POLICY"):
            self.assertEqual(activation["production_default"], rd.RESOLVED_DEFAULT_ACTIVATION_POLICY)
        schemas = {(s["file"], s["path"]): s for s in result["schemas"]}
        names = {f["name"] for f in schemas[("model.yaml", "fluid_threshold")]["fields"]}
        self.assertEqual(names, {f.name for f in dataclasses.fields(ft.FluidThresholdSpec)})
        # No invented direct u*ft override.
        self.assertFalse(any("threshold_m_s" in n or n.startswith("u_") for n in names))

    def test_new_native_constants_units_and_transform_forms(self):
        result = self.native_metadata()
        path = self.service.native.snapshot("maple")["path"]
        self.snapshot_imports(path)
        try:
            geometry = importlib.import_module("maple.core.parameters.geometry")
            ci = importlib.import_module("maple.core.parameters.case_import")
        except Exception as exc:  # pragma: no cover - environment dependent
            self.skipTest(f"cannot import native snapshot here: {exc}")
        choices = {(c["file"], c["path"]): c["choices"] for c in result["choices"]}
        self.assertEqual(choices[("case.yaml", "geometry.surface_edge_policy")], list(geometry.SURFACE_EDGE_POLICIES))
        self.assertEqual(choices[("case.yaml", "import.*.source.value_kind")], list(ci._UNIT_TABLES))
        self.assertEqual(result["transforms"]["value_units_by_kind"], {k: list(v) for k, v in ci._UNIT_TABLES.items()})
        schemas = {(s["file"], s["path"]): s for s in result["schemas"]}
        geo = {f["name"]: f for f in schemas[("case.yaml", "geometry")]["fields"]}
        self.assertEqual(geo["surface_edge_policy"]["default"], geometry.SURFACE_EDGE_POLICY_FOLLOW_TRANSPORT)
        src = {f["name"]: f for f in schemas[("case.yaml", "import.*.source")]["fields"]}
        self.assertIs(src["has_header"]["default"], True)
        self.assertTrue(str(src["columns"]["type"]).startswith("tuple"))
        crop = result["transforms"]["steps"]["crop"]
        self.assertEqual(sorted(crop["integer"]), sorted(["row_start", "row_stop", "col_start", "col_stop"]))
        # Every integer hint names a real parameter of its native step.
        for step, spec in result["transforms"]["steps"].items():
            self.assertTrue(set(spec["integer"]) <= set(spec["required"]) | set(spec["optional"]), step)
        # A native flat-form imported recipe step resolves and validates natively.
        spec = ci.resolve_transform_step({"name": "crop", "row_start": 0, "row_stop": 4, "col_start": 0, "col_stop": 4}, "t")
        self.assertEqual(ci.validate_transform_step(spec, "t"), [])

    def test_syrup_choices_and_layer_shapes_match_native(self):
        result = self.native_metadata()
        syrup = result.get("syrup_soil_layers")
        if not syrup:
            self.skipTest("SYRUP snapshot unavailable")
        try:
            path = self.service.native.snapshot("syrup")["path"]
        except Exception as exc:  # pragma: no cover - environment dependent
            self.skipTest(f"SYRUP snapshot unavailable: {exc}")
        self.snapshot_imports(path)
        try:
            ss = importlib.import_module("maple_syrup.subsurface")
        except Exception as exc:  # pragma: no cover - environment dependent
            self.skipTest(f"cannot import SYRUP snapshot here: {exc}")
        choices = {(c["file"], c["path"]): c["choices"] for c in result["choices"]}
        self.assertEqual(choices[("water.yaml", "soil_layers.diffusion_mode")], list(ss.DIFFUSION_MODES))
        self.assertEqual(choices[("water.yaml", "soil_layers.bottom_drainage")], list(ss.BOTTOM_DRAINAGE_MODES))
        params = {p["name"]: p for p in syrup["parameters"]}
        self.assertEqual({n for n, p in params.items() if p.get("shape") == "layer"}, {"theta_residual", "theta_field_capacity", "theta_saturation"})
        self.assertEqual({n for n, p in params.items() if p.get("shape") == "interface"}, {"diffusivity_m2_s", "interface_conductivity_m_s"})
        self.assertEqual({n for n, p in params.items() if p.get("shape") == "scalar"}, {"theta_evaporation_stress", "evaporation_factor", "diffusion_coefficient"})
        self.assertIs(params["gravity_drainage"]["default"], True)
        # Native shape behaviour behind the adapter: interface arrays are L-1, scalars refuse lists.
        # Lazy imports inside SYRUP must see this test's exact MAPLE snapshot,
        # rather than a cached module from an earlier, removed temp library.
        paths = [self.service.native.snapshot("maple")["path"], path]
        code = "import sys\nsys.path[:0] = " + repr(paths) + "\n" + '''
from maple_syrup import subsurface as ss
common = dict(theta_residual=0.05, theta_field_capacity=0.2, theta_saturation=0.4, theta_evaporation_stress=0.1)
ss.soil_layers([0.0, 0.1, 0.3, 0.6], diffusivity_m2_s=[1e-7, 2e-7], **common)
for values in (
    dict(diffusivity_m2_s=[1e-7, 2e-7, 3e-7], **common),
    dict(diffusivity_m2_s=1e-7, **{**common, "theta_evaporation_stress": [0.1, 0.1, 0.1]}),
):
    try:
        ss.soil_layers([0.0, 0.1, 0.3, 0.6], **values)
    except ValueError:
        pass
    else:
        raise AssertionError("native accepted an invalid soil value shape")
'''
        result = subprocess.run([sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)


class DescribeDataclassTests(unittest.TestCase):
    def test_failing_default_factory_reports_unavailable_not_none(self):
        from masy.gui.native_child import describe_dataclass

        def broken():
            raise RuntimeError("factory needs runtime state")

        @dataclasses.dataclass
        class Spec:
            ok: list = dataclasses.field(default_factory=list)
            bad: list = dataclasses.field(default_factory=broken)

        out = {f["name"]: f for f in describe_dataclass(Spec, [0])["fields"]}
        self.assertEqual(out["ok"]["default"], [])
        self.assertNotIn("default", out["bad"])
        self.assertIn("RuntimeError", out["bad"]["default_unavailable"])
        self.assertFalse(out["bad"]["required"])


class NativePreviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.service = Service(Path(self.temp.name) / "library", ROOTS, [self.temp.name])
        self.case = self.service.dispatch("POST", "/api/cases", {"name": "Terrain", "mode": "maple"})

    def preview(self, files):
        try:
            r = self.service.dispatch("POST", f"/api/cases/{self.case['id']}/preview", {"files": files, "mode": "maple"})
        except GuiError as exc:
            self.skipTest(f"native preview unavailable: {exc.message}")
        if not r.get("available"):
            self.skipTest(f"native preview unavailable: {r.get('reason')}")
        return r

    def test_terrain_form_seed_reproducibility_and_saved_new_seed(self):
        files = edit(self.case["files"],
                     {"file": "case.yaml", "path": ["topography", "perturbation", "relief_m"], "value": 0.01})
        flat = self.preview(files)
        again = self.preview(files)
        self.assertEqual(flat["elevation_m"], again["elevation_m"])
        # The preview reports the seed native actually used for these exact files.
        self.assertEqual(flat["seed"], parse(files["case.yaml"])["seed"])
        hill = edit(files, {"file": "case.yaml", "path": ["topography", "base"], "value": "hill"},
                    {"file": "case.yaml", "path": ["topography", "hill"], "value": {"height_m": 0.2, "width_m": 2.0}})
        self.assertNotEqual(self.preview(hill)["elevation_m"], flat["elevation_m"])
        reseeded = edit(files, {"file": "case.yaml", "path": ["seed"], "value": 987654321})
        self.assertNotEqual(self.preview(reseeded)["elevation_m"], flat["elevation_m"])
        saved = self.service.put(self.case["id"], {"base_revision": self.case["revision"], "files": reseeded})
        self.assertEqual(parse(saved["files"]["case.yaml"])["seed"], 987654321)


if __name__ == "__main__":
    unittest.main()
