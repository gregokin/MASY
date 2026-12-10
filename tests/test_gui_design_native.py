"""Actual native authoring APIs with synthetic/source-owned fixtures, no transport."""
import base64
from pathlib import Path
import os
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from masy.gui.service import Service
from masy.gui.documents import GuiError, render_edits

ROOTS = {"maple": os.environ.get("MSL_TEST_MAPLE_ROOT", "/home/okin/MAPLE"), "syrup": os.environ.get("MSL_TEST_SYRUP_ROOT", "/home/okin/SYRUP"), "leaf": os.environ.get("MSL_TEST_LEAF_ROOT", "/home/okin/LEAF")}


class NativeDesignTests(unittest.TestCase):
    def setUp(self):
        if not all(Path(p).is_dir() for p in ROOTS.values()):
            self.skipTest("native sources unavailable")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.s = Service(Path(self.tmp.name) / "library", ROOTS)
        self.c = self.s.store.create("Synthetic design", "maple")

    def edit(self, path, value):
        self.c["files"] = render_edits(self.c["files"], [{"file": "case.yaml", "path": path, "value": value}], 2_097_152)
        self.c = self.s.store.save(self.c, self.c["revision"])

    def test_hard_base_world_and_negative_total_surface(self):
        self.edit(["fixed_base"], {"elevation_m": {"builder": "uniform", "uniform": {"value": 2.0}}, "sediment_input": "thickness"})
        r = self.s.native_case("preview", self.c)
        self.assertTrue(r["available"], r)
        self.assertEqual(r["fixed_base_m"][0][0], 2.)
        self.assertAlmostEqual(r["elevation_m"][0][0], r["sediment_thickness_m"][0][0] + 2.)
        self.edit(["fixed_base", "sediment_input"], "total_surface")
        r = self.s.native_case("preview", self.c)
        self.assertFalse(r["available"], r)
        self.assertIn("negative", r["reason"].lower())

    def test_native_generation_repeats_saves_source_anchors_and_guards_stale(self):
        fixture = Path(ROOTS["leaf"]) / "examples/phase0/species.json"
        if not fixture.exists():
            self.skipTest("source-owned illustrative catalog unavailable")
        self.c = self.s.dispatch("POST", f"/api/cases/{self.c['id']}/assets", {"base_revision": self.c["revision"], "name": "source/species.json", "data_base64": base64.b64encode(fixture.read_bytes()).decode()})
        route = f"/api/cases/{self.c['id']}/plants/"
        self.s.limits["max_generator_species"] = 1
        with self.assertRaises(GuiError):
            self.s.dispatch("POST", route + "catalog", {"base_revision": self.c["revision"], "catalog_asset": "source/species.json"})
        self.s.limits["max_generator_species"] = 128
        cat = self.s.dispatch("POST", route + "catalog", {"base_revision": self.c["revision"], "catalog_asset": "source/species.json"})
        cfg = {"domain": cat["domain"], "seed": 123, "overlap": "allowed", "limits": {"max_plants": 1000}, "species": {"grass": {"target_cover": .08, "diameter_mean_m": .5, "diameter_std_m": 0.}}}
        args = {"base_revision": self.c["revision"], "catalog_asset": "source/species.json", "config": cfg}
        a = self.s.dispatch("POST", route + "generate", args)
        b = self.s.dispatch("POST", route + "generate", args)
        self.assertEqual(a["generation_id"], b["generation_id"])
        self.assertEqual(a["preview"]["plants"], b["preview"]["plants"])
        self.assertGreater(a["report"]["n_plants"], 0)
        self.assertEqual(self.s.store.get(self.c["id"])["revision"], self.c["revision"])
        with self.assertRaises(GuiError):
            self.s.dispatch("POST", route + "apply", {"generation_id": a["generation_id"]})
        saved = self.s.dispatch("POST", route + "apply", {"generation_id": a["generation_id"], "replace_existing": True})
        self.assertEqual(saved["revision"], self.c["revision"] + 1)
        csv = next(x for x in saved["assets"] if x["name"].endswith("plants.csv"))
        self.assertIn("SURFACE", (self.s.store.root / "blobs" / csv["sha256"]).read_text())
        preview = self.s.native_case("preview", saved)
        self.assertTrue(preview["available"], preview)
        self.assertEqual(len(preview["plants"]), a["report"]["n_plants"])
        self.assertEqual(saved["files"]["water.yaml"], self.c["files"]["water.yaml"])
        target = self.s.store.create("Population import target", "maple")
        plan = self.s.dispatch("POST", f"/api/cases/{target['id']}/components/preview",
                               {"base_revision": target["revision"], "donor_case_id": saved["id"],
                                "donor_revision": saved["revision"], "components": ["plants"]})
        imported = self.s.dispatch("POST", f"/api/cases/{target['id']}/components/apply", {"preview_id": plan["preview_id"]})
        imported_preview = self.s.native_case("preview", imported)
        self.assertTrue(imported_preview["available"], imported_preview)
        self.assertEqual(len(imported_preview["plants"]), a["report"]["n_plants"])
        self.assertTrue(any(x["name"].endswith("plants.metadata.json") for x in imported["assets"]))
        self.assertTrue(all(x["name"].startswith("source/imports/") for x in imported["assets"]))
        plan = self.s.dispatch("POST", route.replace("plants/", "components/preview"),
                               {"base_revision": saved["revision"], "donor_case_id": imported["id"],
                                "donor_revision": imported["revision"], "components": ["plants"]})
        replaced = self.s.dispatch("POST", route.replace("plants/", "components/apply"), {"preview_id": plan["preview_id"]})
        self.assertIn("previous_plant_generation", replaced)
        another = self.s.dispatch("POST", route + "generate", {**args, "base_revision": replaced["revision"], "config": {**cfg, "seed": 124}})
        chosen = self.s.dispatch("POST", route + "apply", {"generation_id": another["generation_id"], "replace_existing": True})
        self.assertEqual(len(chosen["assets"]), len(replaced["assets"]))
        self.assertNotIn("plants", chosen["component_origins"])
        self.assertEqual(chosen["previous_component_origins"]["plants"], replaced["component_origins"]["plants"])
        self.assertFalse({a["name"] for a in saved["assets"] if "/generated/" in a["name"]}
                         & {a["name"] for a in chosen["assets"]})
        self.assertTrue({a["name"] for a in replaced["assets"] if "/imports/" in a["name"]}
                        <= {a["name"] for a in chosen["assets"]})
        self.assertEqual(self.s.store.get(saved["id"], saved["revision"]), saved)
        self.assertTrue((self.s.store.root / "blobs" / csv["sha256"]).is_file())
        with self.assertRaises(GuiError):
            self.s.dispatch("POST", route + "apply", {"generation_id": a["generation_id"], "replace_existing": True})
        self.assertEqual(self.s.store.get(self.c["id"])["revision"], chosen["revision"])

    def test_same_population_can_be_regenerated_and_used_after_worker_restart(self):
        fixture = Path(ROOTS["leaf"]) / "examples/phase0/species.json"
        if not fixture.exists():
            self.skipTest("source-owned illustrative catalog unavailable")
        self.c = self.s.dispatch("POST", f"/api/cases/{self.c['id']}/assets", {"base_revision": 1, "name": "source/species.json", "data_base64": base64.b64encode(fixture.read_bytes()).decode()})
        route = f"/api/cases/{self.c['id']}/plants/"
        data = {"base_revision": self.c["revision"], "catalog_asset": "source/species.json"}
        cat = self.s.dispatch("POST", route + "catalog", data)
        data["config"] = {"domain": cat["domain"], "seed": 123, "limits": {"max_plants": 1000}, "species": {"grass": {"target_cover": .08, "diameter_mean_m": .5, "diameter_std_m": 0.}}}
        first = self.s.dispatch("POST", route + "generate", data)
        restarted = Service(self.s.store.root, ROOTS)
        second = restarted.dispatch("POST", route + "generate", data)
        self.assertNotEqual(first["generation_id"], second["generation_id"])
        self.assertEqual(first["preview"]["plants"], second["preview"]["plants"])
        with self.assertRaises(GuiError):
            restarted.dispatch("POST", route + "apply", {"generation_id": first["generation_id"], "replace_existing": True})
        used = restarted.dispatch("POST", route + "apply", {"generation_id": second["generation_id"], "replace_existing": True})
        self.assertEqual(used["revision"], self.c["revision"] + 1)
