"""Strict masy.coupling_controls.v1 reader/validator (no physics, no runs)."""
from pathlib import Path
import hashlib
import os
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from masy import coupling_controls as cc

GOOD = "schema: masy.coupling_controls.v1\nwind_soil_water_policy: remove_net_erosion\n"


class ValidatorTests(unittest.TestCase):
    def test_absent_is_native_preserve_default(self):
        controls = cc.validate_coupling_controls(None)
        self.assertEqual(controls.wind_soil_water_policy, "preserve")
        self.assertFalse(controls.authored)
        self.assertEqual(cc.DEFAULT_POLICY, "preserve")
        self.assertEqual(cc.POLICIES, ("preserve", "remove_net_erosion"))

    def test_exact_authored_values(self):
        for policy in cc.POLICIES:
            controls = cc.validate_coupling_controls({"schema": cc.SCHEMA, "wind_soil_water_policy": policy})
            self.assertTrue(controls.authored)
            self.assertEqual(controls.canonical(), {"schema": "masy.coupling_controls.v1", "wind_soil_water_policy": policy})

    def test_strict_refusals(self):
        bad = [{}, [], "preserve", {"schema": cc.SCHEMA}, {"wind_soil_water_policy": "preserve"},
               {"schema": "masy.coupling_controls.v2", "wind_soil_water_policy": "preserve"},
               {"schema": cc.SCHEMA, "wind_soil_water_policy": "PRESERVE"},
               {"schema": cc.SCHEMA, "wind_soil_water_policy": True},
               {"schema": cc.SCHEMA, "wind_soil_water_policy": None},
               {"schema": cc.SCHEMA, "wind_soil_water_policy": "remove_net_erosion", "profile": "numpy"},
               {1: "x", "schema": cc.SCHEMA, "wind_soil_water_policy": "preserve"}]
        for raw in bad:
            with self.subTest(raw=raw), self.assertRaises(cc.CouplingControlsError):
                cc.validate_coupling_controls(raw)

    def test_text_parser_refuses_duplicates_aliases_empty_and_oversize(self):
        self.assertEqual(cc.parse_coupling_controls_text(GOOD).wind_soil_water_policy, "remove_net_erosion")
        for text in ("", "schema: masy.coupling_controls.v1\nschema: masy.coupling_controls.v1\nwind_soil_water_policy: preserve\n",
                     "a: &x preserve\nschema: masy.coupling_controls.v1\nwind_soil_water_policy: *x\n",
                     "schema: [unclosed\n", GOOD + "#" * cc.MAX_BYTES):
            with self.subTest(text=text[:40]), self.assertRaises(cc.CouplingControlsError):
                cc.parse_coupling_controls_text(text)

    def test_mode_findings_limit_opt_in_to_bare_maple_syrup(self):
        remove = cc.validate_coupling_controls({"schema": cc.SCHEMA, "wind_soil_water_policy": "remove_net_erosion"})
        preserve = cc.validate_coupling_controls({"schema": cc.SCHEMA, "wind_soil_water_policy": "preserve"})
        self.assertEqual([f["severity"] for f in cc.mode_findings(remove, "maple_syrup")], ["warning"])
        for mode in ("maple", "syrup", "syrup_leaf", "msl"):
            self.assertEqual([f["severity"] for f in cc.mode_findings(remove, mode)], ["error"])
            self.assertEqual(cc.mode_findings(preserve, mode), [])

    def test_capability_states_limits_without_extra_claims(self):
        limits = cc.CAPABILITY["limits"]
        for phrase in ("bare MAPLE-SYRUP", "resident Dense CUDA", "NumPy", "water.yaml"):
            self.assertIn(phrase, limits)
        text = cc.CAPABILITY["explanations"]["remove_net_erosion"]
        for phrase in ("net-eroded", "prewind", "No water is added on deposition", "surface water is not removed", "not ET"):
            self.assertIn(phrase, text)


class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_absent_file(self):
        self.assertEqual(cc.read_coupling_controls(self.dir),
                         {"controls": {"schema": cc.SCHEMA, "wind_soil_water_policy": "preserve"}, "authored": False, "file_sha256": None})

    def test_reads_exact_bytes_read_only(self):
        path = self.dir / "coupling.yaml"
        path.write_bytes(GOOD.encode())
        before = path.stat().st_mtime_ns
        result = cc.read_coupling_controls(self.dir)
        self.assertEqual(result["file_sha256"], hashlib.sha256(GOOD.encode()).hexdigest())
        self.assertEqual(result["controls"]["wind_soil_water_policy"], "remove_net_erosion")
        self.assertEqual(path.read_bytes(), GOOD.encode())
        self.assertEqual(path.stat().st_mtime_ns, before)

    def test_symlink_and_directory_refused(self):
        target = self.dir / "elsewhere.yaml"
        target.write_text(GOOD)
        link = self.dir / "coupling.yaml"
        try:
            os.symlink(target, link)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable")
        with self.assertRaises(cc.CouplingControlsError):
            cc.read_coupling_controls(self.dir)
        link.unlink()
        link.mkdir()
        with self.assertRaises(cc.CouplingControlsError):
            cc.read_coupling_controls(self.dir)

    def test_controls_hash_ignores_layout_only(self):
        a = cc.parse_coupling_controls_text(GOOD)
        b = cc.parse_coupling_controls_text("# note\nwind_soil_water_policy: remove_net_erosion\nschema: masy.coupling_controls.v1\n")
        self.assertEqual(cc.controls_sha256(a), cc.controls_sha256(b))
        self.assertNotEqual(cc.controls_sha256(a), cc.controls_sha256(cc.validate_coupling_controls(None)))


if __name__ == "__main__":
    unittest.main()
