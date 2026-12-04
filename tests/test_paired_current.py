"""Versioned paired inputs and runtime profiles cannot silently change physics."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from masy import paired_current_runner as current
from masy import paired_terrain_runner as legacy
from masy import triplet_current_terrain_runtime as runtime
from masy import triplet_terrain_runtime as old_runtime


class CurrentPairedTests(unittest.TestCase):
    def inputs(self, root, *, schema, controls):
        files = {}
        for name in (*legacy.REQUIRED_FILES, "case/case.yaml"):
            path = root / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"labelled validator fixture\n")
            files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        record = {"schema": schema, "controls": controls, "files": files,
            "scenario_kind": "wind", "genesis": {"directory": str(root), "manifest_sha256": "a" * 64}}
        raw = json.dumps(record).encode()
        (root / "input_manifest.json").write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    def test_v2_and_legacy_inputs_cannot_be_interchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sha = self.inputs(root, schema=current.INPUT_SCHEMA,
                controls={"friction_factor": 5.0, "hydraulics": {"kind": "local_inertial"}})
            # Metadata-only parsing can validate v2 without importing any native model.
            legacy.validate_inputs(root, sha, schema=current.INPUT_SCHEMA)
            with self.assertRaises(legacy.PairedRunError):
                legacy.validate_inputs(root, sha)
            self.assertFalse((root / "output").exists())

    def test_v2_requires_explicit_hydraulic_parameters(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sha = self.inputs(root, schema=current.INPUT_SCHEMA, controls={"friction_factor": 5.0})
            with self.assertRaises(legacy.PairedRunError):
                legacy.validate_inputs(root, sha, schema=current.INPUT_SCHEMA)

    def test_method5_refuses_the_incompatible_exterior_contract_before_native_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sha = self.inputs(root, schema=current.INPUT_SCHEMA,
                controls={"friction_factor": 5.0, "hydraulics": {"kind": "method5"}})
            with self.assertRaisesRegex(legacy.PairedRunError, "per-face exterior elevations"):
                current.validate_inputs(root, sha)
            self.assertFalse((root / "output").exists())

    def test_current_runtime_cannot_retag_old_qualification(self):
        self.assertNotEqual(runtime.LOCK_SCHEMA, old_runtime.LOCK_SCHEMA)
        self.assertNotEqual(runtime.NATIVE_PROFILE, old_runtime.NATIVE_PROFILE)
        self.assertIn("triplet_current_terrain_runtime", runtime.BOOTSTRAP)
        self.assertIn("20261203", runtime.PROFILE)
        with self.assertRaisesRegex(ValueError, "genuine cold terrain runtime"):
            current.main([], runtime=object())

    def test_current_wind_is_separately_pinned_for_every_solver(self):
        from masy import paired_current_wind as wind
        from masy import paired_donor_restart_wind as old
        self.assertIs(current.wind_api(None), wind)
        self.assertNotEqual(wind.SYRUP_PACKAGE_SHA256, old.SYRUP_PACKAGE_SHA256)
        self.assertEqual(wind.MAPLE_COMMIT, "cac231e92ce963ee749a413be50ae8fd5d0c1e2c")


if __name__ == "__main__":
    unittest.main()
