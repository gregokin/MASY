"""Profile and restart metadata guards; native transport has separate checks."""
from pathlib import Path
import tempfile
import unittest
import test_paired_restart as fixtures
from masy import paired_restart as restart
from masy import paired_current_runner as old_runner
from masy import paired_manual_runner as runner
from masy import paired_current_wind as old_wind
from masy import paired_manual_wind as wind
from masy import triplet_current_terrain_runtime as old_runtime
from masy import triplet_manual_terrain_runtime as runtime


class ManualProfileTests(unittest.TestCase):
    def test_old_runtime_and_wind_source_cannot_be_retagged(self):
        self.assertNotEqual(runtime.LOCK_SCHEMA, old_runtime.LOCK_SCHEMA)
        self.assertNotEqual(runtime.NATIVE_PROFILE, old_runtime.NATIVE_PROFILE)
        self.assertNotEqual(wind.MAPLE_COMMIT, old_wind.MAPLE_COMMIT)
        self.assertNotEqual(wind.SYRUP_PACKAGE_SHA256, old_wind.SYRUP_PACKAGE_SHA256)
        self.assertIs(runner.wind_api(None), wind)
        self.assertIs(old_runner.wind_api(None), old_wind)
        self.assertIsNone(old_runner.CurrentRun.parameter_identity(None, object()))
        with self.assertRaisesRegex(ValueError, "genuine cold terrain runtime"):
            runner.main([], runtime=object())

    def test_v2_identity_refuses_old_envelope_without_altering_old_restore(self):
        envelope = fixtures.RestartEnvelopeTests().envelope()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            receipt = restart.publish_record(root / envelope["receipts"]["file"],
                dict(schema=restart.RECEIPTS_SCHEMA, occurrences=[], winds=[], closures=[], closure_history=[]))
            envelope["receipts"]["sha256"] = receipt["sha256"]
            ref = restart.publish_record(root / "boundary.json", envelope)
            before = Path(ref["path"]).read_bytes()
            with self.assertRaisesRegex(restart.RestartError, "identity differ"):
                restart.read_restart(ref["path"], ref["sha256"], expected_identity={**envelope["identity"],
                    "schema":"masy.paired_restart_identity.v2", "reduced_parameters":{"explicit":"native record"}})
            old, _, _ = restart.read_restart(ref["path"], ref["sha256"], expected_identity=envelope["identity"])
            self.assertEqual(restart.canonical(old), restart.canonical(envelope))
            self.assertEqual(before, Path(ref["path"]).read_bytes())
