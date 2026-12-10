"""Current-source dispatch, authored controls and restart boundaries; no GPU."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from masy import paired_latest_runner as latest
from masy import paired_latest_wind as wind
from masy import sequential_terrain_cuda as sequential
from masy import paired_restart as restart
from masy import paired_terrain_runner as paired
from masy.daily_wind import DailyWindError
from test_paired_shallow_wind_loss_wtw import inputs, envelope
from test_paired_wtw import wtw_envelope


def add_settings(root, policy, *, declared=True):
    raw = ("schema: masy.coupling_controls.v1\nwind_soil_water_policy: " + policy + "\n").encode()
    (root / "case/coupling.yaml").write_bytes(raw)
    file = root / "input_manifest.json"
    manifest = json.loads(file.read_text())
    if declared:
        manifest["files"]["case/coupling.yaml"] = hashlib.sha256(raw).hexdigest()
    raw = json.dumps(manifest).encode()
    file.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


class LatestIntegrationTests(unittest.TestCase):
    def test_exported_policy_is_hashed_and_matches_native_manifest(self):
        for policy in ("preserve", "remove_net_erosion"):
            with self.subTest(policy=policy), TemporaryDirectory() as tmp:
                root, _sha = inputs(Path(tmp), policy)
                sha = add_settings(root, policy)
                self.assertEqual(latest.LatestShallowWtwRun.validate_inputs(root, sha)[1]["controls"]["wind_soil_water_policy"], policy)
                (root / "case/coupling.yaml").write_text("changed")
                with self.assertRaises(paired.PairedRunError):
                    latest.LatestShallowWtwRun.validate_inputs(root, sha)

    def test_unhashed_conflicting_or_invalid_gui_policy_is_refused(self):
        for selected, declared in (("preserve", True), ("remove_net_erosion", False), ("invented", True)):
            with self.subTest(policy=selected, declared=declared), TemporaryDirectory() as tmp:
                root, _sha = inputs(Path(tmp))
                sha = add_settings(root, selected, declared=declared)
                with self.assertRaises(paired.PairedRunError):
                    latest.LatestShallowWtwRun.validate_inputs(root, sha)

    def test_latest_checkpoint_keeps_loss_state_and_refuses_mixed_family(self):
        value = envelope()
        original = copy.deepcopy(value)
        value["identity"]["profile"] = latest.SHALLOW_PROFILE
        restart.validate_envelope(value)
        self.assertEqual(restart.schedule_events(value), ("wind_1", "water_1", "wind_2"))
        self.assertIn("wind_erosion_loss_m3", value["state"])
        mixed = copy.deepcopy(value)
        mixed["identity"]["profile"] = latest.WTW_PROFILE
        with self.assertRaises(restart.RestartError):
            restart.validate_envelope(mixed)
        restart.validate_envelope(original)
        full = wtw_envelope(3)
        full["identity"]["profile"] = latest.WTW_PROFILE
        restart.validate_envelope(full)

    def test_new_executor_requires_native_activity_cleared_at_handoff(self):
        executor = object.__new__(wind.LatestSequentialWindExecutor)
        final = SimpleNamespace(state=SimpleNamespace(physical=SimpleNamespace(reduced_wind_activity=object())))
        with patch.object(sequential.SequentialTerrainWindExecutor, "_publish_boundary", return_value="published") as parent:
            with self.assertRaises(DailyWindError):
                executor._publish_boundary(None, None, None, final, 1., work=0, external_reserve_bytes=0)
            parent.assert_not_called()
            final.state.physical.reduced_wind_activity = None
            self.assertEqual(executor._publish_boundary(None, None, None, final, 1., work=0, external_reserve_bytes=0), "published")

    def test_explicit_cli_selectors_parse_and_missing_lock_refuses_without_running(self):
        tool = Path(__file__).resolve().parents[1] / "tools/masy_triplet.py"
        for command in ("run-latest-paired", "run-latest-wtw", "run-latest-shallow-wtw"):
            with self.subTest(command=command):
                flags = []
                for name in ("lock", "lock-sha256", "inputs", "inputs-sha256", "output", "run-dir"):
                    flags.extend(("--" + name, "0" * 64 if name.endswith("sha256") else "/missing-msl-integration-operand"))
                result = subprocess.run([sys.executable, "-I", "-B", str(tool), command, *flags], capture_output=True, text=True, timeout=15)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertEqual(json.loads(result.stdout)["status"], "refused")
                self.assertNotIn("Traceback", result.stderr)
