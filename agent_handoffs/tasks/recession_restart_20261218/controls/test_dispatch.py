"""Test production entry marker delegation without executing a native launcher."""
from pathlib import Path
import hashlib
import importlib.util
import sys
import unittest
from unittest.mock import patch

TASK = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("dispatch_under_test", TASK / "controls/dispatch_case.py")
dispatch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dispatch)


class DispatchTests(unittest.TestCase):
    def setUp(self):
        self.sha = hashlib.sha256((TASK / "run_spec_LOCAL_ONLY.json").read_bytes()).hexdigest()
        self.argv = ["dispatch", "--entrypoint", dispatch.ENTRY, "--stage", "run",
                     "--spec", str(TASK / "run_spec_LOCAL_ONLY.json"), "--spec-sha256", self.sha,
                     "--run-dir", str(TASK / "full_restart_01_LOCAL_ONLY")]

    def test_exact_delegate_and_sanitized_arguments(self):
        with patch.object(sys, "argv", self.argv), patch.object(dispatch.runpy, "run_path") as call:
            dispatch.main()
            launcher = str(TASK / "controls/launch_case.py")
            call.assert_called_once_with(launcher, run_name="__main__")
            self.assertEqual(sys.argv, [launcher] + self.argv[3:])

    def test_incorrect_spec_digest_never_delegates(self):
        argv = ["0" * 64 if value == self.sha else value for value in self.argv]
        with patch.object(sys, "argv", argv), patch.object(dispatch.runpy, "run_path") as call:
            with self.assertRaises(ValueError):
                dispatch.main()
            call.assert_not_called()


if __name__ == "__main__":
    unittest.main()
