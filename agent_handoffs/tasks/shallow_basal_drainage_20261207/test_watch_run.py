"""Synthetic observer classification; no processes are signaled or launched."""
import importlib.util
import json
import hashlib
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("shallow_readonly_watch", Path(__file__).with_name("watch_run.py"))
watch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(watch)


class WatchTests(unittest.TestCase):
    def fixture(self, root):
        (root / "run/model").mkdir(parents=True)
        return dict(run_dir=str(root / "run"), guard_state=str(root / "guard.json"),
                    guard_exit=str(root / "exit.json"), lock_sha256="a" * 64, inputs_sha256="b" * 64,
                    guard={"pid": 123, "start_ticks": "1"}, model={"pid": 124, "start_ticks": "2"})

    def test_failure_is_observed_while_native_process_is_still_alive(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self.fixture(root)
            (root / "run/model/failure.json").write_text(json.dumps(dict(error_type="NativeError", error_detail="labelled fixture")))
            with patch.object(watch, "alive", return_value=True):
                self.assertEqual(watch.terminal(config)[0], "native_failure")

    def test_resource_hold_and_missing_guard_are_distinct_from_native_failure(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self.fixture(root)
            (root / "guard.json").write_text(json.dumps(dict(hold_error=True, violations=["fixture wall guard"])))
            self.assertEqual(watch.terminal(config)[0], "guard_hold")
            (root / "guard.json").unlink()
            with patch.object(watch, "alive", side_effect=lambda ident: ident["pid"] == 124):
                self.assertEqual(watch.terminal(config)[0], "supervisor_missing")

    def test_genuine_terminal_markers_wait_for_guard_exit(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self.fixture(root)
            result = dict(complete=True, physical_complete=True, movie_history_complete=True,
                profile="masy.paired_shallow_wtw_runner.cuda.v1", input_manifest_sha256="b" * 64,
                source_lock={"lock_sha256": "a" * 64}, accepted_events=[dict(event_id=x) for x in watch.EVENTS])
            (root / "run/model/result.json").write_text(json.dumps(result))
            (root / "exit.json").write_text(json.dumps(dict(success=True, supervisor=config["guard"], model=config["model"])))
            with patch.object(watch, "alive", return_value=True):
                self.assertEqual(watch.terminal(config), (None, None))
            with patch.object(watch, "alive", return_value=False):
                self.assertEqual(watch.terminal(config)[0], "completion_evidence")
            result["accepted_events"].pop()
            (root / "run/model/result.json").write_text(json.dumps(result))
            with patch.object(watch, "alive", return_value=False):
                self.assertEqual(watch.terminal(config)[0], "terminal_evidence_needs_diagnosis")

    def test_exit_published_between_first_read_and_guard_liveness_is_rechecked(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self.fixture(root)
            result = dict(complete=True, physical_complete=True, movie_history_complete=True,
                profile="masy.paired_shallow_wtw_runner.cuda.v1", input_manifest_sha256="b" * 64,
                source_lock={"lock_sha256": "a" * 64}, accepted_events=[dict(event_id=x) for x in watch.EVENTS])
            (root / "run/model/result.json").write_text(json.dumps(result))
            (root / "exit.json").write_text(json.dumps(dict(success=True, supervisor=config["guard"], model=config["model"])))
            real_read, calls = watch.read, []
            def late_exit(path):
                if Path(path) == root / "exit.json":
                    calls.append(1)
                    if len(calls) == 1:
                        return None
                return real_read(path)
            with patch.object(watch, "read", side_effect=late_exit), patch.object(watch, "alive", return_value=False):
                self.assertEqual(watch.terminal(config)[0], "completion_evidence")

    def main_fixture(self, root):
        config = self.fixture(root)
        config.update(schema="masy.shallow_wtw_watch.v1", task_dir=str(root),
            gpu_uuid="GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871",
            thread_id="00000000-0000-0000-0000-000000000000", codex=str(Path(sys.executable).resolve()))
        p = root / "config.json"
        p.write_text(json.dumps(config))
        argv = ["watch_run.py", "--config", str(p), "--config-sha256", hashlib.sha256(p.read_bytes()).hexdigest()]
        return argv

    def test_callback_timeout_is_saved_and_never_changes_a_model(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            argv = self.main_fixture(root)
            with patch.object(watch, "__file__", str(root / "watch_run.py")), patch.object(sys, "argv", argv), patch.object(
                watch, "terminal", return_value=("native_failure", {"labelled_fixture": True})), patch.object(
                    watch.subprocess, "run", side_effect=subprocess.TimeoutExpired("fixture", 45)) as queue:
                watch.main()
            state = json.loads((root / "watch_state_LOCAL_ONLY.json").read_text())
            self.assertEqual(state["status"], "callback_failed")
            self.assertIn("TimeoutExpired", state["callback_error"])
            self.assertEqual(state["model_actions"], 0)
            self.assertIs(queue.call_args.kwargs["stdin"], subprocess.DEVNULL)

    def test_old_notification_output_refuses_duplicate_watch_at_startup(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            argv = self.main_fixture(root)
            (root / "watch_alert_LOCAL_ONLY.json").touch()
            with patch.object(watch, "__file__", str(root / "watch_run.py")), patch.object(sys, "argv", argv), patch.object(
                watch.subprocess, "run") as queue:
                with self.assertRaises(RuntimeError):
                    watch.main()
            queue.assert_not_called()
            self.assertFalse((root / "watch_claim_LOCAL_ONLY.json").exists())


if __name__ == "__main__":
    unittest.main()
