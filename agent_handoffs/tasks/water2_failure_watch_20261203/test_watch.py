"""Outcome/birth guards and bounded JSON observation; no simulation or message."""
from pathlib import Path
import importlib.util
import json
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("water2_watch", Path(__file__).with_name("watch_water2.py"))
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)


class WatchTests(unittest.TestCase):
    def test_native_failure_and_guard_error_are_distinct_from_success(self):
        self.assertEqual(w.classify(None, {"error": "native refusal"}, True, True, 0), "native_failure")
        self.assertEqual(w.classify({"complete": False, "success": False, "model_exit_code": 1}, None, False, True, 0), "guard_or_model_failure")
        self.assertEqual(w.classify({"complete": True, "success": True, "model_exit_code": 0}, None, False, True, 0), "completed")
        self.assertNotEqual(w.classify({"complete": True, "success": True, "model_exit_code": 1}, None, False, True, 0), "completed")

    def test_missing_process_has_grace_and_supervisor_loss_does_not_claim_model_stopped(self):
        self.assertIsNone(w.classify(None, None, True, True, 1000))
        self.assertIsNone(w.classify(None, None, False, True, 89))
        self.assertEqual(w.classify(None, None, False, True, 90), "model_exited_guard_pending")
        self.assertEqual(w.classify(None, None, False, False, 90), "process_lost")
        self.assertEqual(w.classify(None, None, True, False, 90), "supervision_lost_model_still_alive")

    def test_pid_birth_is_required(self):
        import os
        actual = Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")", 1)[1].split()[19]
        self.assertTrue(w.alive(dict(pid=os.getpid(), start_ticks=actual)))
        self.assertFalse(w.alive(dict(pid=os.getpid(), start_ticks="0")))

    def test_atomic_json_and_refusal_of_large_or_invalid_records(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "state.json"
            self.assertIsNone(w.read_json(path))
            w.write_json(path, {"counter": 1})
            self.assertEqual(w.read_json(path), {"counter": 1})
            w.write_json(path, {"counter": 2})
            self.assertEqual(w.read_json(path), {"counter": 2})
            self.assertFalse(list(Path(folder).glob("*.tmp")))
            path.write_text("[]")
            with self.assertRaises(ValueError):
                w.read_json(path)
            path.write_text("x" * (w.MAX_JSON_BYTES + 1))
            with self.assertRaises(ValueError):
                w.read_json(path)

    def test_followup_requests_the_cause_and_forbids_rerunning(self):
        prompt = w.followup({"kind": "native_failure", "alert_id": "a" * 64})
        self.assertIn("AND WHY", prompt)
        self.assertIn("Do not restart", prompt)
        self.assertIn("notification_ack", prompt)
        self.assertEqual(w.THREAD, "01a1cd67-0f97-7563-a20d-3c46c2168527")

    def test_notification_uses_the_existing_thread_and_reports_launch_failure(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(w, "HERE", Path(folder)):
            script = Path(folder) / "queue_stub"
            script.write_text("#!/usr/bin/python3\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n")
            script.chmod(0o700)
            self.assertTrue(w.notify(str(script), {"kind": "native_failure", "alert_id": "a" * 64})["queue_succeeded"])
            output = next(Path(folder).glob("*.stdout"))
            sent = json.loads(output.read_text().splitlines()[-1])
            self.assertEqual(sent[:3], ["queue", "--thread", w.THREAD])
            self.assertEqual(sent[-1], "--resume")
            self.assertTrue(w.read_json(Path(folder) / "notification_receipt_LOCAL_ONLY.json")["reaped"])
            self.assertTrue(w.notify(str(script), {"kind": "native_failure", "alert_id": "a" * 64})["queue_succeeded"])
            self.assertEqual(len(output.read_text().splitlines()), 2)  # existing capture never prevents queueing
        with tempfile.TemporaryDirectory() as folder, patch.object(w, "HERE", Path(folder)):
            self.assertFalse(w.notify(str(Path(folder) / "missing_codex"), {"kind": "process_lost", "alert_id": "a" * 64})["queue_succeeded"])
            receipt = w.read_json(Path(folder) / "notification_receipt_LOCAL_ONLY.json")
            self.assertFalse(receipt["queue_succeeded"])
            self.assertIn("FileNotFoundError", receipt["launch_error"])

    def test_auxiliary_bad_json_does_not_mask_a_real_failure(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(w, "RUN", Path(folder)):
            model = Path(folder) / "water2_from_wind2_01_LOCAL_ONLY/model"
            model.mkdir(parents=True)
            (model / "failure.json").write_text('{"error":"native refusal"}')
            (model / "progress.json").write_text("broken")
            terminal, failure, _, _, errors = w.snapshot()
            self.assertTrue(errors)
            self.assertEqual(w.classify(terminal, failure, False, True, 0), "native_failure")

    def test_main_once_never_notifies_or_publishes_a_live_state(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(w, "HERE", Path(folder)), \
                patch.object(w, "snapshot", return_value=(None, None, {}, {}, {})), \
                patch.object(w, "alive", return_value=True), patch.object(w, "notify") as send:
            self.assertEqual(w.main(["--once", "--codex", "unused"]), 0)
            send.assert_not_called()
            self.assertFalse((Path(folder) / "watch_state_LOCAL_ONLY.json").exists())

    def test_unwritable_local_records_do_not_suppress_failure_notification(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(w, "HERE", Path(folder)), \
                patch.object(w, "snapshot", return_value=(None, {"error": "native"}, {}, {}, {})), \
                patch.object(w, "alive", return_value=True), \
                patch.object(w, "write_json", side_effect=OSError("disk full")), \
                patch.object(w, "notify", return_value={"status": "followup_queued", "queue_succeeded": True}) as send:
            self.assertEqual(w.main(["--codex", "unused"]), 0)
            send.assert_called_once()
            self.assertEqual(send.call_args.args[1]["kind"], "native_failure")

    def test_expiry_and_read_error_grace_and_definite_failure_retry(self):
        for mode in ("expiry", "read_error", "retry", "unknown"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder, \
                    patch.object(w, "HERE", Path(folder)), patch.object(w, "alive", return_value=True), \
                    patch.object(w.time, "sleep") as sleep, patch.object(w, "snapshot") as read, \
                    patch.object(w.time, "monotonic") as clock, patch.object(w, "notify") as send:
                read.return_value = (None, None, {}, {}, {})
                clock.side_effect = [0, w.WALL_LIMIT_S + 1]
                send.return_value = {"status": "followup_queued", "queue_succeeded": True}
                if mode == "read_error":
                    read.side_effect = OSError("permission denied")
                    clock.side_effect = [0, 0, w.GRACE_S]
                if mode in ("retry", "unknown"):
                    read.return_value = (None, {"error": "native"}, {}, {}, {})
                    if mode == "retry":
                        send.side_effect = [{"status": "notification_failed", "queue_succeeded": False}] * 2 + [send.return_value]
                    else:
                        send.return_value = {"status": "notification_outcome_unknown", "queue_succeeded": False}
                self.assertEqual(w.main(["--codex", "unused"]), 2 if mode == "unknown" else 0)
                alert = w.read_json(Path(folder) / "alert_LOCAL_ONLY.json")
                self.assertEqual(alert["kind"], {"expiry": "watch_expired_no_terminal_outcome", "read_error": "monitoring_error", "retry": "native_failure", "unknown": "native_failure"}[mode])
                self.assertEqual(send.call_count, 3 if mode == "retry" else 1)


if __name__ == "__main__":
    unittest.main()
