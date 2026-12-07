"""Synthetic control checks: no real Claude, notification, model or GPU process."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class ReviewWaiterTests(unittest.TestCase):
    def fixture(self, root, *, future=False):
        path = Path(__file__).with_name("delayed_review.py")
        spec = importlib.util.spec_from_file_location("synthetic_source_review_waiter", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.T = root
        source = root / "repo/src/example.py"
        source.parent.mkdir(parents=True)
        source.write_text("# labelled synthetic source fixture\n")
        packet = root / "integration_review_retry_packet/example.py"
        packet.parent.mkdir()
        packet.write_bytes(source.read_bytes())
        freeze = {"repositories": {"fixture": {"root": str(root / "repo"),
            "files": {"src/example.py": {"sha256": digest(source)}}}}}
        (root / "candidate_source_freeze_02.json").write_text(json.dumps(freeze))
        cfg = dict(retry_at_utc="2099-01-01T00:00:00+00:00" if future else "2000-01-01T00:00:00+00:00",
            thread_id="labelled-fixture-thread", codex="fixture-codex-do-not-execute",
            packet_files={"example.py": digest(packet)}, controller_sources={},
            continuation_message="Labelled fixture continuation, never actually sent.")
        (root / "review_retry_config.json").write_text(json.dumps(cfg))
        child = SimpleNamespace(pid=os.getpid(), wait=lambda **kwargs: 0)
        return module, source, child

    def test_one_read_only_review_and_one_existing_thread_continuation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            module, _, child = self.fixture(root)
            with patch.object(module.subprocess, "Popen", return_value=child) as launch, patch.object(
                module.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as queue:
                self.assertEqual(module.main(), 0)
            launch.assert_called_once()
            command = launch.call_args.args[0]
            self.assertIn("--review", command)
            self.assertIn("integration_review_retry_packet", command)
            self.assertEqual(queue.call_args.args[0][1:4], ["queue", "--thread", "labelled-fixture-thread"])
            state = json.loads((root / "review_retry_state.json").read_text())
            self.assertEqual((state["attempts"], state["model_actions"], state["status"]), (1, 0, "callback_queued"))

    def test_changed_or_added_runtime_source_prevents_review(self):
        for extra in (False, True):
            with self.subTest(extra=extra), TemporaryDirectory() as tmp:
                root = Path(tmp)
                module, source, child = self.fixture(root)
                (source.with_name("extra.py") if extra else source).write_text("# changed fixture\n")
                with patch.object(module.subprocess, "Popen", return_value=child) as launch, patch.object(
                    module.subprocess, "run", return_value=SimpleNamespace(returncode=0)):
                    with self.assertRaises(RuntimeError):
                        module.main()
                launch.assert_not_called()
                state = json.loads((root / "review_retry_state.json").read_text())
                self.assertEqual((state["attempts"], state["model_actions"], state["status"]), (0, 0, "failed"))

    def test_cancel_during_reset_wait_launches_nothing(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            module, _, child = self.fixture(root, future=True)
            (root / "review_retry.cancel").touch()
            with patch.object(module.subprocess, "Popen", return_value=child) as launch, patch.object(module.subprocess, "run") as queue:
                self.assertEqual(module.main(), 0)
            launch.assert_not_called()
            queue.assert_not_called()
            self.assertEqual(json.loads((root / "review_retry_state.json").read_text())["status"], "cancelled")


if __name__ == "__main__":
    unittest.main()
