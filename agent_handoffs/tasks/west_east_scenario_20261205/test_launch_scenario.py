"""Control-plane tests: no model, device, payload arrays or native physics."""
from pathlib import Path
import copy
import importlib.util
import json
import os
import tempfile
import unittest
from unittest.mock import patch

P = Path(__file__).with_name("launch_scenario.py")
spec = importlib.util.spec_from_file_location("null_launch_under_test", P)
launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch)


class CompletionGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.a = {"previous": dict(guard_exit=str(root / "guard.json"), result=str(root / "result.json"),
            lock_sha256="old-lock", inputs_sha256="old-input",
            model=dict(pid=101, start_ticks="11"), supervisor=dict(pid=102, start_ticks="12"))}
        self.guard = dict(success=True, complete=True, physical_completion_claimed=True,
            model_exit_code=0, reaping=dict(verified=True), sources_unchanged_at_exit=True,
            violations=[], model=self.a["previous"]["model"], supervisor=self.a["previous"]["supervisor"])
        self.result = dict(complete=True, physical_complete=True,
            source_lock=dict(lock_sha256="old-lock"), input_manifest_sha256="old-input",
            accepted_events=[dict(event_id=x) for x in ("wind_1", "water_1", "wind_2", "water_2")],
            sediment_budget=dict(closes_within_native_bounds=True, covers_full_prefix=False))

    def gate(self, alive=False):
        previous = self.a["previous"]
        Path(previous["guard_exit"]).write_text(json.dumps(self.guard))
        Path(previous["result"]).write_text(json.dumps(self.result))
        with patch.object(launch, "same_birth_alive", return_value=alive):
            launch.require_previous_complete(self.a)

    def test_complete_recovery_epoch_allowed(self):
        self.gate()

    def test_each_guard_condition_is_required(self):
        baseline = copy.deepcopy(self.guard)
        variants = [dict(success=False), dict(complete=False), dict(physical_completion_claimed=False),
            dict(model_exit_code=1), dict(reaping=dict(verified=False)), dict(sources_unchanged_at_exit=False),
            dict(violations=["guard"]), dict(model=dict(pid=101, start_ticks="different"))]
        for changed in variants:
            with self.subTest(changed=changed):
                self.guard = {**copy.deepcopy(baseline), **changed}
                with self.assertRaises(ValueError):
                    self.gate()

    def test_each_native_completion_condition_is_required(self):
        baseline = copy.deepcopy(self.result)
        variants = [dict(complete=False), dict(physical_complete=False),
            dict(source_lock=dict(lock_sha256="other")), dict(input_manifest_sha256="other"),
            dict(accepted_events=baseline["accepted_events"][:-1]),
            dict(accepted_events=list(reversed(baseline["accepted_events"]))),
            dict(sediment_budget=dict(closes_within_native_bounds=False))]
        for changed in variants:
            with self.subTest(changed=changed):
                self.result = {**copy.deepcopy(baseline), **changed}
                with self.assertRaises(ValueError):
                    self.gate()

    def test_live_predecessor_prevents_gpu_successor(self):
        with self.assertRaisesRegex(ValueError, "has not exited"):
            self.gate(alive=True)

    def test_reused_pid_is_not_an_authenticated_live_birth(self):
        fields = Path('/proc/{}/stat'.format(os.getpid())).read_text().rsplit(')', 1)[1].split()
        self.assertTrue(launch.same_birth_alive(dict(pid=os.getpid(), start_ticks=fields[19])))
        self.assertFalse(launch.same_birth_alive(dict(pid=os.getpid(), start_ticks="wrong")))

    def test_wrong_external_acceptance_hash_refuses_before_import(self):
        p = Path(self.tmp.name) / "accept.json"
        p.write_text('{}\n')
        with self.assertRaisesRegex(ValueError, "external"):
            launch.load_acceptance(p, "0" * 64)

    def test_missing_or_changed_validation_receipt_prevents_production(self):
        p = Path(self.tmp.name) / "ready.json"
        a = dict(preflight_validation_path=str(p), lock=dict(sha256="l"),
            inputs=dict(sha256="i"), initial_full_holder_digest="bed")
        with self.assertRaises(ValueError):
            launch.validation_checkpoint(a, "accept")
        p.write_text(json.dumps(dict(accepted=True, acceptance_sha256="different")))
        with self.assertRaisesRegex(ValueError, "preflight"):
            launch.validation_checkpoint(a, "accept")


if __name__ == "__main__":
    unittest.main()
