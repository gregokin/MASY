"""Synthetic watch evidence only; no watcher, queue, GPU or model is launched."""
from contextlib import contextmanager
from pathlib import Path
import copy
import hashlib
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location("gpu1_evidence_watch_test", Path(__file__).with_name("watch_gpu1.py"))
watch = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(watch)


@contextmanager
def fixture():
    with tempfile.TemporaryDirectory(prefix="watch_gpu1_fixture_") as temp:
        root = Path(temp).resolve(); run = root / "run"; attempt = root / "attempt02_LOCAL_ONLY"
        (run / "model").mkdir(parents=True); attempt.mkdir()
        with patch.multiple(watch, TASK=root, RUN=run, ATTEMPT=attempt, GUARD_STATE=attempt / "guard_state_LOCAL_ONLY.json"):
            config = dict(schema=watch.SCHEMA, task_dir=str(root), run_dir=str(run), guard_state=str(watch.GUARD_STATE),
                guard_exit=str(attempt / "guard_exit_LOCAL_ONLY.json"), guard=dict(watch.GUARD), model=dict(watch.MODEL),
                guard_config_sha256="a" * 64, gpu_uuid=watch.GPU_UUID, lock_sha256=watch.LOCK_SHA,
                inputs_sha256=watch.INPUT_SHA, profile=watch.PROFILE, event_ids=list(watch.EVENTS), thread_id=watch.THREAD,
                codex=str(Path(sys.executable).resolve()))
            guard = dict(schema="masy.per_event_supervision.state.v1", supervisor={**watch.GUARD, "config_sha256": "a" * 64},
                model=dict(watch.MODEL), run_dir=str(run), gpu_uuid=watch.GPU_UUID, pause=None, hold_error=False,
                violations=[], authorized_manual_resume=dict(prior_violations=[dict(reason="device_monitor_unavailable")]))
            result = dict(complete=True, physical_complete=True, movie_history_complete=True, profile=watch.PROFILE,
                accepted_events=[dict(event_id=e) for e in watch.EVENTS], source_lock=dict(lock_sha256=watch.LOCK_SHA),
                input_manifest_sha256=watch.INPUT_SHA)
            exited = dict(guard, schema="masy.per_event_supervision.exit.v1", success=True, sources_unchanged_at_exit=True,
                reaping=dict(verified=True), model_exit_code=0, policy=dict(fixture=False, event_wall_s=144000,
                event_ids=list(watch.EVENTS)), event_clock=dict(accepted_prefix=list(watch.EVENTS)))
            yield root, config, guard, result, exited


def write(path, value):
    Path(path).write_text(json.dumps(value))


class WatchTests(unittest.TestCase):
    def test_all_nonfinite_json_forms_are_refused_before_serialization(self):
        for value in ("NaN", "Infinity", "-Infinity", "1e999", "-1e999"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                watch.strict_json('{"error_detail":{"residual":' + value + '}}')

    def test_fourth_event_failure_is_seen_before_exit(self):
        with fixture() as (root, c, guard, result, exited):
            write(root / "run/model/failure.json", dict(error_type="FixtureFailure", active_event="water_2"))
            with patch.object(watch, "process_state") as proc:
                self.assertEqual(watch.terminal(c)[0], "native_failure")
            proc.assert_not_called()

    def test_old_resolved_incident_is_historical_but_new_hold_alerts(self):
        with fixture() as (root, c, guard, result, exited):
            write(c["guard_state"], guard)
            with patch.object(watch, "process_state", return_value="R"):
                self.assertEqual(watch.terminal(c), (None, None))
            guard["pause"] = dict(reason="device_monitor_unavailable")
            write(c["guard_state"], guard)
            self.assertEqual(watch.terminal(c)[0], "guard_hold")

    def test_completion_requires_four_events_matching_provenance_reaping_and_absence(self):
        with fixture() as (root, c, guard, result, exited):
            write(c["guard_state"], guard); write(c["guard_exit"], exited)
            write(root / "run/model/result.json", result)
            for state in ("R", "T", "Z"):
                with patch.object(watch, "process_state", return_value=state):
                    self.assertEqual(watch.terminal(c), (None, None))
            with patch.object(watch, "process_state", return_value=None):
                self.assertEqual(watch.terminal(c)[0], "completion_evidence")
                for name, mutate in (
                    ("fourth_event_missing", lambda r, e: r["accepted_events"].pop()),
                    ("other_input", lambda r, e: r.update(input_manifest_sha256="0" * 64)),
                    ("other_source", lambda r, e: r["source_lock"].update(lock_sha256="0" * 64)),
                    ("unverified_reaping", lambda r, e: e["reaping"].update(verified=False)),
                    ("old_guard_receipt", lambda r, e: e["supervisor"].update(pid=3018142)),
                    ("other_birth", lambda r, e: e["model"].update(start_ticks="0"))):
                    with self.subTest(reason=name):
                        changed_r, changed_e = copy.deepcopy(result), copy.deepcopy(exited); mutate(changed_r, changed_e)
                        write(root / "run/model/result.json", changed_r); write(c["guard_exit"], changed_e)
                        self.assertEqual(watch.terminal(c)[0], "terminal_evidence_needs_diagnosis")

    def test_guard_exit_publication_race_is_rechecked(self):
        with fixture() as (root, c, guard, result, exited):
            write(c["guard_state"], guard); write(c["guard_exit"], exited); write(root / "run/model/result.json", result)
            original = watch.read_json; calls = []
            def late(path, **kwargs):
                if str(path) == c["guard_exit"]:
                    calls.append(path)
                    if len(calls) == 1: return None
                return original(path, **kwargs)
            with patch.object(watch, "read_json", side_effect=late), patch.object(watch, "process_state", return_value=None):
                self.assertEqual(watch.terminal(c)[0], "completion_evidence")
            self.assertEqual(len(calls), 2)

    def arguments(self, root, config):
        path = root / "watch_config.json"; raw = json.dumps(config).encode(); path.write_bytes(raw)
        return ["--config", str(path), "--config-sha256", hashlib.sha256(raw).hexdigest()]

    def test_one_callback_timeout_is_recorded_without_delivery_or_model_action_claim(self):
        with fixture() as (root, c, guard, result, exited):
            with patch.object(watch, "own_identity", return_value=dict(pid=90001, start_ticks="1")), patch.object(
                    watch, "terminal", return_value=("native_failure", {"fixture": True})), patch.object(
                    watch.subprocess, "run", side_effect=subprocess.TimeoutExpired("fixture notification", 45)) as queue:
                watch.main(self.arguments(root, c))
            queue.assert_called_once()
            self.assertEqual(queue.call_args.args[0][1:4], ["queue", "--thread", watch.THREAD])
            self.assertIs(queue.call_args.kwargs["stdin"], subprocess.DEVNULL)
            state = json.loads((root / watch.OUTPUTS[1]).read_bytes())
            self.assertEqual((state["status"], state["model_actions"], state["callback_attempts"]), ("callback_failed", 0, 1))
            self.assertTrue(state["callback_reaped"]); self.assertTrue(state["queue_is_not_delivery"])
            self.assertIn("Do not resume, restart or launch the null successor", queue.call_args.args[0][5])

    def test_completed_fixture_queues_once_and_still_requires_independent_successor_gate(self):
        with fixture() as (root, c, guard, result, exited):
            write(c["guard_state"], guard); write(c["guard_exit"], exited)
            write(root / "run/model/result.json", result)
            with patch.object(watch, "own_identity", return_value=dict(pid=90001, start_ticks="1")), patch.object(
                    watch, "process_state", return_value=None), patch.object(watch.subprocess, "run",
                    return_value=subprocess.CompletedProcess(["fixture notification"], 0)) as queue:
                watch.main(self.arguments(root, c))
                with self.assertRaises(ValueError): watch.main(self.arguments(root, c))
            queue.assert_called_once()
            self.assertIn("Only after independent verification confirms completion", queue.call_args.args[0][5])
            state = json.loads((root / watch.OUTPUTS[1]).read_bytes())
            self.assertEqual(state["status"], "callback_queued")
            self.assertEqual(state["kind"], "completion_evidence")
            self.assertFalse(state["physical_completion_claimed"])
            self.assertTrue(state["callback_reaped"]); self.assertTrue(state["queue_is_not_delivery"])

    def test_existing_claim_and_wrong_scope_refuse_before_any_callback(self):
        with fixture() as (root, c, guard, result, exited):
            wrong = dict(c, model=dict(pid=c["model"]["pid"], start_ticks="0"))
            with self.assertRaises(ValueError): watch.validate_config(wrong)
            (root / watch.OUTPUTS[0]).touch()
            with patch.object(watch.subprocess, "run") as queue, self.assertRaises(ValueError):
                watch.main(self.arguments(root, c))
            queue.assert_not_called()
            self.assertFalse((root / watch.OUTPUTS[1]).exists())

    def test_nonfinite_native_failure_is_bounded_monitoring_error_with_one_callback(self):
        with fixture() as (root, c, guard, result, exited):
            write(root / "run/model/failure.json", dict(error_type="FixtureFailure",
                error_detail=dict(residual=float("nan"))))
            args = self.arguments(root, c)
            with patch.object(watch, "own_identity", return_value=dict(pid=90001, start_ticks="1")), patch.object(
                    watch.time, "sleep"), patch.object(watch, "terminal", wraps=watch.terminal) as poll, patch.object(
                    watch.subprocess, "run", return_value=subprocess.CompletedProcess(["fixture"], 0)) as queue:
                watch.main(args)
            self.assertEqual(poll.call_count, 3); queue.assert_called_once()
            state = json.loads((root / watch.OUTPUTS[1]).read_bytes())
            self.assertEqual(state["kind"], "monitoring_error")
            self.assertIn("nonfinite JSON constant", state["monitoring_error"])
            self.assertEqual(state["model_actions"], 0)

    def test_nonfinite_guard_pause_is_bounded_monitoring_error_with_one_callback(self):
        with fixture() as (root, c, guard, result, exited):
            guard["pause"] = dict(reason="fixture", residual=float("inf"))
            write(c["guard_state"], guard); args = self.arguments(root, c)
            with patch.object(watch, "own_identity", return_value=dict(pid=90001, start_ticks="1")), patch.object(
                    watch.time, "sleep"), patch.object(watch, "terminal", wraps=watch.terminal) as poll, patch.object(
                    watch.subprocess, "run", return_value=subprocess.CompletedProcess(["fixture"], 0)) as queue:
                watch.main(args)
            self.assertEqual(poll.call_count, 3); queue.assert_called_once()
            self.assertEqual(json.loads((root / watch.OUTPUTS[1]).read_bytes())["kind"], "monitoring_error")

    def test_missing_live_guard_state_alerts_after_three_polls(self):
        with fixture() as (root, c, guard, result, exited):
            args = self.arguments(root, c)
            with patch.object(watch, "own_identity", return_value=dict(pid=90001, start_ticks="1")), patch.object(
                    watch, "process_state", return_value="R"), patch.object(watch.time, "sleep"), patch.object(
                    watch, "terminal", wraps=watch.terminal) as poll, patch.object(watch.subprocess, "run",
                    return_value=subprocess.CompletedProcess(["fixture"], 0)) as queue:
                watch.main(args)
            self.assertEqual(poll.call_count, 3); queue.assert_called_once()
            state = json.loads((root / watch.OUTPUTS[1]).read_bytes())
            self.assertEqual(state["kind"], "monitoring_error")
            self.assertIn("guard state missing", state["monitoring_error"])

    def test_state_alert_or_all_output_write_failures_still_attempt_callback_once(self):
        for failure in ("state", "alert", "all"):
            with self.subTest(failure=failure), fixture() as (root, c, guard, result, exited):
                args = self.arguments(root, c)
                original_open, original_write = Path.open, Path.write_text
                def opened(path, mode="r", *a, **kw):
                    if ("x" in mode or "w" in mode) and ((failure == "alert" and path == root / watch.OUTPUTS[2])
                            or (failure == "all" and path.parent == root)):
                        raise OSError("fixture storage unavailable")
                    return original_open(path, mode, *a, **kw)
                def written(path, *a, **kw):
                    if failure in ("state", "all") and path.name == watch.OUTPUTS[1] + ".tmp":
                        raise OSError("fixture state storage unavailable")
                    return original_write(path, *a, **kw)
                with patch.object(watch, "own_identity", return_value=dict(pid=90001, start_ticks="1")), patch.object(
                        watch, "terminal", return_value=("native_failure", {"fixture": True})), patch.object(
                        Path, "open", new=opened), patch.object(Path, "write_text", new=written), patch.object(
                        watch.sys, "stderr", new=io.StringIO()), patch.object(watch.subprocess, "run",
                        return_value=subprocess.CompletedProcess(["fixture"], 0)) as queue:
                    watch.main(args)
                queue.assert_called_once()
                self.assertIn("could not be persisted", queue.call_args.args[0][5])
                if failure == "all":
                    self.assertIs(queue.call_args.kwargs["stdout"], subprocess.DEVNULL)
                    self.assertIs(queue.call_args.kwargs["stderr"], subprocess.DEVNULL)


if __name__ == "__main__":
    unittest.main(verbosity=2)
