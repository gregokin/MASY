"""Synthetic metadata only. No model, GPU, real process or queue is accessed."""
from contextlib import contextmanager
from pathlib import Path
import copy
import fcntl
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location("telemetry_recovery_watch_test", Path(__file__).with_name("watch.py"))
watch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(watch)


def write(path, value):
    Path(path).write_text(json.dumps(value))


@contextmanager
def fixture(case_id="gpu1"):
    with tempfile.TemporaryDirectory(prefix="telemetry_watch_fixture_") as temporary:
        root = Path(temporary).resolve()
        directory = root / "cases" / case_id
        directory.mkdir(parents=True)
        run = root / "run"
        (run / "model").mkdir(parents=True)
        cases = copy.deepcopy(watch.CASES)
        cases[case_id]["run_dir"] = str(run)
        with patch.multiple(watch, TASK=root, CASES=cases):
            c = dict(schema=watch.SCHEMA, case_id=case_id, task_dir=str(directory), **cases[case_id],
                guard_state=str(directory / "guard_state.json"), guard_exit=str(directory / "guard_exit.json"),
                guard=dict(pid=90001, start_ticks="101"), model=dict(pid=90002, start_ticks="102"),
                guard_config_sha256="a" * 64, thread_id=watch.THREAD, codex=str(Path(sys.executable).resolve()))
            guard = dict(schema="masy.per_event_supervision.state.v1",
                supervisor={**c["guard"], "config_sha256": c["guard_config_sha256"]}, model=c["model"],
                run_dir=str(run), gpu_uuid=c["gpu_uuid"], pause=None, hold_error=False, violations=[], errors=[],
                policy=dict(fixture=False, event_ids=c["event_ids"], **watch.LIMITS,
                            telemetry_recovery=dict(watch.TELEMETRY_POLICY)))
            result = dict(complete=True, physical_complete=True, movie_history_complete=True,
                profile=c["profile"], accepted_events=[dict(event_id=e) for e in c["event_ids"]],
                source_lock=dict(lock_sha256=c["lock_sha256"]), input_manifest_sha256=c["inputs_sha256"])
            exited = dict(guard, schema="masy.per_event_supervision.exit.v1", success=True,
                sources_unchanged_at_exit=True, reaping=dict(verified=True, method="original_parent_wait",
                    original_popen_verified=True, original_exit_code=0, original_reaped=True,
                    model_process_absent_after=True), model_exit_code=0,
                event_clock=dict(accepted_prefix=c["event_ids"]))
            yield root, directory, c, guard, result, exited


class WatchTests(unittest.TestCase):
    def arguments(self, root, c):
        path = root / "watch_config.json"
        raw = json.dumps(c).encode()
        path.write_bytes(raw)
        return ["--config", str(path), "--config-sha256", hashlib.sha256(raw).hexdigest()]

    def complete(self, c, guard, result, exited):
        write(c["guard_state"], guard)
        write(c["guard_exit"], exited)
        write(Path(c["run_dir"]) / "model/result.json", result)

    def test_nan_infinity_and_numeric_overflow_are_refused(self):
        for value in ("NaN", "Infinity", "-Infinity", "1e999", "-1e999"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                watch.strict_json('{"value":' + value + '}')

    def test_failure_is_seen_before_any_guard_or_process_read(self):
        with fixture() as (_, _, c, _, _, _):
            write(Path(c["run_dir"]) / "model/failure.json", dict(error_type="SyntheticNativeError"))
            with patch.object(watch, "process_state") as proc:
                self.assertEqual(watch.terminal(c)[0], "native_failure")
            proc.assert_not_called()

    def test_recoverable_pause_is_nonterminal_and_other_holds_remain_terminal(self):
        with fixture() as (_, _, c, guard, _, _):
            guard["pause"] = dict(reason="device_monitor_unavailable", auto_resume=True, additional_reasons=[], utc="2000-01-01T00:00:00+00:00")
            write(c["guard_state"], guard)
            with patch.object(watch, "process_state", return_value="S"):
                kind, evidence = watch.terminal(c)
                self.assertIsNone(kind)
                self.assertEqual(evidence["recoverable_pause"], guard["pause"])
                for mutate in (lambda g: g["pause"].update(auto_resume=False),
                    lambda g: g["pause"].update(additional_reasons=["rss_limit"]),
                    lambda g: g.update(violations=[dict(reason="device_monitor_unavailable")]),
                    lambda g: g.update(errors=["other_monitor_error"]),
                    lambda g: g.update(hold_error=True)):
                    changed = copy.deepcopy(guard)
                    mutate(changed)
                    write(c["guard_state"], changed)
                    self.assertEqual(watch.terminal(c)[0], "guard_hold")

    def test_completion_binds_both_case_provenances_events_and_effective_policy(self):
        for case_id in ("gpu0", "gpu1"):
            with self.subTest(case_id=case_id), fixture(case_id) as (_, _, c, guard, result, exited):
                self.complete(c, guard, result, exited)
                for state in ("R", "T", "Z"):
                    with patch.object(watch, "process_state", return_value=state):
                        self.assertEqual(watch.terminal(c), (None, None))
                with patch.object(watch, "process_state", return_value=None):
                    self.assertEqual(watch.terminal(c)[0], "completion_evidence")
                    for name, mutate in (
                        ("missing_event", lambda r, e: r["accepted_events"].pop()),
                        ("changed_source", lambda r, e: r["source_lock"].update(lock_sha256="0"*64)),
                        ("changed_input", lambda r, e: r.update(input_manifest_sha256="0"*64)),
                        ("wrong_profile", lambda r, e: r.update(profile="other")),
                        ("no_reaping", lambda r, e: e.update(reaping=dict(verified=False))),
                        ("no_original_popen", lambda r, e: e["reaping"].update(original_popen_verified=False)),
                        ("wrong_reaping_method", lambda r, e: e["reaping"].update(method="other")),
                        ("original_error_exit", lambda r, e: e["reaping"].update(original_exit_code=1)),
                        ("bool_original_exit", lambda r, e: e["reaping"].update(original_exit_code=False)),
                        ("not_original_reaped", lambda r, e: e["reaping"].update(original_reaped=False)),
                        ("model_present_after_reaping", lambda r, e: e["reaping"].update(model_process_absent_after=False)),
                        ("wrong_birth", lambda r, e: e["model"].update(start_ticks="other")),
                        ("fixture", lambda r, e: e["policy"].update(fixture=True)),
                        ("loosened_rss", lambda r, e: e["policy"].update(rss_limit_bytes=99999999999)),
                        ("changed_telemetry", lambda r, e: e["policy"]["telemetry_recovery"].update(healthy_reads=1)),
                        ("source_check_failed", lambda r, e: e.update(sources_unchanged_at_exit=False))):
                        with self.subTest(reason=name):
                            rr, ee = copy.deepcopy(result), copy.deepcopy(exited)
                            mutate(rr, ee)
                            self.complete(c, guard, rr, ee)
                            self.assertEqual(watch.terminal(c)[0], "terminal_evidence_needs_diagnosis")

    def test_pending_terminal_receipt_is_rechecked_before_missing_supervisor(self):
        with fixture() as (_, _, c, guard, result, exited):
            self.complete(c, guard, result, exited)
            actual = watch.read_json
            calls = []
            def late(path, **kwargs):
                if str(path) == c["guard_exit"]:
                    calls.append(path)
                    if len(calls) == 1:
                        return None
                return actual(path, **kwargs)
            with patch.object(watch, "read_json", side_effect=late), patch.object(watch, "process_state", return_value=None):
                self.assertEqual(watch.terminal(c)[0], "completion_evidence")
            self.assertEqual(len(calls), 2)

    def test_wrong_guard_identity_and_policy_are_named_not_completion(self):
        with fixture() as (_, _, c, guard, _, _):
            wrong = copy.deepcopy(guard)
            wrong["supervisor"]["config_sha256"] = "0"*64
            write(c["guard_state"], wrong)
            self.assertEqual(watch.terminal(c)[0], "guard_evidence_mismatch")
            guard["policy"]["telemetry_recovery"]["auto_resume"] = 1
            write(c["guard_state"], guard)
            self.assertEqual(watch.terminal(c)[0], "guard_policy_mismatch")

    def test_callback_timeout_reaped_and_no_delivery_or_model_action_claim(self):
        with fixture() as (root, directory, c, _, _, _):
            with patch.object(watch, "own_identity", return_value=dict(pid=80001, start_ticks="1")), patch.object(
                    watch, "terminal", return_value=("native_failure", {"synthetic": True})), patch.object(
                    watch.subprocess, "run", side_effect=subprocess.TimeoutExpired("synthetic", 45)) as queue:
                watch.main(self.arguments(root, c))
            queue.assert_called_once()
            self.assertIs(queue.call_args.kwargs["stdin"], subprocess.DEVNULL)
            state = json.loads((directory / watch.OUTPUTS[1]).read_text())
            self.assertEqual(state["status"], "callback_failed")
            self.assertEqual(state["model_actions"], 0)
            self.assertEqual(state["terminal_callback_attempts"], 1)
            self.assertTrue(state["callback_reaped"])
            self.assertTrue(state["queue_is_not_delivery"])

    def test_long_recoverable_pause_notifies_once_and_continues_to_terminal(self):
        with fixture() as (root, directory, c, _, _, _):
            evidence = dict(recoverable_pause=dict(reason="device_monitor_unavailable", auto_resume=True, utc="2000-01-01T00:00:00+00:00"))
            polls = [(None, evidence)]*3 + [("native_failure", {"synthetic": True})]
            with patch.object(watch, "own_identity", return_value=dict(pid=80001, start_ticks="1")), patch.object(
                    watch, "terminal", side_effect=polls) as poll, patch.object(watch.time, "sleep"), patch.object(
                    watch.subprocess, "run", return_value=subprocess.CompletedProcess(["synthetic"], 0)) as queue:
                watch.main(self.arguments(root, c))
            self.assertEqual(poll.call_count, 4)
            self.assertEqual(queue.call_count, 2)
            informational_message = queue.call_args_list[0].args[0][5]
            terminal_message = queue.call_args_list[1].args[0][5]
            self.assertIn(str(directory / watch.OUTPUTS[9]), informational_message)
            self.assertNotIn(str(directory / watch.OUTPUTS[5]), informational_message)
            self.assertIn(str(directory / watch.OUTPUTS[5]), terminal_message)
            self.assertNotIn(str(directory / watch.OUTPUTS[9]), terminal_message)
            info = json.loads((directory / watch.OUTPUTS[6]).read_text())
            self.assertTrue(info["watch_continues"])
            self.assertEqual(info["kind"], "recoverable_telemetry_pause_information")
            state = json.loads((directory / watch.OUTPUTS[1]).read_text())
            self.assertEqual(state["informational_callback_attempts"], 1)
            self.assertEqual(state["terminal_callback_attempts"], 1)

    def test_optional_bad_pause_timing_never_ends_recoverable_observation(self):
        for value in ("2026-12-08T00:00:00", "garbage timestamp", None, 123):
            with self.subTest(utc=value), fixture() as (root, directory, c, _, _, _):
                evidence = dict(recoverable_pause=dict(reason="device_monitor_unavailable", auto_resume=True, utc=value))
                polls = [(None, evidence)]*4 + [("native_failure", {"synthetic": True})]
                with patch.object(watch, "own_identity", return_value=dict(pid=80001, start_ticks="1")), patch.object(
                        watch, "terminal", side_effect=polls) as poll, patch.object(watch.time, "sleep"), patch.object(
                        watch.subprocess, "run", return_value=subprocess.CompletedProcess(["synthetic"], 0)) as queue:
                    watch.main(self.arguments(root, c))
                self.assertEqual(poll.call_count, 5)
                queue.assert_called_once()
                self.assertFalse((directory / watch.OUTPUTS[6]).exists())
                state = json.loads((directory / watch.OUTPUTS[1]).read_text())
                self.assertEqual(state["kind"], "native_failure")
                self.assertEqual(state["informational_callback_attempts"], 0)
                self.assertEqual(state["terminal_callback_attempts"], 1)

    def test_callback_outcome_is_not_inherited_from_informational_notice(self):
        for first, second, stale in (
            (subprocess.CompletedProcess(["synthetic"], 0), subprocess.TimeoutExpired("synthetic", 45), "callback_exit_code"),
            (subprocess.TimeoutExpired("synthetic", 45), subprocess.CompletedProcess(["synthetic"], 0), "callback_error")):
            with self.subTest(stale=stale), fixture() as (root, directory, c, _, _, _):
                evidence = dict(recoverable_pause=dict(reason="device_monitor_unavailable", auto_resume=True, utc="2000-01-01T00:00:00+00:00"))
                with patch.object(watch, "own_identity", return_value=dict(pid=80001, start_ticks="1")), patch.object(
                        watch, "terminal", side_effect=[(None, evidence), ("native_failure", {"synthetic": True})]), patch.object(
                        watch.time, "sleep"), patch.object(watch.subprocess, "run", side_effect=[first, second]) as queue:
                    watch.main(self.arguments(root, c))
                self.assertEqual(queue.call_count, 2)
                state = json.loads((directory / watch.OUTPUTS[1]).read_text())
                self.assertNotIn(stale, state)
                self.assertEqual(state["terminal_callback_attempts"], 1)

    def test_one_terminal_callback_and_no_automatic_duplicate_replacement(self):
        for case_id in ("gpu0", "gpu1"):
            with self.subTest(case_id=case_id), fixture(case_id) as (root, directory, c, guard, result, exited):
                self.complete(c, guard, result, exited)
                with patch.object(watch, "own_identity", return_value=dict(pid=80001, start_ticks="1")), patch.object(
                        watch, "process_state", return_value=None), patch.object(watch.subprocess, "run",
                        return_value=subprocess.CompletedProcess(["synthetic"], 0)) as queue:
                    args = self.arguments(root, c)
                    watch.main(args)
                    with self.assertRaises(ValueError):
                        watch.main(args)
                queue.assert_called_once()
                message = queue.call_args.args[0][5]
                self.assertIn("Only after independent", message)
                self.assertEqual("null successor" in message, case_id == "gpu1")

    def test_singleton_directory_lock_refuses_before_claim_or_callback(self):
        with fixture() as (root, directory, c, _, _, _):
            fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with patch.object(watch.subprocess, "run") as queue, self.assertRaisesRegex(ValueError, "another watch"):
                    watch.main(self.arguments(root, c))
                queue.assert_not_called()
                self.assertFalse((directory / watch.OUTPUTS[0]).exists())
            finally:
                os.close(fd)

    def test_external_config_hash_and_scope_refuse_before_callbacks(self):
        with fixture() as (root, _, c, _, _, _):
            args = self.arguments(root, c)
            with patch.object(watch.subprocess, "run") as queue:
                with self.assertRaisesRegex(ValueError, "external SHA256"):
                    watch.main(args[:-1]+["0"*64])
                for key, value in (("thread_id", "other"), ("case_id", "gpu2"),
                                   ("lock_sha256", "0"*64), ("guard_state", str(root/"other.json"))):
                    with self.subTest(key=key), self.assertRaises(ValueError):
                        watch.validate_config(dict(c, **{key:value}))
            queue.assert_not_called()

    def test_nonfinite_native_evidence_is_monitoring_error_not_model_failure(self):
        with fixture() as (root, directory, c, _, _, _):
            write(Path(c["run_dir"])/"model/failure.json", dict(error_detail=float("nan")))
            with patch.object(watch, "own_identity", return_value=dict(pid=80001, start_ticks="1")), patch.object(
                    watch, "terminal", wraps=watch.terminal) as poll, patch.object(watch.time, "sleep"), patch.object(
                    watch.subprocess, "run", return_value=subprocess.CompletedProcess(["synthetic"], 0)) as queue:
                watch.main(self.arguments(root, c))
            self.assertEqual(poll.call_count, 3)
            queue.assert_called_once()
            self.assertEqual(json.loads((directory/watch.OUTPUTS[1]).read_text())["kind"], "monitoring_error")

    def test_missing_live_guard_metadata_is_monitoring_error_after_three_polls(self):
        with fixture() as (root, directory, c, _, _, _):
            with patch.object(watch, "own_identity", return_value=dict(pid=80001, start_ticks="1")), patch.object(
                    watch, "process_state", return_value="S"), patch.object(watch.time, "sleep"), patch.object(
                    watch, "terminal", wraps=watch.terminal) as poll, patch.object(watch.subprocess, "run",
                    return_value=subprocess.CompletedProcess(["synthetic"], 0)) as queue:
                watch.main(self.arguments(root, c))
            self.assertEqual(poll.call_count, 3)
            queue.assert_called_once()
            self.assertEqual(json.loads((directory/watch.OUTPUTS[1]).read_text())["kind"], "monitoring_error")

    def test_state_alert_and_all_storage_failures_still_attempt_one_callback(self):
        for failure in ("state", "alert", "all"):
            with self.subTest(failure=failure), fixture() as (root, directory, c, _, _, _):
                args = self.arguments(root, c)
                original_open, original_write = Path.open, Path.write_text
                def opened(path, mode="r", *a, **kw):
                    if ("x" in mode or "w" in mode) and ((failure == "alert" and path == directory/watch.OUTPUTS[2])
                            or (failure == "all" and path.parent == directory)):
                        raise OSError("synthetic storage unavailable")
                    return original_open(path, mode, *a, **kw)
                def written(path, *a, **kw):
                    if failure in ("state", "all") and path.name == watch.OUTPUTS[1]+".tmp":
                        raise OSError("synthetic state storage unavailable")
                    return original_write(path, *a, **kw)
                with patch.object(watch, "own_identity", return_value=dict(pid=80001, start_ticks="1")), patch.object(
                        watch, "terminal", return_value=("native_failure", {"synthetic": True})), patch.object(
                        Path, "open", new=opened), patch.object(Path, "write_text", new=written), patch.object(
                        watch.sys, "stderr", new=io.StringIO()), patch.object(watch.subprocess, "run",
                        return_value=subprocess.CompletedProcess(["synthetic"], 0)) as queue:
                    watch.main(args)
                queue.assert_called_once()
                self.assertIn("could not be persisted", queue.call_args.args[0][5])


if __name__ == "__main__":
    unittest.main()
