"""CPU execution-control checks; no native state, solver or GPU is loaded."""
from pathlib import Path
import copy
import hashlib
import importlib.util
import json
import tempfile
import types
import unittest

spec = importlib.util.spec_from_file_location("budget_control_under_test", Path(__file__).with_name("budget_worker.py"))
control = importlib.util.module_from_spec(spec)
spec.loader.exec_module(control)


class Base:
    def water(self, event_id, forcing):
        self.seen = copy.deepcopy(self.sequence)
        self.seen_event, self.seen_forcing = event_id, forcing
        if self.fail:
            raise RuntimeError("native refusal")
        return "native result"

    def profile_record(self):
        return {"original_profile": "preserved"}

    def recheck_sources(self):
        return "original source checks"

    def progress(self, **extra):
        return extra

    def frame(self, *args, **kwargs):
        return args, kwargs


class ExecutionBudgetTests(unittest.TestCase):
    def instance(self, calls=7200, fail=False):
        self.checks = []
        cls = control.budget_run_type(Base, {"explicit_budget": 72000}, lambda: self.checks.append(True))
        run = object.__new__(cls)
        run.sequence = {"max_event_calls": calls, "event_chunk_s": 1.0,
                        "rain_duration_s": 600.0, "intensity_mm_h": 1080.0,
                        "events": ["wind_1", "water_1", "wind_2"]}
        run.fail = fail
        return run

    def test_only_call_allowance_changes_and_original_sequence_survives(self):
        run = self.instance(); original = run.sequence; before = copy.deepcopy(original); forcing = object()
        self.assertEqual(run.water("water_1", forcing), "native result")
        self.assertIs(run.sequence, original)
        self.assertEqual(original, before)
        self.assertEqual(run.seen, {**before, "max_event_calls": 72000})
        self.assertEqual(run.seen_event, "water_1")
        self.assertIs(run.seen_forcing, forcing)
        self.assertEqual(self.checks, [True])

    def test_native_failure_propagates_and_original_sequence_is_restored(self):
        run = self.instance(fail=True); original = run.sequence
        with self.assertRaisesRegex(RuntimeError, "native refusal"):
            run.water("water_1", object())
        self.assertIs(run.sequence, original)
        self.assertEqual(original["max_event_calls"], 7200)

    def test_wrong_original_budget_is_refused_before_any_native_call(self):
        run = self.instance(calls=1)
        with self.assertRaises(ValueError):
            run.water("water_1", object())
        self.assertFalse(hasattr(run, "seen"))

    def test_wrong_chunk_is_refused_before_any_native_call(self):
        run = self.instance();run.sequence["event_chunk_s"] = 6.0
        with self.assertRaises(ValueError):run.water("water_1", object())
        self.assertFalse(hasattr(run, "seen"))

    def test_movie_budget_uses_admitted_limits_and_preserves_frame_inputs(self):
        run = self.instance();run.movie = types.SimpleNamespace(max_frames=1024,max_total_bytes=2 << 30)
        surface,depth = object(),object()
        self.assertEqual(run.frame(surface,depth,phase="rain"),((surface,depth),{"phase":"rain"}))
        self.assertEqual(run.movie.max_frames,2048)
        self.assertEqual(run.movie.max_total_bytes,4 << 30)

    def test_native_source_checks_are_preserved(self):
        run = self.instance()
        self.assertEqual(run.recheck_sources(), "original source checks")
        self.assertEqual(self.checks, [True])

    def test_provenance_retains_original_profile_and_names_explicit_override(self):
        self.assertEqual(self.instance().profile_record(),
                         {"original_profile": "preserved", "execution_budget_override": {"explicit_budget": 72000}})

    def test_progress_carries_override_without_claiming_completion(self):
        run = self.instance();run.out = Path("/nonexistent");run._budget_setup_stamped = True
        self.assertEqual(run.progress(quiet_ready=False),
                         {"quiet_ready": False, "execution_budget_override": {"explicit_budget": 72000}})

    def test_source_digest_drift_is_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); source = root / "source.py"; source.write_text("source")
            plan = root / "plan.json"
            plan.write_text(json.dumps({"control_sources": {str(source): hashlib.sha256(source.read_bytes()).hexdigest()}}))
            digest = hashlib.sha256(plan.read_bytes()).hexdigest()
            control.recheck_plan(plan,digest)
            source.write_text("changed")
            with self.assertRaises(ValueError):control.recheck_plan(plan,digest)


if __name__ == "__main__":
    unittest.main()
