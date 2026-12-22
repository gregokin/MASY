"""Calibration engineering checks; never launch MAPLE or COMSALT physics."""
from contextlib import ExitStack
from pathlib import Path
import copy
import json
import math
import os
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from masy.gui import calibration_runner as runner, comsalt_adapter as adapter
from masy.gui import calibration_workspace as workspace
from masy.gui import calibration_worker as worker
from masy.gui.documents import GuiError, canonical
from masy.gui.service import Service


class CalibrationDefaultTests(unittest.TestCase):
    def test_new_form_suggestions_do_not_change_api_or_historical_omissions(self):
        fields = [{"name": "threshold_winds_m_s", "type": "number_list", "default": None,
                   "new_request_default": [.1, .16, .2, .24]},
                  {"name": "flux_winds_m_s", "type": "number_list", "default": None,
                   "new_request_default": [.35, .45, .55, .65]}]
        self.assertEqual(runner._default_settings(fields, {}), {})
        self.assertEqual(runner._default_settings(fields, {"threshold_winds_m_s": [.19, .23]}),
                         {"threshold_winds_m_s": [.19, .23]})
        standalone = runner._default_settings(runner.STANDALONE_FIELDS, {})
        self.assertNotIn("threshold_initial_m_s", standalone)
        self.assertNotIn("t_max_s", standalone)
        self.assertEqual(standalone["flux_winds_m_s"], [])


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.service = Service(self.root / "library", {"maple": self.root, "syrup": self.root, "leaf": self.root})
        self.case = self.service.store.create("Synthetic", "maple")
        self.sources = {n: {"path": str(self.root), "identity": {"name": n, "head": n + "-head", "package_sha256": n + "-digest", "files": {}}} for n in ("maple", "syrup")}
        self.request = {"engine": "maple_coupled", "grains": [{"class_id": "sand", "diameter_um": "250", "particle_density_kg_m3": 2650., "mass_fraction": 1.}],
                        "campaign": {"threshold_winds_m_s": [.2, .3], "flux_winds_m_s": [.4, .5]}, "reference": {}, "seed": None, "turbulence": None,
                        "source_case": {k: self.case[k] for k in ("id", "revision_id", "name", "revision")}, "base_revision": self.case["revision"],
                        "_case_snapshot": workspace.case_snapshot(self.case)}

    def prepare_context(self):
        stack = ExitStack(); self.addCleanup(stack.close)
        fields = [{"name": n, "type": "number_list", "default": None} for n in ("threshold_winds_m_s", "flux_winds_m_s")] + [{"name": "max_wall_s", "type": "number", "default": 50.}, *runner.RESOURCE_FIELDS]
        install = {"source": {"program_sha256": "external-identity", "directory": "/external/original", "main_path": "/external/original/COMSALT_main.m"},
                   "runtime": {"version": "test-runtime"}, "runtime_identity": {"command": "/test/matlab", "executable_sha256": "runtime-identity"}}
        status = {"engines": [{"id": "maple_coupled", "can_run": True, "source_identity": {}}, {"id": "comsalt_matlab", "can_run": True, "source_identity": {}, "application_reason": "unsupported schema"}],
                  "campaign_fields": {"maple_coupled": fields, "comsalt_matlab": runner.STANDALONE_FIELDS}, "reference_fields": {"maple_coupled": [], "comsalt_matlab": []}, "installation": install}
        stack.enter_context(mock.patch.object(runner, "engine_status", return_value=status))
        stack.enter_context(mock.patch.object(runner, "_sources", return_value=self.sources))
        stack.enter_context(mock.patch.object(runner, "_distribution", return_value={"version": "test", "files": {}}))
        stack.enter_context(mock.patch.object(runner, "worker_name", return_value={"hostname": "synthetic-worker"}))
        stack.enter_context(mock.patch.object(runner, "_worker", return_value={"plan": {"max_wall_s": 50.}, "preset": {"name": "standard-flat", "version": "test"}, "within_call_budget": True}))
        return status

    def prepare(self, request=None):
        return runner.prepare_request(self.service, request or self.request, {})

    def persist(self, prepared, request=None):
        req = request or self.request
        self.service.store.record("calibration_request", {**prepared, "submitted": {k: req[k] for k in ("engine", "grains", "campaign", "reference", "seed", "turbulence")}, "_case_snapshot": req["_case_snapshot"]})

    def test_identity_reuses_reference_across_case_names_but_binds_revision(self):
        self.prepare_context()
        one = self.prepare()
        other = copy.deepcopy(self.request); other["source_case"]["name"] = "Another target"; other["source_case"]["revision_id"] = "new-revision"
        two = self.prepare(other)
        self.assertEqual(one["fingerprint"], two["fingerprint"])
        self.assertNotEqual(one["id"], two["id"])
        self.assertEqual(self.service.store.records("calibration_attempt"), [])

    def test_grain_and_source_changes_require_distinct_reference(self):
        self.prepare_context(); one = self.prepare()
        other = copy.deepcopy(self.request); other["grains"][0]["diameter_um"] = "251"
        self.assertNotEqual(one["fingerprint"], self.prepare(other)["fingerprint"])
        self.sources["maple"]["identity"]["head"] = "new-upstream"
        self.assertNotEqual(one["fingerprint"], self.prepare()["fingerprint"])

    def test_engineering_allowance_preserves_result_match_but_gets_distinct_request(self):
        self.prepare_context(); one = self.prepare()
        req = copy.deepcopy(self.request); req["campaign"]["host_memory_bytes"] = 17_179_869_184
        two = self.prepare(req)
        self.assertEqual(one["fingerprint"], two["fingerprint"])
        self.assertNotEqual(one["policy_fingerprint"], two["policy_fingerprint"])
        self.assertNotEqual(one["id"], two["id"])

    def test_turbulence_values_and_seed_are_real_identity_inputs(self):
        self.prepare_context()
        req = copy.deepcopy(self.request); req.update(engine="comsalt_matlab", turbulence=True, seed=7, campaign={"threshold_initial_m_s": .2, "t_max_s": 10., "flux_winds_m_s": [.4, .5]})
        one = self.prepare(req); req["turbulence"] = False
        two = self.prepare(req); self.assertNotEqual(one["fingerprint"], two["fingerprint"])
        req["seed"] = 8; self.assertNotEqual(two["fingerprint"], self.prepare(req)["fingerprint"])
        req["turbulence"] = None
        with self.assertRaises(GuiError): self.prepare(req)

    def test_fractions_are_refused_without_silent_normalization(self):
        self.prepare_context(); req = copy.deepcopy(self.request); req["grains"][0]["mass_fraction"] = .9
        with self.assertRaises(GuiError): self.prepare(req)
        self.assertEqual(req["grains"][0]["mass_fraction"], .9)

    def test_native_seed_override_and_unknown_budget_are_refused(self):
        self.prepare_context(); req = copy.deepcopy(self.request); req["seed"] = 17
        with self.assertRaises(GuiError): self.prepare(req)
        req["seed"] = None; req["campaign"]["ignored_memory_budget"] = 9000
        with self.assertRaises(GuiError): self.prepare(req)

    def test_completed_dedup_returns_without_launch_or_database_deadlock(self):
        self.prepare_context(); prepared = self.prepare(); self.persist(prepared)
        runner._jobs_table(self.service.store)
        ident = "a" * 32
        job = {"id": ident, "request_id": prepared["id"], "fingerprint": prepared["fingerprint"], "status": "completed", "usable": True}
        with self.service.store.connect() as db:
            db.execute("INSERT INTO calibration_jobs VALUES(?,?,?,?)", (ident, job["fingerprint"], job["status"], canonical(job).decode()))
        # The work/source preflight is mocked, never a model process.
        with mock.patch.object(runner.subprocess, "check_output", side_effect=[b"", "[project]\nname='maple'\n"]), mock.patch.object(runner.subprocess, "Popen") as launch:
            start = time.monotonic(); result = runner.start_job(self.service, self.service.store.get_record("calibration_request", prepared["id"]), {}, repeat=False)
        self.assertLess(time.monotonic() - start, 2.)
        self.assertTrue(result["reused"]); self.assertEqual(result["id"], ident); launch.assert_not_called()

    def test_cancel_targets_only_library_owned_job(self):
        self.prepare_context(); prepared = self.prepare(); self.persist(prepared)
        runner._jobs_table(self.service.store); ident = "b" * 32
        work = self.service.store.root / "calibration-jobs" / ident; work.mkdir(parents=True)
        job = {"id": ident, "request_id": prepared["id"], "fingerprint": prepared["fingerprint"], "status": "running", "supervisor": {"pid": os.getpid(), "birth": runner._birth(os.getpid())}}
        with self.service.store.connect() as db: db.execute("INSERT INTO calibration_jobs VALUES(?,?,?,?)", (ident, job["fingerprint"], job["status"], canonical(job).decode()))
        with mock.patch.object(os, "kill") as kill:
            result = runner.cancel_job(self.service, ident)
            with self.assertRaises(GuiError): runner.cancel_job(self.service, "c" * 32)
        self.assertEqual(result["status"], "cancelling"); self.assertTrue((work / "cancel.request").exists()); kill.assert_not_called()

    def test_expired_windows_receipt_checks_actual_identity_before_releasing_claim(self):
        self.prepare_context(); prepared = self.prepare(); self.persist(prepared)
        runner._jobs_table(self.service.store); ident = "c" * 32
        work = self.service.store.root / "calibration-jobs" / ident; work.mkdir(parents=True)
        external = self.root / "external"; stage = external / "threshold"; stage.mkdir(parents=True)
        receipt = {"state": "running", "pid": 987, "start_ticks": 654, "executable": "C:\\MATLAB\\matlab.exe", "started_utc": "2000-01-01T00:00:00+00:00", "wall_s": 1}
        (stage / "matlab.receipt.json").write_text(json.dumps(receipt))
        (work / "spec.json").write_text(json.dumps({"external_work": str(external)}))
        job = {"id": ident, "request_id": prepared["id"], "fingerprint": prepared["fingerprint"], "status": "running", "created_at": "2000-01-01T00:00:00+00:00"}
        with self.service.store.connect() as db: db.execute("INSERT INTO calibration_jobs VALUES(?,?,?,?)", (ident, job["fingerprint"], job["status"], canonical(job).decode()))
        with mock.patch.object(adapter, "windows_owned_process", return_value=False) as probe:
            result = runner.job_status(self.service, ident)
        probe.assert_called_once_with(receipt); self.assertEqual(result["status"], "interrupted")


class MatlabGlueTests(unittest.TestCase):
    def test_raw_native_progress_keeps_undefined_diagnostics_without_breaking_owner(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "native.progress.jsonl"
            worker.progress(raw, {"kind": "threshold", "unused_diagnostic": float('nan')}, native=True)
            self.assertTrue(math.isnan(json.loads(raw.read_text())["unused_diagnostic"]))
            worker.progress(Path(tmp) / "progress.jsonl", {"kind": "threshold", "completed_arms": 1})

    def test_size_sampling_tolerates_atomic_removal_and_excludes_runtime_staging(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root / "keep").write_bytes(b"123456789"); gone = root / "gone"; gone.write_bytes(b"gone")
            runtime = root / "runtime"; runtime.mkdir(); (runtime / "code").write_bytes(b"not output")
            original = Path.stat
            def stat(path, *args, **kwargs):
                if path == gone:
                    path.unlink(missing_ok=True)
                    raise FileNotFoundError(str(path))
                return original(path, *args, **kwargs)
            with mock.patch.object(Path, "stat", stat):
                self.assertEqual(adapter.tree_bytes(root, exclude=(runtime,)), 9)

    def test_owned_nonmodel_process_is_reaped_when_sampling_raises(self):
        if sys.platform != "linux": self.skipTest("Linux process supervisor")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); command = root / "matlab"; command.write_text("#!/usr/bin/python3\nimport time\ntime.sleep(30)\n"); command.chmod(0o700)
            work = root / "work"; work.mkdir(); real = adapter.subprocess.Popen; children = []
            def launch(*args, **kwargs):
                child = real(*args, **kwargs); children.append(child); return child
            with mock.patch.object(adapter.subprocess, "Popen", launch), mock.patch.object(adapter, "tree_bytes", side_effect=RuntimeError("sampling fault")):
                with self.assertRaisesRegex(RuntimeError, "sampling fault"):
                    adapter.run_matlab(str(command), work, 'NO_MODEL', wall_s=30)
            self.assertEqual(len(children), 1); self.assertIsNotNone(children[0].returncode)

    def test_threshold_and_flux_inputs_have_no_json_nulls_and_bind_runtime(self):
        request = {"seed": 11, "turbulence": False, "matlab_runtime": {"runtime": {"version": "26.2-test"}},
                   "campaign": {"t_max_s": 10., "threshold_initial_m_s": .2, "flux_dt_s": .0075, "height_step_m": .001}}
        threshold = worker.comsalt_call_inputs(request, 0, None, None, .00025)
        self.assertNotIn("wind_m_s", threshold); self.assertNotIn("impact_threshold_m_s", threshold)
        self.assertFalse(any(v is None for v in threshold.values()))
        self.assertEqual(threshold["matlab_version"], "26.2-test"); self.assertEqual(threshold["turbulence"], 0)
        flux = worker.comsalt_call_inputs(request, 1, .5, .21, .00025)
        self.assertEqual(flux["wind_m_s"], .5); self.assertEqual(flux["impact_threshold_m_s"], .21); self.assertEqual(flux["seed"], 12)

    def test_unc_and_drive_paths_resolve_on_worker(self):
        if os.name == "nt": self.skipTest("WSL path mapping")
        with mock.patch.dict(os.environ, {"WSL_DISTRO_NAME": "Ubuntu-24.04"}):
            self.assertEqual(adapter.normal_path(r"\\wsl.localhost\Ubuntu-24.04\home\okin\MAPLE"), Path('/home/okin/MAPLE'))
            self.assertEqual(adapter.normal_path(r"C:\Program Files\MATLAB"), Path('/mnt/c/Program Files/MATLAB'))
            with self.assertRaises(ValueError): adapter.normal_path(r"\\wsl.localhost\another-distro\home\someone")

    def test_installation_under_msl_is_refused_before_program_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); main = root / "COMSALT_main.m"; main.write_text("% synthetic placeholder\n")
            with self.assertRaisesRegex(ValueError, "outside"): adapter.installation(str(main), [root])

    def test_owned_nonmodel_process_wall_and_cancel_are_finite_and_reaped(self):
        if sys.platform != "linux": self.skipTest("Linux process supervisor")
        for cancel in (False, True):
            with self.subTest(cancel=cancel), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); command = root / "matlab"
                command.write_text("#!/usr/bin/python3\nimport time\ntime.sleep(30)\n"); command.chmod(0o700)
                work = root / "work"; work.mkdir(); request = root / "cancel.request"
                if cancel: request.touch()
                started = time.monotonic()
                result = adapter.run_matlab(str(command), work, "VERSION_PROBE_ONLY", wall_s=.3, cancel_path=request)
                self.assertLess(time.monotonic() - started, 3.)
                self.assertNotEqual(result["returncode"], 0)
                self.assertIn(result["receipt"]["state"], ("cancelled", "resource_limit"))


if __name__ == '__main__':
    unittest.main()
