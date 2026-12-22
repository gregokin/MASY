"""Calibration authoring façade, request records, summaries and edge-buffer plumbing.

The Root executor (masy.gui.calibration_runner) is replaced by an in-process
fake module, or explicitly blocked to exercise the unavailable path. No model,
MATLAB, native snapshot or calibration is executed by these tests.
"""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from masy.gui import calibration_workspace as cw
from masy.gui import native_child
from masy.gui.documents import GuiError, parse
from masy.gui.service import Service

RUNNER = "masy.gui.calibration_runner"
ROOTS = {"maple": os.environ.get("MSL_TEST_MAPLE_ROOT", "/home/okin/MAPLE"),
         "syrup": os.environ.get("MSL_TEST_SYRUP_ROOT", "/home/okin/SYRUP"),
         "leaf": os.environ.get("MSL_TEST_LEAF_ROOT", "/home/okin/LEAF")}
STATIC = Path(__file__).resolve().parents[1] / "src" / "masy" / "gui" / "static"

CAMPAIGN_FIELDS = [
    {"name": "shear_velocities_m_s", "label": "Wind grid", "type": "number_list", "default": None, "nullable": False, "units": "m/s"},
    {"name": "timestep_s", "label": "Timestep", "type": "number", "default": 0.001, "nullable": False, "units": "s"},
    {"name": "protocol", "label": "Threshold protocol", "type": "select", "default": "bracket", "choices": ["bracket", "sweep"]},
]


def fake_runner(calls, *, jobs=None):
    mod = types.ModuleType(RUNNER)

    def engine_status(service, config):
        calls.append(("engine_status", config))
        return {"engines": [{"id": "maple_coupled", "label": "Coupled", "can_run": True, "reason": None, "source_identity": {"maple": {"head": "abc"}}},
                            {"id": "maple_comsalt", "label": "Native COMSALT", "can_run": False, "reason": "uncommitted native source", "source_identity": None},
                            {"id": "comsalt_matlab", "label": "Standalone", "can_run": False, "reason": "not checked", "source_identity": None}],
                "campaign_fields": CAMPAIGN_FIELDS, "reference_fields": [], "worker": "test-worker"}

    def prepare_request(service, request, config):
        calls.append(("prepare_request", request))
        fp = "fp-" + request["engine"] + "-" + str(request["turbulence"])
        return {"id": "req-" + request["source_case"]["revision_id"][:8] + "-" + request["engine"], "fingerprint": fp,
                "engine": request["engine"], "source_case": {k: request["source_case"][k] for k in ("id", "revision_id", "name")},
                "grains": request["grains"], "campaign": request["campaign"], "reference": request["reference"],
                "turbulence": request["turbulence"], "seed": request["seed"], "availability": {"can_run": True, "reason": None},
                "warnings": [], "differences": [], "matches": {"completed": [], "active": []}, "created_at": "2026-12-21T00:00:00Z"}

    def start_job(service, prepared, config, repeat=False):
        calls.append(("start_job", prepared["id"], repeat))
        return {"id": "job-1", "status": "queued", "request_id": prepared["id"]}

    def list_jobs(service):
        calls.append(("list_jobs",))
        return list(jobs or [])

    def installation_status(service, config, probe=False):
        calls.append(("installation_status", probe))
        return {"can_run": False, "reason": "MATLAB not found", "matlab_candidates": ["/opt/matlab/bin/matlab"], "main_candidates": []}

    mod.engine_status, mod.prepare_request, mod.start_job = engine_status, prepare_request, start_job
    mod.list_jobs, mod.installation_status = list_jobs, installation_status
    mod.job_status = lambda service, ident: {"id": ident, "status": "running"}
    mod.cancel_job = lambda service, ident: calls.append(("cancel_job", ident)) or {"id": ident, "status": "cancelling"}
    mod.browse_installation = lambda service, config, data: {"path": data["path"], "parent": None, "entries": [], "worker": "w"}
    return mod


class Base(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.service = Service(Path(self.temp.name) / "library", ROOTS, [self.temp.name])
        self.case = self.service.store.create("cal case", "maple")
        cw._SUMMARY_CACHE.clear()

    def with_runner(self, **kw):
        calls = []
        patcher = mock.patch.dict(sys.modules, {RUNNER: fake_runner(calls, **kw)})
        patcher.start()
        self.addCleanup(patcher.stop)
        return calls

    def without_runner(self):
        patcher = mock.patch.dict(sys.modules, {RUNNER: None})
        patcher.start()
        self.addCleanup(patcher.stop)

    def set_grains(self, classes, fractions):
        case = self.service.store.get(self.case["id"])
        doc = parse(case["files"]["case.yaml"])
        doc["grain_classes"] = classes
        if fractions is None:
            doc.pop("grain_mixture", None)
        else:
            doc["grain_mixture"] = {"fractions": fractions}
        case["files"]["case.yaml"] = yaml.safe_dump(doc, sort_keys=False)
        self.case = self.service.store.save(case, case["revision"])
        return self.case

    def body(self, **over):
        body = {"base_revision": self.case["revision"], "engine": "maple_coupled",
                "grains": [{"class_id": "sand", "diameter_um": "250", "particle_density_kg_m3": 2650, "mass_fraction": 1}],
                "campaign": {"shear_velocities_m_s": [0.3, 0.4], "timestep_s": 0.001, "protocol": "bracket"},
                "reference": {}, "turbulence": None, "seed": None}
        body.update(over)
        return body


class MissingExecutorTests(Base):
    def test_engines_visible_but_unavailable(self):
        self.without_runner()
        status = self.service.dispatch("GET", "/api/calibration/engines", {})
        self.assertFalse(status["available"])
        self.assertEqual([e["id"] for e in status["engines"]], ["maple_coupled", "maple_comsalt", "comsalt_matlab"])
        self.assertTrue(all(e["can_run"] is False and e["reason"] for e in status["engines"]))
        self.assertEqual(status["campaign_fields"], [])

    def test_prepare_run_and_check_refuse_without_records(self):
        self.without_runner()
        with self.assertRaises(GuiError) as ctx:
            self.service.dispatch("POST", f"/api/cases/{self.case['id']}/calibration/prepare", self.body())
        self.assertEqual((ctx.exception.code, ctx.exception.status), ("calibration_executor_unavailable", 503))
        self.assertEqual(self.service.store.records("calibration_request"), [])
        with self.assertRaises(GuiError) as ctx:
            self.service.dispatch("POST", "/api/calibration/config/check", {})
        self.assertEqual(ctx.exception.status, 503)
        jobs = self.service.dispatch("GET", "/api/calibration/jobs", {})
        self.assertEqual((jobs["jobs"], jobs["available"]), ([], False))


class ConfigTests(Base):
    def test_default_and_revision_guards(self):
        self.without_runner()
        cfg = self.service.dispatch("GET", "/api/calibration/config", {})
        self.assertEqual((cfg["revision"], cfg["main_path"], cfg["matlab_command"]), (0, cw.DEFAULT_MAIN_PATH, None))
        self.assertIn("worker", cfg)
        for bad, code in (({"base_revision": 0, "main_path": "/x/COMSALT_main.m", "extra": 1}, "calibration_config"),
                          ({"base_revision": 1, "main_path": "/x/COMSALT_main.m"}, "revision_conflict"),
                          ({"base_revision": 0, "main_path": "relative/COMSALT_main.m"}, "main_path"),
                          ({"base_revision": 0, "main_path": "/x/other.m"}, "main_path"),
                          ({"base_revision": 0, "main_path": str(cw.MSL_ROOT / "vendor" / "main.m")}, "main_path")):
            with self.assertRaises(GuiError) as ctx:
                self.service.dispatch("PUT", "/api/calibration/config", bad)
            self.assertEqual(ctx.exception.code, code)
        saved = self.service.dispatch("PUT", "/api/calibration/config", {"base_revision": 0, "matlab_command": " ", "main_path": "/opt/COMSALT/R1/main.m"})
        self.assertEqual((saved["revision"], saved["matlab_command"], saved["main_path"]), (1, None, "/opt/COMSALT/R1/main.m"))
        with self.assertRaises(GuiError) as ctx:
            self.service.dispatch("PUT", "/api/calibration/config", {"base_revision": 0, "main_path": "/opt/COMSALT/R2/main.m"})
        self.assertEqual(ctx.exception.status, 409)

    def test_page_reads_never_probe_or_run(self):
        calls = self.with_runner()
        cfg = self.service.dispatch("GET", "/api/calibration/config", {})
        self.assertEqual(cfg["automatic"]["matlab_candidates"], ["/opt/matlab/bin/matlab"])
        self.service.dispatch("GET", "/api/calibration/engines", {})
        self.service.dispatch("GET", f"/api/cases/{self.case['id']}/calibration/defaults", {})
        self.assertNotIn(("installation_status", True), calls)
        self.assertFalse([c for c in calls if c[0] in ("prepare_request", "start_job")])
        self.service.dispatch("POST", "/api/calibration/config/check", {})
        self.assertIn(("installation_status", True), calls)
        with self.assertRaises(GuiError):
            self.service.dispatch("POST", "/api/calibration/config/check", {"probe": False})


class DefaultsTests(Base):
    def test_nested_classes_um_and_fractions(self):
        self.without_runner()
        self.set_grains({"classes": [
            {"class_id": "fine", "diameter_m": 0.00025, "particle_density_kg_m3": 2650.0},
            {"class_id": "coarse", "diameter_m": 0.0015005, "particle_density_kg_m3": 2600.0, "is_aggregate": False}]},
            {"fine": 0.75, "coarse": 0.25})
        d = self.service.dispatch("GET", f"/api/cases/{self.case['id']}/calibration/defaults", {})
        self.assertEqual([(g["class_id"], g["diameter_um"], g["mass_fraction"]) for g in d["grains"]],
                         [("fine", "250", 0.75), ("coarse", "1500.5", 0.25)])
        self.assertEqual(d["source_case"]["revision"], self.case["revision"])
        self.assertEqual(d["grains"][1]["other_case_fields"], {"is_aggregate": False})

    def test_missing_mixture_is_not_invented(self):
        self.without_runner()
        self.set_grains([{"class_id": "sand", "diameter_m": 0.0002, "particle_density_kg_m3": 2650.0}], None)
        d = self.service.dispatch("GET", f"/api/cases/{self.case['id']}/calibration/defaults", {})
        self.assertIsNone(d["grains"][0]["mass_fraction"])
        self.assertTrue(any("grain_mixture" in w for w in d["warnings"]))


class PrepareTests(Base):
    def prepare(self, body):
        return self.service.dispatch("POST", f"/api/cases/{self.case['id']}/calibration/prepare", body)

    def test_request_shape_refusals(self):
        self.with_runner()
        cases = [
            (self.body(extra=1), "calibration_request"),
            (self.body(base_revision=self.case["revision"] + 1), "revision_conflict"),
            (self.body(engine="comsalt_matlab"), "calibration_request"),                  # turbulence must be explicit
            (self.body(engine="maple_comsalt", turbulence=True), "calibration_request"),  # unsupported turbulence
            (self.body(campaign={"timestep_s": 0.001}), "calibration_request"),           # required list missing
            (self.body(campaign={"shear_velocities_m_s": [0.3], "made_up": 1}), "calibration_request"),
            (self.body(campaign={"shear_velocities_m_s": [0.3], "protocol": "guess"}), "calibration_request"),
            (self.body(seed=True), "calibration_request"),
            (self.body(grains=[{"class_id": "sand", "diameter_um": "abc", "particle_density_kg_m3": 2650, "mass_fraction": 1}]), "calibration_request"),
            (self.body(grains=[{"class_id": "sand", "diameter_um": "250", "particle_density_kg_m3": 2650, "mass_fraction": 1, "x": 1}]), "calibration_request"),
        ]
        for body, code in cases:
            with self.assertRaises(GuiError, msg=body) as ctx:
                self.prepare(body)
            self.assertEqual(ctx.exception.code, code, body)
        self.assertEqual(self.service.store.records("calibration_request"), [])

    def test_prepare_records_immutable_snapshot_and_matches_without_launch(self):
        calls = self.with_runner(jobs=[{"id": "job-a", "status": "running", "fingerprint": "fp-comsalt_matlab-False", "request_id": "r"},
                                       {"id": "job-b", "status": "completed", "fingerprint": "fp-comsalt_matlab-False"}])
        self.service.store.record("calibration", {"id": "c" * 64, "report_sha256": "c" * 64, "name": "prior", "status": "completed",
                                                  "native_supported": False, "usable": True, "request_fingerprint": "fp-comsalt_matlab-False"})
        self.service.store.record("calibration", {"id": "d" * 64, "report_sha256": "d" * 64, "name": "incomplete", "status": "incomplete",
                                                  "native_supported": False, "usable": False, "request_fingerprint": "fp-comsalt_matlab-False"})
        body = self.body(engine="comsalt_matlab", turbulence=False, seed=7,
                         grains=[{"class_id": "sand", "diameter_um": "300.0", "particle_density_kg_m3": "2650", "mass_fraction": 1.0}])
        result = self.prepare(body)
        self.assertNotIn("_case_snapshot", result)
        self.assertEqual(result["turbulence"], False)
        self.assertEqual([m["id"] for m in result["matches"]["completed"]], ["c" * 64])
        self.assertEqual([m["id"] for m in result["matches"]["active"]], ["job-a"])
        self.assertTrue(any(d["field"] == "grains.sand.diameter_um" for d in result["differences"]))
        stored = self.service.store.get_record("calibration_request", result["id"])
        self.assertEqual(stored["_case_snapshot"]["files"], self.service.store.get(self.case["id"])["files"])
        self.assertEqual(stored["_case_snapshot"]["revision_id"], self.case["revision_id"])
        sent = next(c[1] for c in calls if c[0] == "prepare_request")
        self.assertEqual(sent["grains"][0]["diameter_um"], "300")
        self.assertIn("_case_snapshot", sent)
        self.assertFalse([c for c in calls if c[0] == "start_job"])
        # The case itself is never edited by preparing.
        self.assertEqual(self.service.store.get(self.case["id"])["revision"], self.case["revision"])
        listed = self.service.dispatch("GET", "/api/calibration/requests", {})["requests"]
        self.assertEqual([r["id"] for r in listed], [result["id"]])
        reloaded = self.service.dispatch("GET", f"/api/calibration/requests/{result['id']}", {})
        self.assertNotIn("_case_snapshot", reloaded)
        self.assertEqual(reloaded["submitted"]["seed"], 7)

    def test_run_only_by_explicit_request(self):
        calls = self.with_runner()
        result = self.prepare(self.body())
        for bad in ({"repeat": "yes"}, {"repeat": False, "force": True}):
            with self.assertRaises(GuiError):
                self.service.dispatch("POST", f"/api/calibration/requests/{result['id']}/run", bad)
        self.assertFalse([c for c in calls if c[0] == "start_job"])
        job = self.service.dispatch("POST", f"/api/calibration/requests/{result['id']}/run", {"repeat": True})
        self.assertEqual(job["id"], "job-1")
        self.assertIn(("start_job", result["id"], True), calls)
        with self.assertRaises(GuiError) as ctx:
            self.service.dispatch("POST", "/api/calibration/requests/../run", {})
        self.assertEqual(ctx.exception.status, 404)
        self.assertEqual(self.service.dispatch("POST", "/api/calibration/jobs/job-1/cancel", {})["status"], "cancelling")
        with self.assertRaises(GuiError):
            self.service.dispatch("POST", "/api/calibration/jobs/job-1/cancel", {"all": True})


class SummaryTests(Base):
    def register(self, report, name, native_supported=False):
        raw = json.dumps(report).encode()
        sha = self.service.store.put_blob(raw)
        self.service.store.record("calibration", {"id": sha, "report_sha256": sha, "name": name, "status": "retained-unverified",
                                                  "native_supported": native_supported, "source_identity": {}})
        return sha

    def summary(self, sha):
        return next(c for c in self.service.calibrations() if c["id"] == sha)["summary"]

    def test_schema_not_filename_decides_engine(self):
        sha = self.register({"schema": "maple-detachment-calibration-comsalt-native-v1", "impact_threshold_m_s": 0.21,
                             "coefficient_c": 3.5, "usable": True,
                             "grains": [{"class_id": "sand", "diameter_m": 0.00025, "mass_fraction": 1.0}]},
                            "standalone_matlab_report.json")
        s = self.summary(sha)
        self.assertEqual((s["engine_id"], s["impact_threshold_m_s"], s["coefficient_c"], s["usable"]), ("maple_comsalt", 0.21, 3.5, True))
        self.assertEqual(s["grains"][0]["diameter_um"], "250")
        self.assertIsNone(s["turbulence"])
        self.assertIn("turbulence", s["unknown_fields"])

    def test_unknown_historical_metadata_stays_unknown(self):
        sha = self.register({"calibration_id": "old"}, "comsalt_native_matlab_turbulence_on.json")
        s = self.summary(sha)
        self.assertIsNone(s["engine_id"])
        self.assertIsNone(s["turbulence"])
        for key in ("engine_id", "grains", "coefficient_c", "impact_threshold_m_s", "turbulence", "usable"):
            self.assertIn(key, s["unknown_fields"])
        native = self.register({"calibration_id": "v8"}, "x.json", native_supported=True)
        self.assertEqual(self.summary(native)["engine_id"], "maple_coupled")

    def test_listing_does_not_rewrite_records(self):
        sha = self.register({"schema": "msl-comsalt-standalone-v1", "turbulence": True}, "r.json")
        before = self.service.store.get_record("calibration", sha)
        self.assertEqual(self.summary(sha)["engine_id"], "comsalt_matlab")
        self.assertEqual(self.summary(sha)["turbulence"], True)
        self.assertEqual(self.service.store.get_record("calibration", sha), before)
        self.assertNotIn("summary", before)


class EdgeBufferTests(unittest.TestCase):
    def test_support_detection(self):
        self.assertFalse(native_child.edge_buffer_supported(types.SimpleNamespace(DEFAULTS={"overlap": "allow"})))
        self.assertTrue(native_child.edge_buffer_supported(types.SimpleNamespace(DEFAULTS={"edge_buffer": None})))
        self.assertTrue(native_child.edge_buffer_supported(types.SimpleNamespace(GENERATION_CONFIG_KEYS=("seed", "edge_buffer"))))

    def test_off_preserves_existing_placement_on_refused_without_native(self):
        base = {"seed": 1}
        self.assertEqual(native_child.edge_buffer_config({**base, "edge_buffer": {"enabled": False, "distance_m": 0}}, False), base)
        with self.assertRaises(ValueError):
            native_child.edge_buffer_config({**base, "edge_buffer": {"enabled": True, "distance_m": 0}}, False)
        on = {**base, "edge_buffer": {"enabled": True, "distance_m": 0}}
        self.assertEqual(native_child.edge_buffer_config(on, True), on)  # zero = whole crown inside boundary
        for bad in ({"enabled": "yes", "distance_m": 1}, {"enabled": True, "distance_m": -1},
                    {"enabled": True, "distance_m": float("nan")}, {"enabled": True}):
            with self.assertRaises(ValueError):
                native_child.edge_buffer_config({**base, "edge_buffer": bad}, True)
        self.assertEqual(native_child.edge_buffer_config(base, False), base)


class StaticUiTests(unittest.TestCase):
    def setUp(self):
        self.js = (STATIC / "app.js").read_text()

    def test_routes_and_controls_present(self):
        for text in ("Use an existing calibration", "Run a new calibration for this case", "Match current case",
                     "Turbulence", "Browse main.m", "Check again", "Installation instructions", "Save & prepare request",
                     "/api/calibration/engines", "/api/calibration/config/check", "/api/calibration/browse",
                     "edge_buffer", "Keep whole crowns inside a buffer"):
            self.assertIn(text, self.js)

    def test_new_campaign_editor_has_no_json_blocks_and_single_run_call(self):
        start = self.js.index("function calibrationNewSection")
        end = self.js.index("function manualSection")
        editor = self.js[start:end]
        self.assertNotIn("textarea", editor)
        self.assertNotIn("JSON.parse", editor)
        self.assertEqual(self.js.count("/run`"), 1)
        run_at = self.js.index("/run`")
        self.assertGreater(run_at, self.js.index("async function calRun"))
        self.assertLess(run_at, self.js.index("function calRequestsSection"))

    def test_app_js_syntax_when_node_available(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        subprocess.run([node, "--check", str(STATIC / "app.js")], check=True, timeout=60)


if __name__ == "__main__":
    unittest.main()
