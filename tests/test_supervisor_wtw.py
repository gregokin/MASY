"""The three-event supervisor adapter pins the unchanged vendor and changes one tuple.

Source and metadata checks only. No model, GPU probe, signal or process is used:
the vendor's ``main``/``Supervisor`` are never started with an accepted
configuration here. The vendor path comes from ``MASY_WTW_VENDOR_SUPERVISOR`` or
the repository's ``reference/supervisor.py``; its SHA-256 is computed from the
file under test, so these tests do not themselves pin the reviewed vendor hash.
"""
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[1]
ADAPTER_PATH = REPO / "controls" / "supervisor_wtw.py"
THREE = ["wind_1", "water_1", "wind_2"]
FOUR = THREE + ["water_2"]


def _vendor_path():
    named = os.environ.get("MASY_WTW_VENDOR_SUPERVISOR")
    for candidate in ([named] if named else []) + [str(REPO / "reference" / "supervisor.py")]:
        if os.path.isfile(candidate):
            return os.path.realpath(candidate)
    return None


def _adapter():
    spec = importlib.util.spec_from_file_location("masy_test_supervisor_wtw", ADAPTER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@unittest.skipIf(_vendor_path() is None, "pinned vendor supervisor source not available")
class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = _adapter()
        cls.vendor_path = _vendor_path()
        cls.vendor_sha = _sha(cls.vendor_path)

    def load(self):
        return self.adapter.load_vendor(self.vendor_path, self.vendor_sha)[0]

    def config(self, tmp, vendor, **changes):
        tmp = Path(os.path.realpath(tmp))
        control = tmp / "control"
        control.mkdir(mode=0o700, exist_ok=True)
        doc = dict(schema=vendor.SCHEMA_CONFIG, mode="spawn", run_dir=str(tmp / "run"), event_ids=list(THREE),
                   **vendor.PRODUCTION_POLICY, gpu_uuid="FIXTURE-0",
                   expected_sha256={vendor.SELF_PATH: self.vendor_sha, self.adapter.SELF_PATH: _sha(self.adapter.SELF_PATH)},
                   expected_model_entry="masy.paired_wtw_runner:main",
                   state_path=str(control / "state.json"), exit_path=str(control / "exit.json"),
                   command=[sys.executable, "-c", "masy.paired_wtw_runner:main", "--run-dir", "{run}"], environment={})
        doc.update(changes)
        path = tmp / "config.json"
        path.write_text(json.dumps(doc))
        return doc, str(path)

    # -- vendor pin --------------------------------------------------------------------------------
    def test_vendor_is_loaded_only_from_its_exact_hashed_bytes(self):
        before = Path(self.vendor_path).read_bytes()
        vendor, digest = self.adapter.load_vendor(self.vendor_path, self.vendor_sha)
        self.assertEqual(digest, hashlib.sha256(before).hexdigest())
        self.assertEqual(vendor.SELF_PATH, self.vendor_path)
        self.assertEqual(vendor.EVENT_IDS, tuple(FOUR))  # loading alone changes nothing
        self.assertNotIn(self.adapter.VENDOR_MODULE, sys.modules)
        wrong = ("0" * 64, self.vendor_sha[:-1] + ("0" if self.vendor_sha[-1] != "0" else "1"),
                 self.vendor_sha.upper(), self.vendor_sha[:63], "", None)
        for digest in wrong:
            with self.subTest(digest=digest), self.assertRaises(self.adapter.AdapterRefusal):
                self.adapter.load_vendor(self.vendor_path, digest)
        self.assertEqual(Path(self.vendor_path).read_bytes(), before)

    def test_vendor_path_must_be_canonical_and_not_the_adapter(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(os.path.realpath(tmp))
            link = tmp / "supervisor.py"
            link.symlink_to(self.vendor_path)
            relative = os.path.relpath(self.vendor_path)
            for path in (str(link), relative, self.vendor_path + "/", os.path.dirname(self.vendor_path) + "/./" +
                         os.path.basename(self.vendor_path), str(tmp / "absent.py"), None):
                with self.subTest(path=path), self.assertRaises(self.adapter.AdapterRefusal):
                    self.adapter.load_vendor(path, self.vendor_sha)
        with self.assertRaises(self.adapter.AdapterRefusal):
            self.adapter.load_vendor(self.adapter.SELF_PATH, _sha(self.adapter.SELF_PATH))

    def test_a_different_supervisor_with_a_matching_hash_is_refused(self):
        raw = Path(self.vendor_path).read_bytes()
        edits = ((b'EVENT_IDS = ("wind_1", "water_1", "wind_2", "water_2")', b'EVENT_IDS = ("wind_1", "water_1", "wind_2")'),
                 (b"event_wall_s=144000", b"event_wall_s=288000"), (b"rss_limit_bytes=6 << 30", b"rss_limit_bytes=60 << 30"),
                 (b'SCHEMA_CONFIG = "masy.per_event_supervision.config.v1"', b'SCHEMA_CONFIG = "masy.other.config.v1"'))
        with tempfile.TemporaryDirectory() as tmp:
            for index, (old, new) in enumerate(edits):
                self.assertIn(old, raw)
                other = Path(os.path.realpath(tmp)) / f"supervisor_{index}.py"
                other.write_bytes(raw.replace(old, new, 1))
                with self.subTest(new=new), self.assertRaisesRegex(self.adapter.AdapterRefusal, "not the reviewed"):
                    self.adapter.load_vendor(str(other), _sha(other))

    # -- the single change -------------------------------------------------------------------------
    def test_binding_changes_exactly_one_vendor_attribute(self):
        vendor = self.load()
        before = dict(vars(vendor))
        policy = dict(vendor.PRODUCTION_POLICY)
        self.assertIs(self.adapter.bind_three_events(vendor), vendor)
        after = vars(vendor)
        self.assertEqual(set(after), set(before))
        self.assertEqual({k for k in after if after[k] is not before[k]}, {"EVENT_IDS"})
        self.assertEqual(vendor.EVENT_IDS, tuple(THREE))
        self.assertEqual(self.adapter.EVENT_IDS, tuple(THREE))
        # 40 h per event and every other production resource value are the vendor's own.
        self.assertEqual(vendor.PRODUCTION_POLICY, policy)
        self.assertEqual(vendor.PRODUCTION_POLICY["event_wall_s"], 40 * 3600)
        self.assertEqual(self.adapter.VENDOR_POLICY, policy)
        with self.assertRaises(self.adapter.AdapterRefusal):
            self.adapter.bind_three_events(vendor)  # never applied twice or over another change

    def test_supervision_signal_resource_and_completion_code_is_the_vendors(self):
        pristine, bound = self.load(), self.adapter.bind_three_events(self.load())
        for owner, names in (("Supervisor", ("_signal", "_signal_auth", "_pause_model", "_resume_cpu_pause", "_g_rss",
                                             "_g_logs", "_g_gpu", "_g_cpu", "_g_source", "_g_clock", "_owner_guards",
                                             "_startup", "_startup_spawn", "_startup_attach", "_finalize", "_finalize_spawn",
                                             "_native_result", "run")),
                             ("EventClock", ("observe", "elapsed", "expired", "snapshot", "freeze")),
                             ("RunMetadata", ("poll",))):
            for name in names:
                a, b = getattr(getattr(pristine, owner), name), getattr(getattr(bound, owner), name)
                self.assertEqual((a.__code__.co_code, a.__code__.co_consts, a.__code__.co_names),
                                 (b.__code__.co_code, b.__code__.co_consts, b.__code__.co_names), f"{owner}.{name}")
        for name in ("FILE_LIMIT_BYTES", "NOFILE_LIMIT", "CORE_LIMIT", "CPU_MARGIN_S", "GPU_IDLE_MAX_MIB", "MIN_FREE_BYTES",
                     "GPU_UUID_ALLOWLIST", "INTERPRETER_ALLOWLIST", "PRODUCTION_POLICY", "SCHEMA_STATE", "SCHEMA_EXIT"):
            self.assertEqual(getattr(pristine, name), getattr(bound, name), name)
        # The adapter itself holds none of that logic and reaches no process.
        tree = ast.parse(ADAPTER_PATH.read_text())
        imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        self.assertEqual(imported, {"argparse", "hashlib", "json", "os", "re", "stat", "types"})
        self.assertEqual([node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module != "__future__"], [])
        stored = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store)
                  and isinstance(node.value, ast.Name) and node.value.id in ("vendor", "module")}
        self.assertEqual(stored, {"EVENT_IDS", "__file__"})
        used = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        called = {node.func.id for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
        self.assertFalse(used & {"kill", "killpg", "fork", "system", "popen", "Popen", "setrlimit", "prlimit", "execv",
                                 "execve", "spawnv", "chmod", "rename", "replace_file"})
        self.assertFalse(called & {"setattr", "eval", "__import__"})
        self.assertNotIn("class Supervisor", ADAPTER_PATH.read_text())
        self.assertNotIn("class EventClock", ADAPTER_PATH.read_text())

    def test_bound_vendor_validates_exactly_three_ids_and_pristine_only_four(self):
        with tempfile.TemporaryDirectory() as tmp:
            pristine, bound = self.load(), self.adapter.bind_three_events(self.load())

            def build(vendor, ids):
                doc, _path = self.config(tmp, vendor, event_ids=ids)
                fixture = vendor.FixtureOverrides(interpreters=(sys.executable,), cpu_margin_s=vendor.CPU_MARGIN_S,
                    **{k: vendor.PRODUCTION_POLICY[k] for k in ("event_wall_s", "aggregate_cpu_soft_s", "aggregate_cpu_hard_s")})
                return vendor.build_config(doc, "spawn", fixture=fixture)

            cfg = build(bound, THREE)
            self.assertEqual(cfg.event_ids, tuple(THREE))
            self.assertEqual(cfg.policy, pristine.PRODUCTION_POLICY)
            self.assertEqual((cfg.event_wall_s, cfg.cpu_soft_s, cfg.cpu_hard_s), (144000, 576000, 576010))
            for ids in (FOUR, THREE[:2], THREE[::-1], ["wind_1", "water_1", "water_2"], THREE + [""], tuple(THREE), []):
                with self.subTest(ids=ids), self.assertRaises(bound.Refusal):
                    build(bound, ids)
            # The unchanged vendor remains production four-event only.
            self.assertEqual(build(pristine, FOUR).event_ids, tuple(FOUR))
            with self.assertRaises(pristine.Refusal):
                build(pristine, THREE)
            # The vendor's own clock and progress parsing then cover three events and refuse a fourth.
            clock = bound.EventClock(cfg.event_ids, cfg.event_wall_s, 1000.0)
            self.assertEqual((clock.n, clock.wall_s), (3, 144000.0))
            accepted = json.dumps(dict(accepted_events=[dict(event_id=e) for e in THREE], complete=True)).encode()
            self.assertEqual(bound.parse_progress(accepted, cfg.event_ids)[0], THREE)
            with self.assertRaises(bound.MetadataError):
                bound.parse_progress(json.dumps(dict(accepted_events=[dict(event_id=e) for e in FOUR])).encode(), cfg.event_ids)

    # -- configuration pinning ---------------------------------------------------------------------
    def test_config_must_declare_three_ids_and_pin_adapter_and_vendor(self):
        vendor = self.load()
        with tempfile.TemporaryDirectory() as tmp:
            doc, path = self.config(tmp, vendor)
            checked, digest = self.adapter.check_config(vendor, path, self.vendor_sha)
            self.assertEqual(checked, doc)
            self.assertEqual(digest, _sha(path))
            self.assertEqual(vendor.EVENT_IDS, tuple(FOUR))  # checking does not bind
            pins = doc["expected_sha256"]
            without_adapter = {k: v for k, v in pins.items() if k != self.adapter.SELF_PATH}
            without_vendor = {k: v for k, v in pins.items() if k != vendor.SELF_PATH}
            bad = dict(four=dict(event_ids=FOUR), two=dict(event_ids=THREE[:2]), reordered=dict(event_ids=THREE[::-1]),
                       renamed=dict(event_ids=["wind_1", "water_1", "water_2"]), absent=dict(event_ids=None),
                       longer_wall=dict(event_wall_s=288000), float_wall=dict(event_wall_s=144000.0),
                       more_memory=dict(rss_limit_bytes=12 << 30), more_device=dict(driver_device_limit_mib=24000),
                       more_cpu=dict(aggregate_cpu_soft_s=1000000),
                       adapter_unpinned=dict(expected_sha256=without_adapter),
                       adapter_wrong=dict(expected_sha256={**pins, self.adapter.SELF_PATH: "0" * 64}),
                       vendor_unpinned=dict(expected_sha256=without_vendor),
                       vendor_wrong=dict(expected_sha256={**pins, vendor.SELF_PATH: "0" * 64}),
                       no_pins=dict(expected_sha256=None))
            for label, change in bad.items():
                _doc, path = self.config(tmp, vendor, **change)
                with self.subTest(label=label), self.assertRaises(self.adapter.AdapterRefusal):
                    self.adapter.check_config(vendor, path, self.vendor_sha)
            _doc, path = self.config(tmp, vendor)
            with self.assertRaises(self.adapter.AdapterRefusal):  # the external hash, not merely the listed one
                self.adapter.check_config(vendor, path, "0" * 64)
            Path(path).write_text("[]")
            with self.assertRaises(self.adapter.AdapterRefusal):
                self.adapter.check_config(vendor, path, self.vendor_sha)

    def test_files_named_by_the_model_command_must_be_pinned(self):
        vendor = self.load()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(os.path.realpath(tmp))
            launcher, spec, inputs = tmp / "launcher.py", tmp / "spec.json", tmp / "inputs"
            launcher.write_text("# labelled fixture\n")
            spec.write_text("{}\n")
            inputs.mkdir()
            (inputs / "input_manifest.json").write_text("{}\n")
            command = [sys.executable, str(launcher), "--spec", str(spec), "--inputs", str(inputs), "--run-dir", "{run}"]
            base, _path = self.config(tmp, vendor)
            named = {str(launcher): _sha(launcher), str(spec): _sha(spec),
                     str(inputs / "input_manifest.json"): _sha(inputs / "input_manifest.json")}
            _doc, path = self.config(tmp, vendor, command=command, expected_sha256={**base["expected_sha256"], **named})
            self.adapter.check_config(vendor, path, self.vendor_sha)
            for missing in named:
                pins = {**base["expected_sha256"], **{k: v for k, v in named.items() if k != missing}}
                _doc, path = self.config(tmp, vendor, command=command, expected_sha256=pins)
                with self.subTest(missing=missing), self.assertRaisesRegex(self.adapter.AdapterRefusal, "not pinned"):
                    self.adapter.check_config(vendor, path, self.vendor_sha)

    # -- entry -------------------------------------------------------------------------------------
    def run_main(self, *argv):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            code = self.adapter.main(list(argv))
        return code, [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]

    def test_entry_refuses_before_any_vendor_start_or_file(self):
        vendor = self.load()
        with tempfile.TemporaryDirectory() as tmp:
            control = Path(os.path.realpath(tmp)) / "control"
            _doc, good = self.config(tmp, vendor)
            (Path(tmp) / "four").mkdir()
            _doc, four = self.config(Path(tmp) / "four", vendor, event_ids=FOUR)
            for label, argv in (("wrong_vendor_hash", ("--vendor", self.vendor_path, "--vendor-sha256", "0" * 64,
                                                       "--mode", "spawn", "--config", good)),
                                ("four_events", ("--vendor", self.vendor_path, "--vendor-sha256", self.vendor_sha,
                                                 "--mode", "spawn", "--config", four)),
                                ("missing_config", ("--vendor", self.vendor_path, "--vendor-sha256", self.vendor_sha,
                                                    "--mode", "spawn", "--config", str(control / "absent.json")))):
                with self.subTest(label=label):
                    code, lines = self.run_main(*argv)
                    self.assertEqual(code, 3)
                    self.assertEqual([(line["status"], line["signals_sent"]) for line in lines], [("refused", 0)])
                    self.assertEqual(sorted(p.name for p in control.iterdir()), [])
                    self.assertFalse((Path(os.path.realpath(tmp)) / "run").exists())
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.adapter.main(["--mode", "spawn", "--config", good])  # the vendor pin is not optional


if __name__ == "__main__":
    unittest.main()
