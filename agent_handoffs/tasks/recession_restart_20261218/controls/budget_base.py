"""Explicit launch-only execution budgets around the unchanged locked solver.

This helper is a separately reviewed, hash-bound controller. It is not part of
the old solver lock. It changes only the loop's call allowance, records that
override in progress/setup/history/results, and never edits forcing or a native
completion policy. All original source, import and restart checks still run.
"""
from pathlib import Path
import hashlib
import json
import sys

TASK = Path(__file__).resolve().parent.parent
BASE_ENTRY = "masy.paired_transport_balance_wtw_runner:main"
UUID = "GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871"
ORIGINAL_CALLS = 7200
EFFECTIVE_CALLS = 72000
LOCK_SHA = "153c1d1c58981970833fb8f59f36350c0330f88716efd672b36e441abb042081"
INPUT_SHA = "df15badeb7bc39b4ca87c36d7cf8cb50ab395c1626682ad06fc79e5431e74798"
CHECKPOINT_SHA = "db9a2d2c9a05d69b5c7b499cec36cbced79184bd4d760308f3faefd65d8e04d6"


def read(path, expected):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 8 << 20:
        raise ValueError("regular bounded control JSON required")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("control digest differs: " + str(path))
    return json.loads(raw)


def execution_record(plan_path, plan_sha, plan):
    return dict(schema="masy.water_execution_budget_override.v1",
        plan=dict(path=str(plan_path), sha256=plan_sha),
        controller=dict(path=str(Path(__file__).resolve()),
                        sha256=plan["control_sources"][str(Path(__file__).resolve())]),
        original_max_event_calls=ORIGINAL_CALLS, effective_max_event_calls=EFFECTIVE_CALLS,
        original_event_wall_s=144000, effective_event_wall_s=720000,
        original_movie_max_frames=1024, effective_movie_max_frames=2048,
        original_movie_max_bytes=2 << 30, effective_movie_max_bytes=4 << 30,
        original_water_journal_max_bytes=4 << 30, effective_water_journal_max_bytes=16 << 30,
        physical_inputs_unchanged=True, native_completion_policy_unchanged=True,
        original_source_lock_sha256=LOCK_SHA, imported_prefix=["wind_1"])


def recheck_plan(path, digest):
    plan = read(path, digest)
    for name, sha in plan["control_sources"].items():
        p = Path(name)
        if p.is_symlink() or not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            raise ValueError("execution controller source changed: " + name)
    return plan


def budget_run_type(base, record, recheck):
    """Use the existing water implementation; no duplicated event/physics loop."""
    class BudgetRun(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            from masy.paired_terrain_runner import _write_json
            _write_json(self.out / "execution_budget_override_LOCAL_ONLY.json", record)
            self._budget_setup_stamped = False
            if self.water_debug is not None:
                self.water_debug.max_bytes = 16 << 30

        def profile_record(self):
            return {**super().profile_record(), "execution_budget_override": record}

        def progress(self, **extra):
            setup_path = self.out / "setup.json"
            if not self._budget_setup_stamped and setup_path.is_file():
                from masy.paired_terrain_runner import _write_json
                setup = json.loads(setup_path.read_text())
                _write_json(setup_path, {**setup, "execution_budget_override": record})
                self._budget_setup_stamped = True
            return super().progress(execution_budget_override=record, **extra)

        def recheck_sources(self):
            recheck()
            return super().recheck_sources()

        def frame(self, *args, **kwargs):
            if self.movie is not None:
                # Both values are within SurfaceHistory's admitted constructor
                # domain (2048 frames, 4 GiB); retain all per-frame validation.
                self.movie.max_frames = 2048
                self.movie.max_total_bytes = 4 << 30
            return super().frame(*args, **kwargs)

        def water(self, *args, **kwargs):
            recheck()
            original = self.sequence
            if (type(original) is not dict or original.get("max_event_calls") != ORIGINAL_CALLS
                    or type(original.get("event_chunk_s")) is not float or original["event_chunk_s"] != 1.0):
                raise ValueError("only the original 7200-call water sequence may receive this override")
            # The input, restart identity and original resolved sequence stay
            # unchanged. This temporary view is solely the call-loop allowance.
            self.sequence = {**original, "max_event_calls": EFFECTIVE_CALLS}
            try:
                return super().water(*args, **kwargs)
            finally:
                self.sequence = original
    return BudgetRun


def worker_main(argv, plan_path, plan_sha):
    """Independently qualified controller entry after the original cold head.

    Reuse the genuine locked verifier, native import census and context factory.
    The original entry roster is checked too. This additional controller is
    named and pinned separately, never presented as unchanged worker code.
    """
    from masy import triplet_current_terrain_runtime as rt
    from masy import triplet_runtime as tr
    from masy import triplet_lock as tl
    plan = recheck_plan(plan_path, plan_sha)
    path, sha, mode, args_json, cache = argv
    if (sha != LOCK_SHA or mode != BASE_ENTRY or plan["base_entrypoint"] != mode
            or plan["lock"] != dict(path=path, sha256=sha)
            or plan["inputs"]["sha256"] != INPUT_SHA
            or plan["restart_checkpoint"]["sha256"] != CHECKPOINT_SHA
            or plan["max_event_calls"] != EFFECTIVE_CALLS
            or plan["event_wall_s"] != 720000 or plan["gpu_uuid"] != UUID):
        raise ValueError("budget control is outside the authorized original-source handoff")
    if sys.pycache_prefix != cache or any(Path(cache).iterdir()):
        raise ValueError("fresh empty redirected bytecode cache required")
    lock = rt.verify(path, expected_sha256=sha, current_refs=True)
    if mode not in lock["qualification"]["entrypoints"]:
        raise ValueError("original solver entry is outside its locked qualified roster")
    tr.install_prefix(tl.import_prefix(lock))
    source, receipt = rt.verify_imports(lock)
    from masy import paired_transport_balance_wtw_runner as native_runner
    tr._check_import_sources(lock, sys.modules, rt._RUNTIME.refused_families, rt._RUNTIME.refused_detail)
    context = rt._context(path, sha, source, lock)
    args = tl._json(args_json)
    record = execution_record(plan_path, plan_sha, plan)
    run_type = budget_run_type(native_runner.TransportBalanceWtwRun, record,
                               lambda: recheck_plan(plan_path, plan_sha))
    result = native_runner._main(args, context, run_type)
    context.recheck()
    recheck_plan(plan_path, plan_sha)
    if result is not None and type(result) is not int:
        raise ValueError("solver entry must return int or None")
    return 0 if result is None else result
