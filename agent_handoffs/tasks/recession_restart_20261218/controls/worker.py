"""Explicit completion-policy boundary transition and ordinary cold continuation.

The immutable native source pair, cold verifier and native event loop are reused.
This separately hash-bound MASY orchestration controller changes completion
parameters and caller identity, never the physical update laws or source guards.
"""
from pathlib import Path
import hashlib
import json
import sys
import types

TASK = Path(__file__).resolve().parent.parent
ENTRY = "masy.paired_transport_balance_wtw_runner:main"
PARENT_LOCK_SHA = "153c1d1c58981970833fb8f59f36350c0330f88716efd672b36e441abb042081"
LOCK_SHA = "b591ebe97cacb30785a00f9e95a597376b388b815051bc985e98d622f0cb9ca5"
INPUT_SHA = "df15badeb7bc39b4ca87c36d7cf8cb50ab395c1626682ad06fc79e5431e74798"
ORIGINAL_CHECKPOINT_SHA = "db9a2d2c9a05d69b5c7b499cec36cbced79184bd4d760308f3faefd65d8e04d6"
UUID = "GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871"
IDENTITY_KEY = "completion_policy_revision"


def read(path, digest):
    p = Path(path)
    if p.is_symlink() or not p.is_file() or p.stat().st_size > 8 << 20:
        raise ValueError("bounded regular control JSON required")
    raw = p.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("control SHA differs: " + str(p))
    return json.loads(raw)


def recheck(path, digest):
    plan = read(path, digest)
    if (plan["schema"] != "masy.recession_restart_plan.v1"
            or plan["lock"]["sha256"] != LOCK_SHA
            or plan["parent_lock"]["sha256"] != PARENT_LOCK_SHA
            or plan["inputs"]["sha256"] != INPUT_SHA
            or plan["parent_checkpoint"]["sha256"] != ORIGINAL_CHECKPOINT_SHA
            or plan["gpu_uuid"] != UUID or plan["max_event_calls"] != 72000
            or plan["event_wall_s"] != 720000
            or plan["max_excess_depth_m"] != 1e-4
            or plan["mean_excess_depth_m"] != 1e-4 / 300):
        raise ValueError("plan differs from the approved policy/source/budget scope")
    for name, sha in plan["control_sources"].items():
        p = Path(name)
        if (p.is_symlink() or not p.is_file()
                or hashlib.sha256(p.read_bytes()).hexdigest() != sha):
            raise ValueError("controller source changed: " + name)
    return plan


def module(path, digest, name):
    p = Path(path)
    raw = p.read_bytes()
    if p.is_symlink() or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("external source differs")
    m = types.ModuleType(name)
    m.__file__ = str(p)
    sys.modules[name] = m
    exec(compile(raw, str(p), "exec"), m.__dict__)
    return m


def run_type(base, policy, plan_sha, stage):
    class CompletionRun(base):
        def __init__(self, *args, **kwargs):
            self.completion_revision = None
            self.completion_prepare_verified = False
            super().__init__(*args, **kwargs)

        @property
        def completion(self):
            return self._native_completion

        @completion.setter
        def completion(self, value):
            self._native_completion = value
            if stage != "migration":
                policy.apply(self, plan_sha)

        def restart_identity_fields(self):
            fields = super().restart_identity_fields()
            if stage == "migration":
                # The actual native source/kernel pair is byte-identical. Load
                # the accepted parent with ITS caller identity, then explicitly
                # rebind runtime provenance at that boundary, never in a storm.
                fields["source_lock_sha256"] = PARENT_LOCK_SHA
            else:
                if self.completion_revision is None:
                    raise ValueError("completion identity requested before native policy construction")
                fields[IDENTITY_KEY] = self.completion_revision
            return fields

        def profile_record(self):
            return {**super().profile_record(),
                "completion_controller_plan_sha256": plan_sha,
                "completion_controller_stage": stage,
                "external_orchestration_wrapper": "masy.paired_terrain_runner._prepare",
                IDENTITY_KEY: self.completion_revision}

        def progress(self, **extra):
            return super().progress(completion_controller_plan_sha256=plan_sha,
                completion_controller_stage=stage,
                completion_policy_revision=self.completion_revision, **extra)

        def frame(self, *args, **kwargs):
            if stage != "migration":
                return super().frame(*args, **kwargs)

        def boundary_diagnostic(self, *args, **kwargs):
            if stage != "migration":
                return super().boundary_diagnostic(*args, **kwargs)

        def water(self, *args, **kwargs):
            if stage != "run" or not self.completion_prepare_verified:
                raise ValueError("transport requires an authenticated run stage and completed prepare wrapper")
            return super().water(*args, **kwargs)

        def wind_event(self, *args, **kwargs):
            if stage != "run" or not self.completion_prepare_verified:
                raise ValueError("wind requires an authenticated run stage and completed prepare wrapper")
            return super().wind_event(*args, **kwargs)

    return CompletionRun


def post_prepare(run, setup, inventory, *, policy, plan_path, plan_sha, stage, stage_spec):
    """A boundary-only policy/identity transition, outside every native mint window."""
    from masy.paired_terrain_runner import _write_json
    from masy.paired_restart import canonical, digest
    recheck(plan_path, plan_sha)
    if (run.args.checkpoint_only != (stage != "run")
            or run.args.restart_sha256 != stage_spec["restart_checkpoint"]["sha256"]
            or run.parent_restart_sha256 != stage_spec["restart_checkpoint"]["sha256"]):
        raise ValueError("worker stage flags or actual restored checkpoint differ")
    policy.check_topology(run)
    previous_identity = dict(run.restart_identity)
    if stage == "migration":
        if (run.next_event_index != 1 or run.lineage.head.role != "boundary"
                or float(run.lineage.head.t_s) != 7200.0
                or [r["event_id"] for r in run.accepted] != ["wind_1"]
                or IDENTITY_KEY in previous_identity):
            raise ValueError("policy transition requires the original accepted wind1 boundary")
        record = policy.apply(run, plan_sha)
        run.restart_identity = {**previous_identity, "source_lock_sha256": LOCK_SHA, IDENTITY_KEY: record}
        setup = {**setup, IDENTITY_KEY: record,
            "completion_policy_transition": dict(
                parent_checkpoint_sha256=ORIGINAL_CHECKPOINT_SHA,
                previous_identity_sha256=digest(canonical(previous_identity)),
                new_identity_sha256=digest(canonical(run.restart_identity)),
                physical_events_executed=False, physical_state_changed=False,
                history_kind="metadata_only_no_frames",
                history_source_outputs=run.restart_parent_outputs)}
    else:
        if (run.completion_revision is None
                or run.restart_identity.get(IDENTITY_KEY) != run.completion_revision
                or setup.get(IDENTITY_KEY) != run.completion_revision):
            raise ValueError("cold-restored completion identity differs from the new native policy")
    plan = recheck(plan_path, plan_sha)
    setup = {**setup, "completion_controller_plan_sha256": plan_sha,
             "explicit_runtime_migration": plan["runtime_migration"],
             "external_orchestration_wrapper": "masy.paired_terrain_runner._prepare",
             "completion_controller_stage": stage,
             "execution_budget_override": run.profile_record()["execution_budget_override"]}
    _write_json(run.out / "completion_policy_override_LOCAL_ONLY.json",
        dict(plan=dict(path=str(plan_path), sha256=plan_sha), stage=stage,
             policy=run.completion_revision, native_policy_applied=True,
             physical_event_executed=False))
    run.check_boundary(run.lineage.head)
    run.completion_prepare_verified = True
    return setup, inventory


def worker_main(argv, plan_path, plan_sha, stage, spec_path, spec_sha):
    from masy import triplet_current_terrain_runtime as rt
    from masy import triplet_runtime as tr
    from masy import triplet_lock as tl
    if stage not in ("migration", "preflight", "run"):
        raise ValueError("explicit migration, preflight or run stage required")
    plan = recheck(plan_path, plan_sha)
    path, sha, mode, args_json, cache = argv
    if (sha != LOCK_SHA or mode != ENTRY
            or plan["lock"] != dict(path=path, sha256=sha)
            or sys.pycache_prefix != cache or any(Path(cache).iterdir())):
        raise ValueError("original cold source authentication or fresh cache differs")
    lock = rt.verify(path, expected_sha256=sha, current_refs=True)
    if mode not in lock["qualification"]["entrypoints"]:
        raise ValueError("base entrypoint is outside the locked roster")
    tr.install_prefix(tl.import_prefix(lock))
    source, receipt = rt.verify_imports(lock)
    from masy import paired_transport_balance_wtw_runner as native
    from masy import paired_terrain_runner as paired
    tr._check_import_sources(lock, sys.modules, rt._RUNTIME.refused_families, rt._RUNTIME.refused_detail)
    context = rt._context(path, sha, source, lock)
    controls = Path(__file__).resolve().parent
    launcher_path = controls / "launch_case.py"
    launcher = module(launcher_path, plan["control_sources"][str(launcher_path)], "_recession_stage_contract")
    stage_spec = read(spec_path, spec_sha)
    if stage_spec["plan"] != dict(path=plan_path, sha256=plan_sha) or stage_spec["stage"] != stage:
        raise ValueError("cold worker stage differs from external specification")
    launcher.validate(stage_spec, plan, types.SimpleNamespace(stage=stage, run_dir=stage_spec["run_dir"]))
    launcher.check_restart(stage_spec, plan, read)
    actual_args = tl._json(args_json)
    if actual_args != launcher.native_args(stage_spec, plan):
        raise ValueError("worker native arguments or checkpoint-only scope differ")
    budget_path, policy_path = controls / "budget_base.py", controls / "completion_policy.py"
    budget = module(budget_path, plan["control_sources"][str(budget_path)], "_recession_budget_base")
    policy = module(policy_path, plan["control_sources"][str(policy_path)], "_recession_completion_parameters")
    record = budget.execution_record(plan_path, plan_sha, plan)
    record["budget_controller_base"] = dict(record["controller"])
    record.update(schema="masy.recession_execution_budget_override.v1",
        native_completion_policy_unchanged=False,
        active_source_lock_sha256=LOCK_SHA,
        controller=dict(path=str(Path(__file__).resolve()),
                        sha256=plan["control_sources"][str(Path(__file__).resolve())]))
    base = budget.budget_run_type(native.TransportBalanceWtwRun, record,
                                  lambda: recheck(plan_path, plan_sha))
    candidate = run_type(base, policy, plan_sha, stage)
    original_prepare = paired._prepare
    prepare_calls = []

    def controlled_prepare(run):
        if prepare_calls:
            raise ValueError("prepare wrapper called more than once")
        setup, inventory = original_prepare(run)
        prepared = post_prepare(run, setup, inventory, policy=policy,
            plan_path=plan_path, plan_sha=plan_sha, stage=stage, stage_spec=stage_spec)
        prepare_calls.append(True)
        return prepared

    # This explicit orchestration wrapper is recorded separately from the
    # immutable solver source. No native solver function or update law changes.
    paired._prepare = controlled_prepare
    try:
        result = native._main(actual_args, context, candidate)
    finally:
        paired._prepare = original_prepare
    if prepare_calls != [True]:
        raise ValueError("the authenticated prepare wrapper did not execute exactly once")
    context.recheck()
    recheck(plan_path, plan_sha)
    if result is not None and type(result) is not int:
        raise ValueError("native entrypoint must return int or None")
    return 0 if result is None else result
