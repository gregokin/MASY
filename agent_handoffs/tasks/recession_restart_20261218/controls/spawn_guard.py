"""Existing reviewed 200-hour per-event owner, narrowed to this policy restart."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import types

TASK = Path(__file__).resolve().parent.parent
BASE = TASK.parent / "water1_cap_restart_20261216/controls/spawn_guard.py"
BASE_SHA = "c95785a436686d6a6e53b82eaabfafc671220175a03168fb91df82676f3edbcd"
raw = BASE.read_bytes()
if BASE.is_symlink() or hashlib.sha256(raw).hexdigest() != BASE_SHA:
    raise RuntimeError("accepted 200-hour guard adapter changed")
old = types.ModuleType("_original_200h_continuation_guard")
old.__file__ = str(BASE)
sys.modules[old.__name__] = old
exec(compile(raw, str(BASE), "exec"), old.__dict__)
s, v = old.s, old.v
CONTROL = TASK / "controls"


class Supervisor(old.Supervisor):
    def _view(self):
        result = super()._view()
        result["supervisor"].update(adapter_source=str(Path(__file__).resolve()),
            adapter_source_sha256=self.cfg.expected_sha256.get(str(Path(__file__).resolve())),
            completion_policy="100um_maximum_plot1_referenced_mean")
        return result


def validate_config(doc, path, digest):
    config = s.build_config(doc, "spawn", config_path=str(path), config_sha256=digest)
    pins = config.expected_sha256
    for p, sha in pins.items():
        item = Path(p)
        if item.is_symlink() or not item.is_file() or s.sha256_file(p) != sha:
            raise s.Refusal("required restart source/evidence changed: " + p)
    required = [Path(__file__).resolve(), BASE, CONTROL / "dispatch_case.py", CONTROL / "launch_case.py", CONTROL / "worker.py",
        CONTROL / "completion_policy.py", CONTROL / "budget_base.py", TASK / "controller_plan_runtime02_LOCAL_ONLY.json",
        CONTROL / "retire_old.py", CONTROL / "verify_cold.py", CONTROL / "run_cold_stage.py",
        TASK / "observer_controls/watch.py", TASK / "observer_controls/launch_watch.py",
        TASK / "run_spec_LOCAL_ONLY.json", TASK / "restart_acceptance_LOCAL_ONLY.json",
        TASK / "transition_verification_LOCAL_ONLY.json", TASK / "cold_restore_verification_LOCAL_ONLY.json",
        TASK / "migration_lineage_verification_LOCAL_ONLY.json",
        TASK / "preflight_lineage_verification_LOCAL_ONLY.json",
        TASK / "old_retirement_01_LOCAL_ONLY/result_LOCAL_ONLY.json"]
    if any(str(p) not in pins for p in required):
        raise s.Refusal("restart source/preflight/retirement pins are incomplete")
    plan = v.r.strict_json(s.read_bounded(str(TASK / "controller_plan_runtime02_LOCAL_ONLY.json"), s.MAX_SMALL_JSON_BYTES))
    if pins.get(plan["lock"]["path"]) != plan["lock"]["sha256"]:
        raise s.Refusal("the observer's exact production lock pin is required")
    acceptance = v.r.strict_json(s.read_bounded(
        str(TASK / "restart_acceptance_LOCAL_ONLY.json"), s.MAX_SMALL_JSON_BYTES))
    if (acceptance.get("accepted") is not True
            or acceptance.get("user_authorized_restart") is not True
            or acceptance.get("native_cold_transition_verified") is not True
            or acceptance.get("ordinary_cold_restore_verified") is not True
            or acceptance.get("unresolved_blocking_findings") != []):
        raise s.Refusal("independently accepted native transition and cold restore required")
    spec = v.r.strict_json(s.read_bounded(str(TASK / "run_spec_LOCAL_ONLY.json"), s.MAX_SMALL_JSON_BYTES))
    transition = v.r.strict_json(s.read_bounded(str(TASK / "transition_verification_LOCAL_ONLY.json"), s.MAX_SMALL_JSON_BYTES))
    cold = v.r.strict_json(s.read_bounded(str(TASK / "cold_restore_verification_LOCAL_ONLY.json"), s.MAX_SMALL_JSON_BYTES))
    plan_ref = dict(path=str(TASK / "controller_plan_runtime02_LOCAL_ONLY.json"),
                    sha256=pins[str(TASK / "controller_plan_runtime02_LOCAL_ONLY.json")])
    if (spec.get("plan") != plan_ref or spec.get("stage") != "run"
            or transition.get("controller_plan") != plan_ref
            or cold.get("controller_plan") != plan_ref):
        raise s.Refusal("guard, run specification and cold proofs must bind the same controller plan")
    for stage, name in [("migration", "migration_lineage_verification_LOCAL_ONLY.json"),
                        ("preflight", "preflight_lineage_verification_LOCAL_ONLY.json")]:
        lineage = v.r.strict_json(s.read_bounded(str(TASK / name), s.MAX_SMALL_JSON_BYTES))
        if (lineage.get("verified") is not True or lineage.get("stage") != stage
                or lineage.get("controller_plan") != plan_ref
                or lineage.get("parent_envelope_and_epoch_verified") is not True
                or lineage.get("transition_parent_verified") is not True
                or lineage.get("bitwise_equal_native_arrays") != 49
                or lineage.get("equal_native_metadata_groups") != 8):
            raise s.Refusal("independent native lineage proof required")
        expected_source = transition["source_checkpoint"] if stage == "migration" else spec["restart_checkpoint"]
        expected_target = spec["restart_checkpoint"] if stage == "migration" else cold["new_checkpoint"]
        if (lineage.get("source_checkpoint") != expected_source
                or lineage.get("new_checkpoint") != expected_target):
            raise s.Refusal("lineage proof covers a different production checkpoint")
    if (acceptance.get("migrated_checkpoint") != spec.get("restart_checkpoint")
            or transition.get("new_checkpoint") != spec.get("restart_checkpoint")
            or transition.get("verified") is not True
            or cold.get("source_checkpoint") != spec.get("restart_checkpoint")
            or cold.get("verified") is not True
            or cold.get("bitwise_equal_native_arrays") != 49
            or cold.get("equal_native_metadata_groups") != 8):
        raise s.Refusal("acceptance and actual cold proof refer to a different checkpoint")
    retirement = v.r.strict_json(s.read_bounded(str(required[-1]), s.MAX_SMALL_JSON_BYTES))
    if (retirement.get("complete") is not True
            or retirement.get("purpose") != "user_authorized_recession_policy_restart"
            or retirement.get("genuine_original_parent_reaping") is not True
            or retirement.get("original_model") != dict(pid=246645, start_ticks="10270077")
            or retirement.get("original_guard") != dict(pid=246642, start_ticks="10270042")
            or retirement.get("other_gpu_actions") != 0):
        raise s.Refusal("exact old owner/model retirement required")
    command = ["/home/okin/MAPLE/.venv/bin/python", "-B", str(CONTROL / "dispatch_case.py"),
        "--entrypoint", old.ENTRY,
        "--stage", "run", "--spec", str(TASK / "run_spec_LOCAL_ONLY.json"),
        "--spec-sha256", pins[str(TASK / "run_spec_LOCAL_ONLY.json")], "--run-dir", "{run}"]
    if (config.run_dir != str(TASK / "full_restart_01_LOCAL_ONLY")
            or config.state_path != str(TASK / "guard_state_LOCAL_ONLY.json")
            or config.exit_path != str(TASK / "guard_exit_LOCAL_ONLY.json")
            or config.command != command or config.environment != old.ENVIRONMENT
            or config.entry != old.ENTRY or config.event_ids != old.REMAINING
            or config.gpu_uuid != old.UUID
            or any(doc.get(k) != value for k, value in old.POLICY.items())):
        raise s.Refusal("configuration differs from the authorized remaining-event restart")
    return config


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--config", required=True)
    ap.add_argument("--config-sha256", required=True)
    args = ap.parse_args()
    path = Path(args.config)
    if path != TASK / "guard_config_LOCAL_ONLY.json":
        raise s.Refusal("wrong restart guard config path")
    raw = s.read_bounded(str(path), s.MAX_SMALL_JSON_BYTES)
    if hashlib.sha256(raw).hexdigest() != args.config_sha256:
        raise s.Refusal("restart guard config SHA differs")
    cfg = validate_config(v.r.strict_json(raw), path, args.config_sha256)
    return Supervisor(cfg, install_signal_handlers=True).run()


if __name__ == "__main__":
    raise SystemExit(main())
