"""Local bounded qualification worker; no saved model payload goes to Claude."""
from pathlib import Path
import datetime
import hashlib
import json
import os
import runpy
import sys

T = Path(__file__).resolve().parent
OLD = T.parent / "accepted_boundary_restart_20261202"
OLD_LOCK_SHA = "c3e5e1bbdcc26b5edcd5b20732728242f7077a22b43a57ee24b48e656fbccc59"
GPU = "GPU-b02858c1-29c3-9ea9-33b1-831c33f8cf75"


def census(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((root / "src/maple_syrup").glob("*.py"))}


def main():
    mode = sys.argv[1]
    if mode not in ("cpu", "native_numpy", "native_cuda", "component_cuda"):
        raise ValueError(mode)
    gpu = mode.endswith("cuda")
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") == (GPU if gpu else "")
    assert os.environ["PYTHONDONTWRITEBYTECODE"] == "1"
    candidate = T / "syrup_worktree"
    lock_path = OLD / "native_runtime_02/code/triplet_lock.json"
    raw = lock_path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == OLD_LOCK_SHA
    lock = json.loads(raw)
    # Reuse only the old immutable MAPLE and metadata import placement. This
    # development check deliberately records the changed SYRUP source census;
    # it does not claim that the old run lock qualifies the new candidate.
    sys.path.insert(0, "/home/okin/MASY/src")
    from masy.triplet_runtime import install_prefix
    install_prefix(lock["sys_path_prefix"])
    sys.path.insert(0, str(candidate / "src"))
    os.chdir(candidate)
    import maple
    import maple_syrup
    assert Path(maple.__file__).resolve().is_relative_to(
        Path(lock["qualification"]["maple_bundle"]["target"]).resolve())
    assert Path(maple_syrup.__file__).resolve().is_relative_to(candidate.resolve())
    before = census(candidate)
    attempt = sys.argv[2] if len(sys.argv) > 2 else "01"
    assert attempt.isdigit() and len(attempt) == 2
    out = T / (mode + "_" + attempt + "_LOCAL_ONLY")
    out.mkdir(exist_ok=False)
    record = dict(mode=mode, utc_start=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        pid=os.getpid(), start_ticks=Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")", 1)[1].split()[19],
        source_manifest=before, maple_origin=maple.__file__, syrup_origin=maple_syrup.__file__,
        maple_commit=lock["qualification"]["sources"]["maple"]["commit"],
        original_lock_sha256=OLD_LOCK_SHA, candidate_not_bound_to_old_lock=True,
        physical_uuid=GPU if gpu else None, simulation_payloads_remain_local=True)
    (out / "receipt_LOCAL_ONLY.json").write_text(json.dumps(record, indent=2) + "\n")
    code = 1
    try:
        if gpu:
            import cupy as cp
            assert cp.cuda.runtime.getDeviceCount() == 1
            cp.get_default_memory_pool().set_limit(size=2 << 30)
        if mode == "cpu":
            import pytest
            code = pytest.main(["-q", "tests/masy_donor_compat/test_admission.py",
                                "tests/pond_event/test_pond_event_state.py"])
        elif mode.startswith("native_"):
            os.environ["ROOT_DONOR_BACKEND"] = "cuda" if gpu else "numpy"
            os.environ["ROOT_DONOR_OUTPUT"] = str(out / "result_LOCAL_ONLY.json")
            runpy.run_path(str(T / "diagnostics/native_active_donor.py"), run_name="__main__")
            code = 0
        else:
            os.environ["C1_DIAG_DIR"] = str(T / "diagnostics")
            os.environ["C1_FIXTURE_DIR"] = "/home/okin/SYRUP/agent_handoffs/tasks/pond_gpu_layered_20261203/donor_fixture"
            sys.argv = ["run_component_c1.py", str(out / "component"), "cuda"]
            runpy.run_path(str(T / "diagnostics/run_component_c1.py"), run_name="__main__")
            result = json.loads((out / "component/component_cuda.json").read_text())
            assert all(not r["accepted"] for r in result["runs"]["off"])
            assert all(r["accepted"] and r["min_depth_m"] >= 0 and r["limited_cells"] > 0
                       for r in result["runs"]["donor"])
            assert result["inputs_unchanged"]
            code = 0
    finally:
        after = census(candidate)
        record.update(utc_end=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      exit_code=int(code), source_unchanged=(after == before))
        (out / "receipt_LOCAL_ONLY.json").write_text(json.dumps(record, indent=2) + "\n")
        assert after == before, "candidate changed during qualification"
    return code


if __name__ == "__main__":
    raise SystemExit(main())
