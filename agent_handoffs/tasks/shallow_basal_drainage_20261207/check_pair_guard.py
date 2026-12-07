"""Check genuine source/admission guards on a fresh synthetic package, no transport."""
from pathlib import Path
import json
import shutil
import sys

T = Path(__file__).resolve().parent
P = T.parent / "thin_bed_wtw_20261207"


def main():
    lock = json.loads((P / "runtime_01_LOCAL_ONLY/code/triplet_lock.json").read_text())
    sys.path[:0] = [str(P / "masy_worktree/src"), str(T / "syrup_worktree/src"), *lock["sys_path_prefix"]]
    from maple_syrup import native_case_profile as ncp
    from maple_syrup.provenance import source_tree_digest
    from masy import paired_shallow_wtw_wind as new, paired_current_wind as old
    from masy.daily_wind import DailyWindError
    digest = source_tree_digest(T / "syrup_worktree/src/maple_syrup").digest_sha256
    assert new.SYRUP_PACKAGE_SHA256 == digest
    source = ncp.verify_source_profile(lock["qualification"]["maple_bundle"]["target"],
        expected_syrup_digest=digest, profile=lock["qualification"]["native_profile"])
    # Native admission never overwrites processed outputs. Use a fresh case,
    # preserving all prior initialization and source-admission evidence.
    C = T / "source_guard_case_01_LOCAL_ONLY"
    (C / "source").mkdir(parents=True, exist_ok=False)
    for name in ("case.yaml", "model.yaml", "wind.yaml", "slope.yaml", "source/base.asc", "source/surface.asc"):
        shutil.copyfile(T / "short_case_01_LOCAL_ONLY" / name, C / name)
    admission = ncp.admit_package_case(source, C)
    record = new._source(source, admission)
    try:
        old._source(source, admission)
    except DailyWindError:
        pass
    else:
        raise AssertionError("historical source adapter accepted the new SYRUP package")
    source.recheck()
    admission.recheck()
    result = dict(complete=True, new_pair_exactly_accepted=True, old_profile_refuses_new_pair=True,
                  source_record=record, transport_executed=False)
    (T / "source_pair_guard_check.json").write_text(json.dumps(result, indent=2) + "\n")
    print("exact new source/admission guard passed; historical adapter refused it; no transport")


if __name__ == "__main__":
    main()
