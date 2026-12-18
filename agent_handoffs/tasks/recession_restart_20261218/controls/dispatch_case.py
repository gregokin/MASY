"""Give the existing owner guard its required explicit native entry marker.

The unchanged, preflighted launcher still owns every cold-source, input, stage
and restart validation. This wrapper neither imports models nor changes state.
"""
from pathlib import Path
import argparse
import hashlib
import json
import runpy
import sys

TASK = Path(__file__).resolve().parent.parent
ENTRY = "masy.paired_transport_balance_wtw_runner:main"


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--entrypoint", choices=(ENTRY,), required=True)
    ap.add_argument("--stage", choices=("run",), required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--spec-sha256", required=True)
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    raw = Path(args.spec).read_bytes()
    if (Path(args.spec) != TASK / "run_spec_LOCAL_ONLY.json"
            or hashlib.sha256(raw).hexdigest() != args.spec_sha256):
        raise ValueError("exact externally bound production specification required")
    spec = json.loads(raw)
    ref = spec["plan"]
    plan_raw = Path(ref["path"]).read_bytes()
    if (Path(ref["path"]) != TASK / "controller_plan_runtime02_LOCAL_ONLY.json"
            or hashlib.sha256(plan_raw).hexdigest() != ref["sha256"]):
        raise ValueError("production controller plan differs")
    launcher = TASK / "controls/launch_case.py"
    if (launcher.is_symlink() or hashlib.sha256(launcher.read_bytes()).hexdigest()
            != json.loads(plan_raw)["control_sources"][str(launcher)]):
        raise ValueError("preflighted cold launcher differs")
    sys.argv = [str(launcher), "--stage", args.stage, "--spec", args.spec,
                "--spec-sha256", args.spec_sha256, "--run-dir", args.run_dir]
    runpy.run_path(str(launcher), run_name="__main__")


if __name__ == "__main__":
    main()
