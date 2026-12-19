"""Authenticate the original cold bootstrap, then the separately sealed append controller."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import types

CONTROL = Path(__file__).resolve().parent
TASK = CONTROL.parent
BASE = TASK.parent / 'water1_cap_restart_20261216/controls/launch_bound_case.py'
BASE_SHA = '42be2840f32e5f3e7e1da4b1ec358baba4676300b4f67a381b544e0eeaac020b'


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument('--entrypoint',required=True)
    ap.add_argument('--stage',choices=('migration','preflight','run'),required=True)
    ap.add_argument('--spec',required=True)
    ap.add_argument('--spec-sha256',required=True)
    ap.add_argument('--run-dir',required=True)
    args = ap.parse_args()
    # Only the initial local contract import is outside the cold head. Its exact
    # SHA and every controller file are independently checked against the plan.
    contract_path = CONTROL / 'contract.py'
    c = types.ModuleType('_append_contract_launcher');c.__file__ = str(contract_path)
    sys.modules[c.__name__] = c;exec(compile(contract_path.read_bytes(),str(contract_path),'exec'),c.__dict__)
    spec0 = c.read(args.spec,args.spec_sha256)
    planref = spec0['plan'];plan = c.recheck(planref['path'],planref['sha256'])
    spec = c.stage_spec(args.spec,args.spec_sha256,plan,args.stage)
    run = Path(args.run_dir)
    c.need(args.entrypoint == c.ENTRY and args.run_dir == spec['run_dir']
           and run.resolve(strict=True) == run and not (run / 'model').exists()
           and os.environ.get('CUDA_VISIBLE_DEVICES') == c.UUID,
           'fresh exact output directory, entrypoint and selected GPU0 required')
    base = c.module(BASE,BASE_SHA,'_append_accepted_cold_launcher')
    ref = plan['lock']; lock = c.read(ref['path'],ref['sha256'])
    runtime = base.load_pinned_runtime(lock)
    runtime.verify(ref['path'],expected_sha256=ref['sha256'])
    native_args = c.native_args(spec,plan)
    boot = runtime.bootstrap_spec(ref['path'],expected_sha256=ref['sha256'],
        run_dir=str(run),entrypoint=c.ENTRY,argv=native_args)
    index = boot['argv'].index('-c') + 1
    original = boot['argv'][index];tail = 'sys.exit(worker_main(sys.argv[1:]))\n'
    c.need(original.endswith(tail),'original cold authentication head changed')
    worker = CONTROL / 'worker.py';expected = plan['control_sources'][str(worker)]
    extra = ("import types\ncontrol_path=pathlib.Path(" + repr(str(worker)) + ")\n"
        + "control_raw=control_path.read_bytes()\n"
        + "if control_path.is_symlink() or hashlib.sha256(control_raw).hexdigest()!=" + repr(expected) + ":\n"
        + "    raise RuntimeError('append controller source differs')\n"
        + "control=types.ModuleType('_masy_appended_water2_controller')\n"
        + "control.__file__=str(control_path)\nsys.modules[control.__name__]=control\n"
        + "exec(compile(control_raw,str(control_path),'exec'),control.__dict__)\n"
        + "sys.exit(control.worker_main(sys.argv[1:]," + ','.join(map(repr,[str(contract_path),
            plan['control_sources'][str(contract_path)],planref['path'],planref['sha256'],
            args.stage,args.spec,args.spec_sha256])) + "))\n")
    boot['argv'][index] = original[:-len(tail)] + extra
    environment = {**boot['env'],'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
        'PYTHONUNBUFFERED':'1','PYTHONFAULTHANDLER':'1'}
    c.need(environment.get('CUDA_VISIBLE_DEVICES') == c.UUID,'bootstrap selected a different physical GPU')
    for name in ('HOME','TMPDIR','XDG_CACHE_HOME','NUMBA_CACHE_DIR','MPLCONFIGDIR','CUPY_CACHE_DIR','CUDA_CACHE_PATH'):
        if name in environment:
            directory=Path(environment[name])
            c.need(directory.is_relative_to(run) and directory.resolve()==directory,
                   'runtime cache/home/temp must stay in the stage output')
            directory.mkdir(parents=True,exist_ok=True)
    c.publish(run / 'cold_launch_LOCAL_ONLY.json',dict(command=boot['argv'],environment=environment,
        plan=planref,stage=args.stage,original_cold_authentication_head_retained=True,
        controller_sha256=expected,physical_events_authorized=args.stage == 'run'))
    os.execve(boot['argv'][0],boot['argv'],environment)


if __name__ == '__main__':
    raise SystemExit(main())
