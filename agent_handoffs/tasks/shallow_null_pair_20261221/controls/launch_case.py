"""Original cold authentication head followed by a hash-bound task controller."""
from pathlib import Path
import argparse
import os
import sys
import types

CONTROL = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--spec',required=True);p.add_argument('--spec-sha256',required=True)
    p.add_argument('--run-dir',required=True);p.add_argument('--entrypoint',required=True)
    args = p.parse_args()
    cp = CONTROL / 'contract.py'
    c = types.ModuleType('_null_pair_launch_contract');c.__file__ = str(cp)
    sys.modules[c.__name__]=c;exec(compile(cp.read_bytes(),str(cp),'exec'),c.__dict__)
    raw = c.read(args.spec,args.spec_sha256);ref = raw['plan']
    plan = c.recheck(ref['path'],ref['sha256']);spec = c.stage_spec(args.spec,args.spec_sha256,plan)
    run = Path(args.run_dir)
    c.need(args.entrypoint == c.ENTRY and spec['run_dir'] == args.run_dir
        and run.resolve(strict=True) == run and not (run/'model').exists()
        and os.environ.get('CUDA_VISIBLE_DEVICES') == c.UUID,'fresh scoped output/entry/GPU0 required')
    basepath = c.TASK.parent / 'water1_cap_restart_20261216/controls/launch_bound_case.py'
    base = c.module(basepath,plan['control_sources'][str(basepath)],'_null_pair_original_launcher')
    lock = c.read(c.LOCK,c.LOCK_SHA);runtime = base.load_pinned_runtime(lock)
    runtime.verify(c.LOCK,expected_sha256=c.LOCK_SHA)
    boot = runtime.bootstrap_spec(str(c.LOCK),expected_sha256=c.LOCK_SHA,
        run_dir=str(run),entrypoint=c.ENTRY,argv=c.native_args(spec))
    i = boot['argv'].index('-c') + 1;original = boot['argv'][i]
    tail = 'sys.exit(worker_main(sys.argv[1:]))\n'
    c.need(original.endswith(tail),'original cold authentication head differs')
    worker = CONTROL/'worker.py';expected = plan['control_sources'][str(worker)]
    extra = ("import types\ncontrol_path=pathlib.Path("+repr(str(worker))+")\n"
        + "control_raw=control_path.read_bytes()\n"
        + "if control_path.is_symlink() or hashlib.sha256(control_raw).hexdigest()!="+repr(expected)+":\n"
        + "    raise RuntimeError('null control source differs')\n"
        + "control=types.ModuleType('_masy_null_pair_worker')\ncontrol.__file__=str(control_path)\n"
        + "sys.modules[control.__name__]=control\nexec(compile(control_raw,str(control_path),'exec'),control.__dict__)\n"
        + "sys.exit(control.worker_main(sys.argv[1:],"+','.join(map(repr,[str(cp),
            plan['control_sources'][str(cp)],ref['path'],ref['sha256'],args.spec,args.spec_sha256]))+"))\n")
    boot['argv'][i] = original[:-len(tail)] + extra
    env = {**boot['env'],'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
        'PYTHONUNBUFFERED':'1','PYTHONFAULTHANDLER':'1'}
    c.need(env.get('CUDA_VISIBLE_DEVICES') == c.UUID,'cold bootstrap changed GPU')
    for name in ('HOME','TMPDIR','XDG_CACHE_HOME','NUMBA_CACHE_DIR','MPLCONFIGDIR','CUPY_CACHE_DIR','CUDA_CACHE_PATH'):
        if name in env:
            directory=Path(env[name]);c.need(directory.is_relative_to(run) and directory.resolve()==directory,'unscoped runtime cache')
            directory.mkdir(parents=True,exist_ok=True)
    c.publish(run/'cold_launch_LOCAL_ONLY.json',dict(command=boot['argv'],environment=env,
        spec=dict(path=args.spec,sha256=args.spec_sha256),plan=ref,
        original_cold_authentication_head_retained=True,imported_prefix=[],
        physical_events_authorized=not spec['checkpoint_only']))
    os.execve(boot['argv'][0],boot['argv'],env)


if __name__ == '__main__':main()
