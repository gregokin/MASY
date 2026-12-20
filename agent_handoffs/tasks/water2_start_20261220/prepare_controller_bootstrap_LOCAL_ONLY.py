"""Prepare the accepted cold authentication head for a CPU-only serial controller."""
from pathlib import Path
import hashlib
import json
import sys
import types

TASK=Path(__file__).resolve().parent
ready=json.loads((TASK/'controller_ready_LOCAL_ONLY.json').read_text())
cfgref=ready['config']
raw=Path(cfgref['path']).read_bytes()
assert hashlib.sha256(raw).hexdigest()==cfgref['sha256']
cfg=json.loads(raw)
for name,sha in cfg['control_sources'].items():
    p=Path(name)
    assert not p.is_symlink() and hashlib.sha256(p.read_bytes()).hexdigest()==sha
base=TASK.parent/'water1_cap_restart_20261216/controls/launch_bound_case.py'
raw=base.read_bytes()
assert hashlib.sha256(raw).hexdigest()=='42be2840f32e5f3e7e1da4b1ec358baba4676300b4f67a381b544e0eeaac020b'
m=types.ModuleType('_accepted_controller_bootstrap_loader');m.__file__=str(base)
sys.modules[m.__name__]=m;exec(compile(raw,str(base),'exec'),m.__dict__)
lockref=cfg['lock'];lock=json.loads(Path(lockref['path']).read_text())
runtime=m.load_pinned_runtime(lock)
runtime.verify(lockref['path'],expected_sha256=lockref['sha256'])
attempt=int(sys.argv[1]) if len(sys.argv)>1 else 1
assert 1<=attempt<=99
suffix='' if attempt==1 else '_'+f'{attempt:02d}'
for checkonly in (True,False):
    run=TASK/(('controller_check_' if checkonly else 'controller_bootstrap_')+f'{attempt:02d}'+'_LOCAL_ONLY')
    run.mkdir()
    args=['--config',cfgref['path'],'--config-sha256',cfgref['sha256']]
    boot=runtime.bootstrap_spec(lockref['path'],expected_sha256=lockref['sha256'],
        run_dir=str(run),entrypoint='masy.paired_transport_balance_wtww_runner:main',argv=args)
    for name in ('HOME','TMPDIR','XDG_CACHE_HOME','NUMBA_CACHE_DIR','MPLCONFIGDIR','CUPY_CACHE_DIR','CUDA_CACHE_PATH'):
        if name in boot['env']:
            directory=Path(boot['env'][name])
            assert directory.is_relative_to(run) and directory.resolve()==directory
            directory.mkdir(parents=True,exist_ok=True)
    index=boot['argv'].index('-c')+1;original=boot['argv'][index]
    tail='sys.exit(worker_main(sys.argv[1:]))\n';assert original.endswith(tail)
    # Retain the genuine full authentication head, verify all runtime objects
    # and imports, then load the separately hash-bound controller (no context,
    # solver entry or transport). The normal model worker is not invoked here.
    extra='''from masy import triplet_current_terrain_runtime as rt, triplet_runtime as tr, triplet_lock as tl
locked=rt.verify(sys.argv[1],expected_sha256=sys.argv[2],current_refs=True)
tr.install_prefix(tl.import_prefix(locked))
source,receipt=rt.verify_imports(locked)
if any(n=='cupy' or n.startswith('cupy.') for n in sys.modules):
    raise RuntimeError('controller bootstrap imported a device provider')
arguments=tl._json(sys.argv[4])
config_raw=pathlib.Path(arguments[1]).read_bytes()
if hashlib.sha256(config_raw).hexdigest()!=arguments[3]:
    raise RuntimeError('controller config changed')
config=json.loads(config_raw)
for name,expected in config['control_sources'].items():
    item=pathlib.Path(name)
    if item.is_symlink() or hashlib.sha256(item.read_bytes()).hexdigest()!=expected:
        raise RuntimeError('controller source changed: '+name)
'''
    extra += 'control_dir=pathlib.Path('+repr(str(TASK/'controls'))+')\n'
    extra += '''sys.path.append(str(control_dir))
import controller
for name in ('controller','contract'):
    if pathlib.Path(sys.modules[name].__file__).resolve()!=control_dir/(name+'.py'):
        raise RuntimeError('controller import origin differs: '+name)
controller.check_config(arguments[1],arguments[3])
codec=controller.check_codec(config)
if any(n.partition('.')[0] in rt._RUNTIME.refused_families for n in sys.modules):
    raise RuntimeError('controller import loaded a device provider')
tr._check_import_sources(locked,sys.modules,rt._RUNTIME.refused_families,rt._RUNTIME.refused_detail)
'''
    if checkonly:
        extra+='''import predecessor
status,facts=predecessor.observe()
controller.publish(controller.TASK/'''+repr('controller_bootstrap_check'+suffix+'_LOCAL_ONLY.json')+''',dict(
    verified=True,source_lock_sha256=sys.argv[2],codec_origin=codec.__file__,
    original_cold_authentication_head_retained=True,native_import_receipt=receipt,
    predecessor_status=status,predecessor_facts=facts,
    physical_model_events=False,gpu_context=False,predecessor_model_actions=0))
print('controller cold source/import/config/origin check passed; no model or device context')
'''
    else:
        extra+="sys.argv=[str(control_dir/'controller.py'),*arguments]\nsys.exit(controller.main())\n"
    boot['argv'][index]=original[:-len(tail)]+extra
    target=TASK/(('controller_check_command' if checkonly else 'controller_command')+suffix+'_LOCAL_ONLY.json')
    target.write_text(json.dumps(dict(command=boot['argv'],environment=boot['env'],cwd=str(TASK),
        controller_config=cfgref,checkonly=checkonly,original_cold_authentication_head_retained=True,
        device_context_created=False),indent=2)+'\n')
print('cold bootstrap commands prepared; no process launched')
