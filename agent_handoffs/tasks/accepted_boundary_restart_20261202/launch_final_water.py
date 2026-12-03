"""Cold sealed continuation from the verified accepted wind2 checkpoint ONLY."""
from pathlib import Path
import hashlib,json,os,sys
T=Path(__file__).resolve().parent
R=Path(sys.argv[1]).resolve(strict=True)
policy_raw=(T/'conditional_acceptance_policy.json').read_bytes()
acceptance_raw=(T/'conditional_acceptance_LOCAL_ONLY.json').read_bytes()
if hashlib.sha256(policy_raw).hexdigest()!=sys.argv[3] or hashlib.sha256(acceptance_raw).hexdigest()!=sys.argv[2]:raise ValueError('externally bound acceptance/policy changed')
policy=json.loads(policy_raw)
acceptance=json.loads(acceptance_raw)
if acceptance['accepted'] is not True or acceptance['policy_sha256']!=hashlib.sha256((T/'conditional_acceptance_policy.json').read_bytes()).hexdigest():raise ValueError('independent source review and Codex conditional acceptance are required')
ref=policy['runtime_lock']
lock_raw=Path(ref['path']).read_bytes()
if hashlib.sha256(lock_raw).hexdigest()!=ref['sha256']:raise ValueError('native source lock changed')
lock=json.loads(lock_raw)
source=Path(lock['objects']['masy']['path'])/'source'
for row in lock['qualification']['sources']['masy']['files']:
    path=source/row[0]
    if path.is_symlink() or path.stat().st_mode & 0o222 or path.stat().st_size!=row[1] or hashlib.sha256(path.read_bytes()).hexdigest()!=row[2]:raise ValueError('frozen MASY bootstrap source changed')
sys.path.insert(0,str(source/'src'))
from masy import triplet_terrain_runtime as rt
rt.verify(ref['path'],expected_sha256=ref['sha256'])
checkpoint=policy['restart_checkpoint']
if hashlib.sha256(Path(checkpoint['path']).read_bytes()).hexdigest()!=checkpoint['sha256']:raise ValueError('accepted checkpoint changed')
inputs=policy['inputs']
if hashlib.sha256((Path(inputs['path'])/'input_manifest.json').read_bytes()).hexdigest()!=inputs['sha256']:raise ValueError('input schedule changed')
args=['--inputs',inputs['path'],'--inputs-sha256',inputs['sha256'],'--output',str(R/'model'),'--run-dir',str(R),'--failure-diagnostics','--detailed-water-diagnostics','--restart-from',checkpoint['path'],'--restart-sha256',checkpoint['sha256']]
spec=rt.bootstrap_spec(ref['path'],expected_sha256=ref['sha256'],run_dir=str(R),entrypoint='masy.paired_terrain_runner:main',argv=args)
if spec['env']['CUDA_VISIBLE_DEVICES']!=os.environ.get('CUDA_VISIBLE_DEVICES'):raise ValueError('controller and locked source selected different GPUs')
env={**spec['env'],'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONUNBUFFERED':'1','PYTHONFAULTHANDLER':'1'}
(R/'actual_bootstrap_LOCAL_ONLY.json').write_text(json.dumps(dict(command=spec['argv'],environment=env,lock=ref,restart=checkpoint,next_event='water_2',earlier_transport_forbidden=True),indent=2)+'\n')
os.execve(spec['argv'][0],spec['argv'],env)
