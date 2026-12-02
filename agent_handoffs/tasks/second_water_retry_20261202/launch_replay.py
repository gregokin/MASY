"""Same-PID sealed replay bootstrap; no original input, source or state mutation."""
from pathlib import Path
import hashlib
import json
import os
import stat
import sys

T = Path(__file__).resolve().parent
R = Path(sys.argv[1]).resolve(strict=True)
baseline = json.loads((T/'baseline.json').read_text())
contract = json.loads((T/'launch_contract.json').read_text())
prepared_raw = (T/'runtime_01/prepared.json').read_bytes()
if hashlib.sha256(prepared_raw).hexdigest() != contract['prepared_sha256']:
    raise ValueError('prepared runtime changed')
ref = json.loads(prepared_raw)['lock']
if ref != contract['lock']:
    raise ValueError('runtime differs from review-bound launch contract')
raw = Path(ref['path']).read_bytes()
if hashlib.sha256(raw).hexdigest() != ref['sha256']:
    raise ValueError('source lock changed')
lock = json.loads(raw)
source = Path(lock['objects']['masy']['path'])/'source'
for row in lock['qualification']['sources']['masy']['files']:
    rel, size, sha = row[:3]
    f = source/rel
    st = f.lstat()
    if not stat.S_ISREG(st.st_mode) or st.st_mode & 0o222 or st.st_size != size:
        raise ValueError('mutable/incompatible frozen MASY source')
    if hashlib.sha256(f.read_bytes()).hexdigest() != sha:
        raise ValueError('frozen MASY source changed')
sys.path.insert(0, str(source/'src'))
from masy import triplet_terrain_runtime as runtime
runtime.verify(ref['path'], expected_sha256=ref['sha256'])
idxref = baseline['original_inputs_index']
idxraw = Path(idxref['path']).read_bytes()
if hashlib.sha256(idxraw).hexdigest() != idxref['sha256']:
    raise ValueError('original inputs index changed')
inputs = next(x for x in json.loads(idxraw) if x['kind'] == 'wind')
selected = Path(inputs['directory'])
if hashlib.sha256((selected/'input_manifest.json').read_bytes()).hexdigest() != inputs['manifest_sha256']:
    raise ValueError('original input manifest changed')
spec = runtime.bootstrap_spec(ref['path'], expected_sha256=ref['sha256'], run_dir=str(R),
    entrypoint='masy.paired_terrain_runner:main', argv=[
        '--inputs', str(selected), '--inputs-sha256', inputs['manifest_sha256'],
        '--output', str(R/'model'), '--run-dir', str(R),
        '--failure-diagnostics', '--detailed-water-diagnostics',
        '--replay-reference', str(T/'replay_reference_LOCAL_ONLY.json'),
        '--replay-reference-sha256', contract['replay_reference_sha256']])
if spec['env']['CUDA_VISIBLE_DEVICES'] != os.environ.get('CUDA_VISIBLE_DEVICES'):
    raise ValueError('sealed runtime and controller selected different GPUs')
env = {**spec['env'], 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
       'PYTHONUNBUFFERED': '1', 'PYTHONFAULTHANDLER': '1'}
(R/'actual_bootstrap_LOCAL_ONLY.json').write_text(json.dumps(dict(command=spec['argv'], environment=env,
    lock=ref, input_manifest_sha256=inputs['manifest_sha256'],
    launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), indent=2)+'\n')
os.execve(spec['argv'][0], spec['argv'], env)
