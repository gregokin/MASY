"""Replace the supervised worker with the genuine sealed runtime bootstrap."""
from pathlib import Path
import hashlib
import json
import os
import sys

T = Path(__file__).resolve().parent
R = Path(sys.argv[1]).resolve(strict=True)
kind = sys.argv[2]
version=sys.argv[3] if len(sys.argv)>3 else '01'
if version not in ('01','02'):
    raise ValueError('an explicit existing runtime version is required')
if kind not in ('wind', 'null'):
    raise ValueError('one explicit paired scenario kind required')
sys.path.insert(0, str(T))
from preprocessing_imports import activate
activate()
from masy import triplet_terrain_runtime as runtime

prepared = json.loads((T/('runtime_'+version)/'prepared.json').read_text())
ref = prepared['lock']
inputs = next(x for x in json.loads((T/'pair_inputs_02.json').read_text()) if x['kind'] == kind)
selected = Path(inputs['directory'])
if hashlib.sha256((selected/'input_manifest.json').read_bytes()).hexdigest() != inputs['manifest_sha256']:
    raise ValueError('paired input manifest changed')
spec = runtime.bootstrap_spec(ref['path'], expected_sha256=ref['sha256'], run_dir=str(R),
    entrypoint='masy.paired_terrain_runner:main', argv=[
        '--inputs', str(selected), '--inputs-sha256', inputs['manifest_sha256'],
        '--output', str(R/'model'), '--run-dir', str(R), '--failure-diagnostics'])
if spec['env']['CUDA_VISIBLE_DEVICES'] != os.environ.get('CUDA_VISIBLE_DEVICES'):
    raise ValueError('sealed runtime and owned controller selected different physical GPUs')
env = {**spec['env'], 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
(R/'actual_bootstrap_LOCAL_ONLY.json').write_text(json.dumps(dict(command=spec['argv'], environment=env,
    lock=ref, input_manifest_sha256=inputs['manifest_sha256'],
    launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), indent=2)+'\n')
# Same owned PID/process group; the controller retains cleanup responsibility.
os.execve(spec['argv'][0], spec['argv'], env)
