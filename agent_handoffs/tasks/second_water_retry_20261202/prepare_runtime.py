"""Seal reviewed diagnostic MASY with the original frozen native source pair."""
from pathlib import Path
import hashlib
import json
import sys

T = Path(__file__).resolve().parent
sys.path.insert(0, '/home/okin/MASY/src')
from masy import triplet_terrain_runtime as runtime
from masy import triplet_lock as locks

def require(condition, message):
    if not condition:
        raise ValueError(message)

baseline = json.loads((T/'baseline.json').read_text())
oldref = baseline['original_qualification']
raw = Path(oldref['path']).read_bytes()
require(hashlib.sha256(raw).hexdigest() == oldref['sha256'], 'original qualification changed')
old = json.loads(raw)
acceptance = json.loads((T/'qualification_acceptance.json').read_text())
require(acceptance['accepted'] is True, 'independent acceptance is required')
for rel, sha in acceptance['masy_source_files'].items():
    require(hashlib.sha256((Path('/home/okin/MASY')/rel).read_bytes()).hexdigest() == sha, f'accepted source changed: {rel}')
sources = {k: {n: v[n] for n in ('repo', 'ref')} for k, v in old['sources'].items()}
sources['masy']['ref'] = 'refs/heads/run/water2-diagnostic-20261202'
interpreter = acceptance['current_interpreter']
require(interpreter == baseline['observed_current_interpreter'], 'unreviewed interpreter selection')
require(hashlib.sha256(Path(interpreter['path']).read_bytes()).hexdigest() == interpreter['sha256'], 'interpreter changed')
draft = runtime.draft_qualification(sources, interpreter=interpreter, maple_bundle=old['maple_bundle'],
    device=old['device'], entrypoints=['masy.paired_terrain_runner:main'])
q = draft['qualification']
for name in ('maple', 'syrup', 'leaf'):
    require(q['sources'][name] == old['sources'][name], f'{name} changed from original reproduction pair')
require(q['sources']['masy']['commit'] == acceptance['masy_commit'], 'MASY commit changed')
rows = {r[0]: r[2] for r in q['sources']['masy']['files']}
oldrows = {r[0]: r[2] for r in old['sources']['masy']['files']}
changed = {k: v for k, v in rows.items() if oldrows.get(k) != v}
require(not (set(oldrows) - set(rows)), 'a MASY source was removed')
require(set(changed) == {'src/masy/water_diagnostics.py', 'src/masy/paired_terrain_runner.py'}, 'unreviewed MASY source delta')
require(changed == acceptance['masy_source_files'], 'every changed/added MASY source must be hash-bound')
for rel, sha in acceptance['masy_source_files'].items():
    require(rows[rel] == sha, f'accepted source was not committed: {rel}')
base = T/'runtime_01'
base.mkdir()
(base/'excluded_active_work.json').write_bytes(locks.canonical(draft['excluded_active_work']))
q['status'] = 'qualified'
path = base/'qualification.json'
path.write_bytes(locks.canonical(q))
prepared = runtime.prepare(str(path), expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           destination=str(base/'code'))
(base/'prepared.json').write_text(json.dumps(prepared, indent=2)+'\n')
runtime.verify(prepared['lock']['path'], expected_sha256=prepared['lock']['sha256'])
print(json.dumps({'prepared': prepared, 'original_native_pair_preserved': True, 'model_launched': False}), flush=True)
