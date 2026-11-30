"""Seal the independently accepted committed source frontier; launches no model."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

T = Path(__file__).resolve().parent
sys.path.insert(0, '/home/okin/MASY/src')
from masy import triplet_terrain_runtime as runtime
from masy import triplet_lock as lock_tools

parser=argparse.ArgumentParser()
parser.add_argument('--version',default='01',choices=('01','02'))
parser.add_argument('--receipt',default='code_qualification_receipt.json',choices=(
    'code_qualification_receipt.json','code_qualification_receipt_02.json'))
args=parser.parse_args()
receipt = json.loads((T/args.receipt).read_text())
for rel, sha in receipt['masy_source_files'].items():
    assert hashlib.sha256((Path('/home/okin/MASY')/rel).read_bytes()).hexdigest() == sha
old = json.loads((T.parent/'current_triplet_irregular_20261123/runtime_07/qualification.json').read_text())
sources = dict(
    maple=dict(repo='/home/okin/MAPLE', ref='refs/heads/integration/masy-persistent-terrain-20261123'),
    syrup=dict(repo='/home/okin/SYRUP', ref='refs/heads/integration/masy-paired-wind-water-20261130'),
    leaf=dict(repo='/home/okin/LEAF', ref='refs/heads/main'),
    masy=dict(repo='/home/okin/MASY', ref='refs/heads/integration/masy-irregular-20261123'))
draft = runtime.draft_qualification(sources, interpreter=old['interpreter'], maple_bundle=old['maple_bundle'],
    device=dict(physical_uuid='GPU-b02858c1-29c3-9ea9-33b1-831c33f8cf75', logical_ordinal=0),
    entrypoints=['masy.paired_terrain_runner:main'])
q = draft['qualification']
assert q['sources']['maple']['commit'] == receipt['maple']['commit']
assert q['sources']['syrup']['commit'] == receipt['syrup']['commit']
assert q['sources']['syrup']['package_sha256'] == receipt['syrup']['package_sha256']
rows = {r[0]: r[2] for r in q['sources']['masy']['files']}
for rel, sha in receipt['masy_source_files'].items():
    assert rows[rel] == sha, 'the accepted implementation must be committed before sealing'
base = T/('runtime_'+args.version)
base.mkdir()
(base/'excluded_active_work.json').write_bytes(lock_tools.canonical(draft['excluded_active_work']))
# Root authority follows the separately recorded independent review and actual
# code/native checks. This grants code/source scope only, not model completion.
q['status'] = 'qualified'
path = base/'qualification.json'
path.write_bytes(lock_tools.canonical(q))
prepared = runtime.prepare(str(path), expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           destination=str(base/'code'))
(base/'prepared.json').write_text(json.dumps(prepared,indent=2)+'\n')
runtime.verify(prepared['lock']['path'], expected_sha256=prepared['lock']['sha256'])
print(json.dumps(dict(prepared=prepared, sources={k:dict(commit=v['commit'], package_sha256=v['package_sha256'])
    for k,v in q['sources'].items()}, model_launched=False)),flush=True)
