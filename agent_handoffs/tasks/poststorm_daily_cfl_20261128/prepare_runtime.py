"""Root code-only qualification of an accepted committed four-source frontier."""
from pathlib import Path
import argparse,json,sys,hashlib
T=Path(__file__).resolve().parent
sys.path.insert(0,'/home/okin/MASY/src')
from masy import triplet_terrain_runtime as rt,triplet_lock as tl,daily_terrain_cuda as terrain
ap=argparse.ArgumentParser();ap.add_argument('version');a=ap.parse_args()
R=T/('runtime_'+a.version);R.mkdir()
accept=json.loads((T/'four_source_code_acceptance.json').read_text())
assert accept['remaining_blocking_findings']==0 and accept['code_only'] is True
B=Path(json.loads(Path('/home/okin/MASY/agent_handoffs/tasks/current_triplet_irregular_20261123/maple_runtime_02/Root_bundle_receipt_02.json').read_text())['target'])
sources={
 'maple':dict(repo='/home/okin/MAPLE',ref='refs/heads/integration/masy-persistent-terrain-20261123'),
 'syrup':dict(repo='/home/okin/SYRUP',ref='refs/heads/integration/masy-irregular-20261123'),
 'leaf':dict(repo='/home/okin/LEAF',ref='refs/heads/integration/masy-irregular-20261123'),
 'masy':dict(repo='/home/okin/MASY',ref='refs/heads/integration/masy-irregular-20261123')}
draft=rt.draft_qualification(sources,interpreter=dict(path=rt.PYTHON,
 sha256=tl.file_reference(Path(rt.PYTHON).resolve(strict=True),tl.DEFAULT_LIMITS['max_source_bytes'])['sha256'],version=list(sys.version_info[:3])),
 maple_bundle=dict(target=str(B),manifest=tl.file_reference(B/'bundle-manifest.json',tl.DEFAULT_LIMITS['max_manifest_bytes'])),
 device=dict(physical_uuid='GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871',logical_ordinal=0),entrypoints=['masy.terrain_runner:main'])
(R/'observation.json').write_bytes(tl.canonical(draft));q=draft['qualification']
for name in tl.MODELS:
 assert q['sources'][name]['commit']==accept['sources'][name]['commit'],name
 assert q['sources'][name]['package_sha256']==accept['sources'][name]['package_sha256'],name
assert q['sources']['maple']['package_sha256']==terrain.MAPLE_PACKAGE_SHA256
assert q['sources']['syrup']['package_sha256']==terrain.SYRUP_PACKAGE_SHA256
assert q['sources']['leaf']['package_sha256']==terrain.LEAF_PACKAGE_SHA256
q['status']='qualified'
p=R/'qualification.json';p.write_bytes(tl.canonical(q));p.chmod(0o444)
ref=tl.file_reference(p,tl.DEFAULT_LIMITS['max_manifest_bytes'])
prepared=rt.prepare(str(p),expected_sha256=ref['sha256'],destination=str(R/'code'))
(R/'prepared.json').write_bytes(tl.canonical(prepared))
rt.verify(prepared['lock']['path'],expected_sha256=prepared['lock']['sha256'])
receipt=dict(qualification=ref,lock=prepared['lock'],code_only=True,physical_run_pending=True,
 explicit_root_acceptance_sha256=hashlib.sha256((T/'four_source_code_acceptance.json').read_bytes()).hexdigest(),sources={n:{k:v[k] for k in ('commit','package_sha256','ref')} for n,v in q['sources'].items()})
(R/'code_qualification_receipt.json').write_bytes(tl.canonical(receipt));print(json.dumps(receipt),flush=True)
