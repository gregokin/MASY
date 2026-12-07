"""Prepare current committed source snapshots for this new GPU0 experiment.

No model execution. Root source acceptance is separate from native run completion.
"""
from pathlib import Path
import argparse,hashlib,json,sys

T=Path(__file__).resolve().parent
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--masy-repo',required=True);ap.add_argument('--masy-ref',required=True);ap.add_argument('--destination',required=True);ap.add_argument('--entrypoint',required=True);a=ap.parse_args()
    sys.path.insert(0,str(Path(a.masy_repo)/'src'))
    from masy import triplet_current_terrain_runtime as runtime,triplet_lock as tl
    original=json.loads((T.parent/'west_east_scenario_20261205/runtime_01/code/triplet_lock.json').read_text())['qualification']
    sources={n:dict(repo=q['repo'],ref=q['ref']) for n,q in original['sources'].items()}
    sources['masy']=dict(repo=a.masy_repo,ref=a.masy_ref)
    draft=runtime.draft_qualification(sources,interpreter=original['interpreter'],maple_bundle=original['maple_bundle'],
        device=dict(physical_uuid='GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871',logical_ordinal=0),entrypoints=[a.entrypoint],limits=original['limits'])
    q=draft['qualification'];q['status']='qualified';dest=Path(a.destination);dest.mkdir(exist_ok=False)
    (dest/'excluded_active_work_LOCAL_ONLY.json').write_bytes(tl.canonical(draft['excluded_active_work']))
    path=dest/'qualification.json';path.write_bytes(tl.canonical(q));prepared=runtime.prepare(path,expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),destination=dest/'code')
    (dest/'prepared.json').write_text(json.dumps(prepared,indent=2)+'\n');runtime.verify(prepared['lock']['path'],expected_sha256=prepared['lock']['sha256'])
    print(json.dumps(dict(prepared=prepared,source_commits={n:q['commit'] for n,q in q['sources'].items()},model_launched=False)))

if __name__=='__main__':main()
