"""Independently compare the genuine short WTW with fresh native restart.

Actual retained model arrays are read locally. They are never submitted to a
reviewer, and only bounded hashes/qualification metadata leave this verifier.
"""
from pathlib import Path
import importlib.util
import json
import math
import os
import sys
import numpy as np

from verify_preflight import require_closed_launch, sha

TASK = Path(__file__).resolve().parent
EVENTS = ['wind_1', 'water_1', 'wind_2']
PROFILE = 'masy.paired_shallow_wind_loss_wtw_runner.cuda.v1'
UUID = 'GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871'


def read_json(path):
    def reject(value):
        raise RuntimeError('nonfinite qualification metadata: '+value)
    def finite(value):
        x=float(value)
        if not math.isfinite(x):reject(value)
        return x
    return json.loads(Path(path).read_text(),parse_constant=reject,parse_float=finite)


def main():
    cache=TASK/'short_proof_cache_LOCAL_ONLY/numba'
    cache.mkdir(parents=True,exist_ok=True)
    os.environ['NUMBA_CACHE_DIR']=str(cache)
    lock = read_json(TASK/'runtime_01_LOCAL_ONLY/prepared.json')['lock']
    if sha(lock['path']) != lock['sha256']:
        raise RuntimeError('short proof source lock differs from its external SHA256')
    sealed = read_json(lock['path'])
    spec=importlib.util.spec_from_file_location('short_verified_bootstrap',TASK/'launch_bound_case.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    runtime=helper.load_pinned_runtime(sealed)
    runtime.verify(lock['path'],expected_sha256=lock['sha256'])
    sys.path[:0]=sealed['sys_path_prefix']
    from maple_syrup import floating_boundary_checkpoint_cuda as native
    from masy.paired_restart import read_restart
    inputs = read_json(TASK/'short_input_ref_LOCAL_ONLY.json')
    if sha(Path(inputs['path'])/'input_manifest.json') != inputs['sha256']:
        raise RuntimeError('short proof input manifest differs from its retained reference')
    roots = [TASK/'short_wtw_01_LOCAL_ONLY', TASK/'short_restart_01_LOCAL_ONLY']
    models = [p/'model' for p in roots]
    results = []
    metadata = []
    for role, root, model in zip(('short','restart'),roots,models):
        launch = read_json(root/'launch_LOCAL_ONLY.json')
        require_closed_launch(launch)
        if launch.get('lock') != lock or launch.get('physical_uuid') != UUID or launch.get('role') != role:
            raise RuntimeError('short qualification launch source/device/role differs')
        d = read_json(model/'result.json')
        if (d.get('complete') is not True or d.get('physical_complete') is not True
                or d.get('profile') != PROFILE or d.get('source_lock',{}).get('lock_sha256') != lock['sha256']
                or d.get('input_manifest_sha256') != inputs['sha256']
                or [r['event_id'] for r in d['accepted_events']] != EVENTS
                or d['sediment_budget'].get('closes_within_native_bounds') is not True
                or d['water']['cumulative']['wind_soil_water_policy'] != 'remove_net_erosion'):
            raise RuntimeError('genuine short three-event completion/budgets/policy missing')
        ledger = d['water']['native_lifecycle_ledger']
        if any(type(x) not in (int,float) or not math.isfinite(x) for x in ledger.values()):
            raise RuntimeError('native lifetime ledger has nonfinite/nonnumeric values')
        if ledger['residual_bound_m3'] < 0:
            raise RuntimeError('native lifetime ledger bound is negative')
        predicted = sum(r['handoff_receipt']['water']['wind_erosion_loss']['loss_m3'] for r in d['wind']['receipts'])
        if (not predicted > 0 or predicted.hex() != ledger['wind_erosion_loss_m3'].hex()
                or abs(ledger['residual_m3']) > ledger['residual_bound_m3']):
            raise RuntimeError('positive exactly-once native wind-loss accounting is not closed')
        results.append(d)
        ref=read_json(model/'last_checkpoint.json')
        envelope_path=model/'restart/after_03_wind_2.json'
        if Path(ref['path']) != envelope_path or sha(envelope_path) != ref['sha256']:
            raise RuntimeError('short final envelope differs from its accepted reference')
        envelope,_receipts,native_directory=read_restart(envelope_path,ref['sha256'])
        if (envelope['identity']['source_lock_sha256'] != lock['sha256']
                or envelope['identity']['input_manifest_sha256'] != inputs['sha256']):
            raise RuntimeError('final native envelope belongs to another source/input')
        folder=model/'restart/after_03_wind_2.native'
        if native_directory != folder:
            raise RuntimeError('short native directory differs from its authenticated envelope')
        meta=native.read_accepted_boundary_manifest(folder,envelope['identity'],envelope['native']['manifest_sha256'])
        if meta['receipt']['n_arrays'] != 49:
            raise RuntimeError('short checkpoint does not contain the qualified 49-array census')
        for name,row in meta['files'].items():
            path=folder/name
            if path.stat().st_size != row['size'] or sha(path) != row['sha256']:
                raise RuntimeError('short native payload differs from its sealed file table')
        metadata.append(meta)
    files = [p/'restart/after_03_wind_2.native' for p in models]
    count = 0
    for name in ('native_bed.npz','boundary_state.npz'):
        with np.load(files[0]/name,allow_pickle=False) as a, np.load(files[1]/name,allow_pickle=False) as b:
            if a.files != b.files:
                raise RuntimeError('restart native holder roster differs')
            if set(a.files) != set(metadata[0]['arrays'][name]) or set(b.files) != set(metadata[1]['arrays'][name]):
                raise RuntimeError('short holder roster differs from the sealed native census')
            for key in a.files:
                if a[key].dtype != b[key].dtype or a[key].shape != b[key].shape or a[key].tobytes() != b[key].tobytes():
                    raise RuntimeError('restart changed final physical array: '+name+'/'+key)
                count += 1
    if count != 49:
        raise RuntimeError('short restart did not compare every qualified native array')
    groups = ('bed','bed_storage','config','dims','head','root','routing','wind_context')
    for key in groups:
        if metadata[0][key] != metadata[1][key]:
            raise RuntimeError('native final restart metadata differs: '+key)
    for key in ('accepted_events','realized_native_clocks','sediment_budget'):
        if results[0][key] != results[1][key]:
            raise RuntimeError('full-prefix native clocks/accounting/receipts differ: '+key)
    for key in ('cumulative','native_lifecycle_ledger','per_event'):
        if results[0]['water'][key] != results[1]['water'][key]:
            raise RuntimeError('native cumulative water accounting differs: '+key)
    if results[0]['wind']['cumulative'] != results[1]['wind']['cumulative']:
        raise RuntimeError('native cumulative wind accounting differs')
    stdout = (roots[1]/'stdout_LOCAL_ONLY.log').read_text()
    accepted_lines = [json.loads(line)['accepted_event'] for line in stdout.splitlines()
                      if line.startswith('{') and '"accepted_event"' in line]
    if accepted_lines != ['wind_2']:
        raise RuntimeError('restart replayed an earlier event or omitted the last wind')
    proof = dict(verified=True, scope='genuine short WTW and fresh after-water1 continuation',
        source_lock_sha256=lock['sha256'], input_manifest_sha256=inputs['sha256'], all_three_events_physically_complete=True,
        bitwise_equal_final_native_arrays=count, equal_native_metadata_groups=len(groups),
        executed_events_after_restart=accepted_lines, prior_events_replayed=False,
        positive_native_wind_erosion_loss_m3=results[0]['water']['native_lifecycle_ledger']['wind_erosion_loss_m3'],
        exact_cumulative_water_sediment_wind_clocks=True)
    (TASK/'short_restart_verification_LOCAL_ONLY.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof))


if __name__ == '__main__':
    main()
