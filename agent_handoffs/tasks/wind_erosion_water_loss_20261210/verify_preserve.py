"""Local physical default-path comparison with the authenticated prior run."""
from pathlib import Path
import importlib.util
import json
import os
import sys
import numpy as np

from verify_short import read_json
from verify_preflight import require_closed_launch, sha

TASK=Path(__file__).resolve().parent
OLD=TASK.parent/'thin_soil_numerics_20261208'


def main():
    cache=TASK/'preserve_proof_cache_LOCAL_ONLY/numba'
    cache.mkdir(parents=True,exist_ok=True)
    os.environ['NUMBA_CACHE_DIR']=str(cache)
    ref=read_json(TASK/'runtime_01_LOCAL_ONLY/prepared.json')['lock']
    if sha(ref['path']) != ref['sha256']:raise RuntimeError('new source lock changed')
    lock=read_json(ref['path'])
    spec=importlib.util.spec_from_file_location('preserve_verified_bootstrap',TASK/'launch_bound_case.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    runtime=helper.load_pinned_runtime(lock);runtime.verify(ref['path'],expected_sha256=ref['sha256'])
    sys.path[:0]=lock['sys_path_prefix']
    from masy.paired_restart import read_restart
    from maple_syrup import pond_checkpoint as pc
    from maple_syrup import floating_boundary_checkpoint_cuda as native
    oldref=read_json(OLD/'runtime_01_LOCAL_ONLY/prepared.json')['lock']
    if sha(oldref['path']) != oldref['sha256']:raise RuntimeError('prior accepted source lock changed')
    oldinput=read_json(OLD/'short_input_ref_LOCAL_ONLY.json')
    newinput=read_json(TASK/'short_preserve_input_ref_LOCAL_ONLY.json')
    roots=[OLD/'short_wtw_01_LOCAL_ONLY',TASK/'short_preserve_01_LOCAL_ONLY']
    metadata=[];folders=[];results=[]
    for i,root in enumerate(roots):
        expected=oldref if i==0 else ref
        inputs=oldinput if i==0 else newinput
        if sha(Path(inputs['path'])/'input_manifest.json') != inputs['sha256']:
            raise RuntimeError('preserve comparison input manifest changed')
        launch=read_json(root/'launch_LOCAL_ONLY.json');require_closed_launch(launch)
        result=read_json(root/'model/result.json')
        if (launch.get('lock') != expected or result.get('complete') is not True
                or result.get('physical_complete') is not True
                or result.get('source_lock',{}).get('lock_sha256') != expected['sha256']
                or result.get('input_manifest_sha256') != inputs['sha256']
                or [r['event_id'] for r in result['accepted_events']] != ['wind_1','water_1','wind_2']):
            raise RuntimeError('preserve comparison is not bound to completed explicit old/new runs')
        cpref=read_json(root/'model/last_checkpoint.json')
        envelope,_receipts,folder=read_restart(cpref['path'],cpref['sha256'])
        if (envelope['identity']['source_lock_sha256'] != expected['sha256']
                or envelope['identity']['input_manifest_sha256'] != inputs['sha256']):
            raise RuntimeError('preserve envelope source/input identity differs')
        meta=read_json(folder/'accepted_boundary_checkpoint.json')
        # The prior source is explicitly different: authenticate its original
        # seal, without migrating it or claiming it passes the new source guard.
        if (pc._seal_manifest(meta)['manifest_sha256'] != envelope['native']['manifest_sha256']
                or meta['manifest_sha256'] != envelope['native']['manifest_sha256']):
            raise RuntimeError('prior/new native checkpoint seal differs from its authenticated envelope')
        if i==1:
            meta=native.read_accepted_boundary_manifest(folder,envelope['identity'],envelope['native']['manifest_sha256'])
        if meta['receipt']['n_arrays'] != 49:raise RuntimeError('preserve native holder census differs')
        for name,row in meta['files'].items():
            if (folder/name).stat().st_size != row['size'] or sha(folder/name) != row['sha256']:
                raise RuntimeError('preserve native payload differs from its original seal')
        if 'wind_erosion_loss_m3' in meta['head']['record']['ledger']:
            raise RuntimeError('preserve branch added a native erosion-loss ledger key')
        if any('wind_erosion_loss' in w['handoff_receipt']['water'] for w in result['wind']['receipts']):
            raise RuntimeError('preserve branch added a loss receipt')
        folders.append(folder);metadata.append(meta);results.append(result)
    count=0
    for name in ('native_bed.npz','boundary_state.npz'):
        with np.load(folders[0]/name,allow_pickle=False) as a,np.load(folders[1]/name,allow_pickle=False) as b:
            if set(a.files) != set(b.files) or set(a.files) != set(metadata[0]['arrays'][name]):
                raise RuntimeError('preserve physical holder roster changed')
            for key in a.files:
                if a[key].dtype != b[key].dtype or a[key].shape != b[key].shape or a[key].tobytes() != b[key].tobytes():
                    raise RuntimeError('preserve physical state changed: '+key)
                count+=1
    if count != 49:raise RuntimeError('incomplete preserve physical comparison')
    for key in ('bed','bed_storage','config','dims','head','root','routing','wind_context'):
        if metadata[0][key] != metadata[1][key]:raise RuntimeError('preserve native metadata changed: '+key)
    for old,new in zip(results[0]['wind']['receipts'],results[1]['wind']['receipts']):
        # Model resource observations may differ; the native water receipt is exact.
        if old['handoff_receipt']['water'] != new['handoff_receipt']['water']:
            raise RuntimeError('preserve native water receipt changed')
    proof=dict(verified=True,old_source_lock_sha256=oldref['sha256'],new_source_lock_sha256=ref['sha256'],
        physical_native_arrays_byte_equal=count,native_metadata_groups_equal=8,
        default_native_ledger_and_receipts_unchanged=True,old_sources_not_migrated=True)
    (TASK/'preserve_parity_verification_LOCAL_ONLY.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof))


if __name__=='__main__':main()
