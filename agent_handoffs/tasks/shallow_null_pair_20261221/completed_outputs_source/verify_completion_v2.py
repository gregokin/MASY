"""Read-only native completion, exact export comparison and single-run movie proof.

No model entrypoint, physical update, GPU provider, restart or process signal.
Actual evidence is supplied separately and never included in source review.
"""
from pathlib import Path
from fractions import Fraction
import argparse
import csv
import datetime
import hashlib
import importlib.util
import json
import math
import sys
import zipfile

import numpy as np

OUT=Path(__file__).resolve().parent
TASK=OUT.parent
RUN=TASK/'run_01_LOCAL_ONLY/model'
EVENTS=['wind_1','water_1','wind_2','water_2']
UUID='GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871'
PROFILE='masy.paired_transport_balance_wtww_runner.cuda.v1'


def need(value,why):
    if not value:raise ValueError(why)


def sha(path):
    p=Path(path);need(p.is_file() and not p.is_symlink(),'regular evidence required')
    before=p.stat();h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1 << 20),b''):h.update(block)
    after=p.stat()
    stamp=lambda s:(s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
    need(stamp(before)==stamp(after),'evidence changed during read')
    return h.hexdigest()


def read(path,digest=None):
    p=Path(path);need(p.is_file() and not p.is_symlink() and p.stat().st_size<=32 << 20,'bounded metadata required')
    raw=p.read_bytes();need(digest is None or hashlib.sha256(raw).hexdigest()==digest,'metadata changed')
    return json.loads(raw,parse_constant=lambda x:(_ for _ in ()).throw(ValueError(x)))


def ref(path):return dict(path=str(path),sha256=sha(path))


def publish(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


def module(item,name):
    need(sha(item['path'])==item['sha256'],'accepted helper changed')
    spec=importlib.util.spec_from_file_location(name,item['path']);m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m);return m


def native_result(result,*,expected_lock,expected_input,occurrence_checker):
    """Authenticate the owning checkpoint and recompute each cumulative exactly once."""
    from masy import paired_restart as r
    from maple_syrup import floating_boundary_checkpoint_cuda as native
    need(result['complete'] is True and result['physical_complete'] is True
        and result['movie_history_complete'] is True and result['water_reset'] is False
        and result['prefix_accounting_complete'] is True,'native physical completion missing')
    need(result['source_lock']['lock_sha256']==expected_lock
        and result['input_manifest_sha256']==expected_input and result['profile']==PROFILE,'native identity differs')
    accepted=result['accepted_events']
    need([e['event_id'] for e in accepted]==EVENTS
        and [e['event_type'] for e in accepted]==['wind','water','wind','water'],'wrong event roster')
    previous=0.
    for row in accepted:
        clocks=row['clocks'];left=float.fromhex(clocks['start_s_hex']);right=float.fromhex(clocks['end_s_hex'])
        need(left.hex()==previous.hex() and right>=left
            and Fraction(clocks['realized_elapsed_s'])==Fraction(right)-Fraction(left),'clock gap or replay')
        previous=right
    cp=result['last_checkpoint'];envelope,receipts,root=r.read_restart(cp['path'],cp['sha256'])
    need(envelope['next_event_index']==4 and envelope['state']['accepted']==accepted
        and envelope['head']['role']=='boundary' and envelope['head']['time_s_hex']==previous.hex()
        and envelope['epoch']==dict(kind='original',prefix_accounting_complete=True),'wrong terminal boundary/epoch')
    meta=native.read_accepted_boundary_manifest(root,envelope['identity'],envelope['native']['manifest_sha256'])
    for name,item in meta['files'].items():
        need(Path(name).name==name and (root/name).stat().st_size==item['size']
            and sha(root/name)==item['sha256'],'native payload authentication failed')
    need(envelope['identity']['source_lock_sha256']==expected_lock
        and envelope['identity']['input_manifest_sha256']==expected_input,'terminal source/input differs')
    need(r.canonical(receipts['occurrences'])==r.canonical(result['water']['occurrences'])
        and r.canonical(receipts['winds'])==r.canonical(result['wind']['receipts']),'native/wrapper receipts differ')
    occurrences=result['water']['occurrences'];exports={}
    for o in occurrences:
        a=o['native_audit'];water,sediment=a['water'],a['sediment']
        need(a['quiet']['ready'] is True and water['closes'] is True
            and abs(water['global_residual_m3'])<=water['global_bound_m3']
            and water['max_cell_residual_m3']<=water['cell_bound_m3']
            and sediment['closes'] is True
            and all(abs(x)<=sediment['class_closure_bound_kg'] for x in sediment['class_closure_residual_kg'])
            and all(x==0 for x in sediment['mobile_kg']),'native occurrence budget or unresolved mobile load fails')
    for row in accepted:
        rows=[o for o in occurrences if o['event_id']==row['event_id']]
        if row['event_type']=='water':
            start=float.fromhex(row['clocks']['start_s_hex']);end=float.fromhex(row['clocks']['end_s_hex'])
            occurrence_checker(rows,start,end)
            need(sum(o['kind']=='storm' for o in rows)==1
                and float.fromhex(rows[0]['rain_end_s_hex'])-start==600.,'storm omitted, repeated or truncated')
        # Wind reconciliation is allowed, and its export must not disappear.
        exports[row['event_id']]=[sum((Fraction(o['sediment_export_by_class_kg'][j]) for o in rows),Fraction())
            for j in range(len(envelope['initial_inventory_hex']))]
    cumulative=result['water']['cumulative'];ledger=result['water']['native_lifecycle_ledger']
    total=[sum((exports[e][j] for e in EVENTS),Fraction()) for j in range(len(envelope['initial_inventory_hex']))]
    need(total==[Fraction(x) for x in cumulative['sediment_export_by_class_kg_exact']],
        'cumulative sediment export counted twice or omitted')
    need(abs(ledger['residual_m3'])<=ledger['residual_bound_m3']
        and ledger['n_occurrences']==len(occurrences),'native lifetime water budget fails')
    need([float(v) for v in total]==cumulative['sediment_export_by_class_kg'],'float cumulative differs')
    loss=r.audit_wind_erosion_loss(ledger,'remove_net_erosion',receipts['winds'],accepted)
    need(loss.hex()==float(cumulative['wind_erosion_loss_m3']).hex(),'separate wind water-loss accounting differs')
    budget=result['sediment_budget'];winds=result['wind']['cumulative']
    need(budget['covers_full_prefix'] and budget['closes_within_native_bounds']
        and budget['epoch_start_s_hex']==float(0).hex(),'incorrect sediment epoch')
    bound=sum(float(w['wind_receipt']['classes']['inventory_bound_kg']) for w in receipts['winds'])+sum(
        float(o['native_audit']['sediment']['class_closure_bound_kg']) for o in occurrences)
    need(bound==budget['summed_native_bound_kg'],'native class bounds were changed')
    residual=[]
    for j,(initial,final) in enumerate(zip(budget['initial_inventory_hex'],budget['final_inventory_hex'])):
        expected=Fraction(float.fromhex(initial))+Fraction(winds['boundary_input_by_class_kg_exact'][j])-Fraction(
            winds['boundary_export_by_class_kg_exact'][j])-total[j]
        residual.append(float(Fraction(float.fromhex(final))-expected))
    need(residual==budget['residual_by_class_kg'] and all(abs(x)<=bound for x in residual),'recomputed class budget fails')
    return dict(envelope=envelope,receipts=receipts,metadata=meta,total=total,exports=exports,loss=loss)


def main():
    from masy import triplet_current_terrain_runtime as runtime,paired_restart as codec
    ap=argparse.ArgumentParser(allow_abbrev=False);ap.add_argument('--scope-sha256',required=True)
    args=ap.parse_args();scope=read(OUT/'source_evidence_LOCAL_ONLY.json',args.scope_sha256)
    docs={name:read(item['path'],item['sha256']) for name,item in scope['named'].items()}
    need(scope['schema']=='masy.completed_shallow_null_outputs.v1' and scope['physical_model_actions']==0,'wrong output scope')
    plan,cfg,result,guard=(docs[x] for x in ('plan','guard_config','result','guard'))
    runtime.verify(plan['lock']['path'],expected_sha256=plan['lock']['sha256'],current_refs=False)
    for path,digest in cfg['expected_sha256'].items():need(sha(path)==digest,'guard source/proof pin changed')
    inputs=docs['input_manifest'];inputroot=Path(plan['input_refs']['full']['path'])
    need(scope['named']['lock']==plan['lock'] and scope['named']['input_manifest']['sha256']==plan['input_refs']['full']['sha256'],
         'wrong locked input/source pair')
    for path,digest in inputs['files'].items():need(sha(inputroot/path)==digest,'physical input changed')
    vendor=module(scope['helpers']['guard_checker'],'_accepted_null_guard_checker')
    vendor.EVENT_IDS=tuple(EVENTS);vendor.EVENT_TYPES=('wind','water','wind','water')
    launch=docs['guard_launch'];birthguard=launch['guard'];birthmodel=docs['model_wait']
    problems=vendor.guard_receipt_problems(guard,guard=(birthguard['pid'],birthguard['start_ticks']),
        model=(birthmodel['pid'],birthmodel['start_ticks']),run_dir=str(TASK/'run_01_LOCAL_ONLY'),guard_event_ids=EVENTS,
        gpu_uuid=UUID,mode='spawn',policy=plan['resource_policy'],guard_config_sha256=scope['named']['guard_config']['sha256'])
    problems+=vendor.native_result_problems(result,lock_sha256=plan['lock']['sha256'],
        input_sha256=plan['input_refs']['full']['sha256'],covers_full_prefix=True,profile=PROFILE,
        scenario_kind='wind',holder_digest=docs['matched_initial']['matching_initial_full_holder_digest']['sha256'],full_history=True)
    need(not problems,'; '.join(problems))
    need(guard['errors']==[] and guard['violations']==[] and guard['pause'] is None and not guard['hold_error'],
         'guard reports a hold/error')
    need(guard['reaping']==dict(exit_code=0,method='supervisor_popen_wait',model_process_absent_after=True,verified=True),
         'genuine original model wait missing')
    need(birthmodel['exit_code']==0 and birthmodel['reaped'] is True and birthmodel['termination_reason'] is None,
         'original model exit receipt differs')
    parent=docs['guard_parent_wait']
    need(parent['guard']==birthguard and parent['owner']==launch['owner'] and parent['reaped'] is True
        and parent['exit_code']==0 and parent['method']=='original_owner_popen_wait','genuine original guard wait missing')
    need(docs['host_births']['original_guard_and_model_absent'] is True
        and not any(x['original_birth_present'] for x in docs['host_births']['processes'] if x['role'] in ('model','guard')),
        'original model/guard still present')
    observed={x['role']:x for x in docs['host_births']['processes']}
    for role,birth in [('guard',birthguard),('model',dict(pid=birthmodel['pid'],start_ticks=birthmodel['start_ticks']))]:
        need(role in observed and observed[role]['expected']==birth
            and observed[role]['original_birth_present'] is False,'host birth observation belongs to another process')
    need(not (RUN/'failure.json').exists(),'native failure record present')
    clock=guard['event_clock'];resources=guard['resources'];policy=plan['resource_policy']
    need(clock['accepted_prefix']==EVENTS and clock['resolved'] and clock['frozen_at_process_exit']
        and not clock['paused'] and not clock['expired'] and not clock['flags']
        and len(clock['completed'])==4 and all(x['active_wall_s']<=policy['event_wall_s'] for x in clock['completed'])
        and clock['elapsed_active_s']<=policy['event_wall_s'],'invalid per-event execution clock')
    need(resources['peak_rss_bytes']<=policy['rss_limit_bytes']
        and resources['peak_driver_device_bytes']<=policy['driver_device_limit_mib'] << 20
        and resources['cpu']['used_s']<=policy['aggregate_cpu_soft_s']
        and max(resources['logs'].values())<=policy['per_log_limit_bytes'],'resource budget exceeded')
    need(sum(p.stat().st_size for p in RUN.glob('water_diagnostics_LOCAL_ONLY*.jsonl'))<=16 << 30,'journal cap exceeded')
    checker=module(scope['helpers']['occurrence_checker'],'_accepted_null_occurrence_checker')
    current=native_result(result,expected_lock=plan['lock']['sha256'],expected_input=plan['input_refs']['full']['sha256'],
        occurrence_checker=checker.occurrence_chain)
    revision=current['envelope']['identity']['null_comparison_completion']
    need(revision==result['null_comparison_completion'] and revision['controller_plan_sha256']==scope['named']['plan']['sha256']
        and revision['maximum_excess_depth_by_event_m']=={'water_1':1e-4,'water_2':2e-4}
        and revision['mean_excess_depth_m']==1e-4/300,'per-event policy map differs')
    for key,value in [('setup_sha256','setup.json'),('compiled_runtime_sha256','compiled_runtime.json'),
                      ('runtime_origins_sha256','runtime_origins.json')]:need(sha(RUN/value)==result[key],'runtime receipt changed')
    for w in current['receipts']['winds']:
        blocks=w['occurrence']['blocks']
        need(len(blocks)==12 and w['declared_duration_s']==7200
            and all(float.fromhex(b['shear_velocity_m_s']['hex'])==0 and float.fromhex(b['duration_s']['hex'])==600 for b in blocks),
            'null forcing differs')
    # Native avalanching/creep may redistribute cover and remove water even at
    # zero shear. Record the observed loss/export; do not make zero a new gate.
    baseline=docs['baseline_result'];baseline_proof=docs['baseline_proof']
    need(baseline_proof['completion_verified'] is True and baseline_proof['genuine_original_parent_wait'] is True
        and baseline_proof['evidence']['named']['native']==scope['named']['baseline_result'],'baseline proof/result differ')
    need(baseline_proof['input_manifest_sha256']==scope['named']['baseline_inputs']['sha256'],
         'baseline input proof differs')
    other=native_result(baseline,expected_lock=baseline_proof['source_lock_sha256'],expected_input=scope['named']['baseline_inputs']['sha256'],
        occurrence_checker=checker.occurrence_chain)
    need([str(x) for x in other['total']]==baseline_proof['water_sediment_export_by_class_kg_exact'],
         'authenticated baseline cumulative differs')
    need(result['initial_full_holder_digest']==baseline['initial_full_holder_digest']
        and inputs['genesis']==docs['baseline_inputs']['genesis'] and inputs['controls']==docs['baseline_inputs']['controls'],
         'comparison initial state or physical controls differ')
    need(docs['baseline_versions']==baseline_proof['source_versions'],'baseline source-version receipt differs')
    syrup=result['source_lock']['sources']['syrup']
    for selected in [baseline['source_lock']['sources']['syrup'],
                     docs['baseline_versions']['new_water1_wind2']['syrup'],
                     docs['baseline_versions']['appended_water2']['syrup']]:
        need(all(selected[k]==syrup[k] for k in ['commit','package_sha256']),
             'the claim of matching native water sources is unsupported')
    need(set(inputs['files'])==set(docs['baseline_inputs']['files']),'different case-file census')
    for name,digest in inputs['files'].items():
        if name not in ('scenario.csv','wind_1.yaml','wind_2.yaml','case/wind.yaml'):
            need(docs['baseline_inputs']['files'][name]==digest,'non-forcing physical input differs')
    need(Path(codec.__file__).resolve()==Path(docs['lock']['objects']['masy']['path'])/'source/src/masy/paired_restart.py',
         'owning restart reader imported outside the locked MASY source')
    oldpol=baseline['completion_policy_revision']
    need(oldpol['max_excess_depth_m']==2e-4 and oldpol['prefix_completion_revision']['max_excess_depth_m']==1e-4
        and oldpol['mean_excess_depth_m']==revision['mean_excess_depth_m'],'comparison water completion limits differ')
    rows=[];timings={};root=RUN/'surface_history_LOCAL_ONLY';manifest=read(root/'manifest.json')
    need(sha(root/'manifest.json')==result['movie_history']['manifest_sha256'] and manifest['complete'] is True
        and sha(root/'index.jsonl')==manifest['index_sha256'] and sha(root/'static.npz')==manifest['static_sha256'],
         'native history metadata differs')
    index=[json.loads(s) for s in (root/'index.jsonl').read_text().splitlines()]
    need(len(index)==manifest['frame_count']==result['movie_history']['frame_count']<=2048,'history census differs')
    need(index[0]['phase']=='initial' and index[0]['physical_time_s_hex']==float(0).hex()
        and index[-1]['phase']=='final' and index[-1]['physical_time_s_hex']==result['accepted_events'][-1]['clocks']['end_s_hex'],
        'history excludes true initial or final state')
    with np.load(root/'static.npz',allow_pickle=False) as f:mask,initial=f['active_mask'],f['initial_elevation_m']
    need(mask.dtype==np.bool_ and mask.shape==initial.shape==tuple(manifest['shape'])==(259,202)
        and mask.sum()==46646 and manifest['dx_m']==.25 and manifest['origin']=='lower','wrong footprint/units')
    previous=-math.inf
    for i,row in enumerate(index):
        p=root/row['file'];need(row['index']==i and Path(row['file']).name==row['file'] and p.stat().st_size==row['bytes']<=4 << 20
            and sha(p)==row['sha256'],'history frame changed')
        time=float.fromhex(row['physical_time_s_hex']);need(time>=previous and time==row['physical_time_s'],'history clock/order differs')
        previous=time
        with zipfile.ZipFile(p) as z:need(sorted(x.filename for x in z.infolist())==['elevation_m.npy','water_depth_m.npy']
            and all(x.file_size<=mask.size*8+4096 for x in z.infolist()),'unbounded/unknown native frame arrays')
        with np.load(p,allow_pickle=False) as f:
            z,h=f['elevation_m'],f['water_depth_m']
            need(z.shape==h.shape==mask.shape and z.dtype==h.dtype==np.float64
                and np.isfinite(z[mask]).all() and np.isfinite(h[mask]).all() and (h[mask]>=0).all(),'invalid recorded field')
            if i==0:need(z.tobytes()==initial.tobytes(),'original delta reference differs')
        rows.append(dict(row,source_root=str(root),source_index=i,source_segment='single_native_null_run'))
    for event in (result['accepted_events'][1],result['accepted_events'][3]):
        eid=event['event_id'];start=float.fromhex(event['clocks']['start_s_hex']);end=float.fromhex(event['clocks']['end_s_hex'])
        matching=[x for x in index if x['event_id']==eid]
        a=next(x for x in matching if x['phase']=='water_start')
        b=next(x for x in matching if x['phase']=='boundary')
        rain=[x for x in matching if abs(x['physical_time_s']-(start+600))<1e-6]
        need(rain,'native rain-end frame missing; cannot invent an exact phase timing')
        middle=rain[0];at=(root/a['file']).stat().st_mtime;bt=(root/b['file']).stat().st_mtime;mt=(root/middle['file']).stat().st_mtime
        timings[eid]=dict(native_total_s=end-start,native_rain_s=600.,native_recession_s=end-start-600,
            rain_wall_s=mt-at,recession_wall_s=bt-mt,physical_event_wall_s=bt-at,
            clock_basis='actual native frame UTC/mtime; excludes startup/restore; pauses reported separately',
            frames={k:ref(root/v['file']) for k,v in [('start',a),('rain_end',middle),('end',b)]})
    qualification=('Recorded comparison for the configured experiment, not scientific or causal validation. '
        'Both water events use the same accepted SYRUP release and100um/200um maxima; mean unchanged. '
        'The wind comparison retained original wind1 on its earlier SYRUP/MASY epoch. '
        'Null is a fresh original accounting epoch with native avalanching/creep; no real-wind prefix reused.')
    total_null=sum(current['total'],Fraction());total_wind=sum(other['total'],Fraction())
    need(total_null>0,'cannot calculate a percentage against zero null export')
    comparison=dict(wind_total_kg=float(total_wind),null_total_kg=float(total_null),
        wind_total_exact=str(total_wind),null_total_exact=str(total_null),
        wind_minus_null_kg=float(total_wind-total_null),
        wind_percent_difference_relative_to_null=float((total_wind-total_null)/total_null*100),
        wind_to_null_ratio=float(total_wind/total_null),per_event=[],source_qualification=qualification,
        wind_water_loss_m3=other['loss'],null_water_loss_m3=current['loss'],
        baseline_native=scope['named']['baseline_result'],null_native=scope['named']['result'],each_event_counted_once=True)
    for eid in EVENTS:
        if eid.startswith('water') or any(other['exports'][eid]) or any(current['exports'][eid]):
            comparison['per_event'].append(dict(event_id=eid,wind_export_kg=float(sum(other['exports'][eid],Fraction())),
                null_export_kg=float(sum(current['exports'][eid],Fraction()))))
    proof=dict(completion_verified=True,genuine_original_parent_wait=True,physical_event_ids=EVENTS,
        source_lock_sha256=plan['lock']['sha256'],input_manifest_sha256=plan['input_refs']['full']['sha256'],
        terminal_checkpoint=result['last_checkpoint'],source_versions=result['source_lock']['sources'],
        physical_model_actions=0,spliced_frames=len(rows),water_sediment_export_kg=float(total_null),
        water_sediment_export_by_class_kg_exact=[str(x) for x in current['total']],
        per_event_water_sediment_export_kg={k:[float(x) for x in v] for k,v in current['exports'].items()},
        wind_erosion_loss_m3=current['loss'],native_water_budget=result['water']['native_lifecycle_ledger'],
        native_sediment_budget=result['sediment_budget'],completion_policy=revision,
        no_guard_pauses=not clock['pauses'],original_guard_and_model_absent=True,evidence=scope,
        verification_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    versions=dict(null=result['source_lock']['sources'],wind=docs['baseline_versions'],qualification=qualification)
    history=dict(schema='masy.authenticated_null_wtww_single_history.v1',complete=True,origin='lower',
        dx_m=manifest['dx_m'],shape=manifest['shape'],initial_reference_root=str(root),events=result['accepted_events'],
        history_sources=[dict(root=str(root),manifest=ref(root/'manifest.json'),index=ref(root/'index.jsonl'),static=ref(root/'static.npz'))],
        rows=rows,metadata_only_histories_included=False,source_versions=versions,physical_model_actions=0)
    need(not any(x=='cupy' or x.startswith('cupy.') for x in sys.modules),'host verifier loaded a GPU provider')
    for item in scope['named'].values():need(sha(item['path'])==item['sha256'],'evidence changed during verification')
    publish(OUT/'verified_completion_02_LOCAL_ONLY.json',proof)
    history['completion_proof']=ref(OUT/'verified_completion_02_LOCAL_ONLY.json')
    publish(OUT/'spliced_history_02_LOCAL_ONLY.json',history)
    publish(OUT/'comparison_02_LOCAL_ONLY.json',comparison)
    publish(OUT/'source_versions_02_LOCAL_ONLY.json',versions)
    publish(OUT/'event_timing_details_02_LOCAL_ONLY.json',dict(events=timings,no_guard_pauses=not clock['pauses']))
    with (OUT/'sediment_export_comparison_02_LOCAL_ONLY.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['event_id','wind_export_kg','null_export_kg']);w.writeheader();w.writerows(comparison['per_event'])
        w.writerow(dict(event_id='total',wind_export_kg=float(total_wind),null_export_kg=float(total_null)))
    print(json.dumps(dict(completion_verified=True,frames=len(rows),**{k:comparison[k] for k in
        ['wind_total_kg','null_total_kg','wind_minus_null_kg','wind_percent_difference_relative_to_null']})))


if __name__=='__main__':main()
