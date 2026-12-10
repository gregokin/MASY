"""Read-only native completion and exactly-once water-export comparison.

This reads retained local metadata only; no model/GPU/source/control actions.
"""
from pathlib import Path
from fractions import Fraction
import csv
import datetime
import hashlib
import importlib.util
import json
import math

TASK=Path(__file__).resolve().parent
ROOT=TASK.parent
PAIR=ROOT/'tripled_rain_pair_20261207'
RUN=PAIR/'null_1080/full_01_LOCAL_ONLY'
CONTROL=ROOT/'null_successor_telemetry_20261209'
LOCK=ROOT/'west_east_scenario_20261205/runtime_01/code/triplet_lock.json'
LOCK_SHA='47fc50b75dee91e479dee6cbaf6f0051876ca05fb817c409a8608b6a4f16d2c1'
INPUT_SHA='73474c490e48bdb2ea96ab370c6a90717f1e7c467972651c66c000f424f5badf'
CONFIG_SHA='aa61efe3c3ccceb864ba4150ab304e2908c22eb14ff792fedec5c13646cf0d35'
GUARD=(4056234,'164524824')
MODEL=(4056237,'164524875')
PROFILE='masy.paired_terrain_runner.current_20261203.cuda.v1'
HOLDER='e95e4c2acdb5885ca6a0f04cf39b223eff51747dc5e1ca3fd0b4962ff83de552'
UUID='GPU-b02858c1-29c3-9ea9-33b1-831c33f8cf75'
EVENTS=['wind_1','water_1','wind_2','water_2']


def main():
    path=CONTROL/'control/predecessor.py'
    if hashlib.sha256(path.read_bytes()).hexdigest()!='0a3250470e6c6017eced9d98ce1b9d962f2fa6c7663592f6a52de55e2ada3dc8':
        raise RuntimeError('accepted original-predecessor verifier changed')
    spec=importlib.util.spec_from_file_location('tripled_pair_original_native_verifier',path)
    p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
    a_proof=p.verify()  # Recheck A's effective guard AND original genuine parent.
    vendor=p.pinned(ROOT/'tripled_rain_pair_20261207/reference/serial_controller.py',
        '6765413ec82b583ccd904a823702409d82865ea5ae9118c97e1df3595e2f80a6','tripled_pair_common_checks')
    require=p.require
    g=p.document(CONTROL/'guard_exit_LOCAL_ONLY.json')
    b=p.document(RUN/'model/result.json')
    original=p.document(RUN/'exit.json');launch=p.document(RUN/'launch.json')
    problems=vendor.guard_receipt_problems(g,guard=GUARD,model=MODEL,run_dir=str(RUN),guard_event_ids=EVENTS,
        gpu_uuid=UUID,mode='spawn',policy=p.LIMITS,guard_config_sha256=CONFIG_SHA)
    problems+=vendor.native_result_problems(b,lock_sha256=LOCK_SHA,input_sha256=INPUT_SHA,
        covers_full_prefix=True,profile=PROFILE,scenario_kind='null',holder_digest=HOLDER,full_history=True)
    require(not problems,'; '.join(problems))
    require(not (RUN/'model/failure.json').exists() and not g['errors'],'native/monitor error present')
    require(p.sha(LOCK)==LOCK_SHA and p.sha(CONTROL/'guard_config_LOCAL_ONLY.json')==CONFIG_SHA,'source/config changed')
    for name,digest in p.document(CONTROL/'guard_config_LOCAL_ONLY.json')['expected_sha256'].items():
        require(p.sha(name)==digest,'pinned source/evidence changed: '+name)
    require(g['policy']['telemetry_recovery']==p.POLICY,'monitoring policy differs')
    r=g['reaping']
    require(r.get('method')=='supervisor_popen_wait' and r.get('verified') is True
        and r.get('model_process_absent_after') is True and type(r.get('exit_code')) is int and r['exit_code']==0,
        'the original Popen parent did not genuinely reap the model')
    require((launch['pid'],str(launch['start_ticks']))==MODEL
        and (original['pid'],str(original['start_ticks']))==MODEL
        and original['reaped'] is True and type(original['exit_code']) is int and original['exit_code']==0
        and original.get('termination_reason') is None and launch['config_sha256']==CONFIG_SHA
        and original['config_sha256']==CONFIG_SHA and original['physical_uuid']==UUID,'original launch/wait mismatch')
    require(not p.present(GUARD) and not p.present(MODEL),'bound process remains present, including zombie')
    clock=g['event_clock'];resources=g['resources']
    require(clock['accepted_prefix']==EVENTS and clock['resolved'] is True and clock['expired'] is False
        and clock['paused'] is False and not clock['flags'] and clock['frozen_at_process_exit'] is True
        and clock['finalization_charged_to_last_event'] is True
        and 0<=clock['elapsed_active_s']<=p.LIMITS['event_wall_s'],'invalid final per-event clock')
    require([e['event_id'] for e in clock['completed']]==EVENTS
        and all(0<=e['active_wall_s']<=p.LIMITS['event_wall_s'] for e in clock['completed']),'event budget exceeded')
    require(resources['peak_rss_bytes']<=p.LIMITS['rss_limit_bytes']
        and resources['peak_driver_device_bytes']<=p.LIMITS['driver_device_limit_mib']*(1<<20)
        and resources['cpu']['used_s']<=p.LIMITS['aggregate_cpu_soft_s']
        and max(resources['logs'].values())<=p.LIMITS['per_log_limit_bytes'],'resource budget exceeded')
    previous=Fraction(0)
    for event in b['accepted_events']:
        c=event['clocks'];start=Fraction(float.fromhex(c['start_s_hex']));end=Fraction(float.fromhex(c['end_s_hex']))
        require(start==previous and end>=start and Fraction(c['realized_elapsed_s'])==end-start,'clock gap/replay')
        previous=end
    proof=dict(completion_verified=True,genuine_parent_wait=True,genuine_original_parent_wait=True,
        run_dir=str(RUN),guard=dict(zip(('pid','start_ticks'),GUARD)),model=dict(zip(('pid','start_ticks'),MODEL)),
        model_and_guard_absent=True,lock_sha256=LOCK_SHA,inputs_sha256=INPUT_SHA,initial_holder_digest_sha256=HOLDER,
        receipts={str(q):p.sha(q) for q in (CONTROL/'guard_exit_LOCAL_ONLY.json',RUN/'model/result.json',RUN/'launch.json',RUN/'exit.json')},
        per_event_budget_s=p.LIMITS['event_wall_s'],event_active_wall_s={e['event_id']:e['active_wall_s'] for e in clock['completed']},
        reaping_method=r['method'],utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        model_actions=0,physical_complete=True)
    a=p.document(PAIR/'wind_1080/full_01_LOCAL_ONLY/model/result.json')
    require(a['source_lock']==b['source_lock'] and a['versions']==b['versions'],'source/runtime version difference needs qualification')
    require(a['initial_full_holder_digest']==b['initial_full_holder_digest'],'different initial landscape')
    scenarios={};per_event={}
    for name,n in [('wind_1080',a),('null_1080',b)]:
        require(n['restart_epoch']==dict(kind='original',prefix_accounting_complete=True),'nonoriginal accounting epoch')
        occurrences=n['water']['occurrences'];require([x['event_id'] for x in occurrences]==['water_1','water_2'],'water replay/omission')
        totals=[Fraction(0)]*len(n['water']['cumulative']['sediment_export_by_class_kg'])
        rows=[]
        for o in occurrences:
            audit=o['native_audit'];w=audit['water'];s=audit['sediment']
            require(o['kind']=='storm' and o['role_after']=='boundary' and audit['quiet']['ready'] is True,'unfinished native water')
            require(float.fromhex(o['rain_end_s_hex'])-float.fromhex(o['clocks']['start_s_hex'])==600.
                and float.fromhex(o['clocks']['end_s_hex'])>=float.fromhex(o['rain_end_s_hex']),'rain truncated')
            require(w['closes'] is True and abs(w['global_residual_m3'])<=w['global_bound_m3']
                and w['max_cell_residual_m3']<=w['cell_bound_m3'],'native water budget outside bound')
            require(s['closes'] is True and all(abs(v)<=s['class_closure_bound_kg'] for v in s['class_closure_residual_kg'])
                and all(v==0 for v in s['mobile_kg']),'native sediment unsettled/outside bound')
            values=[Fraction(x) for x in o['sediment_export_by_class_kg']]
            native=[Fraction(x)+Fraction(y) for x,y in zip(s['export_wet_kg'],s['export_splash_kg'])]
            require(values==native,'wrapper export differs from actual native boundary ledger')
            require([float(x) for x in values]==n['water']['per_event'][o['event_id']]['sediment_export_by_class_kg'],'per-event export differs')
            totals=[x+y for x,y in zip(totals,values)]
            rows.append(dict(event_id=o['event_id'],sediment_export_kg=float(sum(values)),sediment_export_kg_exact=str(sum(values))))
        cum=n['water']['cumulative']
        require(totals==[Fraction(x) for x in cum['sediment_export_by_class_kg_exact']]
            and [float(x) for x in totals]==cum['sediment_export_by_class_kg'],'cumulative export double counted or omitted')
        ledger=n['water']['native_lifecycle_ledger']
        require(abs(ledger['residual_m3'])<=ledger['residual_bound_m3'] and n['water_reset'] is False,'lifetime water not closed')
        require(n['sediment_budget']['closes_within_native_bounds'] is True and n['sediment_budget']['covers_full_prefix'] is True,'full sediment budget missing')
        total=sum(totals,Fraction(0));scenarios[name]=dict(total_kg=float(total),total_kg_exact=str(total),rows=rows)
        per_event[name]={x['event_id']:Fraction(x['sediment_export_kg_exact']) for x in rows}
    total_a=Fraction(scenarios['wind_1080']['total_kg_exact']);total_b=Fraction(scenarios['null_1080']['total_kg_exact'])
    difference=total_a-total_b;percent=difference/total_b*100
    report=dict(verified=True,scenarios=scenarios,difference_kg=float(difference),difference_kg_exact=str(difference),
        percent_relative_to_null=float(percent),same_native_and_wrapper_source_versions=True,source_lock_sha256=LOCK_SHA,
        source_versions=a['source_lock']['sources'],same_runtime_versions=a['versions'],same_initial_holder_digest=HOLDER,
        rain_intensity_mm_h=1080,rain_duration_s=600,original_full_prefix_each_occurrence_once=True,
        no_inventory_estimate_or_epoch_splice=True,scientific_validation_claimed=False,
        mass_authority='actual native export_wet_kg+export_splash_kg by class; two storms once each',
        predecessor_reverified=a_proof['completion_verified'],completion_proof=proof,
        retained_assumptions=['dry wind over actual retained water','fixed exterior elevations and close-only uphill outlets'],
        exclusion='separate 5cm GPU0 net-erosion-water-loss run is not included')
    for filename,data in [('completion_verified_LOCAL_ONLY.json',proof),('comparison_LOCAL_ONLY.json',report)]:
        with (TASK/filename).open('x') as out:json.dump(data,out,indent=2,allow_nan=False);out.write('\n')
    with (TASK/'comparison_LOCAL_ONLY.csv').open('x',newline='') as out:
        writer=csv.writer(out);writer.writerow(['event','wind_water_wind_water_kg','null_water_null_water_kg','difference_kg'])
        for event in ['water_1','water_2']:
            x,y=per_event['wind_1080'][event],per_event['null_1080'][event];writer.writerow([event,float(x),float(y),float(x-y)])
        writer.writerow(['total',float(total_a),float(total_b),float(difference)])
    text=f'''Tripled-rain pair completed: water-exported sediment\n\n| Event | Wind-water-wind-water (kg) | Null-water-null-water (kg) | Difference (kg) |\n|---|---:|---:|---:|\n'''
    for event in ['water_1','water_2']:
        x,y=per_event['wind_1080'][event],per_event['null_1080'][event];text+=f'| {event} | {float(x):.6f} | {float(y):.6f} | {float(x-y):+.6f} |\n'
    text+=f'| Total | {float(total_a):.6f} | {float(total_b):.6f} | {float(difference):+.6f} |\n\nWind case exported {float(percent):.4f}% more water-borne sediment in this pair. Both use the same47fc50b7 source lock (MAPLEcac231e/SYRUP14e3c3e/MASY85e7247), runtime versions and initial landscape. Two600s1080mm/h storms per scenario. Native audits counted once; no accounting-epoch splice or inventory estimate. This is one exploratory comparison, not scientific validation. Existing wind-moisture and outlet approximations retained. The separately running5cm loss experiment is excluded.\n'
    (TASK/'comparison_LOCAL_ONLY.md').write_text(text)
    print(json.dumps(dict(completion_verified=True,wind_export_kg=float(total_a),null_export_kg=float(total_b),difference_kg=float(difference),percent_more=float(percent),same_source=True)))


if __name__=='__main__':main()
