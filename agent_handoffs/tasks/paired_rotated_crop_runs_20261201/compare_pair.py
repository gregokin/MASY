"""Compare actual complete native water exports; never infer from surface loss."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math


def read(path):
    p=Path(path)
    if p.is_symlink() or not p.is_file() or p.stat().st_size>16<<20:
        raise ValueError('bounded regular native result required')
    raw=p.read_bytes();r=json.loads(raw)
    if (r.get('complete') is not True or r.get('physical_complete') is not True
            or r.get('movie_history_complete') is not True or len(r['accepted_events'])!=4
            or r['sediment_budget']['closes_within_native_bounds'] is not True):
        raise ValueError('each scenario must be physically complete with closed native budgets and movie history')
    if any(r.get(k) is not False for k in ('plants','evapotranspiration','daily_hydrology','water_reset')):
        raise ValueError('unexpected biological, daily or water-reset operation')
    for occ in r['water']['occurrences']:
        if (occ['native_audit']['water']['closes'] is not True
                or occ['native_audit']['sediment']['closes'] is not True):
            raise ValueError('an actual water occurrence did not close')
    return r,dict(path=str(p.resolve()),sha256=hashlib.sha256(raw).hexdigest())


def exported(r,event_ids):
    values=[]
    for occ in r['water']['occurrences']:
        if occ['event_id'] in event_ids:
            values.extend(occ['sediment_export_by_class_kg'])
    value=math.fsum(values)
    if not math.isfinite(value) or value<0:
        raise ValueError('invalid native water sediment export')
    return value


def main():
    p=argparse.ArgumentParser();p.add_argument('wind_result');p.add_argument('null_result');p.add_argument('--output',required=True)
    a=p.parse_args();w,wr=read(a.wind_result);n,nr=read(a.null_result)
    if w['scenario_kind']!='wind' or n['scenario_kind']!='null':
        raise ValueError('wind and null results supplied in the wrong order')
    if (w['initial_full_holder_digest']!=n['initial_full_holder_digest']
            or w['genesis']['manifest_sha256']!=n['genesis']['manifest_sha256']
            or w['source_lock']['lock_sha256']!=n['source_lock']['lock_sha256']
            or any(w['fixed_outlets'][key]!=n['fixed_outlets'][key] for key in (
                'identity_sha256','initial_identity_sha256','initial_topology_sha256'))):
        raise ValueError('the scenarios did not share the exact initial state/source/boundary frontier')
    if any(float(x)!=0 for r in (w,n) for x in r['wind']['cumulative']['boundary_export_by_class_kg']):
        raise ValueError('a periodic wind exported sediment; inspect the native boundary implementation')
    out=Path(a.output);out.mkdir(exist_ok=False)
    rows=[]
    for label,ids in [('water_1',['water_1']),('water_2',['water_2']),
                      ('wind_handoff_recessions',['wind_1','wind_2']),('total',['water_1','water_2','wind_1','wind_2'])]:
        wm,nm=exported(w,ids),exported(n,ids)
        rows.append(dict(period=label,wind_water_export_kg=wm,null_water_export_kg=nm,
                         difference_kg=wm-nm,ratio=None if nm==0 else wm/nm))
    total=rows[-1]
    for result,computed in [(w,total['wind_water_export_kg']),(n,total['null_water_export_kg'])]:
        expected=math.fsum(result['water']['cumulative']['sediment_export_by_class_kg'])
        if abs(expected-computed)>8*math.ulp(max(abs(expected),abs(computed),1.)):
            raise ValueError('water export total disagrees with the actual occurrence receipts')
    with (out/'water_sediment_export_comparison.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    record=dict(schema='masy.paired_water_export_comparison.v1',units='kg',sources=dict(wind=wr,null=nr),
        rows=rows,wind_increased_export=total['difference_kg']>0,
        export_definition='Actual native SYRUP wet plus splash boundary export, including every physical recession; direct splash was disabled.',
        same_native_genesis=True,same_source_lock=True,same_initial_exterior_faces=True,
        approximations=['Wind assumes dry soil and ignores moisture suppression while preserving actual water.',
                        'Fixed local downhill exterior continuation; close uphill faces only at water boundaries, never reopen.'],
        wind_final_outlets=w['fixed_outlets']['final_outlets'],null_final_outlets=n['fixed_outlets']['final_outlets'],
        scientific_validation_claimed=False)
    (out/'comparison.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record),flush=True)


if __name__=='__main__':main()
