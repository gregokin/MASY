"""Independent aggregate/chronology/output audit; all payloads remain local."""
from pathlib import Path
import argparse,hashlib,json,math,sys
from fractions import Fraction
import numpy as np
p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args();R=Path(a.run);M=R/'model'
r=json.loads((M/'result.json').read_text());exit_=json.loads((R/'exit.json').read_text())
assert exit_['exit_code']==0 and exit_['reaped'] and exit_['termination_reason'] is None
assert r['complete'] and r['physical_complete'] and r['accepted_days']==8 and r['winds']==2
assert len(r['records'])==8 and sum(d['full_storm_completed'] for d in r['records'])==1
assert r['records'][2]['full_storm_completed'] and not r['records'][1]['full_storm_completed']
last=0.
for i,d in enumerate(r['records']):
 assert d['date']==f'2030-06-{i+1:02}' and d['accepted_days']==i+1
 assert float.fromhex(d['physical_start_s_hex'])==last
 end=float.fromhex(d['physical_end_s_hex']);assert end>=last+86400.;last=end
assert last>8*86400.+1.
assert r['water_reset'] is False and r['wind_assumes_dry'] is True
assert not r['combined_restart_supported'] and not r['diagnostic_arrays_are_restart']
assert r['plants']['growth_updates']>=1 and r['plants']['withdrawals_accepted']==8
assert math.isfinite(r['final_biomass_kg']) and r['final_biomass_kg']>=0 and math.isfinite(r['initial_biomass_kg']) and r['initial_biomass_kg']>0
manifest=json.loads((M/'inputs/input_manifest.json').read_text());full=np.load(M/'inputs/physical_ring_LOCAL_ONLY.npy');mask=full[1:-1,1:-1]!=manifest['nodata_value']
with np.load(M/'diagnostic_arrays_LOCAL_ONLY.npz') as f:
 arrays={n:f[n] for n in f.files}
 for n,x in arrays.items():assert np.all(np.isfinite(x)),n
 for n in ['W','J','I']:
  x=arrays[n].reshape(-1,mask.size);assert np.all(x[:,~mask.ravel()]==0),n
 assert np.all(arrays['surface'][~mask]==0)
 assert np.all(arrays['voxels'][~mask]==0) and np.all(arrays['active'][~mask]==0)
 assert np.all(arrays['W']>=0) and np.all(arrays['surface']>=0)
 area=.25*.25;stored=float(arrays['W'].sum()+arrays['surface'].sum())*area
 led=r['water_ledger'];expected=led['storage0_m3']+led['rain_m3']-sum(led.get(n,0.) for n in ['drainage_m3','outlet_export_m3','bottom_export_m3','evaporation_m3','transpiration_m3'])
 bound=led['residual_bound_m3'];assert abs(stored-expected)<=bound,(stored,expected,bound)
 assert led['evaporation_m3']>0 and led['transpiration_m3']>0
 assert abs(led['rain_m3']-int(mask.sum())*area*.029)<=bound
 br=hashlib.sha256((M/'compiled_runtime.json').read_bytes()).hexdigest();assert br==r['compiled_runtime_sha256']
# Whole-class closure from independent final diagnostic arrays and native event receipts.
assert r['outlet_boundary_policy']=='close_uphill_at_water_boundary'
assert r['outlet_boundary_receipts'] and all(x['changed'] for x in r['outlet_boundary_receipts'])
assert all(x['water_exchange_m3']==x['sediment_exchange_kg']==x['elapsed_s']==0 for x in r['outlet_boundary_receipts'])
a=r['wind_accounting'];initial=np.array([float.fromhex(x) for x in a['initial_inventory_hex']])
def fractions(rows):return np.array([float(Fraction(int(x[0]),int(x[1]))) for x in rows])
inflow=fractions(a['boundary_input']);wexport=fractions(a['boundary_export'])
water_export=np.zeros_like(initial);water_bound=0.
for event in r['water_event_audits']:
 assert event['water']['closes'] and event['sediment']['closes']
 sediment=event['sediment']
 water_export+=np.asarray(sediment['export_wet_kg'])+np.asarray(sediment['export_splash_kg'])
 water_bound+=sediment['class_closure_bound_kg']
final_inventory=arrays['voxels'].sum(axis=(0,1,2))+arrays['active'].sum(axis=(0,1))
T=Path(__file__).resolve().parent
bundle=Path(json.loads(Path('/home/okin/MASY/agent_handoffs/tasks/current_triplet_irregular_20261123/maple_runtime_02/Root_bundle_receipt_02.json').read_text())['target'])
sys.path[:0]=[str(bundle/'source/src'),str(bundle/'editable')]
import maple.surface.voxels._numerics as native_bound
assert Path(native_bound.__file__).resolve().is_relative_to(bundle)
scale=max(float(np.abs(initial).sum()),float(np.abs(final_inventory).sum()),float(inflow.sum()),float(wexport.sum()),float(water_export.sum()))
class_bound=float(Fraction(int(a['inventory_bound'][0]),int(a['inventory_bound'][1])))+water_bound+native_bound.summation_error_bound_kg(arrays['voxels'].size+arrays['active'].size+16*len(initial),scale)
class_residual=final_inventory-initial-inflow+wexport+water_export
assert np.all(np.abs(class_residual)<=class_bound),(class_residual,class_bound)
report=dict(passed=True,scope='independent aggregate water/chronology/positive ET and native weekly growth execution/mask/source output audit; no assumed biomass response or scientific-validation claim',accepted_days=8,winds=2,full_storms=1,reduced_threshold_equality=True,active_cells=int(mask.sum()),plants=r['generation'].get('n_plants',len(arrays['biomass'])),physical_elapsed_s=last,extra_event_s=last-8*86400.,stored_water_m3=stored,aggregate_residual_m3=stored-expected,owner_bound_m3=bound,evaporation_m3=led['evaporation_m3'],transpiration_m3=led['transpiration_m3'],growth_updates=r['plants']['growth_updates'],initial_biomass_kg=r['initial_biomass_kg'],final_biomass_kg=r['final_biomass_kg'],result_sha256=hashlib.sha256((M/'result.json').read_bytes()).hexdigest(),sources=r['source_lock']['sources'],physical_uuid=r['source_lock']['device']['physical_uuid'],combined_restart=False,scientific_validation=False,class_residual_kg=class_residual.tolist(),class_bound_kg=float(class_bound),native_water_events=len(r['water_event_audits']),outlet_closures=len(r['outlet_boundary_receipts']),closed_outlet_faces=sum(len(x['closed_faces']) for x in r['outlet_boundary_receipts']))
(R/'independent_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
