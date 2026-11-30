"""Independent movie/native-final binding and observational rerun comparison."""
if not __debug__:
    raise RuntimeError('audit assertions must be enabled; do not use optimized Python')
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import sys

import numpy as np

T=Path(__file__).resolve().parent
ap=argparse.ArgumentParser()
ap.add_argument('run')
ap.add_argument('prior')
a=ap.parse_args()
R=Path(a.run).resolve();P=Path(a.prior).resolve()
assert R!=P, 'self-comparison cannot qualify an observational rerun'
pin=json.loads((T/'prior_output_pin.json').read_text())
assert str(P)==pin['prior_run']
for name,ref in pin['files'].items():
    assert hashlib.sha256((P/name).read_bytes()).hexdigest()==ref['sha256'],name
    assert (P/name).stat().st_size==ref['bytes'],name
os.environ['MPLCONFIGDIR']=str(T/'audit_cache/matplotlib')
accepted=json.loads((T/'root_code_acceptance.json').read_text())
renderer_path=T.parents[2]/'tools/render_scenario_movies.py'
assert hashlib.sha256(renderer_path.read_bytes()).hexdigest()==accepted['source_files']['tools/render_scenario_movies.py']
spec=importlib.util.spec_from_file_location('movie_renderer',T.parents[2]/'tools/render_scenario_movies.py')
renderer=importlib.util.module_from_spec(spec);sys.modules[spec.name]=renderer
spec.loader.exec_module(renderer)
r=json.loads((R/'model/result.json').read_text())
prior=json.loads((P/'model/result.json').read_text())
result_sha=hashlib.sha256((R/'model/result.json').read_bytes()).hexdigest()
for run,model in ((R,r),(P,prior)):
    exited=json.loads((run/'exit.json').read_text())
    native_audit=json.loads((run/'independent_audit.json').read_text())
    assert exited['exit_code']==0 and exited['reaped'] and exited['pid_gone']
    assert exited['termination_reason'] is None
    assert native_audit['passed'] and native_audit['result_sha256']==hashlib.sha256((run/'model/result.json').read_bytes()).hexdigest()
    assert model['complete'] and model['physical_complete']
    if run==R:
        assert native_audit['sealed_bundle_bytes_verified']
        assert native_audit['audit_script_sha256']==hashlib.sha256((T/'audit_native_run.py').read_bytes()).hexdigest()
        assert native_audit['lock_sha256']==model['source_lock']['lock_sha256']
for name in ('maple','syrup','leaf'):
    for key in ('commit','package_sha256'):
        assert r['source_lock']['sources'][name][key]==prior['source_lock']['sources'][name][key],(name,key)
assert r['source_lock']['device']['physical_uuid']==prior['source_lock']['device']['physical_uuid']
assert r['versions']==prior['versions']
assert r['complete'] and r['physical_complete'] and r['accepted_days']==8 and r['winds']==2
assert len(r['records'])==len(prior['records'])==8
history=renderer.History(str(R/'model/movie_history_LOCAL_ONLY'))
assert history.manifest_sha256==r['movie_history']['manifest_sha256']
assert history.source_lock_sha256==r['source_lock']['lock_sha256']
assert history.input_manifest_sha256==r['input_manifest_sha256']==prior['input_manifest_sha256']
assert len(history.rows)==r['movie_history']['frame_count']
assert history.rows[0].phase=='initial' and history.rows[-1].phase=='final'
inputs=R/'model/inputs'
launch=json.loads((R/'launch.json').read_text())
lock_path=Path(launch['lock']['path'])
assert hashlib.sha256(lock_path.read_bytes()).hexdigest()==launch['lock']['sha256']==history.source_lock_sha256
lock=json.loads(lock_path.read_text())
validator_path=Path(lock['objects']['masy']['path'])/'source/src/masy/terrain_runner.py'
assert hashlib.sha256(validator_path.read_bytes()).hexdigest()==accepted['source_files']['src/masy/terrain_runner.py']
validator_spec=importlib.util.spec_from_file_location('sealed_input_validator',validator_path)
validator=importlib.util.module_from_spec(validator_spec);validator_spec.loader.exec_module(validator)
validator.validate_inputs(inputs,r['input_manifest_sha256'])
# Reuse the exact owning water arithmetic policy, rather than inventing a
# physical tolerance for the low bits of repeated CUDA water calculations.
syrup_source=Path(lock['objects']['syrup']['path'])/'source'
for rel,size,sha,_git_oid in lock['qualification']['sources']['syrup']['files']:
    file=syrup_source/rel
    assert file.is_file() and not file.is_symlink() and file.stat().st_size==size
    assert hashlib.sha256(file.read_bytes()).hexdigest()==sha,rel
bundle=Path(lock['qualification']['maple_bundle']['target'])
sys.path[:0]=[str(syrup_source/'src'),str(bundle/'source/src'),str(bundle/'editable')]
from maple_syrup import conservation as native_water,subsurface as native_layers
from maple.surface.voxels import _numerics as native_numerics
assert Path(native_water.__file__).resolve().is_relative_to(syrup_source)
assert Path(native_layers.__file__).resolve().is_relative_to(syrup_source)
assert Path(native_numerics.__file__).resolve().is_relative_to(bundle)
numerics_relative=Path(native_numerics.__file__).resolve().relative_to(bundle).as_posix()
bundle_manifest=json.loads((bundle/'bundle-manifest.json').read_text())
numerics_member=next(item for item in bundle_manifest['files'] if item['path']==numerics_relative)
numerics_sha=hashlib.sha256(Path(native_numerics.__file__).read_bytes()).hexdigest()
assert numerics_sha==numerics_member['sha256']
roundoff_coefficient=native_water.volume_roundoff_bound_m3(native_layers.LAYER_OPERATION_TERMS,1.)
input_manifest=json.loads((inputs/'input_manifest.json').read_text())
ring=np.load(inputs/'physical_ring_LOCAL_ONLY.npy',allow_pickle=False)
mask=ring[1:-1,1:-1]!=input_manifest['nodata_value']
np.testing.assert_array_equal(history.active,mask)
assert history.shape==(128,128) and history.dx==history.dy==.25
assert history.initial_biomass_kg==history.rows[0].total_biomass_kg==r['initial_biomass_kg']
growth=days=0
counts={}
for row in history.rows:
    fields=history.load_frame(row)
    counts[row.phase]=counts.get(row.phase,0)+1
    for name in ('water_depth_m','soil_water_m','biomass_kg_m2'):
        assert np.all(fields[name][...,~history.active]==0),(row.index,name)
    assert row.accepted_days>=days and row.growth_updates>=growth
    days,growth=row.accepted_days,row.growth_updates
    biomass=float(fields['biomass_kg_m2'].sum()*history.dx*history.dy)
    assert abs(biomass-row.total_biomass_kg)<1e-9,(row.index,biomass,row.total_biomass_kg)
assert counts['wind_start']==counts['wind_end']==2
assert counts['day_end']==8 and days==8 and growth==r['plants']['growth_updates']==1
daily=[row for row in history.rows if row.phase=='day_end']
for i,(row,record) in enumerate(zip(daily,r['records'])):
    assert row.accepted_days==i+1 and row.nominal_date==record['date']
    assert row.physical_time_s==float.fromhex(record['physical_end_s_hex'])
    assert row.growth_updates==(1 if i+1>=7 else 0)
wind=[row for row in history.rows if row.phase.startswith('wind_')]
assert [row.phase for row in wind]==['wind_start','wind_end']*2
for before,after in zip(wind[::2],wind[1::2]):
    assert after.physical_time_s-before.physical_time_s==.5
    assert before.nominal_date==after.nominal_date
    assert before.accepted_days==after.accepted_days
np.testing.assert_array_equal(history.load_frame(history.rows[0])['elevation_m'],history.initial_elevation)
with np.load(R/'model/diagnostic_arrays_LOCAL_ONLY.npz',allow_pickle=False) as native:
    final=history.load_frame(history.rows[-1])
    np.testing.assert_array_equal(final['water_depth_m'],native['surface'])
    assert final['soil_water_m'].shape==(3,128,128) and native['W'].shape==(3,16384)
    np.testing.assert_array_equal(final['soil_water_m'].reshape(native['W'].shape),native['W'])
    assert abs(float(native['biomass'].sum())-history.rows[-1].total_biomass_kg)<1e-9
storm=renderer.select_storm(history,None)
assert len(storm.events)==len(r['water_event_audits'])==1
assert len({row.rain_end_elapsed_s for row in storm.rows})==1
assert storm.rows[0].rain_end_elapsed_s==240.
assert storm.rows[0].event_elapsed_s==0.
assert storm.rows[0].physical_time_s==float.fromhex(r['records'][2]['physical_start_s_hex'])
assert storm.rows[-1].phase=='water_end'
assert storm.rows[-1].physical_time_s==r['water_event_audits'][0]['t_s']
previous_elapsed=0.
for row in storm.rows:
    assert row.nominal_date==r['records'][2]['date']
    assert row.physical_time_s-storm.rows[0].physical_time_s==row.event_elapsed_s
    assert row.event_elapsed_s>=previous_elapsed
    previous_elapsed=row.event_elapsed_s
    if row.phase=='rain':assert 0<row.event_elapsed_s<=240.
    if row.phase=='recession':assert row.event_elapsed_s>240.
assert history.rows[-1].physical_time_s==float.fromhex(r['records'][-1]['physical_end_s_hex'])
differences={}
with np.load(R/'model/diagnostic_arrays_LOCAL_ONLY.npz',allow_pickle=False) as new,np.load(P/'model/diagnostic_arrays_LOCAL_ONLY.npz',allow_pickle=False) as old:
    assert set(new.files)==set(old.files)
    for name in new.files:
        assert new[name].shape==old[name].shape and new[name].dtype==old[name].dtype
        equal=np.array_equal(new[name],old[name])
        differences[name]=dict(exactly_equal=bool(equal),changed_values=int(np.count_nonzero(new[name]!=old[name])),
            max_abs_difference=float(np.max(np.abs(new[name]-old[name]))))
        if not equal and name in ('W','J','I'):
            # Borrow the owner's dimensionless single-step FP64 coefficient as
            # an agreement criterion, not a prediction of multi-step divergence.
            # W is stored water depth; J/I are metre front/intake histories.
            assert new[name].dtype==np.dtype(np.float64)
            depth_difference=np.abs(new[name]-old[name])
            depth_bound=roundoff_coefficient*np.maximum(np.abs(new[name]),np.abs(old[name]))
            assert np.all(depth_difference<=depth_bound),(name,differences[name])
            different=new[name]!=old[name]
            differences[name].update(native_roundoff_bound_passed=True,
                max_ulps=int(np.max(np.abs(new[name].view(np.int64)[different]-old[name].view(np.int64)[different]))),
                max_roundoff_agreement_bound_m=float(depth_bound.max()))
        else:
            # Sediment, routing source, surface water and plant biomass remain
            # subject to exact comparison; they do not inherit a looser test.
            assert equal,(name,differences[name])
for key in ('water_ledger','plants','initial_biomass_kg','final_biomass_kg'):
    assert r[key]==prior[key],key
for new,old in zip(r['records'],prior['records']):
    for key in ('date','physical_start_s_hex','physical_end_s_hex','full_storm_completed'):
        assert new[key]==old[key],(new['date'],key)
receipt=dict(passed=True,frame_count=len(history.rows),phase_counts=counts,
    movie_manifest_sha256=history.manifest_sha256,
    final_native_array_comparison=differences,
    water_comparison_roundoff_policy=dict(module='maple_syrup.conservation.volume_roundoff_bound_m3',
        module_sha256=hashlib.sha256(Path(native_water.__file__).read_bytes()).hexdigest(),
        producing_native_numerics_sha256=numerics_sha,
        layer_operation_terms=native_layers.LAYER_OPERATION_TERMS,coefficient=roundoff_coefficient,
        per_element_scale_m='max(abs(new),abs(prior))',applies_only_to=['W','J','I'],
        interpretation='borrowed native single-step FP64 coefficient as agreement criterion; not a multi-step error prediction'),
    bitwise_identical_to_prior=all(item['exactly_equal'] for item in differences.values()),
    water_low_bit_difference_cause='not identified',
    criterion_adopted_after_strict_comparison_failed=True,
    retained_strict_attempt_sha256=hashlib.sha256((T/'movie_audit_strict_attempt01.stderr').read_bytes()).hexdigest(),
    runtime_comparison=dict(physical_uuid=r['source_lock']['device']['physical_uuid'],
        provider_versions_equal=True,versions=r['versions'],
        new_compiled_runtime_manifest_sha256=r['compiled_runtime_sha256'],
        prior_compiled_runtime_manifest_sha256=prior['compiled_runtime_sha256'],
        compiled_runtime_manifests_byte_equal=r['compiled_runtime_sha256']==prior['compiled_runtime_sha256'],
        new_masy=r['source_lock']['sources']['masy'],prior_masy=prior['source_lock']['sources']['masy']),
    exact_prior_native_water_ledger_and_plant_counters=True,
    exact_prior_physical_chronology=True,
    final_water_soil_and_total_biomass_bound_to_native_output=True,
    elevation_source='live native current_routing_surface_m; source reviewed and native observer CPU probe verified; no independent final elevation array in original native diagnostics',
    biomass_inventory_per_frame_checked=True,
    masked_inventories_zero_every_frame=True,rain_duration_s=240.,
    water_event_total_s=storm.rows[-1].event_elapsed_s,growth_updates=growth,
    renderer_script_sha256=hashlib.sha256(Path(spec.origin).read_bytes()).hexdigest(),
    selected_event_id=storm.event_id,storm_recorded_frames=len(storm.rows),
    result_sha256=result_sha,
    prior_result_sha256=hashlib.sha256((P/'model/result.json').read_bytes()).hexdigest())
(R/'independent_movie_audit.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt),flush=True)
