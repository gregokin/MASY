"""Root real-native acceptance checks of Claude's source-only helper."""
from pathlib import Path
import dataclasses
import importlib.util
import json
import shutil
import sys
import numpy as np
import tifffile
import yaml

T=Path(__file__).resolve().parent
O=T.parent/'current_triplet_irregular_20261123'
B=Path(json.loads((O/'maple_runtime_02/Root_bundle_receipt_02.json').read_text())['target'])
sys.path[:0]=[str(B/'source/src'),str(B/'editable')]
spec=importlib.util.spec_from_file_location('relaxation_candidate',T/'relax_author/output/avalanche_initialization.py')
ai=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ai;spec.loader.exec_module(ai)
from maple.experiment.orchestrator import compile_case_package
from maple.surface.avalanche.solver import avalanche_to_stability
from maple.core.types.topographic_commit import committed_elevation_m

R=T/('relaxation_check_'+(sys.argv[1] if len(sys.argv)>1 else '01')+'_LOCAL_ONLY');R.mkdir()
C=R/'case';(C/'source').mkdir(parents=True)
cfg=yaml.safe_load((T/'inputs_LOCAL_ONLY/initial_case/case.yaml').read_text())
cfg['run_name']='small_native_relaxation_check';cfg['geometry'].update(nx=7,ny=7)
cfg['topography'].update(nz=20,extra_top_layers=4)
cfg['topography']['perturbation']['correlation_length_m']=.25
z=np.full((7,7),.6);z[3,3]=1.2;mask=np.ones((7,7),bool);mask[0,0]=mask[1,0]=False
base=np.zeros((7,7))
for name,values in [('surface',np.where(mask,z,-32767)),('base',np.where(mask,base,-32767))]:
    with (C/f'source/{name}.asc').open('x') as f:
        f.write('ncols 7\nnrows 7\nxllcorner 0\nyllcorner 0\ncellsize .25\nNODATA_value -32767\n')
        np.savetxt(f,values,fmt='%.17g')
model=yaml.safe_load((T/'inputs_LOCAL_ONLY/initial_case/model.yaml').read_text())
model['execution']={'backend':'numpy'};model['particle_transport']['max_active_cohorts']=512
for name,obj in [('case',cfg),('model',model)]: (C/f'{name}.yaml').write_text(yaml.safe_dump(obj,sort_keys=False))
for name in ('wind.yaml','slope.yaml'):shutil.copyfile(T/'inputs_LOCAL_ONLY/initial_case'/name,C/name)
_,compiled=compile_case_package(C)
initial=committed_elevation_m(compiled.committed_topography).copy()
relaxed=ai.relax_compiled_case(compiled,max_host_bytes=2<<30)
assert relaxed.record['convergence']['converged'] is True
assert relaxed.record['convergence']['published_state_verification']['iterations']==0
assert np.any(initial[relaxed.active_mask]!=relaxed.world_elevation_m[relaxed.active_mask])
assert relaxed.record['holders']['source_unchanged'] is True
assert np.array_equal(initial,committed_elevation_m(compiled.committed_topography))
assert relaxed.record['commit']['commit_count_after']==1
assert relaxed.record['native_semantics']['surface_edge_policy']=='closed'
assert np.all(relaxed.voxel_column.mass_kg[~relaxed.active_mask]==0)
# Genuine nonconvergence must remain failure and leave the source untouched.
limited=dataclasses.replace(compiled,config=dataclasses.replace(compiled.config,
    avalanching=dataclasses.replace(compiled.config.avalanching,max_iterations=1)))
try: ai.relax_compiled_case(limited,max_host_bytes=2<<30)
except ai.AvalancheInitializationError as exc:
    assert exc.code=='nonconvergence'; assert exc.diagnostics['converged'] is False
else: raise AssertionError('iteration guard was accepted as completion')
assert np.array_equal(initial,committed_elevation_m(compiled.committed_topography))
# Real GeoTIFF writer/reader check with an asymmetric mask and known north-first input.
original=R/'original.tif'
tifffile.imwrite(original,np.where(mask,z,-32767).astype(np.float32),metadata=None,
    extratags=[(33550,'d',3,(.25,.25,0.),True),(33922,'d',6,(0.,0.,0.,100.,200.,0.),True),
        (34735,'H',12,(1,1,0,2,1024,0,1,1,3072,0,1,32612),True),(42113,'s',0,'-32767',True)])
export=ai.export_relaxed_elevation_geotiff(original,R/'relaxed.tif',relaxed.world_elevation_m,
    relaxed.active_mask,row_order='north_to_south')
actual=tifffile.imread(R/'relaxed.tif')
assert np.array_equal(actual!=-32767,mask)
assert np.array_equal(actual[mask],np.flipud(relaxed.world_elevation_m)[mask])
try:ai.export_relaxed_elevation_geotiff(original,R/'relaxed.tif',relaxed.world_elevation_m,
    relaxed.active_mask,row_order='north_to_south')
except ai.AvalancheInitializationError:pass
else:raise AssertionError('existing file overwritten')
result=dict(passed=True,small_native_converged=True,nonconvergence_refused=True,
    source_preserved=True,geotiff_north_orientation_and_mask=True,overwrite_refused=True,
    actual_native_source=str(B),convergence=relaxed.record['convergence'],export=export)
(R/'result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
