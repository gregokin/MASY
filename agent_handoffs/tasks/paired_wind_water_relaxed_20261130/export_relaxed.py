"""Publish only the requested new GeoTIFF after independent native-genesis checks."""
from pathlib import Path
import hashlib
import importlib.util
import json
import sys
import numpy as np
import tifffile

T=Path(__file__).resolve().parent
manifest=Path(sys.argv[1]).resolve(strict=True)
if manifest.is_dir():manifest=manifest/'manifest.json'
G=manifest.parent
expected=sys.argv[2]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(manifest)==expected
record=json.loads(manifest.read_text())
assert record['convergence']['converged'] is True
assert record['convergence']['published_state_verification']['iterations']==0
assert record['holders']['relaxed_digest_sha256']==record['full_native_roundtrip_digest']
assert {'native_state.npz','committed_topography.npz','sediment_ledger.npz',
    'initial_available_fraction.npy','elevation_south_first.npy'} <= set(record['artifacts'])
for name,facts in record['artifacts'].items():
    assert Path(name).name==name
    assert (G/name).stat().st_size==facts['bytes'] and sha(G/name)==facts['sha256']
O=T.parent/'current_triplet_irregular_20261123'
B=Path(record['actual_source']['bundle'])
sys.path[:0]=[str(O/'syrup_candidate/src'),str(B/'source/src'),str(B/'editable')]
from maple_syrup import native_case_profile as ncp
source=ncp.verify_source_profile(B,expected_syrup_digest='d20889144c5955ca6ad3b6eb064baedcf66d3958eadea1169266c3be6bdb06b8',profile=ncp.TERRAIN_PROFILE_NAME)
# Host-only publication uses the same pinned source; no CUDA state is executed here.
assert source.maple_commit==record['actual_source']['maple_commit']
assert source.package_digest==record['actual_source']['maple_package_sha256']
from maple.io.outputs.snapshot import load_state_snapshot
from maple.core.types.domain import validate_domain_state
from maple.core.types.topographic_commit import CommittedTopographyState,committed_elevation_m
state=load_state_snapshot(G/'native_state.npz')
mask=state['domain'].valid_mask
validate_domain_state(state['domain'],mask.shape[0],mask.shape[1],verify_content=True)
z=np.load(G/'elevation_south_first.npy',allow_pickle=False)
with np.load(G/'committed_topography.npz',allow_pickle=False) as f:
    committed=CommittedTopographyState(**{k:(float(f[k]) if k=='last_commit_time_s' else
        int(f[k]) if k=='commit_count' else f[k]) for k in f.files})
assert np.array_equal(z[mask].view(np.uint64),committed_elevation_m(committed)[mask].view(np.uint64))
original=Path(record['input_dem']['path'])
assert sha(original)==record['input_dem']['sha256']
assert sha(original)=='f30957074267c5df1df2dc2b73ab2d95def3d77113f1a13d240bc8bbc6a992e0'
inputs=T/'inputs_LOCAL_ONLY'
for rel,pinned in json.loads((inputs/'input_manifest.json').read_text())['artifacts'].items():
    assert sha(inputs/rel)==pinned
with tifffile.TiffFile(original) as tif:
    a=tif.asarray();nodata=float(tif.pages[0].tags['GDAL_NODATA'].value)
assert np.array_equal(mask,np.flipud(a!=nodata))
helper=T/'accepted_source/avalanche_initialization.py'
assert sha(helper)=='01885b55b1dd21d638f8a0ffb3f6b5a40bb7686d5e46fb07f6d2be4e35e98135'
spec=importlib.util.spec_from_file_location('export_helper',helper)
ai=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ai;spec.loader.exec_module(ai)
target=original.with_name('dem_025m_filled_avalanche_relaxed.tif')
delta=np.flipud(z)-a
delta_min,delta_max=float(delta[a!=nodata].min()),float(delta[a!=nodata].max())
receipt=None
try:
    receipt=ai.export_relaxed_elevation_geotiff(original,target,z,mask,row_order='north_to_south')
    written=tifffile.imread(target)
    valid=a!=nodata
    assert written.dtype==np.float64 and np.array_equal(written!=nodata,valid)
    assert np.array_equal(written[valid].view(np.uint64),np.flipud(z)[valid].view(np.uint64))
    assert np.all(written[~valid]==nodata)
    assert sha(original)==record['input_dem']['sha256']
    source.recheck()
except BaseException:
    if receipt is not None and target.is_file() and sha(target)==receipt['sha256']:target.unlink()
    raise
receipt.update(genesis_manifest=str(manifest),genesis_manifest_sha256=expected,
    complete_native_roundtrip_digest=record['full_native_roundtrip_digest'],original_dem_unchanged=True,
    preprocessing_backend=record['preprocessing_backend'],coupled_scenarios_launched=False,
    delta_min_m=delta_min,delta_max_m=delta_max,
    post_commit_genesis=dict(commit_count=committed.commit_count,native_clock_s=committed.last_commit_time_s,
        complete_bed_archive=True,combined_model_restart=False))
(T/'published_relaxed_geotiff.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
