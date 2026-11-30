"""Cold native full-case admission and frozen regional-plane comparison; no transport."""
from pathlib import Path
import hashlib
import json
import shutil
import sys

T = Path(__file__).resolve().parent
B = T.parent / 'current_triplet_irregular_20261123/maple_runtime_02/cache/a8131af38a8619505fa1007d67093f103b92621362c887ba71b7b9963afb52a6'
S = T/'syrup_candidate/src'
sys.path[:0] = [str(S), str(B/'source/src'), str(B/'editable')]
import numpy as np
import maple
from maple_syrup import native_case_profile as ncp
from maple_syrup.provenance import source_tree_digest
from maple.case_tools.generators.regional_plane import regional_slope_result_to_arrays
from maple.core.types.topographic_commit import committed_elevation_m

root = T/'inputs_wind_LOCAL_ONLY'
target = T/'full_case_admission_01_LOCAL_ONLY'
target.mkdir()
manifest = json.loads((root/'input_manifest.json').read_text())
for rel, sha in manifest['files'].items():
    if not rel.startswith('case/'):
        continue
    p = root/rel
    assert hashlib.sha256(p.read_bytes()).hexdigest() == sha
    dst = target/rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(p, dst)
package = source_tree_digest(S/'maple_syrup').digest_sha256
source = ncp.verify_source_profile(B, expected_syrup_digest=package, profile=ncp.TERRAIN_PROFILE_NAME)
admission = ncp.admit_package_case(source, target/'case')
c = admission.compiled
arrays = regional_slope_result_to_arrays(c.regional_slope_result)
with np.load(root/'reference_regional_slope.npz', allow_pickle=False) as ref:
    assert set(arrays) == set(ref.files)
    for name, array in arrays.items():
        actual, expected = np.asarray(array), ref[name]
        assert actual.dtype == expected.dtype and actual.shape == expected.shape and actual.tobytes() == expected.tobytes(), name
assert c.voxel_column.mass_kg.shape == (357,267,106,1)
assert int(c.domain.valid_mask.sum()) == 65982
assert c.config.particle_transport.max_active_cohorts == 1500000
with np.load(T.parent/'paired_wind_water_relaxed_20261130/gpu_relaxation_full_01_LOCAL_ONLY/genesis/committed_topography.npz',allow_pickle=False) as f:
    assert np.array_equal(f['reference_elevation_m'], c.committed_topography.reference_elevation_m)
source.recheck()
assert source_tree_digest(S/'maple_syrup').digest_sha256 == package
result = dict(passed=True, source_package_sha256=package, source_profile=source.profile,
    maple_commit=source.maple_commit, case_sha256=admission.case_identity_sha256,
    n_active=int(c.domain.valid_mask.sum()), shape=list(c.voxel_column.mass_kg.shape),
    native_initial_reference_matches_saved_genesis=True, frozen_regional_plane_all_fields_bitwise_equal=True,
    n_regional_plane_fields=len(arrays), transport_executed=False,
    source_scope='explicit merged source candidate qualification; immutable production lock pending review')
(target/'result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
