"""Prepare the approved crop as a fresh native case; no physical transport."""
from pathlib import Path
import hashlib
import json
import math
import sys

import numpy as np
import tifffile
import yaml

T = Path(__file__).resolve().parent
sys.path.insert(0, str(T))
from preprocessing_imports import activate


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    baseline = json.loads((T / 'baseline.json').read_text())
    lock, bundle = activate()
    dem = Path(baseline['approved_dem']['path'])
    rotation = Path(baseline['rotation_metadata']['path'])
    assert sha(dem) == baseline['approved_dem']['sha256']
    assert sha(rotation) == baseline['rotation_metadata']['sha256']
    geo = json.loads(rotation.read_text())
    angle = geo['grid_y_azimuth_clockwise_from_north_deg']
    with tifffile.TiffFile(dem) as tf:
        page = tf.pages[0]
        z = page.asarray()
        affine = np.array(page.tags['ModelTransformationTag'].value).reshape(4, 4)
        nodata = float(page.tags['GDAL_NODATA'].value)
    valid = z != nodata
    assert z.dtype == np.float64 and z.shape == (259, 202) and int(valid.sum()) == 46646
    assert np.isfinite(z[valid]).all()
    assert np.array_equal(affine, np.array(geo['reduced']['transform']))
    assert np.allclose(np.linalg.norm(affine[:2, :2], axis=0), .25, atol=1e-15, rtol=0)
    old = T.parent / 'paired_wind_water_runs_20261130/inputs_wind_02_LOCAL_ONLY'
    old_manifest = json.loads((old / 'input_manifest.json').read_text())
    for rel in ('case/case.yaml', 'case/model.yaml', 'case/slope.yaml', 'case/source/base.asc',
                'jorn_defaults.json', 'jorn_soil_reference.json'):
        assert sha(old / rel) == old_manifest['files'][rel]
    old_base = np.loadtxt(old / 'case/source/base.asc', skiprows=6)
    floors = np.unique(old_base[old_base != nodata])
    assert floors.size == 1
    floor = float(floors[0])
    assert floor < float(z[valid].min())
    root = T / 'initial_inputs_LOCAL_ONLY'
    case = root / 'case'
    (case / 'source').mkdir(parents=True)
    center = np.asarray(geo['principal_center_world_xy'])
    basis = np.asarray(geo['local_basis_columns_world_xy'])
    local_corner = basis.T @ (affine[:2, 3] - center)
    ny, nx = z.shape

    def write_asc(path, values):
        with path.open('x') as f:
            f.write(f'ncols {nx}\nnrows {ny}\nxllcorner {local_corner[0]:.17g}\n'
                    f'yllcorner {local_corner[1]-ny*.25:.17g}\ncellsize 0.25\nNODATA_value {nodata:.17g}\n')
            np.savetxt(f, values, fmt='%.17g')
        assert np.array_equal(np.loadtxt(path, skiprows=6).view(np.uint64), values.view(np.uint64))

    write_asc(case / 'source/surface.asc', z)
    write_asc(case / 'source/base.asc', np.where(valid, floor, nodata))
    cfg = yaml.safe_load((old / 'case/case.yaml').read_text())
    cfg['run_name'] = 'masy_moab_rotated_upper_two_thirds_200um'
    cfg['geometry'].update(nx=nx, ny=ny)
    cfg['topography']['nz'] = math.ceil((float(z[valid].max()) - floor) / cfg['geometry']['voxel_dz_m'])
    assert cfg['geometry']['surface_edge_policy'] == 'closed'
    assert cfg['geometry']['boundary_x']['kind'] == cfg['geometry']['boundary_y']['kind'] == 'periodic'
    assert 'vegetation' not in cfg
    model = yaml.safe_load((old / 'case/model.yaml').read_text())
    assert model['execution'] == {'backend': 'cupy', 'device_id': 0}
    assert model['particle_transport']['max_active_cohorts'] == 1500000
    slope = yaml.safe_load((old / 'case/slope.yaml').read_text())
    assert slope['regional_slope']['runtime']['physical_edge_policy'] == 'open_support'
    assert slope['regional_slope']['terrain'] == {'source': 'fit_initial', 'fit_region': 'boundary'}
    directions = [(d - angle) % 360 for d in (135., 225.)]
    wind = dict(wind_forcing=dict(blocks=[dict(shear_velocity_m_s=.8,
        direction_deg=directions[i % 2], duration_s=300.) for i in range(24)]))
    null = dict(wind_forcing=dict(blocks=[dict(shear_velocity_m_s=0.,
        direction_deg=directions[i % 2], duration_s=600.) for i in range(12)]))
    for name, obj in [('case', cfg), ('model', model), ('wind', wind), ('slope', slope)]:
        (case / (name + '.yaml')).write_text(yaml.safe_dump(obj, sort_keys=False))
    for name, obj in [('wind', wind), ('null', null)]:
        (root / (name + '.yaml')).write_text(yaml.safe_dump(obj, sort_keys=False))
    from maple_syrup import native_case_profile as ncp
    source = ncp.verify_source_profile(bundle,
        expected_syrup_digest=lock['qualification']['sources']['syrup']['package_sha256'],
        profile=ncp.TERRAIN_CUDA_PROFILE_NAME)
    admission = ncp.admit_package_case(source, case)
    c = admission.compiled
    from maple.core.types.topographic_commit import committed_elevation_m
    assert np.array_equal(c.domain.valid_mask, np.flipud(valid))
    assert np.array_equal(committed_elevation_m(c.committed_topography)[c.domain.valid_mask].view(np.uint64),
                          np.flipud(z)[c.domain.valid_mask].view(np.uint64))
    source.recheck()
    assert sha(dem) == baseline['approved_dem']['sha256']
    record = dict(schema='masy.rotated_crop_initial_case.v1', dem=baseline['approved_dem'],
        shape=list(z.shape), active_cells=int(valid.sum()), nodata=nodata,
        fixed_base_world_elevation_m=floor, fixed_base_policy='retain previous accepted constant world datum',
        source_grid_directions_deg=[135., 225.], grid_rotation_deg=angle, local_directions_deg=directions,
        wind_period_s=7200, wind_blocks=24, null_period_s=7200, null_blocks=12,
        rain=dict(duration_s=600, intensity_mm_h=360, depth_mm=60),
        regional_slope='native fit_initial/boundary on new initial case; frozen before avalanche',
        coordinate_frame=dict(local_upper_left=local_corner.tolist(), local_to_world_basis=basis.tolist(),
                              original_world_center=center.tolist(), rotated_geotiff_affine=affine.tolist()),
        native_voxel_shape=list(c.voxel_column.mass_kg.shape), native_case_identity=admission.case_identity_sha256,
        artifacts={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()},
        transport_executed=False)
    (root / 'manifest.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
