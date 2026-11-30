"""Local exact-raster case preparation; no transport or GPU allocation."""
from pathlib import Path
import hashlib
import json
import math
import subprocess
import sys

import numpy as np
import tifffile
import yaml

T = Path(__file__).resolve().parent
O = T.parent / 'current_triplet_irregular_20261123'
DEM = Path('/home/okin/MAPLE/cases/moab_stream3_march2018/processed/resampled_025m_artifact_repair_v1/dem_025m_filled.tif')
TEMPLATE = Path('/home/okin/MAPLE/cases/moab_stream3_irregular_sw_nw_200um_12h')
HEAD = '79e22a80e0f8b77973fc8e1d7ab3ad7bee7c1806'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    assert subprocess.check_output(['git', '-C', '/home/okin/MAPLE', 'rev-parse', 'HEAD'], text=True).strip() == HEAD
    assert not subprocess.check_output(['git', '-C', '/home/okin/MAPLE', 'status', '--porcelain', '--', 'src', 'pyproject.toml'])
    assert sha(DEM) == 'f30957074267c5df1df2dc2b73ab2d95def3d77113f1a13d240bc8bbc6a992e0'
    record = json.loads((O / 'maple_runtime_01/Root_bundle_receipt_01.json').read_text())
    bundle = Path(record['target'])
    sys.path.insert(0, str(O / 'syrup_candidate/src'))
    from maple_syrup import dependency_bundle as db
    from maple_syrup.provenance import source_tree_digest
    verified = db.verify_materialized(bundle)
    actual = source_tree_digest('/home/okin/MAPLE/src/maple')
    frozen = source_tree_digest(bundle / 'source/src/maple')
    assert actual.digest_sha256 == frozen.digest_sha256 == record['package_digest']
    assert (bundle / 'source/pyproject.toml').read_bytes() == Path('/home/okin/MAPLE/pyproject.toml').read_bytes()
    with tifffile.TiffFile(DEM) as tif:
        page = tif.pages[0]
        a = page.asarray().astype(np.float64)
        nodata = float(page.tags['GDAL_NODATA'].value)
        dx, dy, _ = page.tags['ModelPixelScaleTag'].value
        tie = page.tags['ModelTiepointTag'].value
        assert len(tif.pages) == 1 and dx == dy == .25
        assert tie[:3] == (0., 0., 0.)
        geokeys = tif.geotiff_metadata
    valid = np.isfinite(a) & (a != nodata)
    ny, nx = a.shape
    floor = float(a[valid].min()) - 1.0
    base = np.where(valid, floor, nodata)
    target = T / 'inputs_LOCAL_ONLY'
    target.mkdir()
    case = target / 'initial_case'
    (case / 'source').mkdir(parents=True)

    def write_asc(path, values):
        with path.open('x') as f:
            f.write(f'ncols {nx}\nnrows {ny}\nxllcorner {tie[3]:.17g}\nyllcorner {tie[4]-ny*dy:.17g}\ncellsize {dx:.17g}\nNODATA_value {nodata:.17g}\n')
            np.savetxt(f, values, fmt='%.17g')
        assert np.array_equal(np.loadtxt(path, skiprows=6), values)

    write_asc(case / 'source/surface.asc', a)
    write_asc(case / 'source/base.asc', base)
    cfg = yaml.safe_load((TEMPLATE / 'case.yaml').read_text())
    cfg['run_name'] = 'masy_moab_repaired_full_200um_relax'
    cfg['seed'] = 20261130
    cfg['geometry'].update(nx=nx, ny=ny)
    assert cfg['geometry']['surface_edge_policy'] == 'closed'
    assert cfg['geometry']['boundary_x']['kind'] == cfg['geometry']['boundary_y']['kind'] == 'periodic'
    cfg['topography']['nz'] = math.ceil((float(a[valid].max())-floor)/cfg['geometry']['voxel_dz_m'])
    # No plants; native omitted vegetation section is canonical bare vegetation.
    assert 'vegetation' not in cfg
    model = yaml.safe_load((TEMPLATE / 'model.yaml').read_text())
    model['execution'] = dict(backend='cupy', device_id=0)
    model['particle_transport']['max_active_cohorts'] = 2 * nx * ny * model['particle_transport']['quantile_bins']
    wind = dict(wind_forcing=dict(blocks=[dict(shear_velocity_m_s=.8,
        direction_deg=135. if i % 2 == 0 else 225., duration_s=300.) for i in range(24)]))
    null = dict(wind_forcing=dict(blocks=[dict(shear_velocity_m_s=0.,
        direction_deg=135. if i % 2 == 0 else 225., duration_s=600.) for i in range(12)]))
    slope = yaml.safe_load((TEMPLATE / 'slope.yaml').read_text())
    assert slope['regional_slope']['runtime']['physical_edge_policy'] == 'open_support'
    for name, obj in [('case', cfg), ('model', model), ('wind', wind), ('slope', slope)]:
        (case / f'{name}.yaml').write_text(yaml.safe_dump(obj, sort_keys=False))
    (target / 'wind.yaml').write_text(yaml.safe_dump(wind, sort_keys=False))
    (target / 'null.yaml').write_text(yaml.safe_dump(null, sort_keys=False))
    # This is an exact full-raster experiment, not the previous 128-cell crop.
    # Full-domain exterior elevations must be resolved separately, never invented.
    receipt = dict(schema='masy.paired_wind_water.inputs.v1', dem=dict(path=str(DEM), sha256=sha(DEM),
        shape=[ny,nx], valid_cells=int(valid.sum()), area_m2=float(valid.sum()*dx*dy), nodata=nodata,
        min_m=float(a[valid].min()), max_m=float(a[valid].max()), geotiff=geokeys),
        base=dict(world_elevation_m=floor, rule='same as existing MAPLE template: valid full-raster minimum minus1m'),
        template={p.name:sha(p) for p in (TEMPLATE/'case.yaml', TEMPLATE/'model.yaml', TEMPLATE/'slope.yaml')},
        maple=dict(commit=HEAD, bundle_target=str(bundle), bundle_id=verified['bundle_id'],
            package_sha256=frozen.digest_sha256, source_matches_current_clean_HEAD=True),
        directions=dict(convention='downwind clockwise from north', SE=135., SW=225.),
        wind_period_s=7200., wind_block_s=300., null_period_s=7200., null_block_s=600.,
        rain=dict(duration_s=600., intensity_mm_h=360., depth_mm=60.),
        artifacts={str(p.relative_to(target)):sha(p) for p in sorted(target.rglob('*')) if p.is_file()},
        transported=False, coupled_source_qualification_pending=True)
    (target / 'input_manifest.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps({k:receipt[k] for k in ('dem','base','maple','directions')}))


if __name__ == '__main__':
    main()
