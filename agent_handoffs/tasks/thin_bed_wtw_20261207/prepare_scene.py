"""Author a fresh 5 cm native case over the exact accepted GPU1 initial surface.

CPU-only compilation and raster checks; no water owner, transport or GPU work.
All actual landscapes and initialization arrays stay local.
"""
from pathlib import Path
import hashlib,json,math,os,shutil,sys

T=Path(__file__).resolve().parent
ROOT=T.parents[2]
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def activate():
    ref=T.parent/'west_east_scenario_20261205/runtime_01/code/triplet_lock.json'
    assert sha(ref)=='47fc50b75dee91e479dee6cbaf6f0051876ca05fb817c409a8608b6a4f16d2c1'
    lock=json.loads(ref.read_text());source=Path(lock['objects']['masy']['path'])/'source'
    for name,size,digest,*_ in lock['qualification']['sources']['masy']['files']:
        p=source/name;assert not p.is_symlink() and not p.stat().st_mode&0o222 and p.stat().st_size==size and sha(p)==digest
    sys.path.insert(0,str(source/'src'))
    from masy import triplet_current_terrain_runtime as runtime,triplet_lock
    runtime.verify(ref,expected_sha256=sha(ref))
    sys.path[:0]=triplet_lock.import_prefix(lock)
    return lock,Path(lock['qualification']['maple_bundle']['target'])

def main():
    import numpy as np
    import tifffile,yaml
    lock,bundle=activate()
    old=T.parent/'tripled_rain_pair_20261207/inputs_wind_1080_LOCAL_ONLY'
    manifest=json.loads((old/'input_manifest.json').read_text())
    for rel,digest in manifest['files'].items():assert sha(old/rel)==digest
    G=Path(manifest['genesis']['directory']);assert sha(G/'manifest_v2.json')==manifest['genesis']['manifest_sha256']
    genesis=json.loads((G/'manifest_v2.json').read_text())
    for name,row in genesis['artifacts'].items():assert sha(G/name)==row['sha256']
    dem=Path(genesis['input_dem']['path']);assert sha(dem)==genesis['input_dem']['sha256']
    with tifffile.TiffFile(dem) as tf:
        page=tf.pages[0];old_tif=page.asarray();nodata=float(page.tags['GDAL_NODATA'].value)
        tags=[(tag.code,tag.dtype,tag.count,tag.value,False) for tag in page.tags.values()
              if tag.code in {33550,33922,34264,34735,34736,34737,42112,42113}]
    valid_north=old_tif!=nodata;valid=np.flipud(valid_north).copy()
    z=np.load(G/'elevation_south_first.npy',allow_pickle=False)
    assert z.dtype==np.float64 and z.shape==(259,202) and int(valid.sum())==46646 and np.isfinite(z[valid]).all()
    # This is the actual saved starting surface of GPU1, including the final
    # native relaxation after rotation/cropping, not a simulation's final bed.
    base=np.where(valid_north,np.flipud(z),nodata).astype(np.float64)
    surface=np.where(valid_north,base+0.05,nodata)
    depth=np.where(valid_north,0.05,nodata)
    C=ROOT/'cases/moab_stream3_rotated_reduced_5cm_LOCAL_ONLY'
    C.mkdir(parents=True,exist_ok=False);(C/'source').mkdir();(C/'maps').mkdir()
    for name,values in [('fixed_bed_elevation',base),('initial_surface_elevation',surface),('sediment_thickness_m',depth)]:
        p=C/'maps'/(name+'.tif');tifffile.imwrite(p,values,photometric='minisblack',metadata=None,extratags=tags)
        with tifffile.TiffFile(p) as tf:
            assert np.array_equal(tf.pages[0].asarray().view(np.uint64),values.view(np.uint64))
            assert float(tf.pages[0].tags['GDAL_NODATA'].value)==nodata
            for code,_dtype,_count,value,_writeonce in tags:assert tf.pages[0].tags[code].value==value
    header='\n'.join((old/'case/source/surface.asc').read_text().splitlines()[:6])+'\n'
    for name,values in [('base',base),('surface',surface)]:
        p=C/'source'/(name+'.asc')
        with p.open('x') as f:f.write(header);np.savetxt(f,values,fmt='%.17g')
        assert np.array_equal(np.loadtxt(p,skiprows=6).view(np.uint64),values.view(np.uint64))
    cfg=yaml.safe_load((old/'case/case.yaml').read_text());cfg['run_name']='masy_moab_stream3_fixed_relief_5cm'
    cfg['topography']['nz']=math.ceil(.05/cfg['geometry']['voxel_dz_m'])
    assert cfg['fixed_base']['sediment_input']=='total_surface'
    assert cfg['geometry']['surface_edge_policy']=='closed'
    assert cfg['geometry']['boundary_x']['kind']==cfg['geometry']['boundary_y']['kind']=='periodic'
    (C/'case.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    for name in ['model.yaml','wind.yaml','slope.yaml']:shutil.copyfile(old/'case'/name,C/name)
    from maple_syrup import native_case_profile as ncp
    source=ncp.verify_source_profile(bundle,expected_syrup_digest=lock['qualification']['sources']['syrup']['package_sha256'],profile=lock['qualification']['native_profile'])
    admission=ncp.admit_package_case(source,C);c=admission.compiled;g=c.config.geometry
    from maple.core.types.topographic_commit import committed_elevation_m
    from maple.case_tools.generators.regional_plane import regional_slope_result_to_arrays
    assert np.array_equal(c.domain.valid_mask,valid)
    assert np.array_equal(c.fixed_base.elevation_m[valid].view(np.uint64),z[valid].view(np.uint64))
    world=committed_elevation_m(c.committed_topography)
    assert np.array_equal(world[valid].view(np.uint64),np.flipud(surface)[valid].view(np.uint64))
    native_depth=(c.voxel_column.mass_kg.sum(axis=(2,3))+c.active_layer.mass_kg.sum(axis=2))/(g.bulk_density_kg_m3*g.dx_m*g.dy_m)
    tolerance=64*np.finfo(float).eps*max(1,float(np.abs(z[valid]).max()))
    assert np.max(np.abs(native_depth[valid]-.05))<=tolerance
    assert (native_depth[valid]>0).all() and (native_depth[~valid]==0).all()
    np.savez(C/'reference_regional_slope.npz',**regional_slope_result_to_arrays(c.regional_slope_result))
    records=dict(schema='masy.thin_fixed_bed_landscape.v1',cpu_native_admission=True,physical_transport_executed=False,
        case_directory=str(C),source_initial_genesis=dict(directory=str(G),manifest_sha256=manifest['genesis']['manifest_sha256'],elevation_sha256=sha(G/'elevation_south_first.npy')),
        source_geotiff=dict(path=str(dem),sha256=sha(dem),role='georeferencing/footprint; actual fixed-bed heights come from accepted GPU1 initial genesis'),
        exact_current_initial_surface_used=True,old_tiff_vs_actual_initial_max_abs_m=float(np.max(np.abs(base[valid_north]-old_tif[valid_north]))),
        shape=list(z.shape),n_active=int(valid.sum()),cell_area_m2=g.dx_m*g.dy_m,area_m2=int(valid.sum())*g.dx_m*g.dy_m,
        nominal_sediment_thickness_m=.05,native_depth_min_m=float(native_depth[valid].min()),native_depth_max_m=float(native_depth[valid].max()),native_depth_fp_tolerance_m=tolerance,
        nominal_sediment_volume_m3=int(valid.sum())*g.dx_m*g.dy_m*.05,
        nominal_sediment_mass_kg=int(valid.sum())*g.dx_m*g.dy_m*.05*g.bulk_density_kg_m3,
        native_sediment_mass_kg=float(c.voxel_column.mass_kg.sum()+c.active_layer.mass_kg.sum()),
        fixed_base_sha256=c.fixed_base.sha256,domain_sha256=c.domain.sha256,native_voxel_shape=list(c.voxel_column.mass_kg.shape),
        original_genesis_unchanged=sha(G/'manifest_v2.json')==manifest['genesis']['manifest_sha256'],
        authored_artifacts={str(p.relative_to(C)):dict(sha256=sha(p),bytes=p.stat().st_size) for p in sorted(C.rglob('*')) if p.is_file()})
    source.recheck()
    (C/'landscape_manifest.json').write_text(json.dumps(records,indent=2)+'\n');(T/'landscape_preparation_LOCAL_ONLY.json').write_text(json.dumps(records,indent=2)+'\n')
    print(json.dumps({k:v for k,v in records.items() if k!='authored_artifacts'},indent=2))

if __name__=='__main__':main()
