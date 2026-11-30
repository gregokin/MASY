"""Exact post-minus-pre GeoTIFF and a scientific comparison figure; no model update."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import sys

import numpy as np
import tifffile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize,TwoSlopeNorm

T=Path(__file__).resolve().parent
receipt=json.loads((T/'published_relaxed_geotiff.json').read_text())
original=Path(receipt['original']);relaxed=Path(receipt['path'])
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(original)=='f30957074267c5df1df2dc2b73ab2d95def3d77113f1a13d240bc8bbc6a992e0'
assert sha(relaxed)==receipt['sha256']
manifest=json.loads(Path(receipt['genesis_manifest']).read_text())
B=Path(manifest['actual_source']['bundle']);sys.path[:0]=[str(B/'source/src'),str(B/'editable')]
sp=importlib.util.spec_from_file_location('accepted_export',T/'accepted_source/avalanche_initialization.py')
ai=importlib.util.module_from_spec(sp);sys.modules[sp.name]=ai;sp.loader.exec_module(ai)
with tifffile.TiffFile(original) as tif:
    before=tif.asarray().astype(np.float64)
    nodata=float(tif.pages[0].tags['GDAL_NODATA'].value)
    dx,dy,_=tif.pages[0].tags['ModelPixelScaleTag'].value
    tie=tif.pages[0].tags['ModelTiepointTag'].value
after=tifffile.imread(relaxed)
assert ai._geotiff_contract(original)==ai._geotiff_contract(relaxed)
valid=before!=nodata
assert np.array_equal(after!=nodata,valid)
delta=np.where(valid,after-before,0.).astype(np.float64)
target=original.with_name('dem_025m_filled_avalanche_relaxation_delta.tif')
png=original.with_name('avalanche_relaxation_comparison.png')
refresh='--refresh-png' in sys.argv
if refresh:
    prior=json.loads((T/'published_avalanche_delta.json').read_text())
    assert sha(target)==prior['delta_geotiff']['sha256'] and sha(png)==prior['png']['sha256']
elif target.exists() or png.exists():raise FileExistsError('refusing to overwrite an existing delta or comparison')
# The accepted writer receives model south-first rows and writes original north-first rows.
export=(prior['delta_geotiff'] if refresh else ai.export_relaxed_elevation_geotiff(original,target,
    np.ascontiguousarray(np.flipud(delta)),np.ascontiguousarray(np.flipud(valid)),row_order='north_to_south'))
written=tifffile.imread(target)
assert np.array_equal(written!=nodata,valid)
assert np.array_equal(written[valid].view(np.uint64),delta[valid].view(np.uint64))
ny,nx=valid.shape;area=dx*dy
cut_m3=float(-np.minimum(delta[valid],0.).sum()*area)
fill_m3=float(np.maximum(delta[valid],0.).sum()*area)
vmin,vmax=float(before[valid].min()),float(before[valid].max())
dmin,dmax=float(delta[valid].min()),float(delta[valid].max())
limit=max(abs(dmin),abs(dmax))
extent=(0.,nx*dx,0.,ny*dy)
fig=plt.figure(figsize=(19.,8.5),facecolor='white')
grid=fig.add_gridspec(2,4,height_ratios=(20,1),left=.045,right=.975,bottom=.24,top=.85,wspace=.25,hspace=.45)
axes=[fig.add_subplot(grid[0,i]) for i in range(4)]
elev=plt.get_cmap('viridis').copy();elev.set_bad('#e5e5e5')
change=plt.get_cmap('RdBu').copy();change.set_bad('#e5e5e5')
images=[]
for i,(values,title) in enumerate(((before,'Before relaxation'),(after,'After relaxation'),
    (delta,'Change: full range'),(delta,'Change: detail (±5 cm colours)'))):
    ax=axes[i]
    displayed_limit=.05 if i==3 else limit
    norm=Normalize(vmin,vmax) if i<2 else TwoSlopeNorm(vmin=-displayed_limit,vcenter=0.,vmax=displayed_limit)
    images.append(ax.imshow(np.ma.masked_where(~valid,values),origin='upper',extent=extent,
        cmap=elev if i<2 else change,norm=norm,interpolation='nearest'))
    ax.set_title(title,fontsize=12,pad=10)
    ax.set_xlabel('Distance east (m)')
    if i==0:ax.set_ylabel('Distance north (m)')
    ax.set_aspect('equal');ax.tick_params(labelsize=9)
    ax.plot([5.,15.],[5.,5.],color='black',lw=3,solid_capstyle='butt')
    ax.text(10.,7.,'10 m',ha='center',va='bottom',fontsize=9,
        bbox=dict(facecolor='white',edgecolor='none',alpha=.8,pad=1))
    ax.annotate('N',xy=(.91,.9),xytext=(.91,.78),xycoords='axes fraction',
        ha='center',va='center',fontsize=10,fontweight='bold',
        arrowprops=dict(arrowstyle='-|>',color='black',lw=1.2),
        bbox=dict(facecolor='white',edgecolor='none',alpha=.8,pad=1))
cb=fig.colorbar(images[0],cax=fig.add_subplot(grid[1,:2]),orientation='horizontal')
cb.set_label('Elevation (m) — common scale for before and after')
cb2=fig.colorbar(images[2],cax=fig.add_subplot(grid[1,2]),orientation='horizontal')
cb2.set_label('Δ elevation (m), full range')
cb3=fig.colorbar(images[3],cax=fig.add_subplot(grid[1,3]),orientation='horizontal',extend='both')
cb3.set_label('Δ elevation (m), colours clipped at ±0.05 m')
fig.suptitle('Moab Stream 3 — avalanche relaxation',fontsize=19,fontweight='bold',y=.965)
fig.text(.5,.914,'Native MAPLE • 34° repose, tolerance 10⁻⁶° • closed avalanche edges • no plants • red = erosion; blue = deposition',
    ha='center',fontsize=11)
fig.text(.06,.115,
    f'Observed change: {dmin:+.4f} to {dmax:+.4f} m   |   Final surface cut: {cut_m3:,.3f} m³   |   Final surface fill: {fill_m3:,.3f} m³',fontsize=11)
fig.text(.06,.077,
    f'Grid: {ny} × {nx} at {dx:g} m   |   Active area: {valid.sum()*area:,.3f} m²   |   Grey = outside the footprint',fontsize=10)
fig.text(.06,.041,
    f'Offsets start at {tie[3]:,.2f} E, {tie[4]-ny*dy:,.2f} N (EPSG:32612). Cut/fill are final surface differences, not gross transport.',fontsize=9,color='#444444')
temporary=png.with_name(png.stem+'.rendering.png')
with temporary.open('xb') as handle:fig.savefig(handle,format='png',dpi=180,facecolor='white')
if refresh:assert sha(png)==prior['png']['sha256']
os.replace(temporary,png)
plt.close(fig)
assert sha(original)=='f30957074267c5df1df2dc2b73ab2d95def3d77113f1a13d240bc8bbc6a992e0'
assert sha(relaxed)==receipt['sha256']
result=dict(delta_geotiff=export,png=dict(path=str(png),sha256=sha(png),bytes=png.stat().st_size),
    definition='post-avalanche minus pre-avalanche elevation in metres; positive deposition, negative erosion',
    original_dem_unchanged=True,relaxed_dem_unchanged=True,
    min_delta_m=dmin,max_delta_m=dmax,final_surface_cut_m3=cut_m3,final_surface_fill_m3=fill_m3,
    active_area_m2=float(valid.sum()*area),source_geotiff_sha256=receipt['sha256'])
(T/'published_avalanche_delta.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
