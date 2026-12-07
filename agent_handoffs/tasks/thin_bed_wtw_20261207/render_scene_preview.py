"""Local scientific preview of authored fixed-base and sediment rasters."""
from pathlib import Path
import os
import numpy as np
import tifffile
cache=Path(__file__).resolve().parent/'plot_cache_LOCAL_ONLY'
cache.mkdir(exist_ok=True)
os.environ['MPLCONFIGDIR']=str(cache)
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

def main():
    C=Path('/home/okin/MASY/cases/moab_stream3_rotated_reduced_5cm_LOCAL_ONLY')
    b=tifffile.imread(C/'maps/fixed_bed_elevation.tif');s=tifffile.imread(C/'maps/initial_surface_elevation.tif');valid=b!=-32767
    fig,axes=plt.subplots(1,3,figsize=(13,6.8),layout='constrained');extent=(0,b.shape[1]*.25,0,b.shape[0]*.25)
    lo,hi=float(b[valid].min()),float(s[valid].max())
    for ax,z,title in zip(axes[:2],[b,s],['Fixed, nonerodible bed','Initial surface: bed + 5 cm']):
        image=ax.imshow(np.ma.array(z,mask=~valid),extent=extent,origin='upper',cmap='terrain',vmin=lo,vmax=hi)
        ax.set_title(title)
    fig.colorbar(image,ax=list(axes[:2]),label='Elevation (m)',shrink=.7)
    a=axes[2].imshow(np.ma.array((s-b)*100,mask=~valid),extent=extent,origin='upper',cmap='Blues',vmin=0,vmax=5)
    axes[2].set_title('Erodible sediment thickness');fig.colorbar(a,ax=axes[2],label='Thickness (cm)',shrink=.7)
    for ax in axes:ax.set_xlabel('Model x (m)');ax.set_ylabel('Model y (m)');ax.set_aspect('equal')
    fig.suptitle('Stream 3: relaxed, rotated, reduced footprint — 200 µm sand, no plants\nFixed bed uses the exact saved starting surface of the GPU1 experiment',fontsize=12)
    p=C/'maps/fixed_bed_5cm_preview.png'
    if p.exists():raise FileExistsError(p)
    fig.savefig(p,dpi=160);plt.close(fig)
    print(p)

if __name__=='__main__':main()
