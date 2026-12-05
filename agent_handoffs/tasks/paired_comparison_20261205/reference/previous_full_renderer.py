"""Bounded CPU movies from exact saved surfaces across the accepted recovery."""
from pathlib import Path
import argparse
import json
import math
import os
import sys
from fractions import Fraction

T = Path(__file__).resolve().parent
sys.path.insert(0, str(T))
from stitch_history import frame, load_codec, load_plan, sha, source_rows, read_json, stitch


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--plan-sha256", required=True)
    args = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU rendering requires an empty selected-device list")
    plan = load_plan(args.plan, args.plan_sha256)
    codec = load_codec(plan)
    fps = plan["fps"]
    if type(fps) is not int or not 1 <= fps <= 30:
        raise ValueError("bounded integer fps required")
    output = Path(plan["output"])
    if any(output.resolve().is_relative_to(Path(p).resolve()) for p in
           (plan["original_history"],plan["recovery_history"],plan["archive"])) or output.exists():
        raise ValueError("fresh movie output must be outside all history directories")
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.animation import FFMpegWriter
    if not FFMpegWriter.isAvailable():
        raise ValueError("ffmpeg unavailable")
    root, manifest, rows, mask, initial, join = stitch(plan, codec)
    import numpy as np
    lo, hi, delta_max, water_max = math.inf, -math.inf, 1e-6, 1e-6
    peak_index, peak_volume = 0, -1.0
    for i, row in enumerate(rows):
        z, water = frame(root, row, np)
        lo, hi = min(lo, float(z[mask].min())), max(hi, float(z[mask].max()))
        delta_max = max(delta_max, float(np.abs((z-initial)[mask]).max())*1000)
        water_max = max(water_max, float(water[mask].max())*1000)
        volume = float(water[mask].sum())*manifest["dx_m"]**2
        if volume > peak_volume:
            peak_index, peak_volume = i, volume
    if hi <= lo:
        hi = lo + 1e-6
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm
    from matplotlib.ticker import ScalarFormatter
    output.mkdir(exist_ok=False)
    extent = [0, mask.shape[1]*manifest["dx_m"], 0, mask.shape[0]*manifest["dx_m"]]
    fields = dict(elevation=dict(title="Total elevation (m)",cmap="terrain",vmin=lo,vmax=hi),
        delta=dict(title="Change from original surface (mm)",cmap="RdBu_r",vmin=-delta_max,vmax=delta_max),
        water=dict(title="Surface water depth (mm)",cmap="Blues",norm=SymLogNorm(linthresh=.01,vmin=0.,vmax=water_max)))
    receipts = []
    prefix = "wind_water_wind_water_"
    jobs=[(('elevation',),'total_elevation'),(('delta',),'delta_elevation'),
          (('water',),'water_depth'),(('elevation','delta','water'),'triptych'),
          (('elevation','delta','water'),'triptych_15s')]
    labels=plan.get('movie_labels',[label for _,label in jobs])
    if (type(labels) is not list or not labels or len(set(labels))!=len(labels)
            or any(label not in [name for _,name in jobs] for label in labels)):
        raise ValueError('only unique declared movie labels may render')
    for names, label in jobs:
        if label not in labels:
            continue
        fig, axes = plt.subplots(1,len(names),figsize=(13.2,7.2) if len(names)>1 else (7.2,8.2),
            squeeze=False,layout="constrained")
        artists = []
        for ax, name in zip(axes[0], names):
            kw = dict(fields[name]);title = kw.pop("title")
            ax.set_facecolor('#e9e9e9')
            artist = ax.imshow(np.ma.array(np.zeros(mask.shape),mask=~mask),origin="lower",
                extent=extent,interpolation="nearest",**kw)
            artists.append((name,artist));ax.set(title=title,xlabel="Model X (m)",ylabel="Model Y (m)")
            colorbar = fig.colorbar(artist,ax=ax,shrink=.8)
            if name != "water":
                colorbar.formatter = ScalarFormatter(useOffset=False);colorbar.update_ticks()
        title = fig.suptitle('',fontsize=12)
        fig.supxlabel("Saved native snapshots; no interpolation. Equal playback per frame; model-time increments vary.\n"
            "Wind, rainfall and recession. Water: symlog, linear below 0.01 mm. Delta elevation: linear scale.",fontsize=8)
        path = output / (prefix+label+'.mp4')
        playback_fps = Fraction(len(rows),15) if label=='triptych_15s' else Fraction(fps)
        writer = FFMpegWriter(fps=playback_fps,codec="libx264",bitrate=3000,
            extra_args=['-pix_fmt','yuv420p','-threads','1','-movflags','+faststart'])
        with writer.saving(fig,str(path),dpi=100):
            for i,row in enumerate(rows):
                z,water = frame(root,row,np)
                values = dict(elevation=z,delta=(z-initial)*1000,water=water*1000)
                for name,artist in artists:
                    artist.set_data(np.ma.array(values[name],mask=~mask))
                event_label = row['event_id'] or ('final landscape' if row['phase']=='final' else 'initial landscape')
                epoch_label = ' | donor-enabled water2' if row['source_epoch']=='donor_recovery' else ''
                title.set_text(f"Wind-water-wind-water | {event_label} / {row['phase']}{epoch_label}\n"
                    f"Elapsed model time {row['physical_time_s']/3600:.5f} h ({row['physical_time_s']:.3f} s)")
                writer.grab_frame()
                if label == "triptych" and i in (0,peak_index,len(rows)-1):
                    tag = 'initial' if i==0 else ('final' if i==len(rows)-1 else 'peak_water')
                    fig.savefig(output/(prefix+tag+'.png'),dpi=130)
        plt.close(fig)
        receipts.append(dict(path=str(path),frames=len(rows),fps_rational=str(playback_fps),
            duration_s=float(Fraction(len(rows))/playback_fps),
            bytes=path.stat().st_size,sha256=sha(path)))
        print(json.dumps(receipts[-1]),flush=True)
    load_plan(args.plan,args.plan_sha256)
    for name in ("original_history","recovery_history"):
        source=Path(plan[name]);source_manifest=read_json(source/'manifest.json')
        selected=source_rows(source,source_manifest)
        selected=selected[:join['original_prefix_frames']] if name=='original_history' else selected[1:]
        for row in selected:
            if sha(source/row['file'])!=row['sha256']:
                raise ValueError("original saved frame changed during rendering")
    report=dict(**join,entire_simulation_complete=True,cpu_only=True,ffmpeg_threads=1,
        equal_playback_per_native_snapshot=True,source_histories_unchanged=True,
        bounds=dict(elevation_m=[lo,hi],delta_mm=[-delta_max,delta_max],water_mm=[0.,water_max]),
        peak_surface_water_volume_m3=peak_volume,peak_water_frame_index=peak_index,receipts=receipts,
        source_epoch_change="water1 donor off; water2 accepted donor backport",plan_sha256=args.plan_sha256,
        codec_sha256=plan['codec']['sha256'],python=sys.version,numpy=np.__version__,matplotlib=matplotlib.__version__)
    (output/'render_receipt.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == "__main__":
    main()
