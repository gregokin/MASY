"""Local scientific rendering, fixed scales over both completed scenarios."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocessing_imports import activate
activate()
from masy.sequential_movies import open_history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('wind_history')
    ap.add_argument('null_history')
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    histories = [open_history(args.wind_history), open_history(args.null_history)]
    out = Path(args.output)
    out.mkdir(exist_ok=False)
    a, b = histories
    if not np.array_equal(a[3], b[3]) or not np.array_equal(a[4], b[4]):
        raise ValueError('the two movie histories did not begin on the identical relaxed surface')
    bounds = dict(elevation=[float('inf'), float('-inf')], delta=[0., 0.], water=[0., 0.])
    for root, manifest, rows, mask, initial in histories:
        for row in rows:
            with np.load(root / row['file'], allow_pickle=False) as f:
                z, h = f['elevation_m'], f['water_depth_m']
            if (z.shape != mask.shape or h.shape != mask.shape or not np.isfinite(z).all()
                    or not np.isfinite(h).all() or (h < 0).any()):
                raise ValueError('invalid native surface frame')
            for name, v in [('elevation', z[mask]), ('delta', (z-initial)[mask]), ('water', h[mask])]:
                bounds[name][0] = min(bounds[name][0], float(v.min()))
                bounds[name][1] = max(bounds[name][1], float(v.max()))
    dlim = max(abs(x) for x in bounds['delta'])
    dlim = max(dlim, 1e-6)
    hlim = max(bounds['water'][1], 1e-6)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.colors import SymLogNorm
    if not FFMpegWriter.isAvailable():
        raise RuntimeError('ffmpeg is unavailable')
    receipts = []
    for label, history in zip(('wind_water_wind_water', 'null_water_null_water'), histories):
        root, manifest, rows, mask, initial = history
        extent = [0, mask.shape[1]*manifest['dx_m'], 0, mask.shape[0]*manifest['dx_m']]
        fig, axes = plt.subplots(1, 3, figsize=(13.2, 7.2), layout='constrained')
        images = []
        for ax, name, title, cmap, lo, hi in zip(axes,
                ('elevation', 'delta', 'water'),
                ('Total elevation (m)', 'Change from relaxed start (m)', 'Surface water depth (m)'),
                ('terrain', 'RdBu_r', 'Blues'),
                (bounds['elevation'][0], -dlim, 0.),
                (bounds['elevation'][1], dlim, hlim)):
            ax.set_facecolor('#e9e9e9')
            norm = SymLogNorm(linthresh=1e-5, vmin=0., vmax=hlim) if name == 'water' else None
            kw = dict(norm=norm) if norm is not None else dict(vmin=lo, vmax=hi)
            image = ax.imshow(np.ma.array(np.zeros(mask.shape), mask=~mask), origin='lower',
                              extent=extent, cmap=cmap, interpolation='nearest', **kw)
            images.append(image)
            ax.set_title(title)
            ax.set_xlabel('Model X relative to grid origin (m)')
            ax.set_ylabel('Model Y relative to grid origin (m)')
            fig.colorbar(image, ax=ax, shrink=.75)
        text = fig.suptitle('', fontsize=14)
        fig.supxlabel('Native snapshots, no interpolation. Frames: wind blocks; rain 10 s; recession 60 s.\n'
                      'Each frame has equal playback duration; physical time increments vary.', fontsize=10)
        path = out / (label + '.mp4')
        writer = FFMpegWriter(fps=10, codec='libx264', bitrate=3500,
                             extra_args=['-pix_fmt', 'yuv420p', '-movflags', '+faststart'])
        with writer.saving(fig, str(path), dpi=100):
            for row in rows:
                with np.load(root / row['file'], allow_pickle=False) as f:
                    z, h = f['elevation_m'], f['water_depth_m']
                for image, field in zip(images, (z, z-initial, h)):
                    image.set_data(np.ma.array(field, mask=~mask))
                text.set_text(f"{label.replace('_', ' ')} | {row['event_id']} / {row['phase']}\n"
                              f"Native elapsed time {row['physical_time_s']/3600:.5f} h "
                              f"({row['physical_time_s']:.3f} s)")
                writer.grab_frame()
        fig.savefig(out / (label + '_final.png'), dpi=160)
        plt.close(fig)
        receipts.append(dict(scenario=label, path=str(path), frames=len(rows), fps=10,
                             bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             native_history_sha256=hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest()))
    (out / 'render_receipt.json').write_text(json.dumps(dict(common_bounds=bounds, receipts=receipts,
        common_delta_symmetric_limits_m=[-dlim, dlim], water_scale='symlog, linear below 0.01 mm',
        common_initial_surface_bitwise_equal=True), indent=2)+'\n')
    print(json.dumps(receipts))


if __name__ == '__main__':
    main()
