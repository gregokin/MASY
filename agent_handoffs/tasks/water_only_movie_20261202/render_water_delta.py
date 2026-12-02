"""Water-only elevation change, referenced to the actual pre-rain native surface."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--history', required=True)
    parser.add_argument('--history-sha256', required=True)
    parser.add_argument('--preprocessing-source', required=True)
    parser.add_argument('--preprocessing-sha256', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--scale', choices=('linear', 'symlog'), default='linear')
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU-only rendering requires CUDA_VISIBLE_DEVICES empty')
    helper = Path(args.preprocessing_source).resolve(strict=True)
    if sha(helper) != args.preprocessing_sha256:
        raise ValueError('sealed preprocessing helper differs')
    spec = importlib.util.spec_from_file_location('sealed_preprocessing', helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.activate()
    import numpy as np
    from masy.sequential_movies import open_history

    directory = Path(args.history).resolve(strict=True)
    if sha(directory / 'manifest.json') != args.history_sha256:
        raise ValueError('complete diagnostic excerpt manifest changed')
    root, manifest, all_rows, mask, _ = open_history(directory)
    rows = [row for row in all_rows if row['event_id'] == 'water_1']
    if not (rows and rows[0]['phase'] == 'water_start' and rows[-1]['phase'] == 'boundary'):
        raise ValueError('accepted complete water_1 segment required')
    with np.load(root / rows[0]['file'], allow_pickle=False) as data:
        reference = data['elevation_m'].copy()
    reference.flags.writeable = False
    previous = next(row for row in all_rows if row['index'] == rows[0]['index'] - 1)
    if previous['event_id'] != 'wind_1' or previous['phase'] != 'boundary':
        raise ValueError('water segment does not immediately follow accepted wind_1')
    with np.load(root / previous['file'], allow_pickle=False) as data:
        if data['elevation_m'].tobytes() != reference.tobytes():
            raise ValueError('water-start reference differs from completed post-wind bed')
    limit = 1e-9
    extrema = [0., 0.]
    for row in rows:
        with np.load(root / row['file'], allow_pickle=False) as data:
            delta = (data['elevation_m'] - reference) * 1000
        if not np.isfinite(delta).all():
            raise ValueError('invalid native elevation difference')
        extrema[0] = min(extrema[0], float(delta[mask].min()))
        extrema[1] = max(extrema[1], float(delta[mask].max()))
        limit = max(limit, float(np.abs(delta[mask]).max()))
    output = Path(args.output)
    if not output.is_dir():
        raise ValueError('the existing first-pair movie directory is required')
    suffix = '_symlog' if args.scale == 'symlog' else ''
    path = output / f'first_water_only_delta_elevation{suffix}.mp4'
    preview = output / f'first_water_only_delta_elevation{suffix}_final.png'
    receipt_path = output / f'first_water_only_delta_elevation{suffix}_receipt.json'
    if any(p.exists() for p in (path, preview, receipt_path)):
        raise FileExistsError('never overwrite existing movie artifacts')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.colors import SymLogNorm
    from matplotlib.ticker import ScalarFormatter
    if not FFMpegWriter.isAvailable():
        raise RuntimeError('ffmpeg unavailable')
    fig, ax = plt.subplots(figsize=(7.8, 8.6), layout='constrained')
    ax.set_facecolor('#e9e9e9')
    extent = [0, mask.shape[1] * manifest['dx_m'], 0, mask.shape[0] * manifest['dx_m']]
    scale = dict(norm=SymLogNorm(linthresh=.0001, vmin=-limit, vmax=limit)) if args.scale == 'symlog' \
        else dict(vmin=-limit, vmax=limit)
    image = ax.imshow(np.ma.array(np.zeros(mask.shape), mask=~mask), origin='lower', extent=extent,
                      interpolation='nearest', cmap='RdBu_r', **scale)
    ax.set(xlabel='Model X (m)', ylabel='Model Y (m)', title='Elevation change during water event (mm)')
    colorbar = fig.colorbar(image, ax=ax, shrink=.8)
    if args.scale == 'linear':
        colorbar.formatter = ScalarFormatter(useOffset=False)
        colorbar.update_ticks()
    title = fig.suptitle('', fontsize=12)
    scale_caption = 'Symlog colour scale; linear below 0.0001 mm.' if args.scale == 'symlog' else 'Linear colour scale.'
    fig.supxlabel('Reference: actual surface after wind, immediately before rain. Blue: erosion; red: deposition.\n'
                  'Native snapshots; no interpolation. Equal playback per frame; time increments vary.\n'
                  + scale_caption, fontsize=7)
    fps = 6
    start = rows[0]['physical_time_s']
    writer = FFMpegWriter(fps=fps, codec='libx264', bitrate=3000,
                         extra_args=['-pix_fmt', 'yuv420p', '-threads', '1', '-movflags', '+faststart'])
    with writer.saving(fig, str(path), dpi=100):
        for row in rows:
            with np.load(root / row['file'], allow_pickle=False) as data:
                image.set_data(np.ma.array((data['elevation_m'] - reference) * 1000, mask=~mask))
            title.set_text(f"First water event only | {row['phase']}\n"
                           f"Water time {(row['physical_time_s']-start)/60:.4f} min; "
                           f"native clock {row['physical_time_s']/3600:.5f} h")
            writer.grab_frame()
    fig.savefig(preview, dpi=130)
    plt.close(fig)
    # Revalidate the immutable excerpt's entire file identity after rendering.
    open_history(directory)
    if sha(directory / 'manifest.json') != args.history_sha256:
        raise ValueError('source manifest changed while rendering')
    report = dict(scope='water_1 only, including recession', complete=True,
        path=str(path), sha256=sha(path), bytes=path.stat().st_size, frames=len(rows), fps=fps,
        duration_s=len(rows)/fps, native_start_s_hex=rows[0]['physical_time_s_hex'],
        native_end_s_hex=rows[-1]['physical_time_s_hex'], native_water_duration_s=rows[-1]['physical_time_s']-start,
        reference='water_start, bitwise identical to preceding accepted wind_1 boundary',
        reference_frame=rows[0]['file'], reference_frame_sha256=rows[0]['sha256'],
        reference_array_sha256=hashlib.sha256(reference.tobytes()).hexdigest(),
        history_manifest_sha256=args.history_sha256, source_unchanged=True, original_movies_untouched=True,
        delta_bounds_mm=[-limit, limit], realized_delta_extrema_mm=extrema,
        interpolation=False, equal_playback_per_snapshot=True, CPU_only=True,
        color_scale=args.scale, linear_threshold_mm=.0001 if args.scale == 'symlog' else None,
        render_source_sha256=sha(__file__))
    receipt_path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
