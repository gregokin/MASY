"""Render only the already accepted first wind-water pair, without touching a live model."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def bounded(path, cap):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > cap:
        raise ValueError('unsafe or oversized metadata: ' + str(path))
    raw = path.read_bytes()
    if len(raw) > cap:
        raise ValueError('metadata grew beyond cap')
    return raw


def selected_prefix(source, progress):
    accepted = json.loads(bounded(progress, 1 << 20))['accepted_events']
    if [r['event_id'] for r in accepted[:2]] != ['wind_1', 'water_1']:
        raise ValueError('both first events must be genuinely accepted')
    raw = bounded(source / 'index.jsonl', 8 << 20)
    rows = [json.loads(line) for line in raw.split(b'\n')[:-1] if line]
    end = next(i for i, r in enumerate(rows)
               if r['phase'] == 'boundary' and r['event_id'] == 'water_1')
    selected = rows[:end + 1]
    if len(selected) > 2048 or selected[0]['phase'] != 'initial':
        raise ValueError('bounded initial diagnostic prefix required')
    if [r['event_id'] for r in selected if r['phase'] == 'boundary'] != ['wind_1', 'water_1']:
        raise ValueError('excerpt must end after exactly the first wind-water pair')
    previous = -math.inf
    for i, row in enumerate(selected):
        if (row['index'] != i or row['file'] != f'frame_{i:06d}.npz'
                or not ((i == 0 and row['phase'] == 'initial' and row['event_id'] in (None, 'initial'))
                        or (i > 0 and row['event_id'] in ('wind_1', 'water_1')))
                or not math.isfinite(row['physical_time_s']) or row['physical_time_s'] < previous
                or row['physical_time_s_hex'] != float(row['physical_time_s']).hex()):
            raise ValueError('source frame identity/time/order differs')
        previous = row['physical_time_s']
    for event in accepted[:2]:
        boundary = next(row for row in selected if row['phase'] == 'boundary'
                        and row['event_id'] == event['event_id'])
        if boundary['physical_time_s_hex'] != event['clocks']['end_s_hex']:
            raise ValueError('diagnostic boundary does not match the accepted native event clock')
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-history', required=True)
    parser.add_argument('--progress', required=True)
    parser.add_argument('--preprocessing-source', required=True)
    parser.add_argument('--preprocessing-sha256', required=True)
    parser.add_argument('--archive', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--fps', type=int, default=6, choices=range(1, 31))
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU rendering requires CUDA_VISIBLE_DEVICES empty')
    helper = Path(args.preprocessing_source).resolve(strict=True)
    if sha(helper) != args.preprocessing_sha256:
        raise ValueError('sealed preprocessing helper differs')
    spec = importlib.util.spec_from_file_location('sealed_preprocessing', helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    lock, _ = module.activate()
    import numpy as np
    from masy.sequential_movies import SurfaceHistory, open_history

    source = Path(args.source_history).resolve(strict=True)
    for destination in (Path(args.archive), Path(args.output)):
        if destination.resolve().is_relative_to(source):
            raise ValueError('diagnostic output must be outside the live source history')
    rows = selected_prefix(source, Path(args.progress))
    manifest_raw = bounded(source / 'manifest.json', 1 << 20)
    manifest = json.loads(manifest_raw)
    if (manifest['schema'] != 'masy.sequential_surface_history.v1'
            or manifest['frame_count'] < len(rows) or manifest.get('origin') != 'lower'
            or sha(source / 'static.npz') != manifest['static_sha256']):
        raise ValueError('source diagnostic metadata/static identity differs')
    for row in rows:
        f = source / row['file']
        if f.is_symlink() or f.stat().st_size != row['bytes'] or row['bytes'] > 4 << 20 or sha(f) != row['sha256']:
            raise ValueError('source frame changed')
    if sum(r['bytes'] for r in rows) > 2 << 30 or shutil.disk_usage(source).free < 2 << 30:
        raise ValueError('diagnostic copy exceeds bounded disk budget')
    with np.load(source / 'static.npz', allow_pickle=False) as f:
        mask, initial = f['active_mask'], f['initial_elevation_m']
    if (mask.dtype != np.bool_ or list(mask.shape) != manifest['shape'] or mask.size > 131072
            or initial.dtype != np.float64 or initial.shape != mask.shape):
        raise ValueError('invalid source geometry/dtype')
    history = SurfaceHistory(args.archive, mask, manifest['dx_m'], provenance=dict(
        scope='completed first wind-water pair only; entire scenario remains in progress',
        source_history=str(source), source_manifest_sha256_at_observation=hashlib.sha256(manifest_raw).hexdigest(),
        source_static_sha256=manifest['static_sha256'], source_last_frame_sha256=rows[-1]['sha256'],
        accepted_event_ids=['wind_1', 'water_1'], native_end_s_hex=rows[-1]['physical_time_s_hex'],
        original_history_not_modified=True, runtime_profile=lock['profile']))
    for row in rows:
        with np.load(source / row['file'], allow_pickle=False) as f:
            z, h = f['elevation_m'], f['water_depth_m']
        metadata = {k: v for k, v in row.items()
                    if k not in ('index', 'file', 'bytes', 'sha256', 'physical_time_s_hex')}
        history.append(elevation_m=z, water_depth_m=h, metadata=metadata)
    history.close()
    root, excerpt, copied, checked_mask, checked_initial = open_history(args.archive)
    if not np.array_equal(mask, checked_mask) or initial.tobytes() != checked_initial.tobytes():
        raise ValueError('copied mask/initial reference differs')
    lo, hi, delta_limit, water_limit, peak_index, peak_volume = math.inf, -math.inf, 1e-6, 1e-6, 0, -1.
    for i, (original, copy) in enumerate(zip(rows, copied)):
        with np.load(source / original['file'], allow_pickle=False) as f:
            original_z, original_h = f['elevation_m'], f['water_depth_m']
        with np.load(root / copy['file'], allow_pickle=False) as f:
            z, h = f['elevation_m'], f['water_depth_m']
        if (z.tobytes() != original_z.tobytes() or h.tobytes() != original_h.tobytes()
                or copy['physical_time_s_hex'] != original['physical_time_s_hex']):
            raise ValueError('copied diagnostic frame/time is not exact')
        lo, hi = min(lo, float(z[mask].min())), max(hi, float(z[mask].max()))
        delta_limit = max(delta_limit, float(np.abs((z - initial)[mask]).max()) * 1000)
        water_limit = max(water_limit, float(h[mask].max()) * 1000)
        volume = float(h[mask].sum()) * excerpt['dx_m'] ** 2
        if volume > peak_volume:
            peak_index, peak_volume = i, volume
    if hi <= lo:
        hi = lo + 1e-6

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.colors import SymLogNorm
    from matplotlib.ticker import ScalarFormatter
    if not FFMpegWriter.isAvailable():
        raise RuntimeError('ffmpeg unavailable')
    output = Path(args.output)
    output.mkdir(exist_ok=False)
    extent = [0, mask.shape[1] * excerpt['dx_m'], 0, mask.shape[0] * excerpt['dx_m']]
    fields = dict(elevation=dict(title='Total elevation (m)', cmap='terrain', vmin=lo, vmax=hi),
                  delta=dict(title='Change from initial surface (mm)', cmap='RdBu_r', vmin=-delta_limit, vmax=delta_limit),
                  water=dict(title='Surface water depth (mm)', cmap='Blues',
                             norm=SymLogNorm(linthresh=.01, vmin=0., vmax=water_limit)))
    receipts = []
    for names, label in [(('elevation',), 'total_elevation'), (('delta',), 'delta_elevation'),
                         (('water',), 'water_depth'), (('elevation', 'delta', 'water'), 'triptych')]:
        fig, axes = plt.subplots(1, len(names), figsize=(13.2, 7.2) if len(names) > 1 else (7.2, 8.2),
                                 squeeze=False, layout='constrained')
        artists = []
        for ax, name in zip(axes[0], names):
            kw = dict(fields[name]); title = kw.pop('title')
            ax.set_facecolor('#e9e9e9')
            artist = ax.imshow(np.ma.array(np.zeros(mask.shape), mask=~mask), origin='lower',
                               extent=extent, interpolation='nearest', **kw)
            artists.append((name, artist))
            ax.set(title=title, xlabel='Model X (m)', ylabel='Model Y (m)')
            colorbar = fig.colorbar(artist, ax=ax, shrink=.8)
            if name != 'water':
                colorbar.formatter = ScalarFormatter(useOffset=False)
                colorbar.update_ticks()
        title = fig.suptitle('', fontsize=12)
        fig.supxlabel('Native snapshots; no interpolation. Equal playback per saved frame; model-time increments vary.\n'
                      'Native wind blocks and rain/recession snapshots. Water: symlog, linear below 0.01 mm.', fontsize=8)
        path = output / ('first_wind_water_' + label + '.mp4')
        writer = FFMpegWriter(fps=args.fps, codec='libx264', bitrate=3000,
                             extra_args=['-pix_fmt', 'yuv420p', '-threads', '1', '-movflags', '+faststart'])
        with writer.saving(fig, str(path), dpi=100):
            for i, row in enumerate(copied):
                with np.load(root / row['file'], allow_pickle=False) as f:
                    z, h = f['elevation_m'], f['water_depth_m']
                values = dict(elevation=z, delta=(z - initial) * 1000, water=h * 1000)
                for name, artist in artists:
                    artist.set_data(np.ma.array(values[name], mask=~mask))
                event_label = row['event_id'] or 'initial landscape'
                title.set_text(f"First wind-water pair | {event_label} / {row['phase']}\n"
                               f"Elapsed model time {row['physical_time_s']/3600:.5f} h ({row['physical_time_s']:.3f} s)")
                writer.grab_frame()
                if label == 'triptych' and i in (0, peak_index, len(copied) - 1):
                    tag = 'initial' if i == 0 else ('final' if i == len(copied) - 1 else 'peak_water')
                    fig.savefig(output / ('first_wind_water_' + tag + '.png'), dpi=130)
        plt.close(fig)
        receipts.append(dict(path=str(path), frames=len(copied), fps=args.fps,
                             duration_s=len(copied) / args.fps, bytes=path.stat().st_size, sha256=sha(path)))
        print(json.dumps(receipts[-1]), flush=True)
    # A live writer may append; the entire already accepted prefix must remain intact.
    after = selected_prefix(source, Path(args.progress))
    if after != rows or sha(source / 'static.npz') != manifest['static_sha256']:
        raise ValueError('original accepted diagnostic prefix changed')
    for row in rows:
        if sha(source / row['file']) != row['sha256']:
            raise ValueError('original immutable diagnostic frame changed during rendering')
    report = dict(scope='first accepted wind-water pair only', complete=True,
        entire_simulation_complete=False, source_accepted_prefix_unchanged=True, original_frames_bitwise_preserved=True,
        frame_count=len(copied), native_start_s_hex=copied[0]['physical_time_s_hex'],
        native_end_s_hex=copied[-1]['physical_time_s_hex'], native_end_s=copied[-1]['physical_time_s'],
        initial_reference_preserved=True, interpolation=False, equal_playback_per_native_snapshot=True,
        bounds=dict(elevation_m=[lo, hi], delta_mm=[-delta_limit, delta_limit], water_mm=[0., water_limit]),
        peak_surface_water_volume_m3=peak_volume, peak_water_frame_index=peak_index,
        source_static_sha256=manifest['static_sha256'], history_manifest_sha256=sha(root / 'manifest.json'),
        source_helper_sha256=args.preprocessing_sha256, render_source_sha256=sha(__file__), receipts=receipts)
    (output / 'render_receipt.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
