"""Bounded, opt-in surface diagnostics for retrospective scenario movies.

Snapshots are read-only diagnostic copies, never checkpoints. This module
does not advance clocks, call transport, or update any native physical state.
"""
from __future__ import annotations

import hashlib
import datetime as dt
import json
import math
from pathlib import Path

import numpy as np


class MovieCaptureError(ValueError):
    code = 'movie_capture'


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n'


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class MovieHistory:
    """Append independently hashed frames with explicit finite disk/memory caps."""

    def __init__(self, directory, active_mask, dx_m, dy_m, *, provenance=None,
                 max_frames=512, max_frame_bytes=4 << 20, max_total_bytes=384 << 20):
        mask = np.asarray(active_mask)
        if mask.dtype != np.bool_ or mask.ndim != 2 or not mask.any():
            raise MovieCaptureError('a nonempty two-dimensional boolean physical mask is required')
        if any(not math.isfinite(float(v)) or v <= 0 for v in (dx_m, dy_m)):
            raise MovieCaptureError('positive finite grid spacing required')
        if any(type(v) is not int or v <= 0 for v in (max_frames, max_frame_bytes, max_total_bytes)):
            raise MovieCaptureError('positive integer movie caps required')
        if max_frames > 512 or max_frame_bytes > 4 << 20 or max_total_bytes > 384 << 20:
            raise MovieCaptureError('movie request exceeds this bounded surface profile')
        # Six float64 surface planes per frame; np.savez overhead is bounded.
        if mask.size * 6 * 8 + (64 << 10) > max_frame_bytes:
            raise MovieCaptureError('surface frame does not fit the admitted frame budget')
        self.path = Path(directory)
        self.path.mkdir(exist_ok=False)
        self.mask = mask.copy()
        self.mask.flags.writeable = False
        self.dx_m, self.dy_m = float(dx_m), float(dy_m)
        self.max_frames, self.max_frame_bytes, self.max_total_bytes = max_frames, max_frame_bytes, max_total_bytes
        self.count = self.total_bytes = 0
        self.last_time = None
        self.complete = False
        self.initial_elevation = None
        self.provenance = {} if provenance is None else dict(provenance)
        reserved = {'schema', 'complete', 'shape', 'dx_m', 'dy_m', 'origin', 'frame_count',
                    'total_frame_bytes', 'initial_biomass_kg', 'index_sha256', 'static_sha256',
                    'static_bytes', 'max_frames', 'max_frame_bytes', 'max_total_bytes',
                    'snapshot_interpolation', 'rain_interval_s', 'recession_interval_s',
                    'diagnostics_are_restart'}
        if reserved.intersection(self.provenance) or len(_json(self.provenance).encode()) > 65536:
            raise MovieCaptureError('invalid movie provenance or reserved schema keys')
        self.initial_biomass_kg = None
        self._index = self.path / 'index.jsonl'
        self._index.touch(exist_ok=False)
        self._manifest()

    @property
    def retained_bytes(self):
        return self.mask.nbytes + (0 if self.initial_elevation is None else self.initial_elevation.nbytes) + 65536

    def _manifest(self):
        record = dict(schema='masy.movie_history.v1', complete=self.complete,
            shape=list(self.mask.shape), dx_m=self.dx_m, dy_m=self.dy_m, origin='lower',
            frame_count=self.count, total_frame_bytes=self.total_bytes,
            max_frames=self.max_frames, max_frame_bytes=self.max_frame_bytes,
            max_total_bytes=self.max_total_bytes, initial_biomass_kg=self.initial_biomass_kg,
            snapshot_interpolation=False, rain_interval_s=2.0, recession_interval_s=10.0,
            diagnostics_are_restart=False, **self.provenance)
        static = self.path / 'static.npz'
        if static.exists():
            record.update(static_sha256=_sha(static), static_bytes=static.stat().st_size)
        record['index_sha256'] = _sha(self._index)
        tmp = self.path / 'manifest.tmp'
        tmp.write_text(_json(record))
        tmp.replace(self.path / 'manifest.json')

    def append(self, *, elevation_m, water_depth_m, soil_water_m, biomass_kg_m2, metadata):
        if self.complete or self.count >= self.max_frames:
            raise MovieCaptureError('closed history or frame count budget exhausted')
        time_s = float(metadata['physical_time_s'])
        if not math.isfinite(time_s) or time_s < 0 or (self.last_time is not None and time_s < self.last_time):
            raise MovieCaptureError('finite nondecreasing native physical time required')
        arrays = dict(elevation_m=elevation_m, water_depth_m=water_depth_m,
                      soil_water_m=soil_water_m, biomass_kg_m2=biomass_kg_m2)
        for name, array in arrays.items():
            expected = (3, *self.mask.shape) if name == 'soil_water_m' else self.mask.shape
            if type(array) is not np.ndarray or array.dtype != np.float64 or array.shape != expected:
                raise MovieCaptureError('native float64 surface shape required: ' + name)
            if not np.isfinite(array).all():
                raise MovieCaptureError('nonfinite diagnostic array: ' + name)
            if name != 'elevation_m' and np.any(array < 0):
                raise MovieCaptureError('negative physical inventory in diagnostic: ' + name)
        if self.initial_elevation is None:
            if metadata['phase'] != 'initial':
                raise MovieCaptureError('initial landscape must be the first recorded frame')
            self.initial_elevation = elevation_m.copy()
            self.initial_elevation.flags.writeable = False
            self.initial_biomass_kg = float(metadata['total_biomass_kg'])
            with (self.path / 'static.npz').open('xb') as stream:
                np.savez_compressed(stream, active_mask=self.mask, initial_elevation_m=self.initial_elevation)
        # No caller array is modified, nor is a full voxel/deep state retained.
        name = f'frame_{self.count:06d}.npz'
        target, tmp = self.path / name, self.path / (name + '.tmp')
        with tmp.open('xb') as stream:
            np.savez_compressed(stream, **arrays)
        size = tmp.stat().st_size
        if size > self.max_frame_bytes or self.total_bytes + size > self.max_total_bytes:
            tmp.unlink()
            raise MovieCaptureError('encoded movie history exceeds its declared disk budget')
        tmp.rename(target)
        row = dict(metadata, index=self.count, file=name, sha256=_sha(target), bytes=size,
                   physical_time_s=time_s, physical_time_s_hex=time_s.hex())
        with self._index.open('a') as stream:
            stream.write(_json(row))
        self.count += 1
        self.total_bytes += size
        self.last_time = time_s
        self._manifest()

    def close(self):
        if self.count == 0:
            raise MovieCaptureError('cannot complete an empty movie history')
        self.complete = True
        self._manifest()
        return dict(path=str(self.path), manifest_sha256=_sha(self.path / 'manifest.json'),
                    frame_count=self.count, total_frame_bytes=self.total_bytes, complete=True,
                    diagnostics_are_restart=False)


class TerrainMovieObserver:
    """Read the exact active native bed/water and accepted LEAF population."""

    def __init__(self, directory, mask, geometry, *, provenance):
        for key in ('source_lock_sha256', 'input_manifest_sha256'):
            value = provenance.get(key)
            if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
                raise MovieCaptureError('bare SHA-256 identity required: ' + key)
        self.history = MovieHistory(directory, mask, geometry.dx_m, geometry.dx_m, provenance=provenance)
        self.geometry = geometry
        self.biomass = None
        self.total_biomass = 0.0
        self.event = None
        self.event_id = 0
        self.event_origin = self.rain_end_elapsed = self.last_water_time = None
        self.quiet_was_ready = False
        self.event_extra = 0

    @property
    def retained_bytes(self):
        return self.history.retained_bytes + (0 if self.biomass is None else self.biomass.nbytes) + 4096

    def __call__(self, session, phase, *, day=None, state=None, event=None, extra=0):
        if phase == 'water_start':
            self.event_id += 1
            self.event = event
            self.event_origin = float(state.t_s)
            edges = np.asarray(event.schedule.edges_s)
            positive = (np.asarray(event.schedule.intensity_mm_per_h) > 0) & (edges[1:] > self.event_origin)
            self.rain_end_elapsed = float(edges[1:][positive][-1])-self.event_origin if positive.any() else None
            self.last_water_time = 0.0
            self.quiet_was_ready = False
            self.event_extra = int(extra)
        if phase == 'water_progress':
            elapsed = float(state.t_s) - self.event_origin
            raining = self.rain_end_elapsed is not None and elapsed <= self.rain_end_elapsed
            interval = 2.0 if raining else 10.0
            quiet = bool(state.quiet.ready)
            quiet_edge = quiet and not self.quiet_was_ready and elapsed > self.last_water_time
            self.quiet_was_ready = quiet
            if elapsed - self.last_water_time < interval - 1e-8 and not quiet_edge:
                return
            self.last_water_time = elapsed
            phase = 'rain' if raining else 'recession'
        during_water = phase in ('water_start', 'rain', 'recession', 'water_end')
        self._capture(session, phase, day=day, state=state, extra=self.event_extra if during_water else extra)
        if phase == 'water_end':
            # Do not retain a completed native event/bed across daily updates.
            self.event = None
            self.event_origin = self.rain_end_elapsed = self.last_water_time = None
            self.event_extra = 0

    def _capture(self, session, phase, *, day, state, extra):
        from maple.core.backend import to_host
        from maple_syrup.sediment_bed import current_routing_surface_m
        native = session.lineage.head if state is None else state
        bed = native.bed
        context = session.wind._context if state is None else self.event.context
        n = self.history.mask.size
        # The owning Dense surface diagnostic validates its own partition.
        # Price its temporary masks/reductions without exporting that volume.
        scratch = 4 * int(bed.voxel_column.mass_kg.nbytes) + 256*n + (4 << 20)
        plant_work = 256 * int(session.plants.base.n) if phase in ('initial', 'day_end', 'wind_end', 'final') else 0
        h, d = session._held(extra)
        session.policy.admit(h + scratch + plant_work, d + scratch, 'bounded movie surface snapshot')
        if self.biomass is None or phase in ('day_end', 'wind_end', 'final'):
            from leaf.state import REMOVED
            plants = session.plants.snapshot_state()
            row, col = plants.domain.cell_indices(plants.x_m, plants.y_m)
            selected = plants.status != REMOVED
            if not self.history.mask[row[selected], col[selected]].all():
                raise MovieCaptureError('a retained plant lies outside the physical movie footprint')
            cells = row[selected] * self.history.mask.shape[1] + col[selected]
            mass = np.bincount(cells, weights=plants.agb_dry_kg[selected], minlength=n)
            self.biomass = (mass / (self.geometry.dx_m**2)).reshape(self.history.mask.shape)
            self.total_biomass = float(plants.agb_dry_kg[selected].sum())
        elevation = np.asarray(to_host(current_routing_surface_m(bed, context)), dtype=np.float64)
        if state is None:
            water = native.surface_depth_m
            soil = native.root.water_state.water_m
            physical_time = float(native.t_s)
        else:
            water = native.hydraulic.depth_m
            soil = self.event.vertical.current_payload(native.hydraulic.soil_water_m).state.water_m
            physical_time = float(native.t_s)
        shape = self.history.mask.shape
        water = np.asarray(to_host(water), dtype=np.float64).reshape(shape)
        soil = np.asarray(to_host(soil), dtype=np.float64).reshape(3, *shape)
        date = day.date.isoformat() if day is not None else (
            session._anchor.date() + dt.timedelta(days=min(session.accepted_days, session.plan.day_count-1))).isoformat()
        during_water = phase in ('water_start', 'rain', 'recession', 'water_end')
        metadata = dict(physical_time_s=physical_time, phase=phase, nominal_date=date,
            event_id=self.event_id if during_water else None,
            event_elapsed_s=physical_time-self.event_origin if during_water else None,
            rain_end_elapsed_s=self.rain_end_elapsed if during_water else None,
            accepted_days=session.accepted_days, growth_updates=session.plants.counters()['growth_updates'],
            total_biomass_kg=self.total_biomass)
        self.history.append(elevation_m=elevation, water_depth_m=water, soil_water_m=soil,
                            biomass_kg_m2=self.biomass, metadata=metadata)
