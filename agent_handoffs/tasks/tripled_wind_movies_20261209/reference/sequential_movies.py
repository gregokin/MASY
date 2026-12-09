"""Stream bounded native surface diagnostics for bare sequential scenarios.

Frames contain elevations and surface-water depths only. They are neither
model states nor restart checkpoints. No physical object is retained.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import shutil

import numpy as np


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class SurfaceHistory:
    """One immutable initial reference and independently hashed surface frames."""

    def __init__(self, directory, mask, dx_m, *, provenance=None,
                 max_frames=1024, max_total_bytes=2 << 30):
        if (type(mask) is not np.ndarray or mask.dtype != np.bool_ or mask.ndim != 2
                or not mask.any() or mask.size > 131072):
            raise ValueError("nonempty native footprint <=131072 bounding cells required")
        if not math.isfinite(float(dx_m)) or dx_m <= 0:
            raise ValueError("positive finite cell spacing required")
        if (type(max_frames) is not int or not 1 <= max_frames <= 2048
                or type(max_total_bytes) is not int or not 1 <= max_total_bytes <= 4 << 30):
            raise ValueError("movie request exceeds the sequential surface profile's finite caps")
        self.provenance = dict(provenance or {})
        if len(_json(self.provenance).encode()) > 65536:
            raise ValueError("movie provenance exceeds its cap")
        self.path = Path(directory)
        self.path.mkdir(exist_ok=False)
        self.mask = mask.copy()
        self.mask.flags.writeable = False
        self.dx_m = float(dx_m)
        self.max_frames, self.max_total_bytes = max_frames, max_total_bytes
        self.initial_elevation = None
        self.count = self.total_bytes = 0
        self.last_time = None
        self.complete = False
        self._index = self.path / "index.jsonl"
        self._index.touch(exist_ok=False)
        self._manifest()

    @property
    def retained_bytes(self):
        return int(self.mask.nbytes + (0 if self.initial_elevation is None else
                                     self.initial_elevation.nbytes) + 65536)

    def _manifest(self):
        record = dict(schema="masy.sequential_surface_history.v1", complete=self.complete,
                      shape=list(self.mask.shape), dx_m=self.dx_m, origin="lower",
                      frame_count=self.count, total_frame_bytes=self.total_bytes,
                      max_frames=self.max_frames, max_total_bytes=self.max_total_bytes,
                      index_sha256=_sha(self._index), provenance=self.provenance,
                      diagnostics_are_restart=False, interpolated=False)
        if (self.path / "static.npz").is_file():
            record["static_sha256"] = _sha(self.path / "static.npz")
        tmp = self.path / "manifest.tmp"
        tmp.write_text(_json(record))
        tmp.replace(self.path / "manifest.json")

    def append(self, *, elevation_m, water_depth_m, metadata):
        if self.complete or self.count >= self.max_frames:
            raise ValueError("closed surface history or exhausted frame cap")
        if type(metadata) is not dict or not {"physical_time_s", "phase", "event_id"} <= metadata.keys():
            raise ValueError("native time, phase and event identity required")
        if {"index", "file", "sha256", "bytes", "physical_time_s_hex"} & metadata.keys():
            raise ValueError("reserved surface frame metadata")
        t = float(metadata["physical_time_s"])
        if not math.isfinite(t) or t < 0 or (self.last_time is not None and t < self.last_time):
            raise ValueError("finite nondecreasing native time required")
        if len(_json(metadata).encode()) > 16384:
            raise ValueError("surface frame metadata exceeds its cap")
        for name, a in (("elevation", elevation_m), ("water", water_depth_m)):
            if (type(a) is not np.ndarray or a.dtype != np.float64 or a.shape != self.mask.shape
                    or not np.isfinite(a).all()):
                raise ValueError("native finite float64 surface shape required: " + name)
        if np.any(water_depth_m < 0) or np.any(water_depth_m[~self.mask] != 0):
            raise ValueError("water must be nonnegative and absent outside the footprint")
        if shutil.disk_usage(self.path).free < elevation_m.nbytes + water_depth_m.nbytes + (16 << 20):
            raise ValueError("insufficient disk space for a bounded surface frame")
        if self.initial_elevation is None:
            if metadata["phase"] != "initial":
                raise ValueError("initial reference must be the first frame")
            initial = elevation_m.copy()
            initial.flags.writeable = False
            with (self.path / "static.npz").open("xb") as f:
                np.savez_compressed(f, active_mask=self.mask, initial_elevation_m=initial)
            self.initial_elevation = initial
        name = f"frame_{self.count:06d}.npz"
        target, tmp = self.path / name, self.path / (name + ".tmp")
        with tmp.open("xb") as f:
            np.savez_compressed(f, elevation_m=elevation_m, water_depth_m=water_depth_m)
        size = tmp.stat().st_size
        if size > 4 << 20 or size + self.total_bytes > self.max_total_bytes:
            tmp.unlink()
            raise ValueError("surface frame exceeds its encoded byte cap")
        tmp.rename(target)
        row = dict(metadata, index=self.count, file=name, sha256=_sha(target), bytes=size,
                   physical_time_s=t, physical_time_s_hex=t.hex())
        with self._index.open("a") as f:
            f.write(_json(row))
        self.count += 1
        self.total_bytes += size
        self.last_time = t
        self._manifest()

    def close(self):
        if self.count == 0:
            raise ValueError("cannot complete an empty surface history")
        self.complete = True
        self._manifest()
        return dict(path=str(self.path), complete=True, frame_count=self.count,
                    manifest_sha256=_sha(self.path / "manifest.json"),
                    total_frame_bytes=self.total_bytes, diagnostics_are_restart=False)


def open_history(directory):
    """Validate a completed diagnostic archive before rendering any frame."""
    root = Path(directory).resolve(strict=True)
    m = json.loads((root / "manifest.json").read_text())
    if m.get("schema") != "masy.sequential_surface_history.v1" or m.get("complete") is not True:
        raise ValueError("complete sequential surface history required")
    if _sha(root / "index.jsonl") != m["index_sha256"] or _sha(root / "static.npz") != m["static_sha256"]:
        raise ValueError("surface index/static identity changed")
    if (root / "index.jsonl").stat().st_size > 32 << 20:
        raise ValueError("surface index exceeds its read cap")
    rows = [json.loads(line) for line in (root / "index.jsonl").read_text().splitlines()]
    if not 0 < len(rows) == m["frame_count"] <= 2048:
        raise ValueError("surface frame count differs")
    with np.load(root / "static.npz", allow_pickle=False) as f:
        mask, initial = f["active_mask"], f["initial_elevation_m"]
    if (mask.dtype != np.bool_ or list(mask.shape) != m["shape"] or mask.size > 131072
            or initial.dtype != np.float64 or initial.shape != mask.shape):
        raise ValueError("surface static shape/dtype differs")
    previous = -math.inf
    for i, r in enumerate(rows):
        if (r["index"] != i or r["file"] != f"frame_{i:06d}.npz"
                or not math.isfinite(r["physical_time_s"]) or r["physical_time_s"] < previous):
            raise ValueError("surface frame order differs")
        path = root / r["file"]
        if path.is_symlink() or path.stat().st_size != r["bytes"] or r["bytes"] > 4 << 20 or _sha(path) != r["sha256"]:
            raise ValueError("surface frame identity changed")
        previous = r["physical_time_s"]
    return root, m, rows, mask, initial
