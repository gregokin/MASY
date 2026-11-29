#!/usr/bin/env python3
"""Bounded read-only renderer for a ``masy.movie_history.v1`` streaming history.

    render_scenario_movies.py HISTORY OUTPUT [--fps 12] [--overwrite]
                     [--storm-event-id N] [--water-scale {linear,log}]

Reads a complete history directory (manifest.json, index.jsonl, static.npz and
one NPZ per frame) and writes storm_water.mp4, storm_bed_change.mp4,
storm_soil_water.mp4, combined_wind_water_growth.mp4, contact_sheet.png and
render_receipt.json into OUTPUT.

The renderer only displays recorded fields.  It runs no model, implements no
physics and never interpolates in space or time.  The only arithmetic on data
is unit display scaling (m -> mm) and differences of recorded fields/clocks.
Exactly one frame's arrays are held in memory at a time (plus one reference
elevation array), and every frame is size- and SHA-256-checked before use.
The history directory is opened read-only and never modified.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import io
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import threading
import zipfile
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.cm  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.colors import LogNorm, Normalize  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

# ----------------------------------------------------------------------------
# Contract constants
# ----------------------------------------------------------------------------
SCHEMA = "masy.movie_history.v1"
RECEIPT_SCHEMA = "masy.movie_render_receipt.v1"
MIB = 1024 * 1024
MAX_FRAMES = 512
MAX_FRAME_BYTES = 4 * MIB
MAX_TOTAL_BYTES = 384 * MIB
MAX_MANIFEST_BYTES = 1 * MIB
MAX_INDEX_BYTES = 2 * MIB
MAX_STATIC_BYTES = MAX_FRAME_BYTES
MAX_CELLS = 1 << 20          # renderer memory bound on ny*nx (decompressed arrays)
NPY_HEADER_SLACK = 4096      # allowance for the .npy header inside an NPZ member
SOIL_LAYERS = 3
MM_PER_M = 1000.0

PHASES = ("initial", "wind_start", "wind_end", "water_start", "rain",
          "recession", "water_end", "day_end", "final")
WATER_PHASES = ("water_start", "rain", "recession", "water_end")
HOLD_PHASES = ("initial", "wind_start", "wind_end", "day_end", "final")
HOLD_SECONDS = 0.9           # boundary frames are held about 0.8-1 s of video

FRAME_NAME_RE = re.compile(r"^frame_[0-9]{1,12}\.npz$")
HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")

MOVIES = ("storm_water.mp4", "storm_bed_change.mp4", "storm_soil_water.mp4",
          "combined_wind_water_growth.mp4")
CONTACT_SHEET = "contact_sheet.png"
RECEIPT = "render_receipt.json"

NODATA_COLOR = "#8c8c8c"     # outside the native irregular active mask
DRY_COLOR = "#ffffff"        # water depth <= 0
BARE_COLOR = "#d9c7a3"       # biomass <= 0
DPI = 100

CAPTION = (
    "Recorded model snapshots shown in sequence. Video time is NOT proportional to physical time "
    "(variable time compression;\nsome recorded states are held as repeated identical frames). "
    "No spatial or temporal interpolation; nearest-pixel rendering; fixed colour scales.\n"
    "Axes are model x / model y in metres (row 0 at low model y). Grey = outside the native active mask."
)


class RenderError(Exception):
    """Any validation or rendering failure; the message is shown to the user."""


def fail(message: str) -> "None":
    raise RenderError(message)


# ----------------------------------------------------------------------------
# Small validation helpers
# ----------------------------------------------------------------------------
def is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def is_finite_number(value: Any) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_bounded(path: str, cap: int, what: str) -> bytes:
    """Read a regular, non-symlink file of at most ``cap`` bytes, read-only."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        if stat.S_ISLNK(os.lstat(path).st_mode):
            fail(f"{what}: symlinks are not allowed ({path})")
        fd = os.open(path, flags)
    except OSError as exc:
        fail(f"{what}: cannot open {path}: {exc}")
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode):
            fail(f"{what}: not a regular file ({path})")
        if info.st_size > cap:
            fail(f"{what}: {info.st_size} bytes exceeds cap of {cap} bytes ({path})")
        data = handle.read(cap + 1)
    if len(data) != info.st_size:
        fail(f"{what}: size changed while reading ({path})")
    return data


def _reject_constant(token: str) -> None:
    raise ValueError(f"non-finite JSON constant {token!r}")


def parse_json_object(text: str, what: str) -> Dict[str, Any]:
    try:
        value = json.loads(text, parse_constant=_reject_constant)
    except ValueError as exc:
        fail(f"{what}: invalid JSON: {exc}")
    if not isinstance(value, dict):
        fail(f"{what}: expected a JSON object")
    return value


def need(obj: Dict[str, Any], key: str, what: str) -> Any:
    if key not in obj:
        fail(f"{what}: missing required key {key!r}")
    return obj[key]


def load_npz(data: bytes, spec: Dict[str, Tuple[type, Tuple[int, ...]]],
             what: str) -> Dict[str, np.ndarray]:
    """Decode an NPZ with exactly the arrays in ``spec`` (dtype and shape checked).

    Declared decompressed member sizes are checked before decoding so a small
    compressed file cannot expand beyond the expected array sizes.
    """
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            members = archive.infolist()
            names = sorted(member.filename for member in members)
            if names != sorted(name + ".npy" for name in spec):
                fail(f"{what}: NPZ members {names} do not match the required arrays {sorted(spec)}")
            for member in members:
                dtype, shape = spec[member.filename[:-4]]
                limit = int(np.prod(shape)) * np.dtype(dtype).itemsize + NPY_HEADER_SLACK
                if member.file_size > limit:
                    fail(f"{what}: member {member.filename} declares {member.file_size} bytes, "
                         f"more than the {limit} allowed for its shape")
        arrays: Dict[str, np.ndarray] = {}
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            for name, (dtype, shape) in spec.items():
                array = archive[name]
                if array.dtype != np.dtype(dtype):
                    fail(f"{what}: {name} has dtype {array.dtype}, expected native {np.dtype(dtype)}")
                if array.shape != shape:
                    fail(f"{what}: {name} has shape {array.shape}, expected {shape}")
                arrays[name] = array
        return arrays
    except RenderError:
        raise
    except Exception as exc:  # corrupt zip / npy payloads raise many types
        fail(f"{what}: unreadable NPZ: {type(exc).__name__}: {exc}")


# ----------------------------------------------------------------------------
# History model
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Row:
    ordinal: int                 # 0-based position in index.jsonl
    index: int
    file: str
    sha256: str
    nbytes: int
    physical_time_s: float
    phase: str
    nominal_date: str
    event_id: Optional[int]
    event_elapsed_s: Optional[float]
    rain_end_elapsed_s: Optional[float]
    accepted_days: int
    growth_updates: int
    total_biomass_kg: float
    growth_step: bool            # growth_updates rose relative to the previous row
    hold: bool                   # boundary frame held in the combined movie

    def describe(self) -> Dict[str, Any]:
        return {"index": self.index, "file": self.file, "phase": self.phase,
                "physical_time_s": self.physical_time_s, "nominal_date": self.nominal_date,
                "event_id": self.event_id, "event_elapsed_s": self.event_elapsed_s,
                "rain_end_elapsed_s": self.rain_end_elapsed_s,
                "accepted_days": self.accepted_days, "growth_updates": self.growth_updates,
                "total_biomass_kg": self.total_biomass_kg}


def parse_row(raw: Dict[str, Any], ordinal: int, previous: Optional[Row]) -> Row:
    what = f"index.jsonl row {ordinal + 1}"
    index = need(raw, "index", what)
    if not is_int(index) or index < 0:
        fail(f"{what}: index must be a non-negative integer")
    if previous is not None and index <= previous.index:
        fail(f"{what}: index {index} is not strictly increasing")

    name = need(raw, "file", what)
    if not isinstance(name, str) or not FRAME_NAME_RE.match(name):
        fail(f"{what}: file name {name!r} is not of the form frame_NNNNNN.npz")
    if index != ordinal or name != f"frame_{index:06d}.npz":
        fail(f"{what}: index/file must match the contiguous published frame ordinal")
    digest = need(raw, "sha256", what)
    if not isinstance(digest, str) or not HEX64_RE.match(digest):
        fail(f"{what}: sha256 is not 64 hex characters")
    nbytes = need(raw, "bytes", what)
    if not is_int(nbytes) or not 0 < nbytes <= MAX_FRAME_BYTES:
        fail(f"{what}: bytes must be in 1..{MAX_FRAME_BYTES}")

    time_s = need(raw, "physical_time_s", what)
    time_hex = need(raw, "physical_time_s_hex", what)
    if not is_finite_number(time_s):
        fail(f"{what}: physical_time_s must be a finite number")
    try:
        exact = float.fromhex(time_hex) if isinstance(time_hex, str) else None
    except (ValueError, OverflowError):
        exact = None
    if exact is None or exact != float(time_s):
        fail(f"{what}: physical_time_s_hex {time_hex!r} does not exactly equal physical_time_s")
    if previous is not None and exact < previous.physical_time_s:
        fail(f"{what}: physical_time_s decreases")

    phase = need(raw, "phase", what)
    if phase not in PHASES:
        fail(f"{what}: unknown phase {phase!r}")
    date = need(raw, "nominal_date", what)
    try:
        if not isinstance(date, str) or len(date) != 10:
            raise ValueError
        datetime.date.fromisoformat(date)
    except ValueError:
        fail(f"{what}: nominal_date {date!r} is not YYYY-MM-DD")

    event_id = need(raw, "event_id", what)
    if event_id is not None and (not is_int(event_id) or event_id < 1):
        fail(f"{what}: event_id must be null or an integer >= 1")
    elapsed = need(raw, "event_elapsed_s", what)
    rain_end = need(raw, "rain_end_elapsed_s", what)
    for label, value in (("event_elapsed_s", elapsed), ("rain_end_elapsed_s", rain_end)):
        if value is not None and not is_finite_number(value):
            fail(f"{what}: {label} must be null or a finite number")
    if phase in WATER_PHASES and (event_id is None or elapsed is None):
        fail(f"{what}: water phase {phase!r} requires event_id and event_elapsed_s")

    days = need(raw, "accepted_days", what)
    growth = need(raw, "growth_updates", what)
    for label, value in (("accepted_days", days), ("growth_updates", growth)):
        if not is_int(value) or value < 0:
            fail(f"{what}: {label} must be a non-negative integer")
    biomass = need(raw, "total_biomass_kg", what)
    if not is_finite_number(biomass):
        fail(f"{what}: total_biomass_kg must be a finite number")

    growth_step = previous is not None and growth > previous.growth_updates
    return Row(ordinal=ordinal, index=index, file=name, sha256=digest.lower(), nbytes=nbytes,
               physical_time_s=exact, phase=phase, nominal_date=date, event_id=event_id,
               event_elapsed_s=None if elapsed is None else float(elapsed),
               rain_end_elapsed_s=None if rain_end is None else float(rain_end),
               accepted_days=days, growth_updates=growth, total_biomass_kg=float(biomass),
               growth_step=growth_step, hold=phase in HOLD_PHASES or growth_step)


class History:
    """Validated metadata of a history directory plus a one-frame-at-a-time loader."""

    def __init__(self, directory: str) -> None:
        if os.path.islink(directory.rstrip(os.sep) or directory):
            fail(f"history directory must not be a symlink: {directory}")
        if not os.path.isdir(directory):
            fail(f"history directory not found: {directory}")
        self.directory = os.path.realpath(directory)

        manifest_bytes = read_bounded(self._path("manifest.json"), MAX_MANIFEST_BYTES, "manifest.json")
        self.manifest_sha256 = sha256_hex(manifest_bytes)
        self._load_manifest(manifest_bytes)

        index_bytes = read_bounded(self._path("index.jsonl"), MAX_INDEX_BYTES, "index.jsonl")
        self.index_sha256 = sha256_hex(index_bytes)
        if self.index_sha256 != self.expected_index_sha256:
            fail("index.jsonl: SHA-256 does not match manifest.json")
        self._load_index(index_bytes)

        static_bytes = read_bounded(self._path("static.npz"), MAX_STATIC_BYTES, "static.npz")
        self.static_sha256 = sha256_hex(static_bytes)
        if (self.static_sha256 != self.expected_static_sha256
                or len(static_bytes) != self.expected_static_bytes):
            fail("static.npz: size or SHA-256 does not match manifest.json")
        static = load_npz(static_bytes, {"active_mask": (np.bool_, self.shape),
                                         "initial_elevation_m": (np.float64, self.shape)},
                          "static.npz")
        self.active: np.ndarray = static["active_mask"]
        self.initial_elevation: np.ndarray = static["initial_elevation_m"]
        if not self.active.any():
            fail("static.npz: active_mask has no active cells")
        if not np.isfinite(self.initial_elevation[self.active]).all():
            fail("static.npz: initial_elevation_m is not finite on the active mask")

        ny, nx = self.shape
        self.frame_spec = {"elevation_m": (np.float64, (ny, nx)),
                           "water_depth_m": (np.float64, (ny, nx)),
                           "soil_water_m": (np.float64, (SOIL_LAYERS, ny, nx)),
                           "biomass_kg_m2": (np.float64, (ny, nx))}

    def _path(self, name: str) -> str:
        return os.path.join(self.directory, name)

    def _load_manifest(self, data: bytes) -> None:
        what = "manifest.json"
        try:
            manifest = parse_json_object(data.decode("utf-8"), what)
        except UnicodeDecodeError as exc:
            fail(f"{what}: not UTF-8: {exc}")
        if need(manifest, "schema", what) != SCHEMA:
            fail(f"{what}: schema must be {SCHEMA!r}")
        if need(manifest, "complete", what) is not True:
            fail(f"{what}: history is not marked complete; refusing to render")
        shape = need(manifest, "shape", what)
        if (not isinstance(shape, list) or len(shape) != 2
                or not all(is_int(n) and n >= 1 for n in shape)):
            fail(f"{what}: shape must be [ny, nx] with positive integers")
        if shape[0] * shape[1] > MAX_CELLS:
            fail(f"{what}: shape {shape} exceeds the renderer bound of {MAX_CELLS} cells")
        self.shape: Tuple[int, int] = (shape[0], shape[1])
        self.dx = need(manifest, "dx_m", what)
        self.dy = need(manifest, "dy_m", what)
        for label, value in (("dx_m", self.dx), ("dy_m", self.dy)):
            if not is_finite_number(value) or value <= 0:
                fail(f"{what}: {label} must be a positive finite number")
        if need(manifest, "origin", what) != "lower":
            fail(f"{what}: origin must be 'lower'")
        self.initial_biomass_kg = need(manifest, "initial_biomass_kg", what)
        if not is_finite_number(self.initial_biomass_kg):
            fail(f"{what}: initial_biomass_kg must be a finite number")
        self.source_lock_sha256 = need(manifest, "source_lock_sha256", what)
        self.input_manifest_sha256 = need(manifest, "input_manifest_sha256", what)
        for label, value in (("source_lock_sha256", self.source_lock_sha256),
                             ("input_manifest_sha256", self.input_manifest_sha256)):
            if not isinstance(value, str) or not HEX64_RE.match(value):
                fail(f"{what}: {label} is not 64 hex characters")
        self.frame_count = need(manifest, "frame_count", what)
        if not is_int(self.frame_count) or not 1 <= self.frame_count <= MAX_FRAMES:
            fail(f"{what}: frame_count must be in 1..{MAX_FRAMES}")
        self.total_frame_bytes = need(manifest, "total_frame_bytes", what)
        if not is_int(self.total_frame_bytes) or not 0 < self.total_frame_bytes <= MAX_TOTAL_BYTES:
            fail(f"{what}: total_frame_bytes must be in 1..{MAX_TOTAL_BYTES}")
        self.expected_index_sha256 = need(manifest, "index_sha256", what)
        self.expected_static_sha256 = need(manifest, "static_sha256", what)
        for label, value in (("index_sha256", self.expected_index_sha256),
                             ("static_sha256", self.expected_static_sha256)):
            if not isinstance(value, str) or not HEX64_RE.match(value):
                fail(f"{what}: {label} is not 64 hex characters")
        self.expected_static_bytes = need(manifest, "static_bytes", what)
        if not is_int(self.expected_static_bytes) or not 0 < self.expected_static_bytes <= MAX_STATIC_BYTES:
            fail(f"{what}: invalid static_bytes")
        ny, nx = self.shape
        # imshow extent: fixed model-coordinate box [0, nx*dx] x [0, ny*dy] in metres.
        self.extent = (0.0, nx * float(self.dx), 0.0, ny * float(self.dy))

    def _load_index(self, data: bytes) -> None:
        try:
            lines = data.decode("utf-8").split("\n")
        except UnicodeDecodeError as exc:
            fail(f"index.jsonl: not UTF-8: {exc}")
        if lines and lines[-1] == "":
            lines.pop()
        if len(lines) != self.frame_count:
            fail(f"index.jsonl: {len(lines)} rows but manifest frame_count is {self.frame_count}")
        rows: List[Row] = []
        seen = set()
        for ordinal, line in enumerate(lines):
            if not line.strip():
                fail(f"index.jsonl row {ordinal + 1}: blank line")
            raw = parse_json_object(line, f"index.jsonl row {ordinal + 1}")
            row = parse_row(raw, ordinal, rows[-1] if rows else None)
            if row.file in seen:
                fail(f"index.jsonl row {ordinal + 1}: duplicate frame file {row.file}")
            seen.add(row.file)
            rows.append(row)
        total = sum(row.nbytes for row in rows)
        if total != self.total_frame_bytes:
            fail(f"index.jsonl: frame bytes sum to {total}, manifest says {self.total_frame_bytes}")
        self.rows = rows

    def load_frame(self, row: Row) -> Dict[str, np.ndarray]:
        """Read, size-check, SHA-check and decode one frame (no caching)."""
        what = f"frame {row.file}"
        data = read_bounded(self._path(row.file), MAX_FRAME_BYTES, what)
        if len(data) != row.nbytes:
            fail(f"{what}: size {len(data)} differs from index bytes {row.nbytes}")
        if sha256_hex(data) != row.sha256:
            fail(f"{what}: SHA-256 does not match index.jsonl")
        arrays = load_npz(data, self.frame_spec, what)
        for name, array in arrays.items():
            if not np.isfinite(array[..., self.active]).all():
                fail(f"{what}: {name} is not finite on the active mask")
            if name != "elevation_m" and np.any(array[..., self.active] < 0):
                fail(f"{what}: {name} contains a negative physical inventory")
        return arrays


# ----------------------------------------------------------------------------
# Storm selection and key frames (metadata only)
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Storm:
    event_id: int
    rows: Tuple[Row, ...]        # all water-phase rows of the event, index order
    selection: str               # how the event was chosen
    events: Dict[str, Any]       # summary of every water event in the history


def select_storm(history: History, requested: Optional[int]) -> Storm:
    by_event: Dict[int, List[Row]] = {}
    for row in history.rows:
        if row.phase in WATER_PHASES:
            by_event.setdefault(row.event_id, []).append(row)  # dicts keep first-seen order
    if not by_event:
        fail("history has no water-phase rows; storm movies cannot be rendered")

    def phases(rows: List[Row]) -> Dict[str, int]:
        return {phase: sum(r.phase == phase for r in rows) for phase in WATER_PHASES}

    summary = {
        str(event_id): {
            "rows": len(rows), "phase_rows": phases(rows),
            "first_index": rows[0].index, "last_index": rows[-1].index,
            "nominal_date": rows[0].nominal_date,
            "rain_end_elapsed_s": sorted({r.rain_end_elapsed_s for r in rows
                                          if r.rain_end_elapsed_s is not None}),
        } for event_id, rows in by_event.items()}

    def complete(rows: List[Row]) -> bool:
        count = phases(rows)
        return (rows[0].phase == "water_start" and count["rain"] > 0
                and count["water_end"] > 0)

    if requested is not None:
        if requested not in by_event:
            fail(f"--storm-event-id {requested} not found; events present: {sorted(by_event)}")
        chosen, how = requested, "explicit --storm-event-id"
    else:
        chosen = next((eid for eid, rows in by_event.items() if complete(rows)), None)
        if chosen is None:
            fail("no water event has a leading water_start row plus rain and water_end rows")
        how = ("default: first event_id in index order whose rows start with water_start "
               "and include rain and water_end rows")
    rows = by_event[chosen]
    if rows[0].phase != "water_start":
        fail(f"water event {chosen}: first recorded row is {rows[0].phase!r}, not water_start; "
             "no bed-change reference frame")
    return Storm(event_id=chosen, rows=tuple(rows), selection=how, events=summary)


def select_keyframes(history: History, storm: Storm) -> List[Tuple[str, Optional[Row], str]]:
    """(label, row or None, selection rule) for the contact sheet; recorded rows only."""
    rows = history.rows

    def first(pred) -> Optional[Row]:
        return next((r for r in rows if pred(r)), None)

    def last(seq, pred) -> Optional[Row]:
        return next((r for r in reversed(seq) if pred(r)), None)

    wind_ends: List[Row] = []    # last wind_end row of each wind occurrence
    fresh = True
    for row in rows:
        if row.phase == "wind_start":
            fresh = True
        elif row.phase == "wind_end":
            if fresh or not wind_ends:
                wind_ends.append(row)
                fresh = False
            else:
                wind_ends[-1] = row

    initial = first(lambda r: r.phase == "initial")
    final = last(rows, lambda r: r.phase == "final")
    return [
        ("initial", initial or rows[0],
         "first row with phase initial" if initial else "no initial-phase row; first recorded row"),
        ("wind 1 end", wind_ends[0] if len(wind_ends) > 0 else None,
         "last wind_end row of the first wind occurrence"),
        ("rain end (last rain frame)", last(storm.rows, lambda r: r.phase == "rain"),
         f"last recorded rain-phase row of water event {storm.event_id} "
         "(nearest recorded frame to rain end; not interpolated)"),
        ("water end", last(storm.rows, lambda r: r.phase == "water_end"),
         f"last water_end row of water event {storm.event_id}"),
        ("wind 2 end", wind_ends[1] if len(wind_ends) > 1 else None,
         "last wind_end row of the second wind occurrence"),
        ("first growth update", first(lambda r: r.growth_step),
         "first row whose growth_updates counter exceeds the previous row's"),
        ("final", final or rows[-1],
         "last row with phase final" if final else "no final-phase row; last recorded row"),
    ]


# ----------------------------------------------------------------------------
# One bounded extrema pass -> fixed colour scales
# ----------------------------------------------------------------------------
class Range:
    def __init__(self) -> None:
        self.lo = math.inf
        self.hi = -math.inf

    def add(self, values: np.ndarray) -> None:
        if values.size:
            self.lo = min(self.lo, float(values.min()))
            self.hi = max(self.hi, float(values.max()))

    def as_list(self) -> Optional[List[float]]:
        return [self.lo, self.hi] if self.lo <= self.hi else None

    def max_abs(self) -> float:
        return max(abs(self.lo), abs(self.hi)) if self.lo <= self.hi else 0.0


def extrema_pass(history: History, storm: Storm) -> Dict[str, Any]:
    """Single frame-at-a-time pass; also verifies every frame's size/SHA/shape/finiteness."""
    active = history.active
    elevation, water, water_positive, biomass = Range(), Range(), Range(), Range()
    bed_from_initial, bed_from_storm_start = Range(), Range()
    soil = [Range() for _ in range(SOIL_LAYERS)]
    initial = history.initial_elevation[active]
    elevation.add(initial)
    storm_ordinals = {row.ordinal for row in storm.rows}
    reference: Optional[np.ndarray] = None

    for row in history.rows:
        frame = history.load_frame(row)
        elev = frame["elevation_m"][active]
        depth_mm = frame["water_depth_m"][active] * MM_PER_M
        elevation.add(elev)
        water.add(depth_mm)
        water_positive.add(depth_mm[depth_mm > 0])
        biomass.add(frame["biomass_kg_m2"][active])
        bed_from_initial.add((elev - initial) * MM_PER_M)
        if row.ordinal == storm.rows[0].ordinal:
            reference = elev.copy()
        if row.ordinal in storm_ordinals:
            bed_from_storm_start.add((elev - reference) * MM_PER_M)
            for layer in range(SOIL_LAYERS):
                soil[layer].add(frame["soil_water_m"][layer][active] * MM_PER_M)

    return {
        "scope": "active-mask cells only; one streaming pass over all frames",
        "elevation_m_run": elevation.as_list(),
        "water_depth_mm_run": water.as_list(),
        "water_depth_mm_positive_run": water_positive.as_list(),
        "biomass_kg_m2_run": biomass.as_list(),
        "bed_change_from_initial_mm_run": bed_from_initial.as_list(),
        "bed_change_from_water_start_mm_storm": bed_from_storm_start.as_list(),
        "soil_water_mm_per_layer_storm": [r.as_list() for r in soil],
        "max_abs_bed_change_from_initial_mm": bed_from_initial.max_abs(),
        "max_abs_bed_change_from_water_start_mm": bed_from_storm_start.max_abs(),
    }


# ----------------------------------------------------------------------------
# Display styles
# ----------------------------------------------------------------------------
@dataclass
class Style:
    title: str
    cmap: Any
    norm: Any
    label: str
    extend: str = "neither"
    floor: float = 0.0           # positive values are drawn at >= floor (log scale only)
    sentinel: Optional[float] = None  # display value for cells <= 0 (drawn in 'under' colour)


def make_cmap(name: str, under: Optional[str] = None) -> Any:
    registry = getattr(matplotlib, "colormaps", None)
    base = registry[name] if registry is not None else matplotlib.cm.get_cmap(name)
    cmap = copy.copy(base)
    cmap.set_bad(NODATA_COLOR)
    if under is not None:
        cmap.set_under(under)
    return cmap


def padded(lo: float, hi: float) -> Tuple[float, float]:
    """Display limits; a degenerate (constant-field) range gets a tiny pad."""
    if hi > lo:
        return lo, hi
    pad = max(abs(lo), 1.0) * 1e-6
    return lo - pad, hi + pad


def symmetric_limit(max_abs: float) -> Tuple[float, str]:
    if max_abs > 0:
        return max_abs, ""
    return 1e-6, " [no recorded change; nominal scale]"


def build_styles(history: History, extrema: Dict[str, Any], storm: Storm,
                 water_scale: str) -> Dict[str, Any]:
    lo, hi = padded(*extrema["elevation_m_run"])
    elevation = Style("current bed elevation", make_cmap("cividis"), Normalize(lo, hi),
                      f"elevation (m), fixed {lo:.6g} to {hi:.6g}")

    wmax = extrema["water_depth_mm_run"][1]
    positive = extrema["water_depth_mm_positive_run"]
    cmap = make_cmap("viridis", under=DRY_COLOR)
    if wmax <= 0 or positive is None:
        water = Style("water depth [no water recorded on active cells]", cmap, Normalize(0.0, 1.0),
                      "water depth (mm), linear, nominal 0 to 1; depth <= 0 white",
                      extend="min", sentinel=-1.0)
    elif water_scale == "log":
        vmin = max(positive[0], wmax * 1e-4)
        vmin, vmax = (vmin, wmax) if wmax > vmin else (vmin * 0.5, wmax)
        water = Style("water depth (log colour scale)", cmap, LogNorm(vmin, vmax),
                      f"water depth (mm), LOG, fixed display range {vmin:.3g} to {vmax:.4g};\n"
                      f"wet cells below {vmin:.3g} drawn at lowest colour; depth <= 0 white",
                      extend="min", floor=vmin, sentinel=vmin * 0.5)
    else:
        water = Style("water depth (linear colour scale)", cmap, Normalize(0.0, wmax),
                      f"water depth (mm), linear, fixed display range 0 to {wmax:.4g};\n"
                      "depth <= 0 white",
                      extend="min", sentinel=-1.0)

    def bed(title: str, max_abs: float) -> Style:
        limit, note = symmetric_limit(max_abs)
        return Style(title, make_cmap("RdBu"), Normalize(-limit, limit),
                     f"net bed change (mm), fixed +/-{limit:.4g}{note};\n"
                     "negative = net erosion, positive = deposition/redistribution (not a rate)")

    bed_initial = bed("net bed change from static initial elevation",
                      extrema["max_abs_bed_change_from_initial_mm"])
    bed_storm = bed(f"net bed change since water_start frame (index {storm.rows[0].index})",
                    extrema["max_abs_bed_change_from_water_start_mm"])

    bmax = extrema["biomass_kg_m2_run"][1]
    bmax = bmax if bmax > 0 else 1.0
    biomass = Style("recorded biomass, binned by plant location",
                    make_cmap("Greens", under=BARE_COLOR), Normalize(0.0, bmax),
                    f"biomass (kg/m2), linear, fixed 0 to {bmax:.4g}; biomass <= 0 tan",
                    extend="min", sentinel=-1.0)

    soil = []
    for layer, limits in enumerate(extrema["soil_water_mm_per_layer_storm"]):
        lo, hi = padded(*limits)
        soil.append(Style(f"soil layer {layer + 1} of {SOIL_LAYERS} (array index {layer})",
                          make_cmap("YlGnBu"), Normalize(lo, hi),
                          f"stored soil water (mm in this layer), fixed {lo:.5g} to {hi:.5g}\n"
                          "(native stored water depth; NOT volumetric moisture)"))
    return {"elevation": elevation, "water": water, "bed_initial": bed_initial,
            "bed_storm": bed_storm, "biomass": biomass, "soil": soil}


def describe_style(style: Style) -> Dict[str, Any]:
    return {"title": style.title, "label": style.label.replace("\n", " "),
            "colormap": style.cmap.name, "norm": type(style.norm).__name__,
            "vmin": float(style.norm.vmin), "vmax": float(style.norm.vmax)}


def display(history: History, values: np.ndarray, style: Style) -> np.ma.MaskedArray:
    """Mask non-active / non-finite cells; route <= 0 cells to the 'under' colour if styled so."""
    mask = ~(history.active & np.isfinite(values))
    if style.sentinel is not None:
        with np.errstate(invalid="ignore"):
            values = np.where(values > 0, np.maximum(values, style.floor), style.sentinel)
    return np.ma.array(values, mask=mask)


def combined_fields(history: History, styles: Dict[str, Any],
                    frame: Dict[str, np.ndarray]) -> List[Tuple[Style, np.ma.MaskedArray]]:
    elev = frame["elevation_m"]
    return [
        (styles["elevation"], display(history, elev, styles["elevation"])),
        (styles["water"], display(history, frame["water_depth_m"] * MM_PER_M, styles["water"])),
        (styles["bed_initial"], display(history, (elev - history.initial_elevation) * MM_PER_M,
                                        styles["bed_initial"])),
        (styles["biomass"], display(history, frame["biomass_kg_m2"], styles["biomass"])),
    ]


# ----------------------------------------------------------------------------
# Figure helpers
# ----------------------------------------------------------------------------
def new_figure(width_px: int, height_px: int) -> Figure:
    figure = Figure(figsize=(width_px / DPI, height_px / DPI), dpi=DPI, facecolor="white")
    FigureCanvasAgg(figure)
    return figure


def add_panel(figure: Figure, axis: Any, history: History, style: Style,
              colorbar: bool = True, small: bool = False) -> Any:
    image = axis.imshow(np.ma.masked_all(history.shape), origin="lower", extent=history.extent,
                        interpolation="nearest", aspect="equal", cmap=style.cmap, norm=style.norm)
    axis.set_facecolor(NODATA_COLOR)
    if small:
        axis.set_xticks([])
        axis.set_yticks([])
    else:
        axis.set_title(style.title, fontsize=10)
        axis.set_xlabel("model x (m)", fontsize=8)
        axis.set_ylabel("model y (m)", fontsize=8)
        axis.tick_params(labelsize=7)
    if colorbar:
        bar = figure.colorbar(image, ax=axis, extend=style.extend, fraction=0.046, pad=0.03)
        bar.set_label(style.label, fontsize=7)
        bar.ax.tick_params(labelsize=7)
    return image


def add_texts(figure: Figure) -> Any:
    figure.text(0.01, 0.008, CAPTION, va="bottom", ha="left", fontsize=7.5, color="#202020")
    return figure.text(0.01, 0.992, "", va="top", ha="left", fontsize=9, family="monospace")


def seconds(value: float) -> str:
    return f"{value:,.3f} s"


def event_text(row: Row) -> str:
    """Storm / recession wording taken from the recorded phase and recorded event clocks."""
    if row.event_id is None or row.event_elapsed_s is None:
        return "no water event at this frame"
    text = f"water event {row.event_id}: event time {seconds(row.event_elapsed_s)}"
    rain_end = row.rain_end_elapsed_s
    if rain_end is None:
        return text + " (rain end not recorded)"
    if row.phase == "rain":
        return text + f" | RAIN (rain ends at {seconds(rain_end)} event time)"
    if row.phase == "recession":
        return text + (f" | RECESSION ({seconds(row.event_elapsed_s - rain_end)} after rain end"
                       f" at {seconds(rain_end)})")
    return text + f" | rain end at {seconds(rain_end)} event time"


def storm_status(storm: Storm, row: Row, position: int) -> str:
    phase = row.phase.replace("_", " ").upper()
    return (f"STORM water event {storm.event_id} | phase: {phase} | nominal date {row.nominal_date}"
            f" | recorded frame {position}/{len(storm.rows)} (index {row.index})\n"
            f"{event_text(row)}\n"
            f"physical time {seconds(row.physical_time_s)} | each recorded frame shown once")


def combined_status(history: History, row: Row, position: int, repeat: int, fps: int) -> str:
    difference = row.total_biomass_kg - float(history.initial_biomass_kg)
    held = (f"state held {repeat} video frames ({repeat / fps:.2f} s)" if repeat > 1
            else "shown once")
    growth = "   <<< GROWTH UPDATE RECORDED AT THIS FRAME >>>" if row.growth_step else ""
    return (f"COMBINED wind / water / growth | recorded frame {position}/{len(history.rows)}"
            f" (index {row.index}) | phase: {row.phase} | nominal date {row.nominal_date}\n"
            f"physical time {seconds(row.physical_time_s)} | accepted days {row.accepted_days}"
            f" | growth updates {row.growth_updates} | total biomass {row.total_biomass_kg:.6f} kg"
            f" (manifest initial {float(history.initial_biomass_kg):.6f} kg,"
            f" difference {difference:+.3e} kg)\n"
            f"{event_text(row)}\n"
            f"{held}{growth}")


# ----------------------------------------------------------------------------
# ffmpeg streaming
# ----------------------------------------------------------------------------
class Encoder:
    """Streams raw RGBA frames to ffmpeg (H.264, yuv420p, +faststart). No shell."""

    def __init__(self, ffmpeg: str, path: str, width: int, height: int, fps: int) -> None:
        if width % 2 or height % 2:
            fail(f"frame size {width}x{height} is not even")
        self.frame_bytes = width * height * 4
        command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                   "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{width}x{height}",
                   "-framerate", str(fps), "-i", "pipe:0",
                   "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(fps),
                   "-movflags", "+faststart", "-f", "mp4", path]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE,
                                        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self._log: List[bytes] = []
        self._drain = threading.Thread(target=self._read_stderr, daemon=True)
        self._drain.start()

    def _read_stderr(self) -> None:
        kept = 0
        for chunk in iter(lambda: self.process.stderr.read(4096), b""):
            if kept < 16384:
                self._log.append(chunk)
                kept += len(chunk)

    def _stderr_text(self) -> str:
        self._drain.join(timeout=10)
        return b"".join(self._log).decode("utf-8", "replace").strip()

    def write(self, frame: bytes) -> None:
        if len(frame) != self.frame_bytes:
            fail(f"internal: frame buffer is {len(frame)} bytes, expected {self.frame_bytes}")
        try:
            self.process.stdin.write(frame)
        except OSError as exc:
            self.abort()
            fail(f"ffmpeg stopped accepting frames ({exc}): {self._stderr_text()}")

    def close(self) -> None:
        try:
            self.process.stdin.close()
        except OSError:
            pass
        code = self.process.wait()
        text = self._stderr_text()
        if code != 0:
            fail(f"ffmpeg exited with status {code}: {text}")

    def abort(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
        try:
            self.process.stdin.close()
        except OSError:
            pass
        self.process.wait()


def remove_quietly(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def encode_movie(ffmpeg: str, output_dir: str, name: str, figure: Figure, fps: int,
                 steps: Iterator[int]) -> Dict[str, Any]:
    """``steps`` updates ``figure`` for one recorded frame and yields its repeat count."""
    width, height = (int(v) for v in figure.canvas.get_width_height())
    final = os.path.join(output_dir, name)
    partial = os.path.join(output_dir, f".{name}.partial-{os.getpid()}")
    remove_quietly(partial)
    encoder = Encoder(ffmpeg, partial, width, height, fps)
    recorded = video = held = 0
    try:
        for repeat in steps:
            figure.canvas.draw()
            buffer = bytes(figure.canvas.buffer_rgba())
            for _ in range(repeat):
                encoder.write(buffer)
            recorded += 1
            video += repeat
            held += repeat > 1
        if video == 0:
            fail(f"{name}: no frames to encode")
        encoder.close()
        os.replace(partial, final)
    except BaseException:
        encoder.abort()
        remove_quietly(partial)
        raise
    return {"file": name, "width_px": width, "height_px": height, "fps": fps,
            "recorded_frames": recorded, "video_frames": video, "held_recorded_frames": held,
            "nominal_duration_s": video / fps,
            "requested_encoding": "libx264 / yuv420p / +faststart"}


# ----------------------------------------------------------------------------
# Movies
# ----------------------------------------------------------------------------
def render_storm_single(history: History, storm: Storm, style: Style, field: str,
                        ffmpeg: str, output_dir: str, name: str, fps: int) -> Dict[str, Any]:
    figure = new_figure(960, 800)
    axis = figure.subplots()
    figure.subplots_adjust(left=0.09, right=0.93, top=0.86, bottom=0.14)
    image = add_panel(figure, axis, history, style)
    status = add_texts(figure)

    def steps() -> Iterator[int]:
        reference = None
        if field == "bed":
            reference = history.load_frame(storm.rows[0])["elevation_m"]
        for position, row in enumerate(storm.rows, 1):
            frame = history.load_frame(row)
            if field == "bed":
                values = (frame["elevation_m"] - reference) * MM_PER_M
            else:
                values = frame["water_depth_m"] * MM_PER_M
            image.set_data(display(history, values, style))
            status.set_text(storm_status(storm, row, position))
            yield 1

    return encode_movie(ffmpeg, output_dir, name, figure, fps, steps())


def render_storm_soil(history: History, storm: Storm, styles: List[Style], ffmpeg: str,
                      output_dir: str, name: str, fps: int) -> Dict[str, Any]:
    figure = new_figure(1560, 640)
    axes = figure.subplots(1, SOIL_LAYERS)
    figure.subplots_adjust(left=0.05, right=0.95, top=0.82, bottom=0.16, wspace=0.42)
    images = [add_panel(figure, axis, history, style) for axis, style in zip(axes, styles)]
    status = add_texts(figure)

    def steps() -> Iterator[int]:
        for position, row in enumerate(storm.rows, 1):
            soil = history.load_frame(row)["soil_water_m"]
            for layer, (image, style) in enumerate(zip(images, styles)):
                image.set_data(display(history, soil[layer] * MM_PER_M, style))
            status.set_text(storm_status(storm, row, position))
            yield 1

    return encode_movie(ffmpeg, output_dir, name, figure, fps, steps())


def render_combined(history: History, styles: Dict[str, Any], ffmpeg: str, output_dir: str,
                    name: str, fps: int, hold_frames: int) -> Dict[str, Any]:
    figure = new_figure(1280, 1080)
    axes = figure.subplots(2, 2).ravel()
    figure.subplots_adjust(left=0.06, right=0.94, top=0.87, bottom=0.11, hspace=0.30, wspace=0.34)
    order = [styles["elevation"], styles["water"], styles["bed_initial"], styles["biomass"]]
    images = [add_panel(figure, axis, history, style) for axis, style in zip(axes, order)]
    status = add_texts(figure)

    def steps() -> Iterator[int]:
        for position, row in enumerate(history.rows, 1):
            frame = history.load_frame(row)
            for image, (_, values) in zip(images, combined_fields(history, styles, frame)):
                image.set_data(values)
            repeat = hold_frames if row.hold else 1
            status.set_text(combined_status(history, row, position, repeat, fps))
            yield repeat

    return encode_movie(ffmpeg, output_dir, name, figure, fps, steps())


def render_contact_sheet(history: History, styles: Dict[str, Any],
                         keyframes: List[Tuple[str, Optional[Row], str]],
                         output_dir: str) -> List[Dict[str, Any]]:
    order = [styles["elevation"], styles["water"], styles["bed_initial"], styles["biomass"]]
    figure = new_figure(2240, 1600)
    axes = figure.subplots(len(order), len(keyframes), squeeze=False)
    figure.subplots_adjust(left=0.01, right=0.95, top=0.89, bottom=0.03, hspace=0.06, wspace=0.04)
    record = []
    for column, (label, row, rule) in enumerate(keyframes):
        record.append({"label": label, "selection_rule": rule,
                       "frame": None if row is None else row.describe()})
        if row is None:
            for axis in axes[:, column]:
                axis.set_xticks([])
                axis.set_yticks([])
                axis.set_facecolor("#eeeeee")
                axis.text(0.5, 0.5, "not recorded\nin this history", ha="center", va="center",
                          transform=axis.transAxes, fontsize=9)
            axes[0, column].set_title(label, fontsize=9)
            continue
        frame = history.load_frame(row)
        for axis, (style, values) in zip(axes[:, column], combined_fields(history, styles, frame)):
            add_panel(figure, axis, history, style, colorbar=False, small=True).set_data(values)
        event = "" if row.event_id is None or row.event_elapsed_s is None else (
            f"\nevent {row.event_id} t={seconds(row.event_elapsed_s)}"
            + ("" if row.rain_end_elapsed_s is None
               else f" (rain end {seconds(row.rain_end_elapsed_s)})"))
        axes[0, column].set_title(
            f"{label}\nindex {row.index}, phase {row.phase}, {row.nominal_date}\n"
            f"t={seconds(row.physical_time_s)}, days {row.accepted_days}, "
            f"growth {row.growth_updates}, biomass {row.total_biomass_kg:.4f} kg{event}",
            fontsize=7.5)
    for line, style in enumerate(order):
        mappable = matplotlib.cm.ScalarMappable(norm=style.norm, cmap=style.cmap)
        bar = figure.colorbar(mappable, ax=list(axes[line, :]), extend=style.extend,
                              fraction=0.02, pad=0.01)
        bar.set_label(f"{style.title}\n{style.label}", fontsize=6)
        bar.ax.tick_params(labelsize=7)
    width_m, height_m = history.extent[1], history.extent[3]
    figure.suptitle(
        "Contact sheet of actual recorded key frames (no interpolation; nearest recorded frame for "
        f"each label, rules in render_receipt.json). Each panel: model x 0-{width_m:g} m, "
        f"model y 0-{height_m:g} m, row 0 at low y. Grey = outside active mask.",
        fontsize=10, y=0.995)
    final = os.path.join(output_dir, CONTACT_SHEET)
    partial = os.path.join(output_dir, f".{CONTACT_SHEET}.partial-{os.getpid()}")
    try:
        figure.savefig(partial, format="png", dpi=DPI)
        os.replace(partial, final)
    except BaseException:
        remove_quietly(partial)
        raise
    return record


# ----------------------------------------------------------------------------
# Output handling and receipt
# ----------------------------------------------------------------------------
def prepare_output(history_dir: str, output: str, overwrite: bool) -> str:
    output_dir = os.path.realpath(output)
    if output_dir == history_dir or output_dir.startswith(history_dir + os.sep):
        fail("OUTPUT must not be the history directory or inside it")
    if os.path.lexists(output) and not os.path.isdir(output_dir):
        fail(f"OUTPUT exists and is not a directory: {output}")
    existing = []
    for name in MOVIES + (CONTACT_SHEET, RECEIPT):
        path = os.path.join(output_dir, name)
        if os.path.lexists(path):
            if not stat.S_ISREG(os.lstat(path).st_mode):
                fail(f"output path exists and is not a regular file: {path}")
            existing.append(name)
    if existing and not overwrite:
        fail(f"refusing to overwrite existing outputs {existing}; pass --overwrite to replace them")
    os.makedirs(output_dir, exist_ok=True)
    if RECEIPT in existing:
        # A stale receipt must never describe partially replaced outputs.
        os.unlink(os.path.join(output_dir, RECEIPT))
    return output_dir


def file_identity(path: str) -> Dict[str, Any]:
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(MIB), b""):
            digest.update(chunk)
            size += len(chunk)
    return {"sha256": digest.hexdigest(), "bytes": size}


def tool_version(executable: str) -> Optional[str]:
    try:
        done = subprocess.run([executable, "-version"], stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=30)
        return done.stdout.decode("utf-8", "replace").splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


def probe(ffprobe: Optional[str], path: str) -> Dict[str, Any]:
    """Container/stream facts as reported by ffprobe, if it is installed."""
    if ffprobe is None:
        return {"available": False, "reason": "ffprobe not found on PATH"}
    try:
        done = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=codec_name,pix_fmt,width,height,nb_frames,avg_frame_rate:format=duration",
             "-of", "json", path],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
        if done.returncode != 0:
            return {"available": False, "reason": done.stderr.decode("utf-8", "replace").strip()}
        info = json.loads(done.stdout.decode("utf-8", "replace"))
        stream = (info.get("streams") or [{}])[0]
        return {"available": True, "stream": stream, "format": info.get("format", {})}
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}


def write_json(path: str, payload: Dict[str, Any]) -> None:
    partial = f"{path}.partial-{os.getpid()}"
    try:
        with open(partial, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        os.replace(partial, path)
    except BaseException:
        remove_quietly(partial)
        raise


LIMITATIONS = [
    "Display only: recorded fields are shown as stored; no model, physics, forcing or clock is "
    "recomputed. Arithmetic is limited to m->mm scaling and differences of recorded fields/clocks.",
    "Video time is not proportional to physical time. Each recorded frame is one or more identical "
    "video frames; nothing is interpolated in space or time.",
    "Bed change is a net elevation difference (storm movies: from the event's first water_start "
    "frame; combined movie and contact sheet: from static.npz initial_elevation_m). It is not an "
    "erosion rate.",
    "Soil panels show native stored water depth per layer in mm, not volumetric moisture; each "
    "layer has its own fixed colour scale over the selected storm event.",
    "Storm bed-change and soil colour scales are fixed over the selected storm event; elevation, "
    "water, biomass and bed-change-from-initial scales are fixed run-wide.",
    "The storm event is chosen from index metadata only (see storm.selection). If the history "
    "holds several water events, confirm storm.event_id is the intended one or rerun with "
    "--storm-event-id.",
    "Static mask/reference and index digests are verified against the completed manifest.",
    "Water depth <= 0 and biomass <= 0 cells are drawn in a distinct flat colour; cells outside "
    "the active mask (or non-finite) are grey.",
    "Encoding settings are those requested from ffmpeg; the ffprobe block, when available, "
    "reports what was actually written. No HTML index is produced.",
]


# ----------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------
def run(arguments: argparse.Namespace) -> Dict[str, Any]:
    fps = arguments.fps
    if not 1 <= fps <= 60:
        fail("--fps must be an integer in 1..60")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        fail("ffmpeg not found on PATH")
    ffprobe = shutil.which("ffprobe")

    history = History(arguments.history)
    storm = select_storm(history, arguments.storm_event_id)
    keyframes = select_keyframes(history, storm)
    output_dir = prepare_output(history.directory, arguments.output, arguments.overwrite)

    extrema = extrema_pass(history, storm)          # verifies every frame once
    styles = build_styles(history, extrema, storm, arguments.water_scale)
    hold_frames = max(1, int(round(HOLD_SECONDS * fps)))

    movies = [
        render_storm_single(history, storm, styles["water"], "water", ffmpeg, output_dir,
                            "storm_water.mp4", fps),
        render_storm_single(history, storm, styles["bed_storm"], "bed", ffmpeg, output_dir,
                            "storm_bed_change.mp4", fps),
        render_storm_soil(history, storm, styles["soil"], ffmpeg, output_dir,
                          "storm_soil_water.mp4", fps),
        render_combined(history, styles, ffmpeg, output_dir,
                        "combined_wind_water_growth.mp4", fps, hold_frames),
    ]
    for movie in movies:
        path = os.path.join(output_dir, movie["file"])
        movie.update(file_identity(path))
        movie["ffprobe"] = probe(ffprobe, path)
    sheet_keyframes = render_contact_sheet(history, styles, keyframes, output_dir)
    sheet = {"file": CONTACT_SHEET, "keyframes": sheet_keyframes}
    sheet.update(file_identity(os.path.join(output_dir, CONTACT_SHEET)))

    receipt = {
        "schema": RECEIPT_SCHEMA,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "history": {
            "directory": history.directory, "schema": SCHEMA,
            "manifest_sha256": history.manifest_sha256, "index_sha256": history.index_sha256,
            "static_sha256": history.static_sha256,
            "source_lock_sha256": history.source_lock_sha256,
            "input_manifest_sha256": history.input_manifest_sha256,
            "frame_count": history.frame_count, "total_frame_bytes": history.total_frame_bytes,
            "shape": list(history.shape), "dx_m": history.dx, "dy_m": history.dy,
            "initial_biomass_kg": history.initial_biomass_kg,
            "first_frame": history.rows[0].describe(), "last_frame": history.rows[-1].describe(),
            "all_frames_size_and_sha256_verified": True,
        },
        "storm": {"event_id": storm.event_id, "selection": storm.selection,
                  "recorded_frames": len(storm.rows),
                  "bed_change_reference_frame": storm.rows[0].describe(),
                  "last_frame": storm.rows[-1].describe(), "water_events": storm.events},
        "settings": {"fps": fps, "water_scale": arguments.water_scale,
                     "combined_hold_video_frames": hold_frames,
                     "combined_hold_seconds": hold_frames / fps,
                     "combined_hold_rule": f"phases {list(HOLD_PHASES)} or a growth_updates "
                                           "increase; all other frames once",
                     "storm_frame_rule": "every recorded frame of the event shown once"},
        "extrema": extrema,
        "color_scales": {key: ([describe_style(s) for s in value] if isinstance(value, list)
                               else describe_style(value)) for key, value in styles.items()},
        "movies": movies,
        "contact_sheet": sheet,
        "renderer": {"script_sha256": file_identity(os.path.abspath(__file__))["sha256"],
                     "python": sys.version.split()[0], "numpy": np.__version__,
                     "matplotlib": matplotlib.__version__, "ffmpeg": ffmpeg,
                     "ffmpeg_version": tool_version(ffmpeg), "ffprobe": ffprobe},
        "limitations": LIMITATIONS,
    }
    write_json(os.path.join(output_dir, RECEIPT), receipt)
    return receipt


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render movies from a complete masy.movie_history.v1 directory (read-only).")
    parser.add_argument("history", metavar="HISTORY", help="history directory (never modified)")
    parser.add_argument("output", metavar="OUTPUT", help="output directory (created if missing)")
    parser.add_argument("--fps", type=int, default=12, help="video frame rate (default 12)")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace existing output files in OUTPUT")
    parser.add_argument("--storm-event-id", type=int, default=None,
                        help="water event_id for the storm movies (default: first complete event)")
    parser.add_argument("--water-scale", choices=("linear", "log"), default="linear",
                        help="colour scale for water depth (default linear)")
    arguments = parser.parse_args(argv)
    try:
        receipt = run(arguments)
    except RenderError as exc:
        print(f"render_movies: error: {exc}", file=sys.stderr)
        return 2
    print(f"storm movies use water event {receipt['storm']['event_id']} "
          f"({receipt['storm']['selection']}); water events present: "
          f"{sorted(receipt['storm']['water_events'], key=int)}")
    for movie in receipt["movies"]:
        print(f"{movie['file']}: {movie['recorded_frames']} recorded frames, "
              f"{movie['video_frames']} video frames, {movie['nominal_duration_s']:.2f} s, "
              f"sha256 {movie['sha256']}")
    print(f"{CONTACT_SHEET}: sha256 {receipt['contact_sheet']['sha256']}")
    print(f"{RECEIPT} written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
