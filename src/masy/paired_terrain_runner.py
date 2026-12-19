"""Bounded sequential bare-terrain CUDA runner: wind/null -> water -> wind/null -> water.

One process runs ONE scenario kind from the shared, saved, avalanche-relaxed
native CUDA bed (a genesis directory). No calendar, vegetation model, ET, daily
hydrology or nominal date exists here, and LEAF is never imported. Every
physical operation is an owning MAPLE/SYRUP call; this module only orders them,
admits memory, checks identities and writes scalar receipts.

Output JSON is never a restart. Saved arrays are local inspection diagnostics.
This module makes no test, qualification or scientific-validation claim.
See docs/paired_terrain_runner.md.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import re
import stat
from fractions import Fraction
from pathlib import Path

PROFILE = "masy.paired_terrain_runner.cuda.v1"
INPUT_SCHEMA = "masy.paired_bare_inputs.v1"
CURRENT_INPUT_SCHEMA = "masy.paired_bare_inputs.v2"
SEQUENCE_SCHEMA = "masy.paired_bare_sequence.v1"
GENESIS_SCHEMA = "masy.native_cuda_relaxed_genesis.v1"
DIGEST_ALGORITHM = "masy.paired_bare.holder_digest.v1"
OUTLET_RULE = "masy.paired_bare.fixed_exterior_outlets.v1"

NODATA = -32767.0
GENESIS_ARTIFACTS = ("native_state.npz", "committed_topography.npz", "sediment_ledger.npz",
                     "initial_available_fraction.npy", "elevation_south_first.npy")
HOLDERS = ("voxel_column", "active_layer", "sediment_availability", "committed_topography",
           "sediment_ledger", "water", "fixed_base", "domain")
REQUIRED_FILES = ("wind.yaml", "null.yaml", "jorn_defaults.json", "jorn_soil_reference.json", "scenario.csv",
                  "reference_regional_slope.npz")
EVENT_ROWS = (("wind_1", "wind"), ("water_1", "water"), ("wind_2", "wind"), ("water_2", "water"))
# Explicit opt-in: one separately hashed wind record per wind event. Only the current
# input schema may declare these two root names, and only together.
PER_EVENT_SEQUENCE_SCHEMA = "masy.paired_bare_sequence.v2"
EVENT_WIND_FILES = ("wind_1.yaml", "wind_2.yaml")
# Explicit three-event wind -> water -> wind schedule (masy.paired_wtw_runner). The input
# schema and the sequence schema are admitted only together; neither is reachable from a
# v1/v2 manifest or sequence, and no fourth row exists to append or to drop.
WTW_INPUT_SCHEMA = "masy.paired_bare_inputs.wtw.v1"
SHALLOW_WTW_INPUT_SCHEMA = "masy.paired_bare_inputs.shallow_wtw.v1"
SHALLOW_WIND_LOSS_WTW_INPUT_SCHEMA = "masy.paired_bare_inputs.shallow_wind_loss_wtw.v1"
WTW_INPUT_SCHEMAS = (WTW_INPUT_SCHEMA, SHALLOW_WTW_INPUT_SCHEMA, SHALLOW_WIND_LOSS_WTW_INPUT_SCHEMA)
WIND_SOIL_WATER_POLICIES = ("preserve", "remove_net_erosion")
SHALLOW_SOIL_CONTROLS = dict(diffusion_mode="constant", diffusivity_source="nominal_equal_layer_mapping",
                             bottom_drainage="open_through_base", exposed_bed_infiltration="zero")
WTW_SEQUENCE_SCHEMA = "masy.bare_wind_water_wind_sequence.v1"
WTW_EVENT_ROWS = (("wind_1", "wind"), ("water_1", "water"), ("wind_2", "wind"))
WTW_REQUIRED_FILES = tuple(n for n in REQUIRED_FILES if n not in ("wind.yaml", "null.yaml")) + EVENT_WIND_FILES
# Explicit four-event appended-water schedule of the shallow wind-loss transport-balance
# family (masy.paired_transport_balance_wtww_runner): the same strict soil and wind-loss
# controls and the same two distinct wind records as the shallow wind-loss three-event
# schema, with exactly the rows wind_1, water_1, wind_2, water_2. Its input and sequence
# schemas are admitted only together and neither is in WTW_INPUT_SCHEMAS.
SHALLOW_WIND_LOSS_WTWW_INPUT_SCHEMA = "masy.paired_bare_inputs.shallow_wind_loss_wtww.v1"
WTWW_SEQUENCE_SCHEMA = "masy.bare_shallow_wind_water_wind_water_sequence.v1"
WTWW_EVENT_ROWS = (("wind_1", "wind"), ("water_1", "water"), ("wind_2", "wind"), ("water_2", "water"))

MAX_MANIFEST_BYTES = 1 << 20
MAX_INPUT_FILES = 512
MAX_INPUT_FILE_BYTES = 64 << 20
MAX_INPUT_TOTAL_BYTES = 256 << 20
MAX_GENESIS_FILE_BYTES = 512 << 20
MAX_GENESIS_TOTAL_BYTES = 1 << 30
MAX_SCENARIO_BYTES = 64 << 10
MAX_CELLS = 100000
MAX_VOXELS = 140
MAX_COHORTS = 1500000
MAX_WIND_BLOCKS = 24
MAX_ACCOUNTING_STEPS_CEILING = 4000000
MAX_NATIVE_STEPS_PER_CALL = 50000
MAX_RECEIPT_BYTES = 1 << 20
MAX_DEVICE_BYTES = 11 << 30
MAX_HOST_BYTES = 8 << 30
HOST_RESERVE_BYTES = 256 << 20
DEVICE_RESERVE_BYTES = 128 << 20
BATCH_CELLS = 64
HASH_CHUNK_BYTES = 16 << 20
MAX_DIAGNOSTIC_BYTES = 4 << 30
MOVIE_MAX_FRAMES = 1024
MOVIE_MAX_TOTAL_BYTES = 2 << 30

_HEX = re.compile(r"[0-9a-f]{64}\Z")
_COMMENT = re.compile(r"# ([a-z_]+)=([A-Za-z0-9_.]+)\Z")
_DECIMAL = re.compile(r"[0-9]{1,9}(\.[0-9]{1,9})?\Z")
_INTEGER = re.compile(r"[0-9]{1,9}\Z")
_SEQUENCE_KEYS = ("schema", "water_duration_s", "water_intensity_mm_h", "event_chunk_s", "max_event_calls",
                  "max_recession_occurrences", "water_movie_interval_s", "recession_movie_interval_s")


class PairedRunError(RuntimeError):
    """A refusal or an incomplete native run. Never a completion."""

    def __init__(self, code, detail):
        self.code, self.detail = code, str(detail)[:1000]
        super().__init__(f"{code}: {self.detail}")


def wind_soil_water_policy_record(mode):
    """Closed descriptive binding only. SYRUP owns every water calculation."""
    if type(mode) is not str or mode not in WIND_SOIL_WATER_POLICIES:
        raise PairedRunError("wind_soil_water_policy", "choose preserve or remove_net_erosion explicitly")
    return dict(schema="masy.wind_soil_water_policy.v1", mode=mode,
        application="completed_wind_boundary", erosion_basis="net",
        loss_moisture_basis="prewind_layer_moisture" if mode == "remove_net_erosion" else "not_applied",
        deposition_adds_water=False, survivor_remapping="existing_floating_semantics",
        water_carried_with_sediment="deferred")


def wind_api(hydraulic_limiter):
    """Select a separately source-pinned profile; never change an old pin."""
    if hydraulic_limiter == "off":
        from masy import paired_restart_wind as api
    elif hydraulic_limiter == "donor":
        from masy import paired_donor_restart_wind as api
    else:
        raise PairedRunError("hydraulic_limiter", "choose off or donor explicitly")
    return api


# --- bounded stdlib file handling ----------------------------------------------------------------

def _stamp(st):
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _read_regular(path, cap, *, keep):
    """Stream one regular, non-symlink file under a byte cap. Returns (sha256, size, bytes|None)."""
    path = Path(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size > cap:
            raise PairedRunError("input", f"{path} is not a regular file within its {cap} byte cap")
        h, n, parts = hashlib.sha256(), 0, []
        while True:
            data = os.read(fd, min(1 << 20, cap - n + 1))
            if not data:
                break
            n += len(data)
            if n > cap:
                raise PairedRunError("input", f"{path} grew beyond its {cap} byte cap")
            h.update(data)
            if keep:
                parts.append(data)
        after = os.fstat(fd)
    finally:
        os.close(fd)
    if _stamp(before) != _stamp(after) or n != before.st_size:
        raise PairedRunError("input", f"{path} changed while it was read")
    return h.hexdigest(), n, (b"".join(parts) if keep else None)


def _no_symlink_below(root, path):
    current = Path(path)
    while current != root:
        if current.is_symlink():
            raise PairedRunError("input", f"symlinked input path {current}")
        if current.parent == current:
            raise PairedRunError("input", f"{path} is outside {root}")
        current = current.parent


def _hex(value, name):
    if type(value) is not str or _HEX.fullmatch(value) is None:
        raise PairedRunError("input", f"{name} must be a lowercase SHA-256")
    return value


def _write_json(path, value):
    """Atomic local scalar record; non-finite numbers are refused, never written."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, path)


def _plain(value, depth=0):
    """Native audit/receipt values as JSON scalars only. Large or device arrays are refused."""
    if depth > 24:
        raise PairedRunError("receipt", "native record nesting exceeds the scalar receipt layout")
    if value is None or type(value) in (bool, str, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise PairedRunError("receipt", "non-finite scalar in a native record")
        return value
    if isinstance(value, Fraction):
        return f"{value.numerator}/{value.denominator}"
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _plain(getattr(value, f.name), depth + 1) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): _plain(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v, depth + 1) for v in value]
    if hasattr(value, "__cuda_array_interface__"):
        raise PairedRunError("receipt", "a device array reached a scalar receipt")
    if hasattr(value, "dtype") and hasattr(value, "tolist"):
        if int(getattr(value, "size", 1)) > 4096:
            raise PairedRunError("receipt", "an array payload reached a scalar receipt")
        return _plain(value.tolist(), depth + 1)
    raise PairedRunError("receipt", f"unsupported native record value {type(value).__name__}")


def _clock(start, end):
    start, end = float(start), float(end)
    elapsed = Fraction(end) - Fraction(start)
    return dict(start_s_hex=start.hex(), end_s_hex=end.hex(), start_s=start, end_s=end,
                realized_elapsed_s=f"{elapsed.numerator}/{elapsed.denominator}")


# --- inputs --------------------------------------------------------------------------------------

def validate_inputs(root, expected_sha256, *, schema=INPUT_SCHEMA):
    """Own validator of the ``masy.paired_bare_inputs.v1`` manifest; stdlib only."""
    root = Path(root).resolve(strict=True)
    _hex(expected_sha256, "inputs sha256")
    manifest = root / "input_manifest.json"
    if manifest.is_symlink():
        raise PairedRunError("input", "symlinked input manifest")
    sha, _size, raw = _read_regular(manifest, MAX_MANIFEST_BYTES, keep=True)
    if sha != expected_sha256:
        raise PairedRunError("input", "input manifest does not match its external SHA256")
    record = json.loads(raw)
    wtw = schema in WTW_INPUT_SCHEMAS
    # The appended-water schema is its own closed admission, never a member of WTW_INPUT_SCHEMAS.
    wtww = schema == SHALLOW_WIND_LOSS_WTWW_INPUT_SCHEMA
    if (schema not in (INPUT_SCHEMA, CURRENT_INPUT_SCHEMA, *WTW_INPUT_SCHEMAS, SHALLOW_WIND_LOSS_WTWW_INPUT_SCHEMA)
            or type(record) is not dict or record.get("schema") != schema
            or not {"schema", "files", "genesis", "scenario_kind", "controls"} <= set(record)
            or set(record) - {"schema", "files", "genesis", "scenario_kind", "controls", "provenance"}):
        raise PairedRunError("input", "versioned paired bare input manifest with exactly its declared keys required")
    files = record["files"]
    if type(files) is not dict or not 0 < len(files) <= MAX_INPUT_FILES:
        raise PairedRunError("input", "a bounded relative-path -> SHA256 file dictionary is required")
    if wtww and (any(name not in files for name in WTW_REQUIRED_FILES)
                 or not any(type(k) is str and k.startswith("case/") for k in files)):
        raise PairedRunError("input", "wind_1.yaml, wind_2.yaml, both soil files, scenario.csv, the regional plane and "
                             "case/ files are required by the appended-water four-event input schema")
    if wtw and (any(name not in files for name in WTW_REQUIRED_FILES)
                or not any(type(k) is str and k.startswith("case/") for k in files)):
        raise PairedRunError("input", "wind_1.yaml, wind_2.yaml, both soil files, scenario.csv, the regional plane and "
                             "case/ files are required by the wind-water-wind input schema")
    if not wtw and not wtww and (any(name not in files for name in REQUIRED_FILES)
                                 or not any(type(k) is str and k.startswith("case/") for k in files)):
        raise PairedRunError("input", "wind.yaml, null.yaml, both soil files, scenario.csv and case/ files are required")
    # Per-event wind records exist only for the current input schema; an older schema
    # keeps refusing these names below exactly as any other undeclared root path.
    per_event = tuple(n for n in EVENT_WIND_FILES if n in files) if schema == CURRENT_INPUT_SCHEMA else ()
    if per_event and per_event != EVENT_WIND_FILES:
        raise PairedRunError("input", "wind_1.yaml and wind_2.yaml must be declared and hashed together")
    # The three-event schema declares exactly its own two wind records: a reusable
    # wind.yaml/null.yaml would be an unused, misleading record and is an unexpected path.
    # The appended-water schema declares exactly the same two records and nothing reusable.
    allowed = WTW_REQUIRED_FILES if wtw or wtww else REQUIRED_FILES + per_event
    total, sequence_raw = 0, None
    for rel, digest in files.items():
        parts = rel.split("/") if type(rel) is str else [""]
        if ("\\" in rel or rel.startswith("/") or any(p in ("", ".", "..") for p in parts) or rel == "input_manifest.json"
                or not (rel in allowed or (parts[0] == "case" and len(parts) > 1))):
            raise PairedRunError("input", f"unexpected or unsafe input path {rel!r}")
        _hex(digest, rel)
        path = root.joinpath(*parts)
        _no_symlink_below(root, path)
        keep = (bool(per_event) or wtw or wtww) and rel == "scenario.csv"
        got, size, body = _read_regular(path, MAX_INPUT_FILE_BYTES, keep=keep)
        total += size
        if total > MAX_INPUT_TOTAL_BYTES or got != digest:
            raise PairedRunError("input", f"input body changed or exceeds the bounded read budget: {rel}")
        if keep:
            sequence_raw = body
    genesis = record["genesis"]
    if (type(genesis) is not dict or set(genesis) != {"directory", "manifest_sha256"}
            or type(genesis["directory"]) is not str or not os.path.isabs(genesis["directory"])
            or os.path.normpath(genesis["directory"]) != genesis["directory"]):
        raise PairedRunError("input", "genesis {directory: canonical absolute path, manifest_sha256} required")
    _hex(genesis["manifest_sha256"], "genesis manifest sha256")
    if record["scenario_kind"] not in ("wind", "null"):
        raise PairedRunError("input", "scenario_kind must be 'wind' or 'null'")
    if wtw and record["scenario_kind"] != "wind":
        raise PairedRunError("input", "the wind-water-wind input schema has only the 'wind' scenario")
    if wtww and record["scenario_kind"] != "wind":
        raise PairedRunError("input", "the appended-water four-event input schema has only the 'wind' scenario")
    controls = record["controls"]
    expected_controls = {"friction_factor"} if schema == INPUT_SCHEMA else {"friction_factor", "hydraulics"}
    if schema in (SHALLOW_WTW_INPUT_SCHEMA, SHALLOW_WIND_LOSS_WTW_INPUT_SCHEMA, SHALLOW_WIND_LOSS_WTWW_INPUT_SCHEMA):
        expected_controls.add("soil")
    if schema in (SHALLOW_WIND_LOSS_WTW_INPUT_SCHEMA, SHALLOW_WIND_LOSS_WTWW_INPUT_SCHEMA):
        expected_controls.add("wind_soil_water_policy")
    if type(controls) is not dict or set(controls) != expected_controls:
        raise PairedRunError("input", "controls must hold exactly " + ", ".join(sorted(expected_controls)))
    if (schema in (SHALLOW_WTW_INPUT_SCHEMA, SHALLOW_WIND_LOSS_WTW_INPUT_SCHEMA, SHALLOW_WIND_LOSS_WTWW_INPUT_SCHEMA)
            and controls["soil"] != SHALLOW_SOIL_CONTROLS):
        raise PairedRunError("soil", "the shallow wind-water-wind profile requires its explicit approved soil controls")
    if schema in (SHALLOW_WIND_LOSS_WTW_INPUT_SCHEMA, SHALLOW_WIND_LOSS_WTWW_INPUT_SCHEMA):
        wind_soil_water_policy_record(controls["wind_soil_water_policy"])
    if schema in (CURRENT_INPUT_SCHEMA, *WTW_INPUT_SCHEMAS, SHALLOW_WIND_LOSS_WTWW_INPUT_SCHEMA):
        hydraulic = controls["hydraulics"]
        if type(hydraulic) is not dict or type(hydraulic.get("kind")) is not str or len(hydraulic) > 8:
            raise PairedRunError("input", "bounded native hydraulic parameters with an explicit kind required")
    friction = controls["friction_factor"]
    if type(friction) not in (int, float) or not math.isfinite(friction) or not 0 < friction <= 1000:
        raise PairedRunError("input", "friction_factor must be a plain finite positive number")
    if per_event or wtw or wtww:
        # Only the opt-in is parsed here, from the very bytes just hashed: declared per-event
        # records and a sequence that does not consume exactly them are refused together.
        # Inputs without these names keep the metadata-only validation above. The three-event
        # schema is always parsed: it admits nothing but its own exact three rows. The
        # appended-water schema is always parsed: it admits nothing but its own exact four rows.
        parse_sequence(sequence_raw, record["scenario_kind"], input_schema=schema, files=files)
    return root, record, expected_sha256


def freeze_inputs(selected, destination, *, validator=validate_inputs):
    """Verified read-only copies; the model never rereads the mutable originals."""
    root, record, expected_sha = selected
    destination = Path(destination)
    destination.mkdir(exist_ok=False)
    for rel, expected in {**record["files"], "input_manifest.json": expected_sha}.items():
        cap = MAX_MANIFEST_BYTES if rel == "input_manifest.json" else MAX_INPUT_FILE_BYTES
        sha, _size, raw = _read_regular(root.joinpath(*rel.split("/")), cap, keep=True)
        if sha != expected:
            raise PairedRunError("input", f"input copy differs from its manifest: {rel}")
        target = destination.joinpath(*rel.split("/"))
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(raw)
        target.chmod(0o444)
    validator(root, expected_sha)
    return validator(destination, expected_sha)


def verify_genesis(genesis):
    """Hash-stream the external genesis manifest and its five artifacts under explicit caps."""
    directory = Path(genesis["directory"])
    if directory.resolve(strict=True) != directory or not directory.is_dir():
        raise PairedRunError("genesis", "the genesis directory must be a real canonical directory")
    path = directory / "manifest_v2.json"
    if path.is_symlink():
        raise PairedRunError("genesis", "symlinked genesis manifest")
    sha, _size, raw = _read_regular(path, MAX_MANIFEST_BYTES, keep=True)
    if sha != genesis["manifest_sha256"]:
        raise PairedRunError("genesis", "genesis manifest differs from the externally supplied SHA256")
    manifest = json.loads(raw)
    artifacts = manifest.get("artifacts") if type(manifest) is dict else None
    if (type(manifest) is not dict or manifest.get("schema") != GENESIS_SCHEMA or type(artifacts) is not dict
            or set(artifacts) != set(GENESIS_ARTIFACTS)):
        raise PairedRunError("genesis", "versioned native CUDA relaxed genesis with exactly its five artifacts required")
    contract = manifest.get("initialization_contract")
    if (manifest.get("native_cuda_already_committed") is not True or type(contract) is not dict
            or contract.get("native_backend") != "cupy" or contract.get("commit_count") != 1
            or type(contract.get("native_clock_s")) not in (int, float) or contract["native_clock_s"] != 0
            or contract.get("combined_restart") is not False):
        raise PairedRunError("genesis", "the genesis must declare a native CUDA commit-count-1 bed at clock 0, not a restart")
    total, stamps = 0, {}
    for name in GENESIS_ARTIFACTS:
        row = artifacts[name]
        if type(row) is not dict or type(row.get("bytes")) is not int or not 0 < row["bytes"] <= MAX_GENESIS_FILE_BYTES:
            raise PairedRunError("genesis", f"artifact {name} needs a plain byte count within its 512 MiB cap")
        _hex(row.get("sha256"), name)
        total += row["bytes"]
        if total > MAX_GENESIS_TOTAL_BYTES:
            raise PairedRunError("genesis", "genesis artifacts exceed the 1 GiB total cap")
        target = directory / name
        if target.is_symlink():
            raise PairedRunError("genesis", f"symlinked genesis artifact {name}")
        got, size, _ = _read_regular(target, row["bytes"], keep=False)
        if got != row["sha256"] or size != row["bytes"]:
            raise PairedRunError("genesis", f"genesis artifact {name} differs from its manifest")
        stamps[name] = list(_stamp(target.stat()))
    return dict(directory=directory, manifest=manifest, stamps=stamps, total_bytes=total)


def parse_sequence(raw, scenario_kind, *, input_schema=None, files=None):
    """Strict ``masy.paired_bare_sequence.v1`` CSV: plain keys, finite caps, exactly four events.

    ``masy.paired_bare_sequence.v2`` is the same controls with ``wind_1.yaml`` for the
    first wind and ``wind_2.yaml`` for the second. It is admitted only when the caller
    passes the current input schema and a manifest file dictionary declaring both
    records, and only for the ``wind`` scenario. A v1 result is unchanged.

    ``masy.bare_wind_water_wind_sequence.v1`` is the same controls with exactly the
    three rows wind_1 (``wind_1.yaml``), water_1, wind_2 (``wind_2.yaml``). It and
    ``masy.paired_bare_inputs.wtw.v1`` are admitted only together.

    ``masy.bare_shallow_wind_water_wind_water_sequence.v1`` is the same controls with
    exactly the four rows wind_1 (``wind_1.yaml``), water_1, wind_2 (``wind_2.yaml``),
    water_2. It and ``masy.paired_bare_inputs.shallow_wind_loss_wtww.v1`` are admitted
    only together; no other sequence is padded to it or truncated from it.
    """
    if type(raw) is not bytes or len(raw) > MAX_SCENARIO_BYTES or b"\r" in raw or not raw.endswith(b"\n"):
        raise PairedRunError("sequence", "a bounded LF-terminated scenario.csv is required")
    try:
        lines = raw.decode("ascii").split("\n")[:-1]
    except UnicodeDecodeError:
        raise PairedRunError("sequence", "scenario.csv must be ASCII") from None
    values, index = {}, 0
    while index < len(lines) and lines[index].startswith("#"):
        match = _COMMENT.fullmatch(lines[index])
        if match is None or match.group(1) not in _SEQUENCE_KEYS or match.group(1) in values:
            raise PairedRunError("sequence", f"unknown, repeated or malformed control line {index + 1}; "
                                 "calendar and other undeclared fields are refused")
        values[match.group(1)] = match.group(2)
        index += 1
    if set(values) != set(_SEQUENCE_KEYS) or values["schema"] not in (SEQUENCE_SCHEMA, PER_EVENT_SEQUENCE_SCHEMA,
                                                                      WTW_SEQUENCE_SCHEMA, WTWW_SEQUENCE_SCHEMA):
        raise PairedRunError("sequence", "every declared sequencing control and the exact schema are required")
    per_event = values["schema"] == PER_EVENT_SEQUENCE_SCHEMA
    wtw = values["schema"] == WTW_SEQUENCE_SCHEMA
    wtww = values["schema"] == WTWW_SEQUENCE_SCHEMA
    if wtw != (input_schema in WTW_INPUT_SCHEMAS):
        raise PairedRunError("sequence", "the three-event wind-water-wind sequence and its own input schema are admitted "
                             "only together; a four-event sequence is never truncated and a three-event one never padded")
    if wtww != (input_schema == SHALLOW_WIND_LOSS_WTWW_INPUT_SCHEMA):
        raise PairedRunError("sequence", "the appended-water four-event sequence and its own input schema are admitted "
                             "only together; no other sequence is padded to it or truncated from it")
    declared = () if files is None else tuple(n for n in EVENT_WIND_FILES if n in files)
    if wtw and (declared != EVENT_WIND_FILES or scenario_kind != "wind"
                or any(n in files for n in ("wind.yaml", "null.yaml"))):
        raise PairedRunError("sequence", "the wind-water-wind sequence requires the wind scenario and exactly "
                             "wind_1.yaml and wind_2.yaml hashed in the input manifest")
    if wtww and (declared != EVENT_WIND_FILES or scenario_kind != "wind"
                 or any(n in files for n in ("wind.yaml", "null.yaml"))):
        raise PairedRunError("sequence", "the appended-water sequence requires the wind scenario and exactly "
                             "wind_1.yaml and wind_2.yaml hashed in the input manifest")
    if per_event and (input_schema != CURRENT_INPUT_SCHEMA or declared != EVENT_WIND_FILES or scenario_kind != "wind"):
        raise PairedRunError("sequence", "sequence.v2 requires the current input schema, the wind scenario and both "
                             "wind_1.yaml and wind_2.yaml hashed in the input manifest")
    if not per_event and not wtw and not wtww and declared:
        raise PairedRunError("sequence", "declared per-event wind records require sequence.v2; sequence.v1 would ignore them")
    out = {}
    for name in ("water_duration_s", "water_intensity_mm_h", "event_chunk_s", "water_movie_interval_s",
                 "recession_movie_interval_s"):
        if _DECIMAL.fullmatch(values[name]) is None:
            raise PairedRunError("sequence", f"{name} must be a plain decimal")
        out[name] = float(values[name])
        if not math.isfinite(out[name]) or out[name] <= 0:
            raise PairedRunError("sequence", f"{name} must be finite and positive")
    for name, upper in (("max_event_calls", 1000000), ("max_recession_occurrences", 64)):
        if _INTEGER.fullmatch(values[name]) is None or not 1 <= int(values[name]) <= upper:
            raise PairedRunError("sequence", f"{name} must be a plain integer in 1..{upper}")
        out[name] = int(values[name])
    if (out["water_duration_s"] > 86400 or out["water_intensity_mm_h"] > 2000 or out["event_chunk_s"] > out["water_duration_s"]
            or out["water_movie_interval_s"] < out["event_chunk_s"] or out["recession_movie_interval_s"] < out["event_chunk_s"]
            or out["max_event_calls"] * out["event_chunk_s"] < out["water_duration_s"]
            or out["max_event_calls"] * out["event_chunk_s"] > 4096 * 100.0):
        raise PairedRunError("sequence", "sequencing controls are inconsistent or exceed the finite physical-duration ceiling")
    if index >= len(lines) or lines[index] != "event_id,event_type,event_file":
        raise PairedRunError("sequence", "the exact column row event_id,event_type,event_file is required")
    rows = [line.split(",") for line in lines[index + 1:]]
    if wtw:
        names = iter(EVENT_WIND_FILES)
        expected = [[eid, kind, next(names) if kind == "wind" else ""] for eid, kind in WTW_EVENT_ROWS]
        if rows != expected:
            raise PairedRunError("sequence", "exactly the three rows wind_1 (wind_1.yaml), water_1, wind_2 (wind_2.yaml) "
                                 "are required; no fourth or zero event exists in this schema")
        out["schema"] = WTW_SEQUENCE_SCHEMA
    elif wtww:
        names = iter(EVENT_WIND_FILES)
        expected = [[eid, kind, next(names) if kind == "wind" else ""] for eid, kind in WTWW_EVENT_ROWS]
        if rows != expected:
            raise PairedRunError("sequence", "exactly the four rows wind_1 (wind_1.yaml), water_1, wind_2 (wind_2.yaml), "
                                 "water_2 are required; no row is padded, dropped or added in this schema")
        out["schema"] = WTWW_SEQUENCE_SCHEMA
    elif per_event:
        names = iter(EVENT_WIND_FILES)
        expected = [[eid, kind, next(names) if kind == "wind" else ""] for eid, kind in EVENT_ROWS]
        if rows != expected:
            raise PairedRunError("sequence", "exactly the rows wind_1 (wind_1.yaml), water_1, wind_2 (wind_2.yaml), "
                                 "water_2 are required")
        # The schema is recorded only for the opt-in, so a v1 record and its digest are unchanged.
        out["schema"] = PER_EVENT_SEQUENCE_SCHEMA
    else:
        wind_file = "wind.yaml" if scenario_kind == "wind" else "null.yaml"
        expected = [[eid, kind, wind_file if kind == "wind" else ""] for eid, kind in EVENT_ROWS]
        if rows != expected:
            raise PairedRunError("sequence", f"exactly the rows wind_1, water_1, wind_2, water_2 with {wind_file} are required")
    out["events"] = [dict(event_id=r[0], event_type=r[1], event_file=r[2]) for r in rows]
    return out


def remaining_events(sequence, next_event_index):
    """The declared rows still to run after an accepted prefix; never a row outside the schedule."""
    rows = sequence["events"]
    if type(next_event_index) is not int or not 0 <= next_event_index <= len(rows):
        raise PairedRunError("schedule", "the event cursor is outside the declared schedule")
    return rows[next_event_index:]


def schedule_fully_accepted(sequence, accepted):
    """True only when the accepted events are exactly the validated resolved rows, in order.

    Four rows for every historical sequence, three for the wind-water-wind sequence:
    a prefix, an extra event or a differently typed event is not a completion.
    """
    declared = [(row["event_id"], row["event_type"]) for row in sequence["events"]]
    return bool(declared) and [(row["event_id"], row["event_type"]) for row in accepted] == declared


def prepare_wind_occurrences(root, sequence, files, reader):
    """One actual native occurrence per wind row, read from that row's own frozen file.

    ``reader`` is the selected profile's ``SequentialWindOccurrence.read``. The native
    occurrence identity and hash are retained as returned. No GPU, no transport.
    """
    occurrences = {}
    for index, row in enumerate(r for r in sequence["events"] if r["event_type"] == "wind"):
        name = row["event_file"]
        if name not in ("wind.yaml", "null.yaml") + EVENT_WIND_FILES or name not in files:
            raise PairedRunError("wind", f"wind event {row['event_id']} names a record outside the input manifest")
        occ = reader(Path(root) / name, index=index, occurrence_id=row["event_id"])
        if occ.sha256 != files[name] or not 0 < len(occ.blocks) <= MAX_WIND_BLOCKS:
            raise PairedRunError("wind", "the frozen wind record differs from the manifest or exceeds 24 blocks")
        occurrences[row["event_id"]] = occ
    return occurrences


def wind_block_accounting_steps(occurrence, outer_timestep_s):
    """The existing exact per-block accounting-step formula for one occurrence."""
    outer, steps = Fraction(outer_timestep_s), 0
    for block in occurrence.blocks:
        quotient = Fraction(block.duration_s) / outer
        steps += -(-quotient.numerator // quotient.denominator) + 1
    return steps


def wind_accounting_step_bound(occurrences, outer_timestep_s):
    """Native per-execution accounting limit: the largest occurrence, never the first by position."""
    return max(wind_block_accounting_steps(occ, outer_timestep_s) for occ in occurrences)


def wind_event_records(occurrences, outer_timestep_s):
    """Truthful per-event setup metadata: which file, which hash, which native identity."""
    return [dict(event_id=event_id, event_file=occ.reference, file_sha256=occ.sha256, occurrence_index=occ.index,
                 occurrence_id=occ.occurrence_id, occurrence_sha256=occ.occurrence_sha256, blocks=len(occ.blocks),
                 declared_duration_s=occ.declared_duration_s,
                 accounting_steps=wind_block_accounting_steps(occ, outer_timestep_s))
            for event_id, occ in occurrences.items()]


# --- genesis bed ---------------------------------------------------------------------------------

def _feed(h, path, value, to_host, depth=0):
    """Canonical holder traversal: dataclass type/field names, array dtype/shape/bytes, exact scalars."""
    if depth > 12:
        raise PairedRunError("digest", "holder nesting exceeds the native layout")
    if hasattr(value, "dtype") and hasattr(value, "shape") and hasattr(value, "nbytes"):
        import numpy as np
        dtype = np.dtype(value.dtype)
        if dtype.hasobject or not dtype.isnative:
            raise PairedRunError("digest", f"{path} has an unsupported dtype")
        h.update(f"A|{path}|{dtype.str}|{tuple(int(s) for s in value.shape)}\0".encode())
        if not value.flags.c_contiguous:
            raise PairedRunError("digest", f"{path} is not C-contiguous")
        flat = value.reshape(-1)
        step = max(1, HASH_CHUNK_BYTES // max(1, dtype.itemsize))
        for lo in range(0, int(flat.shape[0]), step):
            part = flat[lo:lo + step]
            part = np.ascontiguousarray(to_host(part) if hasattr(part, "__cuda_array_interface__") else part)
            h.update(memoryview(part).cast("B"))
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        h.update(f"D|{path}|{type(value).__qualname__}\0".encode())
        for f in dataclasses.fields(value):
            _feed(h, path + "." + f.name, getattr(value, f.name), to_host, depth + 1)
    elif isinstance(value, (tuple, list)):
        h.update(f"T|{path}|{len(value)}\0".encode())
        for i, item in enumerate(value):
            _feed(h, f"{path}[{i}]", item, to_host, depth + 1)
    elif value is None or isinstance(value, (bool, str)) or type(value).__name__ in ("bool_", "bool"):
        h.update(f"S|{path}|{(value if value is None or isinstance(value, str) else bool(value))!r}\0".encode())
    elif isinstance(value, float) or type(value).__name__.startswith("float"):
        h.update(f"F|{path}|{float(value).hex()}\0".encode())
    elif isinstance(value, int) or type(value).__name__.startswith(("int", "uint")):
        h.update(f"I|{path}|{int(value)}\0".encode())
    else:
        raise PairedRunError("digest", f"{path} holds an unsupported leaf {type(value).__name__}")


def holder_digest(holders, fraction, to_host):
    """Reproducible SHA-256 of all eight holders plus the initial fraction, host or device.

    The same bytes give the same digest on either backend, so two runs loading the
    same genesis can be compared. It is NOT the genesis author's own digest.
    """
    h = hashlib.sha256(DIGEST_ALGORITHM.encode() + b"\0")
    for name in HOLDERS:
        _feed(h, name, holders[name], to_host)
    _feed(h, "initial_available_fraction", fraction, to_host)
    return h.hexdigest()


def load_genesis_holders(directory):
    """Genuine native snapshot loader plus the exact committed-topography and ledger dataclasses."""
    import numpy as np
    from maple.core.types.sediment_ledger import SedimentLedgerState
    from maple.core.types.topographic_commit import CommittedTopographyState
    from maple.io.outputs.snapshot import load_state_snapshot

    snapshot = load_state_snapshot(directory / "native_state.npz")
    if snapshot.get("mobile_state") is not None:
        raise PairedRunError("genesis", "the snapshot carries an airborne pool; it is never discarded here")
    if float(snapshot["time_s"]).hex() != (0.0).hex():
        raise PairedRunError("genesis", "the native snapshot is not at clock 0")

    def exact(cls, path, scalars):
        with np.load(path, allow_pickle=False) as f:
            names = {x.name for x in dataclasses.fields(cls)}
            if set(f.files) != names:
                raise PairedRunError("genesis", f"{path.name} does not hold exactly the native {cls.__name__} fields")
            return cls(**{k: (scalars[k](f[k]) if k in scalars else f[k]) for k in f.files})

    committed = exact(CommittedTopographyState, directory / "committed_topography.npz",
                      dict(last_commit_time_s=float, commit_count=int))
    ledger = exact(SedimentLedgerState, directory / "sediment_ledger.npz",
                   dict(largest_residual_kg=float, present_processes=lambda v: tuple(int(x) for x in v)))
    holders = dict(voxel_column=snapshot["voxel_column"], active_layer=snapshot["active_layer"],
                   sediment_availability=snapshot["sediment_availability"], committed_topography=committed,
                   sediment_ledger=ledger, water=snapshot["water"], fixed_base=snapshot["fixed_base"],
                   domain=snapshot["domain"])
    if any(holders[name] is None for name in HOLDERS):
        raise PairedRunError("genesis", "the genesis does not hold all eight native holders")
    fraction = np.ascontiguousarray(np.load(directory / "initial_available_fraction.npy", allow_pickle=False))
    elevation = np.ascontiguousarray(np.load(directory / "elevation_south_first.npy", allow_pickle=False))
    metadata = dict(restartable=bool(snapshot.get("restartable", False)), is_diagnostic=bool(snapshot.get("is_diagnostic", False)),
                    snapshot_schema_version=int(snapshot.get("snapshot_schema_version", 0)))
    return holders, fraction, elevation, metadata


def _bits_equal(np, a, b):
    return (type(a) is np.ndarray and type(b) is np.ndarray and a.dtype == b.dtype == np.float64 and a.shape == b.shape
            and np.array_equal(np.ascontiguousarray(a).view(np.uint64), np.ascontiguousarray(b).view(np.uint64)))


# --- native parameter helpers (no physics; values come from the frozen inputs) --------------------

def native_soil_config(root, context, n_cells, *, bottom_drainage="open"):
    """Parameter-only extraction of the existing three-layer equal-depth soil mapping.

    Same Jorn preset/reference hash check, the owning donor-depth law for the
    constant diffusivity mapping, pure-sand texture, final FC/SAT/Ks overrides,
    open bottom, zero matrix history. Returns ``(config, law_summary, reference)``.
    """
    import numpy as np
    from maple_syrup import native_floating_soil as nfs, subsurface as ss

    preset = json.loads((root / "jorn_defaults.json").read_text())
    reference = json.loads((root / "jorn_soil_reference.json").read_text())
    if _read_regular(root / "jorn_soil_reference.json", MAX_INPUT_FILE_BYTES, keep=False)[0] != preset["source"]["case_file_sha256"]:
        raise PairedRunError("soil", "soil reference differs from the explicit preset source hash")
    p, layers = preset["parameters"], reference["layers"]
    if (preset["schema"] != "syrup.jorn_defaults/1" or layers["edges_m"] != [0, 0.1, 0.2, 0.3]
            or p["theta_field_capacity_all_layers"] != layers["theta_field_capacity"][0]
            or any(v != layers["theta_field_capacity"][0] for v in layers["theta_field_capacity"])
            or p["conductivity_multiplier"] != 1.0 or p["interface_conductivity_method"] != "harmonic"
            or p["theta_evaporation_stress"] != layers["theta_evaporation_stress"]
            or p["diffusion_coefficient"] != reference["physics"]["diffusion_coefficient"]
            or p["evaporation_factor"] != reference["physics"]["evaporation_factor"]):
        raise PairedRunError("soil", "the explicit selected three-layer equal-depth soil preset/reference disagree")
    law = ss.soil_layers(layers["edges_m"], theta_residual=layers["theta_residual"],
        theta_field_capacity=layers["theta_field_capacity"], theta_saturation=layers["theta_saturation"],
        theta_evaporation_stress=p["theta_evaporation_stress"], diffusion_mode="tietjen_donor_depth",
        diffusion_coefficient=p["diffusion_coefficient"], interface_conductivity_m_s=layers["interface_conductivity_m_s"])
    if not np.allclose(law.diffusivity_down_m2_s, law.diffusivity_up_m2_s, rtol=8 * np.finfo(float).eps, atol=0):
        raise PairedRunError("soil", "unequal-layer directional diffusion is not a constant-diffusivity case")
    ks = [r["Ks_m_s"] for r in reference["provenance"]["layer_properties"]]
    override = dict(theta_33_override=np.tile(np.array(layers["theta_field_capacity"])[:, None], (1, n_cells)),
        theta_saturation_override=np.tile(np.array(layers["theta_saturation"])[:, None], (1, n_cells)),
        saturated_conductivity_override_m_s=np.full((1, n_cells), ks[0]))
    config = nfs.native_floating_config(layer_thickness_m=(0.1, 0.1, 0.1),
        grain_texture=np.tile(np.array([1.0, 0.0, 0.0]), (len(context.grain_classes.classes), 1)),
        organic_matter_percent=np.zeros(3), bulk_density_kg_m3=context.geometry.bulk_density_kg_m3,
        latent_theta_field_capacity=np.array(layers["theta_field_capacity"]),
        latent_theta_saturation=np.array(layers["theta_saturation"]),
        theta_residual=float(layers["theta_residual"][0]), theta_evaporation_stress=p["theta_evaporation_stress"],
        evaporation_factor=p["evaporation_factor"], diffusivity_m2_s=np.array(law.diffusivity_down_m2_s),
        bottom_drainage=bottom_drainage, matrix_conductivity_mode="texture_ks",
        latent_saturated_conductivity_m_s=ks[-1], matrix_suction_m=reference["matrix"]["suction_m"],
        matrix_vegetation_factor=reference["matrix"]["local_conductivity_factor"],
        initial_wetting_m=0.0, initial_cumulative_intake_m=0.0, overrides=override, backend="cuda",
        property_mode="supplied_final")
    if not config.supplied_final:
        raise PairedRunError("soil", "the native soil configuration is not the supplied-final mode")
    return config, law.summary(), reference


def native_sediment(context, cp):
    """Native PLOT1 last (sand) class constants for the one 200 um class; nothing is invented."""
    import numpy as np
    from maple_syrup import sediment_physics as sp
    return sp.sediment_physics_parameters(
        diameter_m=np.array([c.diameter_m for c in context.grain_classes.classes]),
        raindrop_a=np.array(sp.PLOT1_RAINDROP_A)[[-1]], raindrop_b=np.array(sp.PLOT1_RAINDROP_B)[[-1]],
        raindrop_c=np.array(sp.PLOT1_RAINDROP_C)[[-1]], raindrop_max_depth_mm=np.array(sp.PLOT1_RAINDROP_MAX_MM)[[-1]],
        raindrop_depth_attenuation_per_cm=np.array(sp.LEGACY_RAINDROP_DEPTH_ATTENUATION_PER_CM)[[-1]],
        particle_density_g_cm3=sp.PLOT1_PARTICLE_DENSITY_G_CM3,
        active_layer_sensitivity_mm=sp.PLOT1_ACTIVE_LAYER_SENSITIVITY_MM, ke_model=sp.PLOT1_KE_MODEL, xp=cp)


def fixed_exterior_outlets(z, mask):
    """Frozen per-face exterior elevations from the relaxed initial surface.

    A D4 face of an active cell that leaves the footprint (grid edge or an
    inactive neighbour; never wrapped) is an outlet when the opposite inward
    neighbour is active and strictly higher: exterior = 2*z_edge - z_inward.
    No minimum drop is added. A face whose extrapolation rounds to no strict
    drop is not an outlet and is counted. Inactive elevations are never written.
    """
    import numpy as np
    ny, nx = mask.shape
    pad = np.zeros((ny + 2, nx + 2), dtype=bool)
    pad[1:-1, 1:-1] = mask
    zp = np.zeros((ny + 2, nx + 2), dtype=np.float64)
    zp[1:-1, 1:-1] = np.where(mask, z, 0.0)
    rows_out, skipped = [], 0
    for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        outside = ~pad[1 + dr:1 + dr + ny, 1 + dc:1 + dc + nx]
        inward_active = pad[1 - dr:1 - dr + ny, 1 - dc:1 - dc + nx]
        z_in = zp[1 - dr:1 - dr + ny, 1 - dc:1 - dc + nx]
        select = mask & outside & inward_active & (z < z_in)
        exterior = 2.0 * z - z_in
        strict = select & np.isfinite(exterior) & (exterior < z)
        skipped += int(np.count_nonzero(select & ~strict))
        for row, col in zip(*np.nonzero(strict)):
            rows_out.append((int(row), int(col), dr, dc, float(exterior[row, col])))
    rows_out.sort(key=lambda r: r[:4])
    if not rows_out:
        raise PairedRunError("outlets", "no boundary face with a real extrapolated drop; no ghost slope is introduced")
    identity = hashlib.sha256(json.dumps(dict(rule=OUTLET_RULE, faces=[[r[0], r[1], r[2], r[3], r[4].hex()] for r in rows_out]),
                                         sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return [r[:4] for r in rows_out], tuple(r[4] for r in rows_out), dict(rule=OUTLET_RULE, faces=len(rows_out),
        faces_rounded_to_no_drop=skipped, identity_sha256=identity, nodata_value=NODATA,
        formula="exterior = 2*z_edge - z_inward; frozen once from the relaxed initial surface")


# --- the run -------------------------------------------------------------------------------------

class _Run:
    """Ordering, admission and receipts of one process. Holds no physics."""

    profile = PROFILE
    validate_inputs = staticmethod(validate_inputs)
    wind_api = staticmethod(wind_api)

    def hydraulic_control(self, controls):
        from maple_syrup.experimental_hydrology import HydraulicControl
        # Historical MASY meaning is explicit even when a newer SYRUP default changes.
        return HydraulicControl(limiter=self.args.hydraulic_limiter, friction_treatment="implicit_quadratic")

    def validate_initial_soil_depth(self, owner, mask):
        """The admitted soil mapping's depth guard on the freshly initialized native owner.

        Default: the unchanged refusal of any active cell shallower than the equal
        three-layer 0.3 m mapping. Only a separately reviewed explicit profile may
        override this; the per-occurrence guard in :meth:`water` is not affected.
        """
        import numpy as np
        if np.min(owner.depth_m[mask.reshape(-1)]) < 0.3:
            raise PairedRunError("soil", "the equal nominal-layer diffusion mapping requires the full modeled soil depth")

    def soil_configuration(self, root, context, n_cells):
        """The historical soil mapping; separately versioned profiles may select native options."""
        return native_soil_config(root, context, n_cells)

    def validate_water_soil_depth(self, depth):
        """Historical full-profile guard, also applied before every water occurrence."""
        import numpy as np
        if type(depth) is not np.ndarray or depth.shape != (self.mask.size,) or np.any(depth[self.mask.reshape(-1)] < 0.3):
            raise PairedRunError("soil", "soil became shallower than the admitted equal three-layer mapping (0.3 m)")

    def profile_record(self):
        """Extra schedule identity for the result and history provenance. Historical profiles add nothing."""
        return {}

    def wind_boundary_kwargs(self, controls):
        """Historical calls supply no new native options."""
        return {}

    def wind_handoff_kwargs(self):
        """A separately selected profile may bind native boundary policy."""
        return {}

    def water_cumulative(self, native_ledger):
        """Historical scalar summary, with no geometry-boundary loss folded into storm drainage."""
        return dict(rain_m3=self.rain_m3, drainage_m3=self.drainage_m3, outlet_export_m3=self.export_m3,
            outlet_export_m3_exact=_plain(self.water_export_exact),
            sediment_export_by_class_kg=[float(v) for v in self.sediment_export_exact],
            sediment_export_by_class_kg_exact=[_plain(v) for v in self.sediment_export_exact])

    def __init__(self, out, args, facts, runtime):
        self.out, self.args, self.facts, self.runtime = out, args, facts, runtime
        self.stage, self.active_event, self.accepted = "setup", None, []
        self.counters = dict(wind_blocks=0, evolve_calls=0, accepted_water_steps=0, water_occurrences=0,
                             recession_occurrences=0, outlet_closure_calls=0, outlet_closure_changes=0,
                             outlet_faces_closed=0, movie_frames=0)
        self.occurrences, self.winds, self.closures, self.diagnostics = [], [], [], []
        self.lineage = self.movie = self.policy = None
        self.native = (0, 0)
        self.static = (0, 0)
        self.diagnostic_bytes = 0
        self.rain_m3 = self.drainage_m3 = self.export_m3 = 0.0
        self.water_export_exact = Fraction(0)
        self.sediment_export_exact = None
        self.wind_export_exact = self.wind_input_exact = None
        self.closure_history = []
        self.next_event_index = 0
        self.parent_restart_sha256 = None
        self.restart_epoch = dict(kind="original", prefix_accounting_complete=True)
        self.restart_parent_outputs = None
        self.water_debug = self.active_water_event = self.active_water_state = None
        if getattr(args, "detailed_water_diagnostics", False):
            from masy.water_diagnostics import WaterDiagnostics
            self.water_debug = WaterDiagnostics(out / "water_diagnostics_LOCAL_ONLY.jsonl")

    # -- records -------------------------------------------------------------------------------
    def progress(self, **extra):
        head = None if self.lineage is None else self.lineage.head
        _write_json(self.out / "progress.json", dict(profile=self.profile, stage=self.stage, active_event=self.active_event,
            accepted_events=list(self.accepted), counters=dict(self.counters),
            head_role=None if head is None else getattr(head, "role", None),
            head_time_s_hex=None if head is None else float(head.t_s).hex(), complete=False, failure=None, **extra))

    def failure(self, exc):
        """Truthful failure record. Never complete; diagnostic I/O cannot mask the original error."""
        import traceback
        record = dict(profile=self.profile, complete=False, physical_complete=False, stage=self.stage,
            active_event=self.active_event, accepted_events=list(self.accepted), counters=dict(self.counters),
            error_type=type(exc).__name__, error_code=getattr(exc, "code", None), error_detail=str(exc)[:2000],
            recoverable_combined_checkpoint=False, json_is_restart=False)
        if self.water_debug is not None:
            record["full_traceback"] = "".join(traceback.format_exception(exc))
            record["water_diagnostic_log"] = self.water_debug.path.name
            record["water_diagnostic_parts"] = [p.name for p in self.water_debug.parts]
            record["water_diagnostic_error"] = None if self.water_debug.failed is None else str(self.water_debug.failed)
            # Persist the small error evidence before any large failure-only I/O.
            record["diagnostics_pending"] = True
            try:
                _write_json(self.out / "failure.json", record)
            except Exception:  # noqa: BLE001 - preserve the native failure
                pass
            try:
                record["active_water_inspection"] = self.save_active_water_diagnostic()
            except BaseException as inner:  # noqa: BLE001 - preserve the original failure
                record["active_water_inspection_error"] = f"{type(inner).__name__}: {inner}"
        try:
            head = None if self.lineage is None else self.lineage.head
            record["head"] = None if head is None else dict(kind=type(head).__name__, role=getattr(head, "role", None),
                time_s_hex=float(head.t_s).hex(), pending_recession=getattr(head, "role", None) == "pending_recession",
                native_water_active=type(head).__name__ == "Occurrence")
            record["completed_water_occurrences"] = [dict(event_id=o["event_id"], kind=o["kind"]) for o in self.occurrences]
            record["completed_winds"] = [w["event_id"] for w in self.winds]
        except Exception as inner:  # noqa: BLE001 - evidence only
            record["head_error"] = f"{type(inner).__name__}: {inner}"[:500]
        if self.args.failure_diagnostics:
            try:
                head = self.lineage.head
                if type(head).__name__ != "Boundary":
                    raise PairedRunError("diagnostic", "the head is an active native occurrence; no boundary holders exist")
                record["failure_diagnostic"] = self.save_diagnostic(head, "failure")
            except BaseException as inner:  # noqa: BLE001 - the original error stays authoritative
                record["failure_diagnostic_error"] = f"{type(inner).__name__}: {inner}"[:500]
        try:
            record["diagnostics_pending"] = False
            _write_json(self.out / "failure.json", record)
        except Exception:  # noqa: BLE001
            pass

    # -- memory --------------------------------------------------------------------------------
    def footprint_of(self, boundary):
        from masy.gpu_contract import footprint
        r = boundary.root
        h, d = footprint(boundary.bed, r.water_state, r.history, r.depth_m, r.ks_m_s, boundary.surface_depth_m,
                         boundary.qx_m2_s, boundary.qy_m2_s, boundary.routing, r.config)
        d += int(r.column.estimate.retained_bytes) + int(r.matrix_op.retained_bytes)
        return h + self.static[0], d + self.static[1]

    def held_host(self):
        movie = 0 if self.movie is None else int(getattr(self.movie, "retained_bytes", 0))
        return self.native[0] + movie + (4 << 20)

    def quota(self, device_held=None):
        p = self.policy
        return dict(available_bytes_fn=p.device_available_bytes_fn,
            reserve_bytes=p.device_reserve_bytes + (self.native[1] if device_held is None else device_held),
            host_available_bytes_fn=p.host_available_bytes_fn, host_reserve_bytes=p.host_reserve_bytes + self.held_host(),
            memory_budget_bytes=p.max_device_bytes, host_memory_budget_bytes=p.max_host_bytes)

    # -- diagnostics ---------------------------------------------------------------------------
    def frame(self, bed, depth, time_s, phase, event_id):
        """One bounded surface frame from the actual native surface diagnostic; no voxel download."""
        import numpy as np
        from maple.core.backend import to_host
        from maple_syrup import sediment_bed as sb
        if self.movie is None:
            return
        n = self.mask.size
        scratch = 4 * int(bed.voxel_column.mass_kg.nbytes) + 256 * n + (4 << 20)
        self.policy.admit(self.held_host() + 32 * n, scratch, "bounded surface history frame")
        elevation = np.asarray(to_host(sb.current_routing_surface_m(bed, self.context)), dtype=np.float64)
        water = np.asarray(to_host(depth), dtype=np.float64).reshape(self.mask.shape)
        self.movie.append(elevation_m=elevation, water_depth_m=water,
                          metadata=dict(physical_time_s=float(time_s), phase=phase, event_id=event_id))
        self.counters["movie_frames"] += 1

    def save_diagnostic(self, boundary, label):
        """Local inspection holders of an accepted boundary. NOT a combined restart."""
        import numpy as np
        from maple.core.backend import to_host
        from masy.gpu_contract import leaves
        r = boundary.root
        rows = leaves(boundary.bed, "bed") + [("soil_water_m", r.water_state.water_m), ("wetting_m", r.history.wetting_m),
            ("cumulative_intake_m", r.history.cumulative_intake_m), ("surface_depth_m", boundary.surface_depth_m),
            ("qx_m2_s", boundary.qx_m2_s), ("qy_m2_s", boundary.qy_m2_s), ("routing_source_m", boundary.routing[1])]
        need = sum(int(a.nbytes) for _, a in rows)
        if self.diagnostic_bytes + need > MAX_DIAGNOSTIC_BYTES:
            raise PairedRunError("diagnostic", "local boundary diagnostics exceed their explicit byte budget")
        self.policy.admit(self.held_host() + 2 * need + (16 << 20), 1 << 20, "local boundary diagnostic holders")
        arrays = {name.replace(".", "__"): np.asarray(to_host(a)) for name, a in rows}
        path = self.out / f"boundary_{label}_LOCAL_ONLY.npz"
        with path.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
        del arrays
        self.diagnostic_bytes += need
        sha, size, _ = _read_regular(path, MAX_DIAGNOSTIC_BYTES, keep=False)
        return dict(file=path.name, sha256=sha, bytes=size, time_s_hex=float(boundary.t_s).hex(), role=boundary.role,
                    topology_sha256=boundary.routing[0].topology_sha256, combined_restart=False,
                    scope="inspection-only native holders; no native codec for the fixed-exterior topology is used")

    def boundary_diagnostic(self, boundary, label):
        """Inspection output only: a refused or failed write is recorded and never continues silently."""
        if self.args.no_boundary_diagnostics:
            return
        try:
            self.diagnostics.append(dict(label=label, **self.save_diagnostic(boundary, label)))
        except Exception as exc:  # noqa: BLE001 - inspection I/O; physics is unaffected and the gap is reported
            self.diagnostics.append(dict(label=label, error=f"{type(exc).__name__}: {exc}"[:500]))

    def save_active_water_diagnostic(self):
        """Bounded last-accepted native arrays/metadata; inspection only, never a restart."""
        import numpy as np
        from maple.core.backend import to_host
        from masy.gpu_contract import leaves
        from masy.water_diagnostics import metadata
        state, event = self.active_water_state, self.active_water_event
        if state is None or event is None:
            return None
        payload = event.vertical.current_payload(state.hydraulic.soil_water_m)
        rows = leaves(state, "state") + leaves(payload, "floating_payload")
        need = sum(int(a.nbytes) for _, a in rows)
        if self.diagnostic_bytes + need > MAX_DIAGNOSTIC_BYTES:
            raise PairedRunError("diagnostic", "active inspection exceeds the run's diagnostic byte budget")
        # Failure-only download. No physical commit, finalizer, integration or reset.
        self.policy.admit(self.held_host() + 2 * need + (16 << 20), 1 << 20, "active water inspection")
        path = self.out / "active_water_last_accepted_LOCAL_ONLY.npz"
        arrays = {f"array_{i}": np.asarray(to_host(a)) for i, (_, a) in enumerate(rows)}
        with path.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
        del arrays
        self.diagnostic_bytes += need
        description = dict(combined_restart=False, complete=False,
            scope="last-accepted native water state; inspection only, not a native checkpoint",
            event_id=self.active_event, time_s_hex=float(state.t_s).hex(),
            array_paths={f"array_{i}": name for i, (name, _) in enumerate(rows)},
            state=metadata(state), floating_payload=metadata(payload),
            control=metadata(event.control), completion_policy=metadata(event.policy),
            last_accepted_record=metadata(self.water_debug.last_record))
        try:
            n = int(state.hydraulic.depth_m.size)
            scratch = 4 * int(state.bed.voxel_column.mass_kg.nbytes) + 256 * n + (4 << 20)
            self.policy.admit(self.held_host() + (8 << 20), scratch, "failure-only native audit")
            audit = event.audit(state)
            try:
                description["native_audit"] = _plain(audit)
            except (ValueError, PairedRunError):
                description["native_audit_metadata"] = metadata(audit)
        except BaseException as exc:  # noqa: BLE001 - an audit refusal is evidence
            description["native_audit_error"] = f"{type(exc).__name__}: {exc}"
        info = self.out / "active_water_last_accepted_LOCAL_ONLY.json"
        _write_json(info, description)
        sha, size, _ = _read_regular(path, MAX_DIAGNOSTIC_BYTES, keep=False)
        return dict(file=path.name, sha256=sha, bytes=size, metadata=info.name, combined_restart=False)

    def check_replay_boundary(self, head, event_id):
        """Optional diagnostic gate: reproduce the original prefix before continuing."""
        if self.args.replay_reference is None:
            return
        import numpy as np
        import zipfile
        sha, _, raw = _read_regular(self.args.replay_reference, MAX_MANIFEST_BYTES, keep=True)
        if sha != self.args.replay_reference_sha256:
            raise PairedRunError("replay", "reference manifest changed")
        manifest = json.loads(raw)
        if set(manifest) != {"schema", "boundaries"} or manifest["schema"] != "masy.water_retry_reference.v1":
            raise PairedRunError("replay", "invalid replay reference schema")
        rows = manifest["boundaries"]
        if set(rows) != {"wind_1", "water_1", "wind_2"}:
            raise PairedRunError("replay", "exactly three original accepted boundaries required")
        if event_id not in rows:
            return
        ref = rows[event_id]
        if set(ref) != {"path", "sha256", "time_s_hex"} or float(head.t_s).hex() != ref["time_s_hex"]:
            raise PairedRunError("replay", "replayed boundary clock differs from original")
        if _read_regular(ref["path"], MAX_DIAGNOSTIC_BYTES, keep=False)[0] != ref["sha256"]:
            raise PairedRunError("replay", "original boundary snapshot changed")
        current = self.out / f"boundary_{event_id}_LOCAL_ONLY.npz"
        # Bound decompression and the largest paired-array comparison before load.
        with zipfile.ZipFile(ref["path"]) as old_zip, zipfile.ZipFile(current) as new_zip:
            sizes = [i.file_size for z in (old_zip, new_zip) for i in z.infolist()]
            need = sum(sizes)
        if need > 512 << 20:
            raise PairedRunError("replay", "reference arrays exceed the bounded comparison layout")
        self.policy.admit(self.held_host() + need + (16 << 20), 1 << 20, "replay prefix comparison")
        with np.load(ref["path"], allow_pickle=False) as old, np.load(current, allow_pickle=False) as new:
            if set(old.files) != set(new.files):
                raise PairedRunError("replay", "boundary array fields differ")
            for name in old.files:
                a, b = old[name], new[name]
                if (a.dtype != b.dtype or a.shape != b.shape or not np.array_equal(
                        np.ascontiguousarray(a).view(np.uint8), np.ascontiguousarray(b).view(np.uint8))):
                    raise PairedRunError("replay", f"original and replayed boundary array differ: {name}")
        if self.water_debug is not None:
            self.water_debug.write("replay_boundary_verified", event_id=event_id,
                time_s_hex=float(head.t_s).hex(), original_snapshot_sha256=ref["sha256"],
                arrays_bitwise_equal=True)
            self.water_debug.sync()

    # -- checks --------------------------------------------------------------------------------
    def check_boundary(self, head):
        cp = self.policy.gate()
        flat, grid = self.inactive_flat, self.inactive
        if (bool(cp.any(head.root.water_state.water_m[:, flat] != 0))
                or bool(cp.any(head.surface_depth_m.reshape(-1)[flat] != 0))
                or bool(cp.any(head.root.history.wetting_m.reshape(-1)[flat] != 0))
                or bool(cp.any(head.root.history.cumulative_intake_m.reshape(-1)[flat] != 0))
                or bool(cp.any(head.bed.voxel_column.mass_kg[grid] != 0))
                or bool(cp.any(head.bed.active_layer.mass_kg[grid] != 0))
                or bool(cp.any(head.bed.water.mobile_mass_by_cell_class_kg != 0))):
            raise PairedRunError("mask", "nonzero water/history/sediment outside the footprint or unsettled water-borne load")

    def inventory(self, bed):
        from masy.gpu_contract import host_vector
        from maple_syrup import sediment_bed as sb
        return host_vector(sb.bed_inventory(bed), size=self.n_classes)

    def recheck_sources(self):
        self.validate_inputs(self.args.inputs, self.args.inputs_sha256)
        self.validate_inputs(self.out / "inputs", self.args.inputs_sha256)
        self.admission.recheck()
        self.runtime.recheck()

    # -- water ---------------------------------------------------------------------------------
    def close_outlets(self, head):
        """Fixed-exterior, close-only compatibility before EVERY native water occurrence."""
        from maple_syrup import floating_boundary_outlets as outlets
        self.stage = "outlet_closure"
        head, receipt = outlets.close_uphill_boundary_outlets(self.lineage, head, self.context,
                                                              max_cells=MAX_CELLS, **self.quota())
        receipt = _plain(receipt)
        self.closure_history.append(receipt)
        raw = json.dumps(receipt, sort_keys=True, allow_nan=False)
        self.counters["outlet_closure_calls"] += 1
        closed = len(receipt.get("closed_faces", ()))
        if receipt.get("changed"):
            self.counters["outlet_closure_changes"] += 1
            self.counters["outlet_faces_closed"] += closed
            if int(receipt.get("outlets_after", 0)) > int(receipt.get("outlets_before", 0)):
                raise PairedRunError("outlets", "native closure reopened an outlet; only closing is admitted")
            with (self.out / "outlet_closures_LOCAL_ONLY.jsonl").open("a") as stream:
                stream.write(raw + "\n")
            self.closures.append(dict(event_id=self.active_event, receipt_sha256=hashlib.sha256(raw.encode()).hexdigest(),
                **{k: receipt.get(k) for k in ("time_s_hex", "role", "outlets_before", "outlets_after", "topology_before",
                    "topology_after", "generation_before", "generation_after", "removed_prior_unit_discharge_max_m2_s")},
                closed_faces=closed))
        self.native = self.footprint_of(head)
        return head

    def water(self, event_id, kind, schedule, rain_end_s, cause):
        """One genuine native occurrence to its real completion. A cap is a failure, never a completion."""
        import numpy as np
        from maple_syrup import floating_event_lifecycle as lc
        from maple_syrup.pond_event import PondEvent
        seq = self.sequence
        head = self.close_outlets(self.lineage.head)
        depth = head.root.host_depth
        self.validate_water_soil_depth(depth)
        before = self.inventory(head.bed)
        start = float(head.t_s)
        self.stage = "water_" + kind

        def factory(vertical, carried_topology):
            return PondEvent(self.context, None, self.sediment, schedule, carried_topology, control=self.event_control,
                             policy=self.completion, splash=None, floating_vertical=vertical)

        occurrence, state = lc.begin_occurrence(self.lineage, head, factory, **self.quota())
        event = occurrence.event
        if self.water_debug is not None:
            self.active_water_event, self.active_water_state = event, state
        self.frame(state.bed, state.hydraulic.depth_m, state.t_s, "water_start", event_id)
        last_frame, calls, steps = start, 0, 0
        for _ in range(seq["max_event_calls"]):
            end = float(state.t_s) + seq["event_chunk_s"]
            if not math.isfinite(end) or end <= state.t_s:
                raise PairedRunError("clock_limit", "native event cannot advance")
            call_start = float(state.t_s)
            if self.water_debug is None:
                result = event.evolve(state, end, stop_when_quiet=True, max_steps=MAX_NATIVE_STEPS_PER_CALL)
            else:
                try:
                    with self.water_debug.observe_steps(event, event_id=event_id, occurrence_kind=kind):
                        result = event.evolve(state, end, stop_when_quiet=True, max_steps=MAX_NATIVE_STEPS_PER_CALL)
                finally:
                    if self.water_debug.last_state is not None:
                        self.active_water_state = self.water_debug.last_state
                self.active_water_state = result.state
                self.water_debug.evolve_result(result, event_id=event_id, occurrence_kind=kind,
                                              call=calls + 1, start_s=call_start)
            state = result.state
            calls += 1
            steps += int(result.n_accepted_steps)
            self.counters["evolve_calls"] += 1
            self.counters["accepted_water_steps"] += int(result.n_accepted_steps)
            now = float(state.t_s)
            raining = rain_end_s is not None and now <= rain_end_s
            self.progress(native_time_s_hex=now.hex(), event_calls=calls, quiet_ready=bool(result.quiet_ready),
                          reached_target=bool(result.reached_target), stop_reason=result.stop_reason, raining=raining)
            interval = seq["water_movie_interval_s"] if raining else seq["recession_movie_interval_s"]
            if now - last_frame >= interval - 1e-9:
                self.frame(state.bed, state.hydraulic.depth_m, now, "rain" if raining else "recession", event_id)
                last_frame = now
            if result.quiet_ready:
                retained = event.settle_retaining_water(state)
                state = retained.state
                if self.water_debug is not None:
                    self.active_water_state = state
                if retained.complete:
                    audit = event.audit(state)
                    boundary = lc.close_occurrence(self.lineage, occurrence, event.completion_capability(retained, state),
                                                   state, **self.quota())
                    return self._accept_water(event_id, kind, cause, boundary, audit, before, start, rain_end_s, calls, steps)
            elif not result.reached_target:
                raise PairedRunError("water_incomplete", f"native evolve stopped: {result.stop_reason}")
        raise PairedRunError("water_incomplete", "the native event execution cap was reached; a cap is not completion")

    def _accept_water(self, event_id, kind, cause, boundary, audit, before, start, rain_end_s, calls, steps):
        import numpy as np
        self.native = self.footprint_of(boundary)
        audit = _plain(audit)
        water, sediment = audit["water"], audit["sediment"]
        if water["closes"] is not True or sediment["closes"] is not True or water["inactive_unchanged"] is not True:
            raise PairedRunError("accounting", "native water/sediment audits do not close")
        if rain_end_s is not None and float(boundary.t_s) < rain_end_s:
            raise PairedRunError("water_incomplete", "the native occurrence closed before its rainfall ended")
        if rain_end_s is None and float(water["rain_m3"]) != 0.0:
            raise PairedRunError("accounting", "a recession follow-up integrated rain")
        export = np.asarray(sediment["export_wet_kg"], dtype=np.float64) + np.asarray(sediment["export_splash_kg"], dtype=np.float64)
        after = self.inventory(boundary.bed)
        bound = float(sediment["class_closure_bound_kg"])
        if export.shape != (self.n_classes,) or not np.all(np.isfinite(export)) or not np.all(np.abs(before - after - export) <= bound):
            raise PairedRunError("accounting", "per-class bed/export identity exceeds the native closure bound")
        self.check_boundary(boundary)
        # The same float additions, in the same order, as the native lifetime ledger.
        self.rain_m3 += float(water["rain_m3"])
        self.drainage_m3 += float(water["drainage_m3"])
        self.export_m3 += float(water["export_m3"])
        led = boundary.ledger
        self.counters["water_occurrences"] += 1
        self.counters["recession_occurrences"] += int(kind == "recession")
        if (float(led["rain_m3"]).hex() != self.rain_m3.hex() or float(led["drainage_m3"]).hex() != self.drainage_m3.hex()
                or float(led["outlet_export_m3"]).hex() != self.export_m3.hex()
                or int(led["n_occurrences"]) != self.counters["water_occurrences"]):
            raise PairedRunError("accounting", "the native cumulative water ledger differs from the accepted occurrence audits")
        self.water_export_exact += Fraction(float(water["export_m3"]))
        self.sediment_export_exact = [a + Fraction(float(v)) for a, v in zip(self.sediment_export_exact, export)]
        self.frame(boundary.bed, boundary.surface_depth_m, boundary.t_s, "water_end", event_id)
        self.occurrences.append(dict(event_id=event_id, kind=kind, cause=cause, clocks=_clock(start, boundary.t_s),
            rain_end_s_hex=None if rain_end_s is None else float(rain_end_s).hex(), event_calls=calls, accepted_steps=steps,
            role_after=boundary.role, water_export_m3=float(water["export_m3"]), rain_m3=float(water["rain_m3"]),
            drainage_m3=float(water["drainage_m3"]), sediment_export_by_class_kg=[float(v) for v in export],
            inventory_before_hex=[float(v).hex() for v in before], inventory_after_hex=[float(v).hex() for v in after],
            topology_sha256=boundary.routing[0].topology_sha256, topology_generation=int(boundary.routing[0].generation),
            native_audit=audit))
        if self.water_debug is not None:
            self.water_debug.write("accepted_water_occurrence", occurrence=self.occurrences[-1])
            self.water_debug.sync()
            self.active_water_event = self.active_water_state = None
            self.water_debug.last_state = self.water_debug.last_record = None
        self.progress()
        return boundary

    def recession(self, event_id, cause):
        """Zero-rain native follow-ups until the head is a complete boundary, up to the explicit cap."""
        from maple_syrup.rainfall import constant_rainfall
        for _ in range(self.sequence["max_recession_occurrences"]):
            if self.lineage.head.eligible_for_interevent:
                return
            self.water(event_id, "recession", constant_rainfall(0, 1, 0), None, cause)
        if not self.lineage.head.eligible_for_interevent:
            raise PairedRunError("water_incomplete", "native recession did not finish within its explicit occurrence cap")

    def storm(self, event_id):
        from maple_syrup.rainfall import constant_rainfall
        self.recession(event_id, "pending_before_storm")
        seq = self.sequence
        start = float(self.lineage.head.t_s)
        end = start + seq["water_duration_s"]
        self.water(event_id, "storm", constant_rainfall(start, end, seq["water_intensity_mm_h"]), end, "declared_storm")
        self.recession(event_id, "post_storm_surface_return")

    # -- wind ----------------------------------------------------------------------------------
    def observe_block(self, physical, index):
        """After a complete native block: progress and one surface frame. Retains no state."""
        from masy import daily_wind as dw
        from maple_syrup import sediment_bed as sb
        self.counters["wind_blocks"] += 1
        bed = sb.BedState(*(getattr(physical, name) for name in dw._SHARED_FIELDS))
        self.frame(bed, physical.water.depth_m, physical.time_s, "wind_block", self.active_event)
        self.progress(native_time_s_hex=float(physical.time_s).hex(), wind_block_index=int(index))

    def inspect_finalized_wind(self, finalized, event_id):
        """Optional cold inspection hook; historical profiles retain no extra data."""

    def wind_event(self, event_id, occurrence):
        """One continuous native wind period, its genuine finalizer, then the native handoff."""
        import numpy as np
        from maple_syrup import floating_event_lifecycle as lc, floating_wind_handoff_cuda as wh
        from masy.gpu_contract import footprint
        self.recession(event_id, "pending_before_wind")
        self.stage = "wind"
        head = self.lineage.head
        if type(head) is not lc.Boundary or head.role != "boundary":
            raise PairedRunError("not_ready", "wind requires a completed native boundary")
        start = float(head.t_s)
        self.native = self.footprint_of(head)
        # Held native workspace besides the bed: the executor prices its own bed copies.
        external = self.native[1] - footprint(head.bed)[1]
        finalized = self.wind.execute_finalized(head.bed, occurrence, start, vegetation=self.vegetation,
                                               external_reserve_bytes=external)
        self.stage = "wind_handoff"
        self.inspect_finalized_wind(finalized, event_id)
        q = self.quota(device_held=external)
        candidate = wh.stage_wind_handoff(self.lineage, head, finalized.finalization, finalized.candidate.state,
            context=self.wind_context, occurrence_id=occurrence.occurrence_id,
            occurrence_sha256=occurrence.occurrence_sha256, start_s=start, limits=self.handoff_limits,
            batch_cells=BATCH_CELLS, terrain_source=self.terrain_source, **self.wind_handoff_kwargs(), **q)
        wind_receipt, handoff_receipt = finalized.candidate.receipt(), candidate.receipt()
        end = float(finalized.candidate.end_s)
        if float(candidate.end_s).hex() != end.hex():
            raise PairedRunError("clock", "native wind and handoff end clocks differ")
        # Staged natively: release the transient finalization, scheduler and empty pool first.
        finalized = None
        self.policy.gate().get_default_memory_pool().free_all_blocks()
        boundary = wh.adopt_wind_handoff(self.lineage, head, candidate, terrain_source=self.terrain_source,
                                         before_publish=self.wind._recheck, **q)
        if self.lineage.head is not boundary or not candidate.consumed or float(boundary.t_s).hex() != end.hex():
            raise PairedRunError("interface", "native adoption did not publish the staged wind boundary")
        self.native = self.footprint_of(boundary)
        self.check_boundary(boundary)
        classes = wind_receipt["classes"]
        exports = [Fraction(float.fromhex(v)) for v in classes["boundary_export_hex"]]
        inputs = [Fraction(float.fromhex(v)) for v in classes["boundary_input_hex"]]
        after = self.inventory(boundary.bed)
        if (len(exports) != self.n_classes or len(inputs) != self.n_classes
                or [float(v).hex() for v in after] != classes["inventory_after_hex"]
                or not np.all(np.isfinite(after))):
            raise PairedRunError("accounting", "the adopted bed is not the native wind candidate's class inventory")
        self.wind_export_exact = [a + b for a, b in zip(self.wind_export_exact, exports)]
        self.wind_input_exact = [a + b for a, b in zip(self.wind_input_exact, inputs)]
        self.frame(boundary.bed, boundary.surface_depth_m, boundary.t_s, "wind_end", event_id)
        self.winds.append(dict(event_id=event_id, clocks=_clock(start, end), role_after=boundary.role,
            declared_duration_s=occurrence.declared_duration_s, occurrence=occurrence.record(),
            external_reserve_bytes=external, wind_receipt=_plain(wind_receipt), handoff_receipt=_plain(handoff_receipt)))
        self.progress()
        # A zero-time capacity return is real water: complete it natively before anything else.
        self.recession(event_id, "wind_handoff_surface_return")


def _prepare(run):
    """Cold setup: frozen inputs, genesis identity proofs, native owners. No transport."""
    import cupy as cp
    import numpy as np
    from maple.core.backend import to_device_tree, to_host
    from maple.core.types.domain import domain_identity
    from maple.core.types.fixed_base import fixed_base_identity
    from maple.core.types.topographic_commit import committed_elevation_m
    from maple.core.types.vegetation import VegetationState
    from maple.surface.topographic_commit.commit import is_already_committed
    from maple_syrup import floating_wind_handoff_cuda as wh
    from maple_syrup import native_case_profile as ncp, native_dense_cuda_profile as nd, native_floating_soil as nfs
    from maple_syrup import sediment_bed as sb
    from maple_syrup.experimental_storm import ExperimentalControl
    from maple_syrup.floating_soil_layers_cuda import device_reader
    from maple_syrup.pond_event import PondCompletionPolicy, PondEvent, PondEventControl
    from maple_syrup.pond_network import build_pond_topology
    from maple_syrup.rainfall import constant_rainfall
    from maple_syrup.subsurface import default_host_available_bytes
    from masy.daily_wind import DailyWindLimits
    from masy.gpu_contract import GpuPolicy, footprint

    out, args, facts, source = run.out, run.args, run.facts, run.runtime.source_profile
    seq = run.wind_api(args.hydraulic_limiter)
    policy = run.policy = GpuPolicy(0, facts["device"]["physical_uuid"], MAX_HOST_BYTES, MAX_DEVICE_BYTES,
        HOST_RESERVE_BYTES, DEVICE_RESERVE_BYTES, default_host_available_bytes, device_reader(cp))
    policy.gate().get_default_memory_pool().set_limit(size=policy.max_device_bytes)

    run.stage = "inputs"
    root, manifest, _sha = freeze_inputs(run.selected, out / "inputs", validator=run.validate_inputs)
    kind = manifest["scenario_kind"]
    run.sequence = parse_sequence((root / "scenario.csv").read_bytes(), kind, input_schema=manifest["schema"],
                                  files=manifest["files"])
    genesis = verify_genesis(manifest["genesis"])
    case = out / "case"
    for rel in manifest["files"]:
        if rel.startswith("case/"):
            target = out.joinpath(*rel.split("/"))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((root.joinpath(*rel.split("/"))).read_bytes())

    run.stage = "native_case"
    admission = run.admission = ncp.admit_package_case(source, case)
    # Recompile from the identical original authored terrain, then prove that
    # its regional plane is the frozen preprocessing plane in every field.
    # The relaxed surface never becomes a new aerodynamic plane fit source.
    from maple.case_tools.generators.regional_plane import regional_slope_result_to_arrays
    regional = regional_slope_result_to_arrays(admission.compiled.regional_slope_result)
    with np.load(root / "reference_regional_slope.npz", allow_pickle=False) as reference:
        if set(regional) != set(reference.files):
            raise PairedRunError("regional_plane", "frozen regional-plane field census differs")
        for name, array in regional.items():
            actual, expected = np.asarray(array), reference[name]
            if (actual.dtype != expected.dtype or actual.shape != expected.shape
                    or actual.tobytes() != expected.tobytes()):
                raise PairedRunError("regional_plane", "frozen regional-plane value differs: " + name)
    prepared = nd.prepare_native_dense_cuda_case(admission, device_id=policy.device_id,
        caller_host_reserve_bytes=policy.host_reserve_bytes, caller_device_reserve_bytes=policy.device_reserve_bytes,
        host_available_bytes_fn=policy.host_available_bytes_fn, device_available_bytes_fn=policy.device_available_bytes_fn)
    compiled, cfg = admission.compiled, admission.compiled.config
    g = cfg.geometry
    ny, nx, classes = int(g.ny), int(g.nx), cfg.grain_classes.classes
    if (prepared.context.domain is None or prepared.context.fixed_base is None or ny * nx > MAX_CELLS
            or len(classes) != 1 or classes[0].diameter_m != 0.0002 or g.dx_m != g.dy_m
            or g.surface_edge_policy != "closed" or g.boundary_x.kind.value != "periodic" or g.boundary_y.kind.value != "periodic"
            or compiled.initial_mobile_state is not None):
        raise PairedRunError("case", "an irregular fixed-base footprint <=100000 cells, one 200 um class, square cells, "
                             "periodic wind boundaries and closed surface edges are required")
    vegetation = compiled.vegetation
    if (type(vegetation) is not VegetationState or vegetation.source != "none" or vegetation.objects is not None
            or np.any(vegetation.raster.cover_fraction != 0) or np.any(vegetation.raster.height_m != 0)
            or np.any(vegetation.raster.frontal_area_density != 0)):
        raise PairedRunError("vegetation", "the compiled case is not the canonical bare state; no plants are invented or removed")

    run.stage = "genesis"
    holders, fraction, elevation, snapshot_meta = load_genesis_holders(genesis["directory"])
    again = verify_genesis(manifest["genesis"])
    if again["stamps"] != genesis["stamps"]:
        raise PairedRunError("genesis", "a genesis artifact changed while it was loaded")
    run.validate_inputs(args.inputs, args.inputs_sha256)
    committed, voxels = holders["committed_topography"], holders["voxel_column"].mass_kg
    declared_shape = genesis["manifest"].get("native_semantics", {}).get("shape")
    if (int(committed.commit_count) != 1 or float(committed.last_commit_time_s).hex() != (0.0).hex()
            or voxels.ndim != 4 or voxels.shape[:2] != (ny, nx) or voxels.shape[3] != 1 or voxels.shape[2] > MAX_VOXELS
            or declared_shape != list(voxels.shape)):
        raise PairedRunError("genesis", "the saved bed is not the commit-count-1 clock-0 bed of this native geometry")
    host_fraction = np.asarray(to_host(prepared.context.initial_available_fraction))
    if (not _bits_equal(np, committed.reference_elevation_m, compiled.committed_topography.reference_elevation_m)
            or holders["fixed_base"].sha256 != compiled.fixed_base.sha256 or holders["domain"].sha256 != compiled.domain.sha256
            or not _bits_equal(np, np.ascontiguousarray(fraction), host_fraction)
            or not _bits_equal(np, np.ascontiguousarray(elevation), committed_elevation_m(committed))):
        raise PairedRunError("genesis", "saved reference surface, fixed base, domain, fraction or elevation differ from the "
                             "frozen compiled case")
    payload = footprint(holders, fraction)[0]
    policy.admit(2 * payload + (64 << 20), 2 * payload + (64 << 20), "cold native CUDA genesis placement")
    host_digest = holder_digest(holders, fraction, to_host)
    # One MAPLE tree placement of all eight holders and the initial fraction.
    placed = to_device_tree(dict(holders=holders, fraction=fraction), cp)
    device, fraction_device = placed["holders"], placed["fraction"]
    del placed
    if (type(fraction_device) is not cp.ndarray or fixed_base_identity(device["fixed_base"]) != fixed_base_identity(prepared.context.fixed_base)
            or domain_identity(device["domain"]) != domain_identity(prepared.context.domain)):
        raise PairedRunError("genesis", "placed fixed base/domain identities differ from the genuine prepared context")
    eps = cfg.numerics.mass_resolution_kg
    if not is_already_committed(device["sediment_ledger"], device["committed_topography"], device["voxel_column"],
                                device["active_layer"], g, eps, 0.0):
        raise PairedRunError("genesis", "the native CUDA already-committed predicate refuses the saved bed at clock 0")
    if holder_digest(device, fraction_device, to_host) != host_digest:
        raise PairedRunError("genesis", "device placement did not preserve every saved holder")
    if not _bits_equal(np, np.ascontiguousarray(elevation), np.asarray(to_host(committed_elevation_m(device["committed_topography"])))):
        raise PairedRunError("genesis", "the device committed surface differs from the saved elevation")
    # Genuine context and source capability; only the terrain owners and the fraction are the saved holders.
    context = run.context = dataclasses.replace(prepared.context, fixed_base=device["fixed_base"], domain=device["domain"],
                                                initial_available_fraction=fraction_device)
    run.terrain_source = prepared.source
    prepared_fingerprint = prepared.fingerprint
    bed = sb.BedState(device["voxel_column"], device["active_layer"], device["water"], device["sediment_ledger"],
                      device["committed_topography"], device["sediment_availability"])
    # The prepared initial bed and the host holders are dead: only context, source and the saved bed remain.
    del prepared, holders, device, committed, voxels, host_fraction, fraction, elevation
    cp.get_default_memory_pool().free_all_blocks()

    run.stage = "native_owners"
    mask = run.mask = np.ascontiguousarray(np.asarray(to_host(context.domain.valid_mask), dtype=np.bool_))
    run.n_classes = 1
    run.inactive = cp.asarray(~mask)
    run.inactive_flat = cp.asarray(~mask.reshape(-1))
    run.vegetation = to_device_tree(vegetation, cp)
    run.static = footprint(run.vegetation, context.fixed_base, context.domain, context.initial_available_fraction)
    config, soil_law, _reference = run.soil_configuration(root, context, mask.size)
    quota = dict(available_bytes_fn=policy.device_available_bytes_fn, reserve_bytes=policy.device_reserve_bytes,
        memory_budget_bytes=policy.max_device_bytes, host_available_bytes_fn=policy.host_available_bytes_fn,
        host_reserve_bytes=policy.host_reserve_bytes, host_memory_budget_bytes=policy.max_host_bytes)
    owner = None
    if args.restart_from is None and args.legacy_wind2_evidence is None and getattr(args, "migration", None) is None:
        owner = nfs.initialize_native_floating_soil(nfs.NativeBed(bed.voxel_column, bed.active_layer, g, context.grain_classes,
            context.mass_resolution_kg, mask), config, initial_relative_saturation=0.25, **quota)
        run.validate_initial_soil_depth(owner, mask)
    run.sediment = native_sediment(context, cp)
    run.event_control = PondEventControl(backend="cuda", time=ExperimentalControl(
        max_dt_s=0.2, min_dt_s=1 / 1024, max_retries=12, max_steps=MAX_NATIVE_STEPS_PER_CALL),
        hydraulic=run.hydraulic_control(manifest["controls"]))
    run.completion = PondCompletionPolicy(hold_s=1.0, max_depth_change_m=1e-4, max_unit_discharge_m2_s=1e-3,
                                          deposit_mobile_at_flow_end=True)

    z = np.asarray(to_host(committed_elevation_m(bed.committed_topography)), dtype=np.float64)
    full = np.full((ny + 2, nx + 2), NODATA, dtype=np.float64)
    full[1:-1, 1:-1][mask] = z[mask]
    outlets, exterior, outlet_meta = fixed_exterior_outlets(z, mask)
    np.save(out / "fixed_outlets_LOCAL_ONLY.npy", np.array([[*o, e] for o, e in zip(outlets, exterior)], dtype=np.float64))
    friction = float(manifest["controls"]["friction_factor"])
    topology = build_pond_topology(full, mask, np.full(mask.shape, friction), g.dx_m, outlets, nodata_value=NODATA,
        exterior_face_elevation_m=exterior, allow_closed_components=True)
    if [o.as_tuple() for o in topology.outlets] != [tuple(o) for o in outlets]:
        raise PairedRunError("outlets", "native outlet order differs from the frozen exterior-elevation alignment")
    outlet_meta.update(friction_factor=friction, initial_topology_sha256=topology.topology_sha256,
        initial_identity_sha256=topology.identity_sha256, n_closed_components=int(topology.n_closed_components))

    def initial_factory(vertical, carried_topology=None):
        # No rain is advanced here: a zero-intensity native schedule on the default initial topology.
        return PondEvent(context, None, run.sediment, constant_rainfall(0, 1, 0),
                         topology if carried_topology is None else carried_topology, control=run.event_control,
                         policy=run.completion, splash=None, floating_vertical=vertical)

    run.checkpoint_factory, run.original_topology = initial_factory, topology
    initial_wind_kwargs = run.wind_boundary_kwargs(manifest["controls"])
    from masy.paired_restart import canonical, digest
    run.restart_identity = dict(schema="masy.paired_restart_identity.v1", source_lock_sha256=facts["lock_sha256"],
        device_uuid=policy.physical_uuid, input_manifest_sha256=args.inputs_sha256,
        genesis_manifest_sha256=manifest["genesis"]["manifest_sha256"], case_identity_sha256=admission.case_identity_sha256,
        prepared_case_fingerprint=prepared_fingerprint, soil_config_sha256=config.sha256,
        original_topology_sha256=topology.topology_sha256, original_identity_sha256=topology.identity_sha256,
        sequence_sha256=digest(canonical(run.sequence)))
    if args.hydraulic_limiter == "donor":
        # This choice belongs to the new epoch and its checkpoint identity.
        # An old explicit-off checkpoint cannot silently adopt donor dynamics.
        run.restart_identity["hydraulic_limiter"] = "donor"
    if hasattr(run, "hydraulic_parameters"):
        run.restart_identity["hydraulics"] = run.hydraulic_parameters["physical"]
    if run.sequence.get("schema") == WTW_SEQUENCE_SCHEMA:
        # The three-event schedule is its own restart family: profile and both schemas are
        # sealed beside the sequence digest, so no four-event record can rebind to it.
        run.restart_identity.update(profile=run.profile, input_schema=manifest["schema"],
                                    sequence_schema=WTW_SEQUENCE_SCHEMA)
        if manifest["schema"] in (SHALLOW_WTW_INPUT_SCHEMA, SHALLOW_WIND_LOSS_WTW_INPUT_SCHEMA):
            run.restart_identity["soil_policy"] = dict(SHALLOW_SOIL_CONTROLS)
        if manifest["schema"] == SHALLOW_WIND_LOSS_WTW_INPUT_SCHEMA:
            mode = manifest["controls"]["wind_soil_water_policy"]
            record = wind_soil_water_policy_record(mode)
            run.restart_identity.update(wind_soil_water_policy=mode, wind_soil_water_policy_record=record,
                wind_soil_water_policy_sha256=digest(canonical(record)))
    extra_identity = getattr(run, "restart_identity_fields", None)
    if extra_identity is not None:
        run.restart_identity.update(extra_identity())

    run.handoff_limits = wh.WindHandoffLimits(max_cells=MAX_CELLS, max_voxels=MAX_VOXELS, max_classes=1,
        max_batch_cells=BATCH_CELLS, max_scan_bytes=MAX_DEVICE_BYTES, max_candidate_bytes=MAX_DEVICE_BYTES,
        max_receipt_bytes=MAX_RECEIPT_BYTES, max_cohorts=MAX_COHORTS)
    if cfg.particle_transport.max_active_cohorts > MAX_COHORTS:
        raise PairedRunError("limits", "the configured native cohort pool exceeds the explicit 1.5M cap")
    initial_inventory = run.inventory(bed)
    run.sediment_export_exact = [Fraction(0)]
    run.wind_export_exact, run.wind_input_exact = [Fraction(0)], [Fraction(0)]
    restored_setup = None
    if getattr(args, "migration", None) is not None:
        from masy.paired_source_migration import prepare_migration
        boundary, envelope, restored_setup = prepare_migration(run)
        initial_inventory = np.array([float.fromhex(v) for v in envelope["initial_inventory_hex"]])
    elif args.restart_from is not None:
        from masy.paired_restart import check_schedule, read_restart, restore_restart
        envelope, receipts, child = read_restart(args.restart_from, args.restart_sha256,
                                                expected_identity=run.restart_identity)
        # The accepted prefix must be a prefix of THIS run's resolved rows, before any native restore.
        check_schedule(envelope, run.sequence)
        boundary = restore_restart(run, envelope, receipts, child)
        run.next_event_index = envelope["next_event_index"]
        run.parent_restart_sha256 = args.restart_sha256
        initial_inventory = np.array([float.fromhex(v) for v in envelope["initial_inventory_hex"]])
        restored_setup = envelope["setup"]
    elif args.legacy_wind2_evidence is not None:
        from masy.paired_legacy_recovery import evidence, recover_wind2
        selected = evidence(args.legacy_wind2_evidence, args.legacy_wind2_evidence_sha256,
            input_sha256=args.inputs_sha256, genesis_sha256=manifest["genesis"]["manifest_sha256"])
        initial_inventory = recover_wind2(run, bed, config, manifest=selected, initial_inventory=initial_inventory)
        run.next_event_index = 3
        boundary = run.lineage.head
        epoch_holders = dict(voxel_column=boundary.bed.voxel_column, active_layer=boundary.bed.active_layer,
            sediment_availability=boundary.bed.sediment_availability, committed_topography=boundary.bed.committed_topography,
            sediment_ledger=boundary.bed.ledger, water=boundary.bed.water, fixed_base=context.fixed_base, domain=context.domain)
        host_digest = holder_digest(epoch_holders, context.initial_available_fraction, to_host)
    else:
        lineage, boundary, run.wind_context = wh.start_wind_boundary(owner, bed, initial_factory, bed_context=context,
            limits=run.handoff_limits, batch_cells=BATCH_CELLS, terrain_source=run.terrain_source, **initial_wind_kwargs, **quota)
        if lineage.head is not boundary or boundary.role != "boundary" or float(boundary.t_s).hex() != (0.0).hex():
            raise PairedRunError("interface", "native initialization did not publish a complete boundary at clock 0")
        run.lineage = lineage
        run.native = run.footprint_of(boundary)
    del owner

    run.stage = "wind_setup"
    wind_file = "wind.yaml" if kind == "wind" else "null.yaml"
    # The appended-water sequence names its own two wind records; no reusable wind.yaml is recorded for it.
    per_event = run.sequence.get("schema") in (PER_EVENT_SEQUENCE_SCHEMA, WTW_SEQUENCE_SCHEMA, WTWW_SEQUENCE_SCHEMA)
    # Each row's own frozen file. Under sequence.v1 both rows name the same file, as before.
    run.wind_occurrences = prepare_wind_occurrences(root, run.sequence, manifest["files"],
                                                    seq.SequentialWindOccurrence.read)
    outer = cfg.time_and_forcing.outer_timestep_s
    # The largest occurrence bounds every native execution; equal to the first under same-forcing reuse.
    accounting = wind_accounting_step_bound(run.wind_occurrences.values(), outer)
    if not 0 < accounting <= MAX_ACCOUNTING_STEPS_CEILING:
        raise PairedRunError("limits", "the exact native accounting-step bound exceeds its explicit ceiling")
    run.wind = seq.prepare_sequential_wind_cuda(source, admission, context,
        limits=DailyWindLimits(MAX_CELLS, MAX_VOXELS, MAX_COHORTS, MAX_WIND_BLOCKS, accounting, 256 << 20,
                               MAX_DEVICE_BYTES, MAX_RECEIPT_BYTES),
        policy=policy, block_observer=run.observe_block)

    setup = dict(scenario_kind=kind, shape=[ny, nx], n_active=int(mask.sum()), n_voxels=int(boundary.bed.voxel_column.mass_kg.shape[2]),
        dx_m=float(g.dx_m), genesis=dict(directory=str(genesis["directory"]), manifest_sha256=manifest["genesis"]["manifest_sha256"],
            artifacts=genesis["manifest"]["artifacts"], snapshot_metadata=snapshot_meta,
            declared_relaxed_digest_sha256=genesis["manifest"].get("holders", {}).get("relaxed_digest_sha256"),
            declared_digest_recomputed_here=False, declared_physical_uuid=genesis["manifest"].get("physical_uuid")),
        initial_full_holder_digest=dict(algorithm=DIGEST_ALGORITHM, sha256=host_digest, host_equals_device=True,
            holders=list(HOLDERS) + ["initial_available_fraction"]),
        prepared_case_fingerprint=prepared_fingerprint, case_identity_sha256=admission.case_identity_sha256,
        fixed_outlets=outlet_meta, frozen_regional_plane_all_fields_bitwise_equal=True,
        soil_diffusion=_plain(soil_law), soil_config_sha256=config.sha256,
        initial_relative_saturation=0.25, initial_inventory_hex=[float(v).hex() for v in initial_inventory],
        sequence={k: v for k, v in run.sequence.items()}, wind_file=wind_file,
        wind_executor_identity_sha256=run.wind.identity_sha256, wind_accounting_step_bound=accounting,
        wind_context=_plain(run.wind_context.record()), policy=policy.record(),
        limits=dict(handoff=run.handoff_limits.as_record(), max_native_steps_per_call=MAX_NATIVE_STEPS_PER_CALL,
                    batch_cells=BATCH_CELLS, outlet_closure_max_cells=MAX_CELLS))
    if per_event:
        # No single reused file exists: the legacy key is removed rather than left misleading.
        del setup["wind_file"]
        setup["wind_events"] = wind_event_records(run.wind_occurrences, outer)
    if args.hydraulic_limiter == "donor" or hasattr(run, "hydraulic_parameters"):
        setup["hydraulic_control"] = dataclasses.asdict(run.event_control.hydraulic)
    if hasattr(run, "hydraulic_parameters"):
        setup["hydraulic_parameters"] = run.hydraulic_parameters
    if manifest["schema"] in (SHALLOW_WIND_LOSS_WTW_INPUT_SCHEMA, SHALLOW_WIND_LOSS_WTWW_INPUT_SCHEMA):
        setup.update(run.profile_record())
    if restored_setup is not None:
        if getattr(args, "migration", None) is not None:
            # Keep original-source observations in the explicit chain while
            # naming the new source/device used by the actual continuation.
            chain = restored_setup["source_migration"]
            chain["old_wind_executor_identity_sha256"] = restored_setup["wind_executor_identity_sha256"]
            chain["continuation_wind_executor_identity_sha256"] = setup["wind_executor_identity_sha256"]
            chain["old_policy"] = restored_setup["policy"]
            restored_setup = {**restored_setup, "wind_executor_identity_sha256": setup["wind_executor_identity_sha256"],
                              "policy": setup["policy"]}
        setup = restored_setup
    if args.restart_from is not None or args.legacy_wind2_evidence is not None or getattr(args, "migration", None) is not None:
        setup = {**setup, "restart_epoch": run.restart_epoch, "resumed_native_time_s_hex": float(boundary.t_s).hex(),
                 "next_event_index": run.next_event_index, "earlier_events_reexecuted": False}
        if args.legacy_wind2_evidence is not None:
            setup.update(initial_relative_saturation=None, soil_initialization="saved layered water and matrix history",
                         accounting_epoch_start_s_hex=float(boundary.t_s).hex())
        run.check_boundary(boundary)
        if args.restart_from is not None and run.closure_history:
            with (out / "outlet_closures_LOCAL_ONLY.jsonl").open("x") as stream:
                for receipt in run.closure_history:
                    if receipt.get("changed"):
                        stream.write(json.dumps(receipt, sort_keys=True, allow_nan=False) + "\n")
    return setup, initial_inventory


def main(argv=None, *, runtime):
    """Worker-compatible entry point (``masy.paired_terrain_runner:main``)."""
    from masy.triplet_terrain_runtime import TerrainCudaRuntimeContext
    return _main(argv, runtime=runtime, runtime_type=TerrainCudaRuntimeContext)


def _main(argv, *, runtime, runtime_type, run_type=_Run, hydraulic_limiter_default="off"):
    if type(runtime) is not runtime_type:
        raise ValueError("this transport entry requires the genuine cold terrain runtime")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--inputs-sha256", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--failure-diagnostics", action="store_true")
    parser.add_argument("--no-boundary-diagnostics", action="store_true")
    parser.add_argument("--detailed-water-diagnostics", action="store_true")
    parser.add_argument("--hydraulic-limiter", choices=("off", "donor"), default=hydraulic_limiter_default,
                        help="explicit native surface limiter; donor requires its separately qualified source pair")
    parser.add_argument("--replay-reference")
    parser.add_argument("--replay-reference-sha256")
    parser.add_argument("--checkpoint-dir")
    parser.add_argument("--restart-from")
    parser.add_argument("--restart-sha256")
    parser.add_argument("--legacy-wind2-evidence")
    parser.add_argument("--legacy-wind2-evidence-sha256")
    parser.add_argument("--checkpoint-only", action="store_true",
                        help="publish and verify the initial/restored boundary, then stop before any event")
    configure_parser = getattr(run_type, "configure_parser", None)
    if configure_parser is not None:
        configure_parser(parser)
    args = parser.parse_args(argv)
    validate_arguments = getattr(run_type, "validate_arguments", None)
    if validate_arguments is not None:
        validate_arguments(args)
    if hydraulic_limiter_default is None:
        if args.hydraulic_limiter is not None:
            parser.error("the current profile takes all hydraulic parameters from its input manifest")
        if args.legacy_wind2_evidence is not None:
            parser.error("the current profile has no qualified migration of historical inspection dumps")
    for path, sha in ((args.restart_from, args.restart_sha256),
                      (args.legacy_wind2_evidence, args.legacy_wind2_evidence_sha256)):
        if (path is None) != (sha is None):
            parser.error("restart/recovery paths require their external SHA256")
    if args.restart_from is not None and args.legacy_wind2_evidence is not None:
        parser.error("choose checkpoint restore or legacy inspection recovery")
    if args.replay_reference is not None and (args.restart_from is not None or args.legacy_wind2_evidence is not None):
        parser.error("prefix replay checks cannot be combined with direct restart")
    if (args.replay_reference is None) != (args.replay_reference_sha256 is None):
        parser.error("replay reference and external SHA256 must be supplied together")
    if args.replay_reference is not None and (args.no_boundary_diagnostics or not args.detailed_water_diagnostics):
        parser.error("replay verification requires boundary and detailed-water diagnostics")
    run_dir = Path(args.run_dir).resolve(strict=True)
    if Path(os.environ.get("CUPY_CACHE_DIR", "")).resolve() != run_dir / "cache/cupy":
        raise ValueError("run directory differs from the cold runtime cache binding")
    selected = run_type.validate_inputs(args.inputs, args.inputs_sha256)
    facts = runtime.record()
    runtime.recheck()
    validate_live = getattr(run_type, "validate_live", None)
    if validate_live is not None:
        validate_live(facts, args)
    out = Path(args.output)
    out.mkdir(exist_ok=False)
    run = run_type(out, args, facts, runtime)
    run.checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else out / "restart"
    run.selected = selected
    try:
        return _execute(run, run_dir)
    except BaseException as exc:
        run.failure(exc)
        raise
    finally:
        if run.water_debug is not None:
            run.water_debug.close()


def run(runtime, argv):
    """Entry point ``run(runtime, argv)``; identical to :func:`main`."""
    return main(argv, runtime=runtime)


def _execute(run, run_dir):
    import cupy as cp
    import numpy as np
    from masy.sequential_movies import SurfaceHistory  # before any model work: an absent module fails early

    out, args, facts = run.out, run.args, run.facts
    seq = run.wind_api(args.hydraulic_limiter)
    run.progress()
    setup, initial_inventory = _prepare(run)
    _write_json(out / "setup.json", setup)

    if getattr(args, "migration", None) is not None:
        # Source conversion is metadata/cold capture only: no diagnostic frame
        # or counter is appended before the unchanged accepted prefix is sealed.
        if not args.checkpoint_only:
            raise PairedRunError("migration", "migration must stop before every event")
        from masy.paired_restart import save_restart
        run.check_boundary(run.lineage.head)
        run.recheck_sources()
        ref = save_restart(run, run.checkpoint_dir, next_event_index=run.next_event_index,
                           initial_inventory=initial_inventory, setup=setup)
        _write_json(out / "last_checkpoint.json", ref)
        run.recheck_sources()
        run.stage = "checkpoint_only"
        run.progress()
        _write_json(out / "checkpoint_only.json", dict(source_lock_sha256=facts["lock_sha256"],
            time_s_hex=float(run.lineage.head.t_s).hex(), next_event_index=run.next_event_index,
            next_event=run.sequence["events"][run.next_event_index]["event_id"],
            physical_event_executed=False, diagnostic_frame_appended=False, checkpoint=ref,
            epoch=run.restart_epoch, source_migration=setup["source_migration"]))
        return 0

    run.stage = "movie"
    run.movie = SurfaceHistory(out / "surface_history_LOCAL_ONLY", run.mask, float(run.context.geometry.dx_m),
        provenance=dict(source_lock_sha256=facts["lock_sha256"], input_manifest_sha256=args.inputs_sha256,
            genesis_manifest_sha256=setup["genesis"]["manifest_sha256"], scenario_kind=setup["scenario_kind"],
            physical_uuid=facts["device"]["physical_uuid"], runner_profile=run.profile, **run.profile_record()),
        max_frames=MOVIE_MAX_FRAMES, max_total_bytes=MOVIE_MAX_TOTAL_BYTES)
    head = run.lineage.head
    run.frame(head.bed, head.surface_depth_m, head.t_s, "initial", None)
    run.boundary_diagnostic(head, "initial")
    run.recheck_sources()
    from masy.paired_restart import save_restart
    ref = save_restart(run, run.checkpoint_dir, next_event_index=run.next_event_index,
                       initial_inventory=initial_inventory, setup=setup)
    _write_json(out / "last_checkpoint.json", ref)
    run.progress()

    if args.checkpoint_only:
        run.recheck_sources()
        run.stage = "checkpoint_only"
        run.progress()
        _write_json(out / "checkpoint_only.json", dict(source_lock_sha256=facts["lock_sha256"],
            time_s_hex=float(head.t_s).hex(), next_event_index=run.next_event_index,
            next_event=(run.sequence["events"][run.next_event_index]["event_id"]
                        if run.next_event_index < len(run.sequence["events"]) else None),
            physical_event_executed=False, checkpoint=ref, epoch=run.restart_epoch))
        return 0

    for row in remaining_events(run.sequence, run.next_event_index):
        event_id = run.active_event = row["event_id"]
        start = float(run.lineage.head.t_s)
        if row["event_type"] == "wind":
            run.wind_event(event_id, run.wind_occurrences[event_id])
        else:
            run.storm(event_id)
        head = run.lineage.head
        if type(head).__name__ != "Boundary" or head.role != "boundary":
            raise PairedRunError("incomplete", "an event ended without a complete native boundary")
        run.stage = "boundary"
        run.frame(head.bed, head.surface_depth_m, head.t_s, "boundary", event_id)
        run.boundary_diagnostic(head, event_id)
        run.check_replay_boundary(head, event_id)
        run.recheck_sources()
        run.accepted.append(dict(event_id=event_id, event_type=row["event_type"], clocks=_clock(start, head.t_s)))
        run.next_event_index = len(run.accepted)
        ref = save_restart(run, run.checkpoint_dir, next_event_index=run.next_event_index,
                           initial_inventory=initial_inventory, setup=setup)
        _write_json(out / "last_checkpoint.json", ref)
        run.active_event = None
        run.progress()
        print(json.dumps(dict(accepted_event=event_id, physical_end_s_hex=float(head.t_s).hex())), flush=True)

    run.stage = "final_accounting"
    head = run.lineage.head
    final_inventory = run.inventory(head.bed)
    water_sediment = [float(v) for v in run.sediment_export_exact]
    bound = sum(float(w["wind_receipt"]["classes"]["inventory_bound_kg"]) for w in run.winds) + sum(
        float(o["native_audit"]["sediment"]["class_closure_bound_kg"]) for o in run.occurrences)
    expected = [Fraction(float(a)) + i - e - w for a, i, e, w in zip(initial_inventory, run.wind_input_exact,
                                                                    run.wind_export_exact, run.sediment_export_exact)]
    residual = [float(Fraction(float(v)) - x) for v, x in zip(final_inventory, expected)]
    # Every row of the validated resolved schedule, exactly: four for each historical
    # sequence, three for the wind-water-wind sequence. A prefix is never a completion.
    if not schedule_fully_accepted(run.sequence, run.accepted):
        raise PairedRunError("incomplete", "the accepted events are not exactly the declared schedule")
    if not np.all(np.isfinite(final_inventory)) or any(abs(r) > bound for r in residual):
        raise PairedRunError("accounting", "the accounting-epoch per-class bed/export identity exceeds the summed native bounds")
    again = verify_genesis(json.loads((out / "inputs/input_manifest.json").read_text())["genesis"])
    if again["manifest"]["artifacts"] != setup["genesis"]["artifacts"]:
        raise PairedRunError("genesis", "the genesis changed during the run")

    per_event = {}
    for occ in run.occurrences:
        row = per_event.setdefault(occ["event_id"], dict(occurrences=0, recession_occurrences=0, rain_m3=0.0, drainage_m3=0.0,
            water_export_m3=0.0, sediment_export_by_class_kg=[0.0] * run.n_classes))
        row["occurrences"] += 1
        row["recession_occurrences"] += int(occ["kind"] == "recession")
        for key in ("rain_m3", "drainage_m3", "water_export_m3"):
            row[key] += occ[key]
        row["sediment_export_by_class_kg"] = [a + b for a, b in zip(row["sediment_export_by_class_kg"],
                                                                    occ["sediment_export_by_class_kg"])]
    module_sha = _read_regular(Path(__file__).resolve(), MAX_INPUT_FILE_BYTES, keep=False)[0]
    result = dict(profile=run.profile, complete=False, physical_complete=True, scenario_kind=setup["scenario_kind"],
        accepted_events=run.accepted, realized_native_clocks=dict(start_s_hex=(0.0).hex(), end_s_hex=float(head.t_s).hex(),
            end_s=float(head.t_s), events=run.accepted),
        water=dict(per_event=per_event, occurrences=run.occurrences,
            cumulative=run.water_cumulative(head.ledger),
            native_lifecycle_ledger=_plain(dict(head.ledger))),
        wind=dict(receipts=run.winds, cumulative=dict(
            boundary_export_by_class_kg=[float(v) for v in run.wind_export_exact],
            boundary_export_by_class_kg_exact=[_plain(v) for v in run.wind_export_exact],
            boundary_input_by_class_kg=[float(v) for v in run.wind_input_exact],
            boundary_input_by_class_kg_exact=[_plain(v) for v in run.wind_input_exact])),
        sediment_budget=dict(initial_inventory_hex=setup["initial_inventory_hex"],
            final_inventory_hex=[float(v).hex() for v in final_inventory], residual_by_class_kg=residual,
            summed_native_bound_kg=bound, closes_within_native_bounds=True,
            epoch_start_s_hex=setup.get("accounting_epoch_start_s_hex", (0.0).hex()),
            covers_full_prefix=run.restart_epoch["prefix_accounting_complete"]),
        fixed_outlets=dict(**setup["fixed_outlets"], closure_calls=run.counters["outlet_closure_calls"],
            closure_changes=run.counters["outlet_closure_changes"], faces_closed=run.counters["outlet_faces_closed"],
            closures=run.closures, final_topology_sha256=head.routing[0].topology_sha256,
            final_outlets=len(head.routing[0].outlets), policy="fixed exterior elevations; close only; never reopened"),
        initial_full_holder_digest=setup["initial_full_holder_digest"], genesis=setup["genesis"],
        setup_sha256=_read_regular(out / "setup.json", MAX_INPUT_FILE_BYTES, keep=False)[0],
        input_manifest_sha256=args.inputs_sha256, source_lock=facts,
        wrapper_sources={**seq._sources(), "paired_terrain_runner.py": module_sha},
        wind_executor_identity=run.wind.identity(), counters=dict(run.counters),
        boundary_diagnostics=run.diagnostics,
        boundary_diagnostics_complete=bool(run.diagnostics) and all("error" not in d for d in run.diagnostics),
        plants=False, evapotranspiration=False, daily_hydrology=False, calendar=False, wind_assumes_dry=True,
        water_reset=False, combined_restart_supported=True, json_is_restart=False, diagnostic_arrays_are_restart=False,
        restart_epoch=run.restart_epoch, prefix_accounting_complete=run.restart_epoch["prefix_accounting_complete"],
        last_checkpoint=ref,
        scientific_validation_claimed=False, tests_claimed=False, movie_history_complete=False)
    result.update(run.profile_record())
    # Preserve truthful native completion even if a final diagnostic write refuses.
    _write_json(out / "physical_result.json", result)
    run.stage = "final_diagnostics"
    run.frame(head.bed, head.surface_depth_m, head.t_s, "final", None)
    result["movie_history"] = _plain(run.movie.close())
    result["movie_history_complete"] = result["movie_history"].get("complete") is True
    result["counters"] = dict(run.counters)
    _write_json(out / "physical_result.json", result)
    run.stage = "runtime_inventory"
    from masy.runtime_binary_inventory import inventory
    try:
        _write_json(out / "compiled_runtime.json", inventory(run_dir))
        result["compiled_runtime_sha256"] = _read_regular(out / "compiled_runtime.json", MAX_INPUT_FILE_BYTES, keep=False)[0]
        origins = run.runtime.recheck()
        _write_json(out / "runtime_origins.json", _plain(origins))
        result["runtime_origins_sha256"] = _read_regular(out / "runtime_origins.json", MAX_INPUT_FILE_BYTES, keep=False)[0]
        run.recheck_sources()
    except BaseException as exc:
        result.update(complete=False, verification_failure=f"{type(exc).__name__}: {exc}"[:500])
        _write_json(out / "result.json", result)
        raise
    result["versions"] = dict(numpy=np.__version__, cupy=cp.__version__,
        cuda_runtime=int(cp.cuda.runtime.runtimeGetVersion()), cuda_driver=int(cp.cuda.runtime.driverGetVersion()))
    result["complete"] = bool(result["movie_history_complete"])
    _write_json(out / "result.json", result)
    run.stage = "complete"
    _write_json(out / "progress.json", dict(profile=run.profile, stage="complete", active_event=None,
        accepted_events=run.accepted, counters=dict(run.counters), head_role=head.role,
        head_time_s_hex=float(head.t_s).hex(), complete=result["complete"], failure=None))
    return 0
