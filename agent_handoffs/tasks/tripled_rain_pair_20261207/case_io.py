"""Hash-bound case helper for one tripled-rain four-event scenario (wind or null).

    python -B case_io.py --mode inputs     --spec <JSON> --spec-sha256 <HEX>
    python -B case_io.py --mode checkpoint --checkpoint-only --spec <JSON> --spec-sha256 <HEX>
    python -B case_io.py --mode validate   --spec <JSON> --spec-sha256 <HEX> --checkpoint-only-sha256 <HEX>
    python -B case_io.py --mode production --spec <JSON> --spec-sha256 <HEX> --run <DIR>

The case spec is written by Root and bound by an external SHA-256. This helper
adds no physics and changes no source: it reuses the same public immutable cold
bootstrap as the accepted launcher (lock -> immutable masy source ->
``triplet_current_terrain_runtime.verify`` / ``bootstrap_spec``), the native
``parse_sequence`` / ``SequentialWindOccurrence`` readers, ``read_restart`` and
``read_accepted_boundary_manifest``. The owning native entrypoint is always
``masy.paired_current_runner:main``.

  inputs      host-only, writes nothing: declared input changes and forcing.
  checkpoint  genuine native ``--checkpoint-only`` initialization, no transport.
  validate    host-only: full initial holder/soil/domain/genesis identity, the
              declared inputs, the native clock-zero checkpoint; publishes the
              accepted receipt (exclusive, read-only).
  production  re-validates that receipt and starts the native runner from ONLY
              that validated initial checkpoint. No replay, no reconstruction.

Every mode that writes or launches first requires the predecessor scenario to
be genuinely complete with both of its births gone (fixed births, or a
pipeline-written proof that is re-derived here from the guard's own receipts).
Standard library only at import time; nothing here signals any process.
"""
from __future__ import annotations

import argparse
import datetime
import errno
import hashlib
import json
import math
import os
import re
import stat
import sys
import types
from pathlib import Path

SCHEMA_SPEC = "masy.tripled_rain_pair.case_spec.v1"
SCHEMA_VALIDATION = "masy.tripled_rain_pair.validation.v1"
SCHEMA_PROOF = "masy.tripled_rain_pair.predecessor_proof.v1"
PROFILE = "masy.paired_terrain_runner.current_20261203.cuda.v1"
ENTRYPOINT = "masy.paired_current_runner:main"
EVENT_IDS = ("wind_1", "water_1", "wind_2", "water_2")
WIND_IDS = ("wind_1", "wind_2")
# The reviewed production guard policy: forty hours PER EVENT and the original resource limits.
GUARD_POLICY = dict(event_wall_s=144000, aggregate_cpu_soft_s=576000, aggregate_cpu_hard_s=576010,
                    rss_limit_bytes=6 << 30, driver_device_limit_mib=11136, per_log_limit_bytes=4 << 20)
ZERO_HEX = (0.0).hex()  # "0x0.0p+0"

# Fixed forcing expectations. The spec must state them explicitly and exactly.
RAIN = dict(duration_s=600.0, intensity_mm_h=1080.0, base_intensity_mm_h=360.0)
WIND_V2 = dict(kind="wind_v2", event_files=["wind_1.yaml", "wind_2.yaml"], directions_deg=[90.0, 270.0],
               shear_velocity_m_s=0.8, blocks=24, block_duration_s=300.0, duration_s=7200.0,
               default_names=["wind.yaml", "case/wind.yaml"])
NULL_V1 = dict(kind="null_v1", shear_velocity_m_s=0.0, blocks=12, block_duration_s=600.0, duration_s=7200.0)
CHANGED_INPUT = "scenario.csv"
MANIFEST_NAME = "input_manifest.json"
CACHE_VARIABLES = ("CUPY_CACHE_DIR", "CUDA_CACHE_PATH", "NUMBA_CACHE_DIR", "TMPDIR", "XDG_CACHE_HOME", "MPLCONFIGDIR")
CACHE_DIRS = ("home", "tmp", "cache/cupy", "cache/cuda", "cache/numba", "cache/matplotlib")

MAX_SPEC_BYTES = 1 << 20
MAX_JSON_BYTES = 8 << 20
MAX_SOURCE_BYTES = 16 << 20
MAX_CSV_BYTES = 1 << 20

SELF_PATH = os.path.realpath(__file__)
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_DIGITS = re.compile(r"[0-9]{1,20}\Z")
_GPU = re.compile(r"GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\Z")
_CASE_ID = re.compile(r"[a-z][a-z0-9_]{0,31}\Z")

_SPEC = ("schema", "case_id", "kind", "physical_uuid", "profile", "entrypoint", "event_ids", "guard_policy",
         "vendor", "lock", "inputs", "base_inputs", "declared_input_changes", "expected_initial",
         "hydraulic_identity", "rain", "forcing", "expected_setup_subset", "setup_absent_keys", "paths",
         "predecessor")
_PATHS = ("preflight_run", "validation_receipt", "production_run", "guard_config", "guard_state", "guard_exit")
FRESH_PATHS = ("preflight_run", "validation_receipt", "production_run", "guard_state", "guard_exit")
_INITIAL = ("full_holder_digest_sha256", "soil_config_sha256", "shape", "n_active", "genesis_manifest_sha256")
_NULL_KEYS = tuple(NULL_V1) + ("null_files", "null_sha256", "default_case_wind")
PREDECESSOR_BOUND = ("run_dir", "guard_exit_path", "guard_config_sha256", "lock_sha256", "input_manifest_sha256",
                     "profile", "scenario_kind", "initial_full_holder_digest_sha256")
_PROOF = ("schema", "completion_verified", "case_id", "gpu_uuid", "guard_policy", "guard", "model",
          "guard_exit_sha256", "result_path", "result_sha256", "launch_path", "launch_sha256",
          "dispatch_receipt_path", "dispatch_receipt_sha256", "plan_sha256", "utc", "note") + PREDECESSOR_BOUND


class Refusal(ValueError):
    """Nothing was written, launched or signalled."""


# --- bounded reads and strict field checks ----------------------------------------------------------

def read_bounded(path, cap):
    """One regular non-symlink file under a byte cap."""
    fd = os.open(os.fspath(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, "not a regular file", os.fspath(path))
        if st.st_size > cap:
            raise OSError(errno.EFBIG, "file exceeds its read cap", os.fspath(path))
        parts, n = [], 0
        while True:
            data = os.read(fd, min(1 << 20, cap + 1 - n))
            if not data:
                break
            n += len(data)
            if n > cap:
                raise OSError(errno.EFBIG, "file grew beyond its read cap", os.fspath(path))
            parts.append(data)
        return b"".join(parts)
    finally:
        os.close(fd)


def digest(path):
    """Streamed SHA-256 of one regular non-symlink file of any size (bytes only, never parsed)."""
    h = hashlib.sha256()
    fd = os.open(os.fspath(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(errno.EINVAL, "not a regular file", os.fspath(path))
        while True:
            block = os.read(fd, 1 << 20)
            if not block:
                return h.hexdigest()
            h.update(block)
    finally:
        os.close(fd)


def _no_constant(name):
    raise ValueError("non-finite JSON constant: " + name)


def read_json(path, limit=MAX_JSON_BYTES):
    doc = json.loads(read_bounded(path, limit), parse_constant=_no_constant)
    if type(doc) is not dict:
        raise ValueError("a JSON object is required: " + os.fspath(path))
    return doc


def load_pinned_module(path, sha256, name):
    """Execute exactly the hashed bytes of one pinned standard-library-only module."""
    raw = read_bounded(path, MAX_SOURCE_BYTES)
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise Refusal("pinned module differs from its SHA-256: " + path)
    module = types.ModuleType(name)
    module.__file__ = path
    exec(compile(raw, path, "exec"), module.__dict__)  # noqa: S102 - the bytes are hash-pinned by Root
    return module


def equal_strict(value, expected):
    """Deep equality where a boolean never stands in for a number; int and float compare by value."""
    if isinstance(expected, bool) or isinstance(value, bool):
        return value is expected
    if isinstance(expected, (int, float)):
        return type(value) in (int, float) and math.isfinite(value) and value == expected
    if isinstance(expected, (list, tuple)):
        return type(value) is list and len(value) == len(expected) and all(
            equal_strict(a, b) for a, b in zip(value, expected))
    if isinstance(expected, dict):
        return type(value) is dict and set(value) == set(expected) and all(
            equal_strict(value[k], expected[k]) for k in expected)
    return type(value) is type(expected) and value == expected


def keys(doc, names, name):
    if type(doc) is not dict or set(doc) != set(names):
        found = set(doc) if type(doc) is dict else set()
        raise Refusal("%s keys must be exactly the declared set; missing=%s unexpected=%s"
                      % (name, sorted(set(names) - found), sorted(found - set(names))))


def path_field(value, name):
    if type(value) is not str or "\0" in value or not os.path.isabs(value) or os.path.normpath(value) != value:
        raise Refusal(f"{name} must be a canonical absolute path")
    return value


def sha_field(value, name):
    if type(value) is not str or _HEX.fullmatch(value) is None:
        raise Refusal(f"{name} must be a lowercase SHA-256")
    return value


def text_field(value, name):
    if type(value) is not str or not 0 < len(value) <= 200 or not value.isascii() or "\0" in value:
        raise Refusal(f"{name} must be a short non-empty ASCII string")
    return value


def number_field(value, name, upper):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= upper:
        raise Refusal(f"{name} must be a positive number no greater than {upper}")
    return value


def identity_field(value, name):
    keys(value, ("pid", "start_ticks"), name)
    if type(value["pid"]) is not int or value["pid"] <= 1 or value["pid"] == os.getpid():
        raise Refusal(f"{name}.pid must be an explicit foreign PID")
    if type(value["start_ticks"]) is not str or _DIGITS.fullmatch(value["start_ticks"]) is None:
        raise Refusal(f"{name}.start_ticks must be the decimal start-ticks string")
    return dict(value)


def ref_field(value, name):
    keys(value, ("path", "sha256"), name)
    return dict(path=path_field(value["path"], name + ".path"), sha256=sha_field(value["sha256"], name + ".sha256"))


def gpu_field(value, name):
    if type(value) is not str or _GPU.fullmatch(value) is None:
        raise Refusal(f"{name} must be one physical GPU UUID")
    return value


def case_id_field(value, name):
    if type(value) is not str or _CASE_ID.fullmatch(value) is None:
        raise Refusal(f"{name} must match [a-z][a-z0-9_]{{0,31}}")
    return value


def name_field(value, name):
    """A manifest-relative file name."""
    if (type(value) is not str or not 0 < len(value) <= 255 or "\0" in value or "\\" in value or value.startswith("/")
            or any(part in ("", ".", "..") for part in value.split("/"))):
        raise Refusal(f"{name} must be a safe manifest-relative file name")
    return value


def overlap(a, b):
    return a == b or a.startswith(b + os.sep) or b.startswith(a + os.sep)


# --- case spec --------------------------------------------------------------------------------------

def build_spec(doc, *, spec_path, spec_sha256):
    """Strictly validate one Root-written case spec. Nothing here touches a process or a model."""
    keys(doc, _SPEC, "spec")
    if doc["schema"] != SCHEMA_SPEC:
        raise Refusal("spec schema differs")
    s = dict(spec_path=path_field(spec_path, "spec path"), spec_sha256=sha_field(spec_sha256, "spec sha256"))
    s["case_id"] = case_id_field(doc["case_id"], "case_id")
    if doc["kind"] not in ("wind", "null"):
        raise Refusal("kind must be wind or null")
    s["kind"] = kind = doc["kind"]
    s["physical_uuid"] = gpu_field(doc["physical_uuid"], "physical_uuid")
    if doc["profile"] != PROFILE or doc["entrypoint"] != ENTRYPOINT:
        raise Refusal("profile/entrypoint must be the fixed current runner profile and owning native entrypoint")
    s["profile"], s["entrypoint"] = PROFILE, ENTRYPOINT
    if doc["event_ids"] != list(EVENT_IDS):
        raise Refusal("event_ids must be exactly wind_1, water_1, wind_2, water_2 in order")
    policy = doc["guard_policy"]
    if type(policy) is not dict or set(policy) != set(GUARD_POLICY) or any(
            type(policy[k]) is not int or policy[k] != v for k, v in GUARD_POLICY.items()):
        raise Refusal("guard_policy must be exactly the original forty-hours-per-event policy")
    for name in ("vendor", "lock", "inputs", "base_inputs"):
        s[name] = ref_field(doc[name], name)
    if overlap(s["inputs"]["path"], s["base_inputs"]["path"]) or s["inputs"]["sha256"] == s["base_inputs"]["sha256"]:
        raise Refusal("inputs and base_inputs must be distinct roots with distinct manifests")
    changes = doc["declared_input_changes"]
    keys(changes, (CHANGED_INPUT,), "declared_input_changes")
    keys(changes[CHANGED_INPUT], ("base_sha256", "sha256"), "declared_input_changes." + CHANGED_INPUT)
    change = {k: sha_field(changes[CHANGED_INPUT][k], "declared change " + k) for k in ("base_sha256", "sha256")}
    if change["base_sha256"] == change["sha256"]:
        raise Refusal("the declared scenario.csv change must change its bytes")
    s["declared_input_changes"] = {CHANGED_INPUT: change}
    initial = doc["expected_initial"]
    keys(initial, _INITIAL, "expected_initial")
    for key in ("full_holder_digest_sha256", "soil_config_sha256", "genesis_manifest_sha256"):
        sha_field(initial[key], "expected_initial." + key)
    shape = initial["shape"]
    if type(shape) is not list or not 1 <= len(shape) <= 4 or any(type(v) is not int or v <= 0 for v in shape):
        raise Refusal("expected_initial.shape must be a list of positive integers")
    if type(initial["n_active"]) is not int or initial["n_active"] <= 0:
        raise Refusal("expected_initial.n_active must be a positive integer")
    s["expected_initial"] = dict(initial)
    if type(doc["hydraulic_identity"]) is not dict or not doc["hydraulic_identity"]:
        raise Refusal("hydraulic_identity must be the explicit native hydraulic identity object")
    s["hydraulic_identity"] = doc["hydraulic_identity"]
    if not equal_strict(doc["rain"], RAIN):
        raise Refusal("rain must be exactly 1080 mm/h for 600 s over the 360 mm/h base (tripled rate, same duration)")
    s["rain"] = dict(RAIN)
    forcing = doc["forcing"]
    if kind == "wind":
        if not equal_strict(forcing, WIND_V2):
            raise Refusal("wind forcing must be exactly 2 h u*=0.8 as 24 x 300 s, direction 90 then 270")
        s["forcing"] = dict(WIND_V2)
    else:
        keys(forcing, _NULL_KEYS, "forcing")
        if not equal_strict({k: forcing[k] for k in NULL_V1}, NULL_V1):
            raise Refusal("null forcing must be exactly the qualified zero-shear 2 h as 12 x 600 s (null_v1)")
        names = forcing["null_files"]
        if type(names) is not list or not 1 <= len(names) <= 4 or len(set(names)) != len(names):
            raise Refusal("forcing.null_files must list 1..4 distinct manifest names")
        default = forcing["default_case_wind"]
        keys(default, ("name", "sha256"), "forcing.default_case_wind")
        s["forcing"] = dict(NULL_V1, null_files=[name_field(n, "forcing.null_files") for n in names],
                            null_sha256=sha_field(forcing["null_sha256"], "forcing.null_sha256"),
                            default_case_wind=dict(name=name_field(default["name"], "default_case_wind.name"),
                                                   sha256=sha_field(default["sha256"], "default_case_wind.sha256")))
    subset, absent = doc["expected_setup_subset"], doc["setup_absent_keys"]
    if type(subset) is not dict or len(subset) > 32 or any(type(k) is not str for k in subset):
        raise Refusal("expected_setup_subset must be an object of at most 32 exact native setup values")
    if type(absent) is not list or len(absent) > 16 or any(type(k) is not str or not k for k in absent):
        raise Refusal("setup_absent_keys must be a list of at most 16 key names")
    s["expected_setup_subset"], s["setup_absent_keys"] = subset, list(absent)
    paths = doc["paths"]
    keys(paths, _PATHS, "paths")
    s["paths"] = {k: path_field(paths[k], "paths." + k) for k in _PATHS}
    values = [s["paths"][k] for k in _PATHS]
    if any(overlap(a, b) for i, a in enumerate(values) for b in values[i + 1:]):
        raise Refusal("the case paths must be distinct and must not contain one another")
    s["predecessor"] = pred = _predecessor(doc["predecessor"])
    foreign = [pred["run_dir"], pred["guard_exit_path"], s["inputs"]["path"], s["base_inputs"]["path"]]
    if any(overlap(s["paths"][k], other) for k in FRESH_PATHS for other in foreign):
        raise Refusal("fresh case outputs must be outside the predecessor run and every input root")
    return s


def _predecessor(doc):
    if type(doc) is not dict or doc.get("mode") not in ("fixed", "pipeline_proof"):
        raise Refusal("predecessor.mode must be fixed or pipeline_proof")
    fixed = doc["mode"] == "fixed"
    keys(doc, ("mode",) + PREDECESSOR_BOUND + (("guard", "model") if fixed else ("proof_path",)), "predecessor")
    out = dict(mode=doc["mode"])
    for key in ("run_dir", "guard_exit_path"):
        out[key] = path_field(doc[key], "predecessor." + key)
    for key in ("guard_config_sha256", "lock_sha256", "input_manifest_sha256", "initial_full_holder_digest_sha256"):
        out[key] = sha_field(doc[key], "predecessor." + key)
    for key in ("profile", "scenario_kind"):
        out[key] = text_field(doc[key], "predecessor." + key)
    if fixed:
        out["guard"] = identity_field(doc["guard"], "predecessor.guard")
        out["model"] = identity_field(doc["model"], "predecessor.model")
        if out["guard"]["pid"] == out["model"]["pid"]:
            raise Refusal("predecessor guard and model PIDs must differ")
    else:
        out["proof_path"] = path_field(doc["proof_path"], "predecessor.proof_path")
    return out


def load_spec(path, expected_sha256):
    path_field(path, "spec path")
    sha_field(expected_sha256, "spec sha256")
    try:
        raw = read_bounded(path, MAX_SPEC_BYTES)
        doc = json.loads(raw, parse_constant=_no_constant)
    except (OSError, ValueError) as exc:
        raise Refusal("spec unreadable: " + str(exc)[:200]) from None
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise Refusal("spec differs from its externally supplied SHA-256")
    return build_spec(doc, spec_path=path, spec_sha256=expected_sha256)


# --- pure validators: declared inputs and forcing ---------------------------------------------------

def _cell_number(text):
    try:
        value = float(text.strip())
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def csv_rate_change_problems(base_raw, new_raw, old=RAIN["base_intensity_mm_h"], new=RAIN["intensity_mm_h"]):
    """Format-agnostic byte-level gate: identical header, identical row/cell layout, and every differing
    cell is exactly the rain rate ``old`` -> ``new``. The native ``parse_sequence`` remains the authority
    on what the cell means; this only proves nothing ELSE changed."""
    try:
        base, changed = base_raw.decode("utf-8"), new_raw.decode("utf-8")
    except UnicodeDecodeError:
        return ["scenario.csv is not UTF-8"]
    a, b = base.split("\n"), changed.split("\n")
    if a[0] != b[0]:
        return ["scenario.csv header line differs from the base"]
    if len(a) != len(b):
        return ["scenario.csv line count differs from the base"]
    out, rate_cells = [], 0
    for number, (x, y) in enumerate(zip(a, b), 1):
        if x == y:
            continue
        # The actual sequential native schema stores the shared rate in a
        # comment control, not an event-table cell. Match only that named key.
        header = re.fullmatch(r"(# ?water_intensity_mm_h ?= ?)([0-9]+(?:\.[0-9]+)?)", x)
        if header is not None and y.startswith(header.group(1)):
            target = y[len(header.group(1)):]
            if _cell_number(header.group(2)) == old and _cell_number(target) == new:
                rate_cells += 1
                continue
        xc, yc = x.split(","), y.split(",")
        if len(xc) != len(yc):
            out.append(f"scenario.csv line {number}: cell count differs")
            continue
        for p, q in zip(xc, yc):
            if p == q:
                continue
            if _cell_number(p) == old and _cell_number(q) == new:
                rate_cells += 1
            else:
                out.append(f"scenario.csv line {number}: a cell other than the rain rate {old:g} -> {new:g} differs")
    if not rate_cells and not out:
        out.append("scenario.csv carries no rain-rate change")
    return out


def manifest_change_problems(base, new, declared, kind):
    """Only the declared scenario.csv hash may differ between a case manifest and its own base."""
    if type(base) is not dict or type(new) is not dict:
        return ["an input manifest is not a JSON object"]
    bf, nf = base.get("files"), new.get("files")
    if type(bf) is not dict or type(nf) is not dict:
        return ["an input manifest has no files table"]
    out = []
    if set(bf) != set(nf):
        out.append("the manifest file sets differ: " + ", ".join(sorted(set(bf) ^ set(nf)))[:300])
    differing = sorted(name for name in set(bf) & set(nf) if bf[name] != nf[name])
    if differing != sorted(declared):
        out.append("files differing from the base are not exactly the declared changes: " + ", ".join(differing)[:300])
    for name, change in declared.items():
        if bf.get(name) != change["base_sha256"] or nf.get(name) != change["sha256"]:
            out.append(f"{name} hashes differ from the declared base/new hashes")
    if set(base) != set(new):
        out.append("the manifest top-level keys differ from the base")
    for key in sorted(set(base) & set(new)):
        # Native validate_inputs admits `provenance` as descriptive metadata;
        # the runner obtains physics only from the hashed files, genesis and
        # controls. A new rate needs a truthful new provenance description.
        # The complete new manifest, including that description, remains pinned.
        if key not in ("files", "provenance") and base[key] != new[key]:
            out.append(f"manifest {key} differs from the base (schema, controls, genesis and kind must be unchanged)")
    if "provenance" in new and type(new["provenance"]) is not dict:
        out.append("new manifest provenance must be a metadata object")
    if new.get("scenario_kind") != kind:
        out.append("manifest scenario_kind differs from the case kind")
    return out


def _is_number(value, expected):
    return type(value) in (int, float) and value == expected


def sequence_change_problems(base, new):
    """Natively parsed sequences: identical schema, events and controls; rain exactly 360 -> 1080 for 600 s."""
    if type(base) is not dict or type(new) is not dict:
        return ["a parsed sequence is not a mapping"]
    out = []
    if set(base) != set(new):
        out.append("the parsed sequence keys differ from the base")
    for key in sorted(set(base) & set(new)):
        if key != "water_intensity_mm_h" and base[key] != new[key]:
            out.append(f"sequence {key} differs from the base")
    if not _is_number(base.get("water_intensity_mm_h"), RAIN["base_intensity_mm_h"]):
        out.append("the base rain rate is not exactly 360 mm/h")
    if not _is_number(new.get("water_intensity_mm_h"), RAIN["intensity_mm_h"]):
        out.append("the rain rate is not exactly 1080 mm/h")
    if not _is_number(new.get("water_duration_s"), RAIN["duration_s"]) \
            or not _is_number(base.get("water_duration_s"), RAIN["duration_s"]):
        out.append("the rain duration is not exactly 600 s (the rate is tripled, never the duration)")
    return out


def wind_blocks_problems(blocks, declared_duration_s, direction_deg):
    """``blocks``: [(direction_deg, shear_velocity_m_s, duration_s), ...] of ONE native wind occurrence."""
    out = []
    if len(blocks) != WIND_V2["blocks"] or declared_duration_s != WIND_V2["duration_s"]:
        out.append("wind occurrence is not 24 blocks over a declared 7200 s")
    if any(d != direction_deg or u != WIND_V2["shear_velocity_m_s"] or t != WIND_V2["block_duration_s"]
           for d, u, t in blocks):
        out.append(f"a wind block is not direction {direction_deg:g}, u*=0.8, 300 s")
    return out


def null_blocks_problems(blocks, declared_duration_s):
    """Every block of the qualified null forcing has exactly zero shear; 12 x 600 s over 7200 s."""
    out = []
    if len(blocks) != NULL_V1["blocks"] or declared_duration_s != NULL_V1["duration_s"]:
        out.append("null occurrence is not 12 blocks over a declared 7200 s")
    if any(t != NULL_V1["block_duration_s"] for _, _, t in blocks):
        out.append("a null block is not 600 s")
    if any(type(u) is not float or u != 0.0 for _, u, _ in blocks):
        out.append("a null block has non-zero shear velocity")
    return out


def wind_file_problems(files):
    """The admitted/default wind records must equal the first requested wind."""
    first = files.get(WIND_V2["event_files"][0])
    out = []
    if first is None or WIND_V2["event_files"][1] not in files:
        out.append("the per-event wind files are not in the manifest")
    if any(files.get(name) != first for name in WIND_V2["default_names"]):
        out.append("wind.yaml / case/wind.yaml do not equal the first requested wind")
    return out


def null_file_problems(files, base_files, forcing):
    out = []
    for name in forcing["null_files"]:
        if files.get(name) != forcing["null_sha256"] or base_files.get(name) != forcing["null_sha256"]:
            out.append(f"null forcing file {name} is not the one qualified null record in both manifests")
    default = forcing["default_case_wind"]
    if files.get(default["name"]) != default["sha256"] or base_files.get(default["name"]) != default["sha256"]:
        out.append("the baseline default case wind record is not preserved")
    return out


def wind_metadata_problems(metadata, expected):
    """Native setup per-event wind metadata against independently parsed occurrences."""
    if type(metadata) is not list or len(metadata) != len(expected) or any(type(m) is not dict for m in metadata):
        return ["native setup lacks truthful per-event wind metadata"]
    return [f"native setup wind metadata {row['occurrence_id']}.{key} differs"
            for meta, row in zip(metadata, expected) for key, value in row.items() if meta.get(key) != value]


# --- pure validators: initial state, checkpoint, receipt --------------------------------------------

def setup_problems(setup, spec):
    """The full native starting holder/soil/domain/genesis/frozen-plane identity of a fresh genesis."""
    if type(setup) is not dict:
        return ["native setup record is not a JSON object"]
    initial, out = spec["expected_initial"], []
    holder = setup.get("initial_full_holder_digest")
    if setup.get("scenario_kind") != spec["kind"]:
        out.append("setup scenario_kind differs from the case kind")
    if type(holder) is not dict or holder.get("sha256") != initial["full_holder_digest_sha256"]:
        out.append("initial full-holder digest differs from the original genesis holder")
    if type(holder) is not dict or holder.get("host_equals_device") is not True:
        out.append("initial holder host/device equality is not recorded")
    if setup.get("soil_config_sha256") != initial["soil_config_sha256"]:
        out.append("soil configuration differs")
    if setup.get("shape") != initial["shape"] or type(setup.get("n_active")) is not int \
            or setup["n_active"] != initial["n_active"]:
        out.append("domain shape or active-cell count differs")
    genesis = setup.get("genesis")
    if type(genesis) is not dict or genesis.get("manifest_sha256") != initial["genesis_manifest_sha256"]:
        out.append("genesis manifest differs: a fresh ORIGINAL genesis is required")
    if setup.get("frozen_regional_plane_all_fields_bitwise_equal") is not True:
        out.append("frozen regional plane is not bitwise equal in all fields")
    for key, value in spec["expected_setup_subset"].items():
        if key not in setup or not equal_strict(setup[key], value):
            out.append(f"setup {key} differs from the spec-declared value")
    absent = list(spec["setup_absent_keys"]) + (["wind_file"] if spec["kind"] == "wind" else [])
    out += [f"setup carries the excluded key {key}" for key in absent if key in setup]
    return out


def preflight_record_problems(info, progress, lock_sha256):
    """A genuine clock-zero checkpoint-only record: nothing accepted, no transport."""
    if type(info) is not dict or type(progress) is not dict:
        return ["checkpoint-only or progress record is not a JSON object"]
    counters = progress.get("counters") if type(progress.get("counters")) is dict else {}
    out = []
    if info.get("physical_event_executed") is not False:
        out.append("a physical event was executed or its absence is not recorded")
    if type(info.get("next_event_index")) is not int or info["next_event_index"] != 0 \
            or info.get("next_event") != EVENT_IDS[0]:
        out.append("next cursor is not index 0 / wind_1")
    if info.get("time_s_hex") != ZERO_HEX:
        out.append("native time is not exactly zero")
    if info.get("source_lock_sha256") != lock_sha256:
        out.append("checkpoint-only source lock differs")
    if progress.get("accepted_events") != [] or progress.get("active_event") is not None:
        out.append("progress records an accepted or active event")
    for key in ("wind_blocks", "accepted_water_steps"):
        if type(counters.get(key)) is not int or counters[key] != 0:
            out.append(f"progress counter {key} is not the integer 0")
    return out


def restart_problems(envelope, receipts, spec):
    """The native initial checkpoint: original epoch, cursor 0, clock 0, no accepted transport."""
    out = []
    try:
        head, identity = envelope["head"], envelope["identity"]
        if envelope["next_event_index"] != 0 or type(envelope["next_event_index"]) is not int:
            out.append("checkpoint cursor is not 0")
        if envelope["state"]["accepted"] != []:
            out.append("checkpoint carries accepted events")
        if head["role"] != "boundary" or head["time_s_hex"] != ZERO_HEX:
            out.append("checkpoint head is not the clock-zero boundary")
        if identity["source_lock_sha256"] != spec["lock"]["sha256"]:
            out.append("checkpoint source lock differs")
        if identity["input_manifest_sha256"] != spec["inputs"]["sha256"]:
            out.append("checkpoint input manifest differs")
        if not equal_strict(identity.get("hydraulics"), spec["hydraulic_identity"]):
            out.append("checkpoint hydraulic identity differs")
        if envelope["epoch"].get("kind") != "original":
            out.append("checkpoint epoch is not original (a restored or migrated bed is refused)")
        if receipts["winds"] or receipts["occurrences"]:
            out.append("checkpoint carries accepted wind/water transport receipts")
    except (KeyError, TypeError, AttributeError) as exc:
        out.append("checkpoint envelope is malformed: " + repr(exc)[:120])
    return out


def validation_receipt_problems(doc, spec, *, checkpoint_only_sha256=None):
    """Why a published validation receipt does NOT admit production of this exact spec."""
    if type(doc) is not dict:
        return ["validation receipt is absent or not a JSON object"]
    out = []
    expected = dict(schema=SCHEMA_VALIDATION, accepted=True, physical_event_executed=False, next_event=EVENT_IDS[0],
                    time_s_hex=ZERO_HEX, case_id=spec["case_id"], kind=spec["kind"], spec_sha256=spec["spec_sha256"],
                    lock_sha256=spec["lock"]["sha256"], inputs_sha256=spec["inputs"]["sha256"],
                    base_inputs_sha256=spec["base_inputs"]["sha256"], runner_profile=PROFILE,
                    initial_full_holder_digest_sha256=spec["expected_initial"]["full_holder_digest_sha256"],
                    epoch_kind="original", accepted_transport=False)
    for key, value in expected.items():
        if type(doc.get(key)) is not type(value) or doc[key] != value:
            out.append(f"validation receipt {key} differs")
    if type(doc.get("next_event_index")) is not int or doc["next_event_index"] != 0:
        out.append("validation receipt cursor is not 0")
    if not _is_number(doc.get("rain_intensity_mm_h"), RAIN["intensity_mm_h"]) or isinstance(
            doc.get("rain_intensity_mm_h"), bool) or not _is_number(doc.get("rain_duration_s"), RAIN["duration_s"]):
        out.append("validation receipt rain is not 1080 mm/h for 600 s")
    for key in ("initial_full_holder_digest_bitwise_equal", "soil_config_equal", "domain_equal", "genesis_equal",
                "frozen_regional_plane_equal", "declared_inputs_only", "forcing_verified", "hydraulic_identity_equal"):
        if doc.get(key) is not True:
            out.append(key + " is not true")
    checkpoint = doc.get("checkpoint")
    if type(checkpoint) is not dict or type(checkpoint.get("path")) is not str \
            or type(checkpoint.get("sha256")) is not str or _HEX.fullmatch(checkpoint["sha256"]) is None:
        out.append("validation receipt names no hash-bound checkpoint")
    elif not overlap(checkpoint["path"], spec["paths"]["preflight_run"]) or checkpoint["path"] == spec["paths"]["preflight_run"]:
        out.append("the validated checkpoint is not inside this case's preflight run")
    artifacts = doc.get("artifacts")
    if type(artifacts) is not list or not artifacts or any(
            type(a) is not dict or type(a.get("path")) is not str or type(a.get("sha256")) is not str for a in artifacts):
        out.append("validation receipt lists no hash-bound artifacts")
    if checkpoint_only_sha256 is not None and doc.get("checkpoint_only_sha256") != checkpoint_only_sha256:
        out.append("receipt is not bound to the observed checkpoint-only record")
    return out


def environment_problems(env, run_dir, selected):
    """The launch environment must name the one selected device and keep every cache run-owned."""
    out = []
    if env.get("CUDA_VISIBLE_DEVICES") != selected:
        out.append("bootstrap device differs from the selected GPU UUID")
    out += [f"{name} is not inside the run directory" for name in CACHE_VARIABLES
            if name in env and not overlap(env[name], run_dir)]
    return out


# --- pure validators: completion of a guarded run ---------------------------------------------------

def guard_hold_reason(doc):
    """A hold, violation or hold error recorded in a guard state or exit document; None when clear.

    A held model is incomplete: never a success and never a completed predecessor. A pause that the
    guard itself will resume (kernel CPU-limit adjustment pending) is not reported as a hold."""
    if type(doc) is not dict:
        return None
    pause = doc.get("pause")
    if doc.get("violations"):
        first = doc["violations"][0] if type(doc["violations"]) is list else doc["violations"]
        return "violation: " + str(first.get("reason") if type(first) is dict else first)[:120]
    if doc.get("hold_error") is True:
        return "hold_error"
    if doc.get("held_at_exit") is True:
        return "held_at_exit"
    if type(pause) is dict and pause.get("auto_resume") is not True:
        return "paused: " + str(pause.get("reason"))[:120]
    return None


def event_clock_problems(receipt):
    """The guard's frozen per-event clock: all four events accepted, resolved, each within forty hours."""
    clock = receipt.get("event_clock") if type(receipt) is dict else None
    if type(clock) is not dict:
        return ["guard receipt carries no event clock"]
    out, wall = [], GUARD_POLICY["event_wall_s"]
    if clock.get("accepted_prefix") != list(EVENT_IDS) or clock.get("accepted_prefix_known") is not True:
        out.append("guard event cursor is not the full accepted wind_1, water_1, wind_2, water_2 prefix")
    if clock.get("resolved") is not True or clock.get("current_event_id") != EVENT_IDS[-1]:
        out.append("guard event clock is unresolved or not at the last event")
    if clock.get("expired") is not False or clock.get("paused") is not False:
        out.append("guard event clock is expired or paused")
    if clock.get("frozen_at_process_exit") is not True or clock.get("finalization_charged_to_last_event") is not True:
        out.append("guard event clock was not frozen at a fully accepted process exit")
    if type(clock.get("event_wall_s")) not in (int, float) or clock["event_wall_s"] != wall:
        out.append("guard event wall differs from forty hours per event")
    elapsed = clock.get("elapsed_active_s")
    if type(elapsed) not in (int, float) or not 0 <= elapsed <= wall:
        out.append("last event active time is absent or beyond forty hours")
    completed = clock.get("completed")
    if type(completed) is not list or not len(EVENT_IDS) - 1 <= len(completed) <= len(EVENT_IDS) or any(
            type(row) is not dict for row in completed):
        out.append("guard event clock does not record the completed event boundaries")
    else:
        if [row.get("event_id") for row in completed] != list(EVENT_IDS[:len(completed)]):
            out.append("completed event clocks are not the ordered event prefix")
        if any(type(row.get("active_wall_s")) not in (int, float) or not 0 <= row["active_wall_s"] <= wall
               for row in completed):
            out.append("a completed event's active wall time is absent or beyond forty hours")
    return out


def completion_problems(vendor, *, receipt, result, launch, failure_present, expect):
    """Why one guarded four-event run is NOT a genuine physical completion, grouped by authority.

    ``vendor`` is the pinned reference controller module whose pure validators are inherited.
    ``expect``: guard=(pid, start_ticks), model=(pid, start_ticks) or None (learned from the guard's own
    launch+exit receipts), run_dir, gpu_uuid (None skips), guard_config_sha256, lock_sha256,
    input_manifest_sha256, profile, scenario_kind, holder_digest."""
    out = dict(guard=[], native=[], clock=[], launch=[])
    if receipt is None:
        out["guard"].append("guard exit receipt is absent")
        return out
    out["guard"] = vendor.guard_receipt_problems(
        receipt, guard=expect["guard"], model=expect["model"], run_dir=expect["run_dir"], guard_event_ids=EVENT_IDS,
        gpu_uuid=expect["gpu_uuid"], mode="spawn", policy=GUARD_POLICY,
        guard_config_sha256=expect["guard_config_sha256"])
    native = receipt.get("native_result")
    if type(native) is not dict or native.get("movie_history_complete") is not True:
        out["guard"].append("the guard did not observe a complete native history")
    out["native"] = vendor.native_result_problems(
        result, lock_sha256=expect["lock_sha256"], input_sha256=expect["input_manifest_sha256"],
        covers_full_prefix=True, profile=expect["profile"], scenario_kind=expect["scenario_kind"],
        holder_digest=expect["holder_digest"], full_history=True)
    if failure_present:
        out["native"].append("a native failure record exists")
    out["clock"] = event_clock_problems(receipt)
    model = vendor.identity_tuple(receipt.get("model"))
    if type(launch) is not dict or vendor.identity_tuple(launch) is None or vendor.identity_tuple(launch) != model:
        out["launch"].append("the guard's launch receipt does not name the model birth of its exit receipt")
    else:
        if launch.get("config_sha256") != expect["guard_config_sha256"]:
            out["launch"].append("launch receipt guard configuration hash differs")
        if expect["gpu_uuid"] is not None and launch.get("physical_uuid") != expect["gpu_uuid"]:
            out["launch"].append("launch receipt device differs from the selected GPU UUID")
    return out


def flatten(problems):
    return [f"{group}: {text}" for group, texts in problems.items() for text in texts]


def proof_problems(proof, pred, gpu_uuid):
    """A pipeline-written predecessor proof must bind exactly the spec-declared run, lock, inputs and policy."""
    if type(proof) is not dict or set(proof) != set(_PROOF):
        return ["predecessor proof is absent or its keys are not exactly the declared set"]
    out = [f"predecessor proof {key} differs from the spec" for key in PREDECESSOR_BOUND if proof[key] != pred[key]]
    if proof["schema"] != SCHEMA_PROOF or proof["completion_verified"] is not True:
        out.append("predecessor proof schema differs or it claims no verified completion")
    if proof["gpu_uuid"] != gpu_uuid:
        out.append("predecessor proof device differs")
    if not equal_strict(proof["guard_policy"], GUARD_POLICY):
        out.append("predecessor proof guard policy is not forty hours per event")
    if proof["result_path"] != os.path.join(pred["run_dir"], "model", "result.json") \
            or proof["launch_path"] != os.path.join(pred["run_dir"], "launch.json"):
        out.append("predecessor proof names receipts outside the declared run")
    for key in ("guard", "model"):
        value = proof[key]
        if type(value) is not dict or type(value.get("pid")) is not int or type(value.get("start_ticks")) is not str:
            out.append(f"predecessor proof {key} birth is malformed")
    for key in ("guard_exit_sha256", "result_sha256", "launch_sha256"):
        if type(proof[key]) is not str or _HEX.fullmatch(proof[key]) is None:
            out.append(f"predecessor proof {key} is not a SHA-256")
    return out


def check_predecessor(spec, vendor):
    """Re-derive predecessor completion from the guard's own receipts. Returns (problems, facts).

    Read-only. A fixed predecessor names both births in the spec. A pipeline-proof predecessor's
    births are LEARNED from the authenticated guard launch+exit receipts that the proof hash-binds;
    the proof alone grants nothing: every bound receipt is re-read, re-hashed and re-validated."""
    pred, problems, proof = spec["predecessor"], [], None
    result_path = os.path.join(pred["run_dir"], "model", "result.json")
    launch_path = os.path.join(pred["run_dir"], "launch.json")
    try:
        if pred["mode"] == "pipeline_proof":
            proof, _ = vendor.read_json(pred["proof_path"])
            problems = proof_problems(proof, pred, spec["physical_uuid"])
            if problems:
                return problems, None
            guard, model = proof["guard"], proof["model"]
        else:
            guard, model = pred["guard"], pred["model"]
        receipt, receipt_sha = vendor.read_json(pred["guard_exit_path"])
        result, result_sha = vendor.read_json(result_path, vendor.MAX_RESULT_BYTES)
        launch, launch_sha = vendor.read_json(launch_path)
    except (OSError, ValueError) as exc:
        return [f"predecessor evidence unreadable: {type(exc).__name__}: {exc}"[:300]], None
    if proof is not None and (receipt_sha, result_sha, launch_sha) != (
            proof["guard_exit_sha256"], proof["result_sha256"], proof["launch_sha256"]):
        problems.append("a predecessor receipt changed after the pipeline proof was written")
    problems += flatten(completion_problems(
        vendor, receipt=receipt, result=result, launch=launch,
        failure_present=os.path.lexists(os.path.join(pred["run_dir"], "model", "failure.json")),
        expect=dict(guard=(guard["pid"], guard["start_ticks"]), model=(model["pid"], model["start_ticks"]),
                    run_dir=pred["run_dir"], gpu_uuid=spec["physical_uuid"],
                    guard_config_sha256=pred["guard_config_sha256"], lock_sha256=pred["lock_sha256"],
                    input_manifest_sha256=pred["input_manifest_sha256"], profile=pred["profile"],
                    scenario_kind=pred["scenario_kind"], holder_digest=pred["initial_full_holder_digest_sha256"])))
    for name, identity in (("guard", guard), ("model", model)):
        if vendor.birth_present(identity):
            problems.append(f"the predecessor {name} birth is still present")
    return problems, dict(guard=guard, model=model, guard_exit_sha256=receipt_sha, result_sha256=result_sha,
                          launch_sha256=launch_sha)


def require_predecessor(spec):
    vendor = load_pinned_module(spec["vendor"]["path"], spec["vendor"]["sha256"], "tripled_rain_vendor")
    problems, _ = check_predecessor(spec, vendor)
    if problems:
        raise Refusal("predecessor scenario is not a genuine exited completion: " + "; ".join(problems)[:1500])


# --- native-backed steps (the actual masy APIs; never exercised by the metadata tests) --------------

def bootstrap(spec):
    """The same public immutable cold bootstrap as the accepted launcher. Returns (lock, runtime)."""
    ref, inputs = spec["lock"], spec["inputs"]
    if digest(ref["path"]) != ref["sha256"]:
        raise Refusal("immutable source lock changed")
    lock = read_json(ref["path"])
    if lock["qualification"]["device"]["physical_uuid"] != spec["physical_uuid"]:
        raise Refusal("locked device differs from the selected GPU UUID")
    source = Path(lock["objects"]["masy"]["path"]) / "source"
    for row in lock["qualification"]["sources"]["masy"]["files"]:
        f = source / row[0]
        if f.is_symlink() or f.stat().st_mode & 0o222 or f.stat().st_size != row[1] or digest(f) != row[2]:
            raise Refusal("immutable bootstrap source changed: " + str(row[0]))
    sys.path.insert(0, str(source / "src"))
    from masy import triplet_current_terrain_runtime as runtime
    runtime.verify(ref["path"], expected_sha256=ref["sha256"])
    if digest(Path(inputs["path"]) / MANIFEST_NAME) != inputs["sha256"]:
        raise Refusal("scenario input manifest changed")
    return lock, runtime


_NATIVE_PREFIXED = []


def native_import_prefix(lock):
    if not _NATIVE_PREFIXED:
        from masy import triplet_lock as tl
        sys.path[:0] = tl.import_prefix(lock)
        _NATIVE_PREFIXED.append(True)


def _occurrence(reader, path, index):
    occ = reader.read(path, index=index, occurrence_id=WIND_IDS[index])
    blocks = [(float(b.direction_deg), float(b.shear_velocity_m_s), float(b.duration_s)) for b in occ.blocks]
    return occ, blocks


def validate_inputs(spec, lock, setup=None):
    """Declared-changes-only inputs and exact forcing. With ``setup`` the native wind metadata is checked too.

    Raises Refusal. Returns a small facts dict (hashes and counts only)."""
    native_import_prefix(lock)
    from masy.paired_terrain_runner import parse_sequence
    from masy.paired_current_wind import SequentialWindOccurrence
    root, base_root = Path(spec["inputs"]["path"]), Path(spec["base_inputs"]["path"])
    if digest(base_root / MANIFEST_NAME) != spec["base_inputs"]["sha256"]:
        raise Refusal("base input manifest changed")
    base, new = read_json(base_root / MANIFEST_NAME), read_json(root / MANIFEST_NAME)
    problems = manifest_change_problems(base, new, spec["declared_input_changes"], spec["kind"])
    if problems:
        raise Refusal("inputs differ from the base beyond the declared change: " + "; ".join(problems)[:1200])
    files, base_files = new["files"], base["files"]
    base_raw = read_bounded(base_root / CHANGED_INPUT, MAX_CSV_BYTES)
    new_raw = read_bounded(root / CHANGED_INPUT, MAX_CSV_BYTES)
    if hashlib.sha256(base_raw).hexdigest() != base_files[CHANGED_INPUT] \
            or hashlib.sha256(new_raw).hexdigest() != files[CHANGED_INPUT]:
        raise Refusal("scenario.csv bytes differ from their manifest hashes")
    problems = csv_rate_change_problems(base_raw, new_raw)
    sequence = parse_sequence(new_raw, new["scenario_kind"], input_schema=new["schema"], files=files)
    base_sequence = parse_sequence(base_raw, base["scenario_kind"], input_schema=base["schema"], files=base_files)
    problems += sequence_change_problems(base_sequence, sequence)
    rows = [r for r in sequence["events"] if r["event_type"] == "wind"]
    if [r["event_id"] for r in sequence["events"]] != list(EVENT_IDS) or [r["event_id"] for r in rows] != list(WIND_IDS):
        problems.append("the sequence is not exactly wind_1, water_1, wind_2, water_2")
    occurrences = []
    if spec["kind"] == "wind":
        problems += wind_file_problems(files)
        if [r.get("event_file") for r in rows] != WIND_V2["event_files"]:
            problems.append("the west/east event-file mapping differs")
        else:
            for index, direction in enumerate(WIND_V2["directions_deg"]):
                name = WIND_V2["event_files"][index]
                occ, blocks = _occurrence(SequentialWindOccurrence, root / name, index)
                if occ.sha256 != files[name]:
                    problems.append(f"{name} differs from its native occurrence hash")
                problems += wind_blocks_problems(blocks, occ.declared_duration_s, direction)
                occurrences.append(dict(event_file=name, file_sha256=occ.sha256, occurrence_index=index,
                                        occurrence_id=WIND_IDS[index], occurrence_sha256=occ.occurrence_sha256,
                                        declared_duration_s=occ.declared_duration_s, blocks=len(occ.blocks)))
            if setup is not None:
                problems += wind_metadata_problems(setup.get("wind_events"), occurrences)
    else:
        forcing = spec["forcing"]
        problems += null_file_problems(files, base_files, forcing)
        for name in forcing["null_files"]:
            for index in range(len(WIND_IDS)):  # the SAME null record serves both wind slots
                occ, blocks = _occurrence(SequentialWindOccurrence, root / name, index)
                if occ.sha256 != forcing["null_sha256"]:
                    problems.append(f"{name} differs from the qualified null record hash")
                problems += null_blocks_problems(blocks, occ.declared_duration_s)
                occurrences.append(dict(event_file=name, file_sha256=occ.sha256, occurrence_index=index,
                                        occurrence_id=WIND_IDS[index], blocks=len(occ.blocks)))
    for name, sha in files.items():
        if digest(root / name_field(name, "manifest file name")) != sha:
            problems.append("input bytes differ from the manifest: " + name)
    if problems:
        raise Refusal("declared inputs/forcing not accepted: " + "; ".join(problems)[:1500])
    return dict(files=len(files), rain_intensity_mm_h=sequence["water_intensity_mm_h"],
                rain_duration_s=sequence["water_duration_s"], wind_occurrences=occurrences)


def validate_checkpoint(spec, lock, checkpoint_only_sha256):
    """Host-only acceptance of the genuine checkpoint-only initialization. Returns the receipt document."""
    native_import_prefix(lock)
    from masy.paired_restart import read_restart, canonical
    from maple_syrup.floating_boundary_checkpoint_cuda import read_accepted_boundary_manifest
    root = Path(spec["paths"]["preflight_run"]) / "model"
    if digest(root / "checkpoint_only.json") != checkpoint_only_sha256:
        raise Refusal("externally observed checkpoint-only record changed")
    info, setup, progress = (read_json(root / n) for n in ("checkpoint_only.json", "setup.json", "progress.json"))
    problems = preflight_record_problems(info, progress, spec["lock"]["sha256"]) + setup_problems(setup, spec)
    if problems:
        raise Refusal("checkpoint-only initialization not accepted: " + "; ".join(problems)[:1500])
    facts = validate_inputs(spec, lock, setup)
    cp = info["checkpoint"]
    envelope, receipts, native_dir = read_restart(cp["path"], cp["sha256"])
    if canonical(envelope["setup"]) != canonical(setup):
        raise Refusal("checkpoint setup differs from the checked setup record")
    problems = restart_problems(envelope, receipts, spec)
    if problems:
        raise Refusal("native initial checkpoint identity differs: " + "; ".join(problems)[:1200])
    native = read_accepted_boundary_manifest(native_dir, envelope["identity"], envelope["native"]["manifest_sha256"])
    paths = [root / "checkpoint_only.json", root / "setup.json", root / "progress.json", Path(cp["path"]),
             Path(cp["path"]).parent / envelope["receipts"]["file"], Path(native_dir) / "accepted_boundary_checkpoint.json"]
    for name, row in native["files"].items():
        path = Path(native_dir) / name
        if path.is_symlink() or path.stat().st_size != row["size"] or digest(path) != row["sha256"]:
            raise Refusal("native checkpoint payload changed: " + name)
        paths.append(path)
    holder = spec["expected_initial"]["full_holder_digest_sha256"]
    return dict(
        schema=SCHEMA_VALIDATION, accepted=True, case_id=spec["case_id"], kind=spec["kind"],
        spec_path=spec["spec_path"], spec_sha256=spec["spec_sha256"], lock_sha256=spec["lock"]["sha256"],
        inputs_sha256=spec["inputs"]["sha256"], base_inputs_sha256=spec["base_inputs"]["sha256"],
        runner_profile=PROFILE, initial_full_holder_digest_sha256=holder,
        initial_full_holder_digest_bitwise_equal=True, soil_config_equal=True, domain_equal=True, genesis_equal=True,
        frozen_regional_plane_equal=True, declared_inputs_only=True, forcing_verified=True,
        hydraulic_identity_equal=True, epoch_kind="original", accepted_transport=False,
        physical_event_executed=False, next_event_index=0, next_event=EVENT_IDS[0], time_s_hex=ZERO_HEX,
        rain_intensity_mm_h=facts["rain_intensity_mm_h"], rain_duration_s=facts["rain_duration_s"],
        wind_occurrences=facts["wind_occurrences"], checkpoint_only_sha256=checkpoint_only_sha256,
        checkpoint=dict(path=cp["path"], sha256=cp["sha256"]),
        initial_native_manifest_sha256=envelope["native"]["manifest_sha256"],
        artifacts=[dict(path=str(p), sha256=digest(p)) for p in paths],
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        note="identity and forcing admission only; no physical event ran and no scientific validation is claimed")


def validated_checkpoint(spec):
    """Production gate: re-validate the published receipt, every bound artifact and the checkpoint itself."""
    receipt = read_json(spec["paths"]["validation_receipt"])
    problems = validation_receipt_problems(receipt, spec)
    if problems:
        raise Refusal("matching accepted validation receipt required: " + "; ".join(problems)[:1200])
    for ref in receipt["artifacts"]:
        if digest(ref["path"]) != ref["sha256"]:
            raise Refusal("validated artifact changed: " + ref["path"])
    ref = receipt["checkpoint"]
    if digest(ref["path"]) != ref["sha256"]:
        raise Refusal("validated checkpoint changed")
    from masy.paired_restart import read_restart
    envelope, receipts, _ = read_restart(ref["path"], ref["sha256"])
    problems = restart_problems(envelope, receipts, spec)
    if problems:
        raise Refusal("only the validated original clock-zero checkpoint can launch: " + "; ".join(problems)[:1200])
    return ref, hashlib.sha256(read_bounded(spec["paths"]["validation_receipt"], MAX_JSON_BYTES)).hexdigest()


def launch(spec, runtime, mode, run_dir):
    """Replace this process with the owning native runner (same bootstrap call as the accepted launcher)."""
    selected = os.environ.get("CUDA_VISIBLE_DEVICES")
    if selected != spec["physical_uuid"]:
        raise Refusal("launcher device differs from the selected GPU UUID")
    if os.path.lexists(os.path.join(run_dir, "model")):
        raise Refusal("fresh declared run directory required; no replay or overwrite")
    ref, inputs = spec["lock"], spec["inputs"]
    native_args = ["--inputs", inputs["path"], "--inputs-sha256", inputs["sha256"],
                   "--output", os.path.join(run_dir, "model"), "--run-dir", run_dir,
                   "--failure-diagnostics", "--detailed-water-diagnostics"]
    checkpoint = receipt_sha = None
    if mode == "checkpoint":
        native_args += ["--checkpoint-only"]
    else:
        checkpoint, receipt_sha = validated_checkpoint(spec)
        native_args += ["--restart-from", checkpoint["path"], "--restart-sha256", checkpoint["sha256"]]
    for relative in CACHE_DIRS:
        os.makedirs(os.path.join(run_dir, relative), exist_ok=True)
    boot = runtime.bootstrap_spec(ref["path"], expected_sha256=ref["sha256"], run_dir=run_dir,
                                  entrypoint=ENTRYPOINT, argv=native_args)
    env = {**boot["env"], "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "PYTHONUNBUFFERED": "1", "PYTHONFAULTHANDLER": "1"}
    problems = environment_problems(env, run_dir, selected)
    if problems:
        raise Refusal("launch environment refused: " + "; ".join(problems))
    with open(os.path.join(run_dir, "actual_bootstrap_LOCAL_ONLY.json"), "x") as f:
        json.dump(dict(command=boot["argv"], environment=env, lock=ref, checkpoint=checkpoint, mode=mode,
                       inputs=inputs, case_id=spec["case_id"], spec_path=spec["spec_path"],
                       spec_sha256=spec["spec_sha256"], validation_receipt_sha256=receipt_sha,
                       entrypoint=ENTRYPOINT, run_owned_cache_variables_absent=[
                           name for name in CACHE_VARIABLES if name not in env]), f, indent=2)
        f.write("\n")
    os.execve(boot["argv"][0], boot["argv"], env)


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False, description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("inputs", "checkpoint", "validate", "production"), required=True)
    ap.add_argument("--checkpoint-only", action="store_true")
    ap.add_argument("--spec", required=True)
    ap.add_argument("--spec-sha256", required=True)
    ap.add_argument("--checkpoint-only-sha256")
    ap.add_argument("--run")
    args = ap.parse_args(argv)
    if args.checkpoint_only != (args.mode == "checkpoint"):
        raise Refusal("checkpoint mode requires --checkpoint-only; every other mode forbids it")
    if (args.run is not None) != (args.mode == "production") \
            or (args.checkpoint_only_sha256 is not None) != (args.mode == "validate"):
        raise Refusal("--run belongs to production only and --checkpoint-only-sha256 to validate only")
    spec = load_spec(args.spec, args.spec_sha256)
    lock, runtime = bootstrap(spec)
    if args.mode == "inputs":
        facts = validate_inputs(spec, lock)
        print(json.dumps(dict(accepted=True, mode="inputs", case_id=spec["case_id"], wrote_nothing=True, **facts),
                         sort_keys=True, default=str))
        return 0
    require_predecessor(spec)
    if args.mode == "validate":
        sha_field(args.checkpoint_only_sha256, "--checkpoint-only-sha256")
        receipt = validate_checkpoint(spec, lock, args.checkpoint_only_sha256)
        path = Path(spec["paths"]["validation_receipt"])
        with path.open("x") as f:
            json.dump(receipt, f, sort_keys=True, indent=2, default=str)
            f.write("\n")
        path.chmod(0o444)
        print(json.dumps(dict(accepted=True, path=str(path), sha256=digest(path))))
        return 0
    if args.mode == "checkpoint":
        run_dir = spec["paths"]["preflight_run"]
        os.mkdir(run_dir, 0o700)  # exclusive: a retained earlier attempt is never reused
    else:
        run_dir = str(Path(args.run).resolve(strict=True))
        if run_dir != spec["paths"]["production_run"]:
            raise Refusal("production runs only in the spec-declared production directory")
    launch(spec, runtime, args.mode, run_dir)
    return 0  # unreachable: launch replaces this process


if __name__ == "__main__":
    raise SystemExit(main())
