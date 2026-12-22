"""Calibration authoring façade: setup config, request preparation, job routing.

This module owns MSL-side authoring only: validation of request shape, the
case-derived grain defaults, immutable request records, worker-side setup
configuration and derived report summaries. Execution, engine qualification,
installation probing, native/standalone planning, fingerprinting and job
supervision belong to the independently written ``calibration_runner`` module
(Root executor). That module is imported lazily inside each operation; when it
is absent or fails to import, the affected operations report an explicit
unavailable state or refuse with a precise GuiError. Nothing here launches a
calibration, runs MATLAB, or invokes a native model.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import importlib
import json
import math
from pathlib import Path
import re
import socket

from .documents import GuiError, canonical, parse
from .store import digest, now

ENGINES = (
    ("maple_coupled", "MAPLE legacy coupled reference"),
    ("maple_comsalt", "COMSALT — MAPLE native implementation"),
    ("comsalt_matlab", "COMSALT — standalone MATLAB program"),
)
ENGINE_IDS = tuple(e for e, _ in ENGINES)
ENGINE_LABELS = dict(ENGINES)
STANDALONE = "comsalt_matlab"

DEFAULT_MAIN_PATH = "/home/okin/MAPLE/COMSALTv1.14/v1.14R/COMSALT_main.m"
MAIN_NAMES = ("COMSALT_main.m", "main.m")
BROWSE_KINDS = ("matlab", "comsalt_main")

REQUEST_KEYS = frozenset({"base_revision", "engine", "grains", "campaign", "reference", "turbulence", "seed"})
GRAIN_KEYS = frozenset({"class_id", "diameter_um", "particle_density_kg_m3", "mass_fraction"})
FIELD_TYPES = ("number", "integer", "select", "number_list", "multi_select")
ACTIVE_JOB_STATES = frozenset({"queued", "pending", "reserved", "starting", "running", "cancelling"})

# Authoring-shape bounds (not scientific limits): they keep a single request
# record bounded. Native/engine validation decides scientific admissibility.
MAX_GRAIN_ROWS = 256
MAX_FIELDS = 256
MAX_LIST_VALUES = 10_000
MAX_TEXT = 4096
MAX_SAVED_REQUESTS = 200
MAX_ID = 128
SEED_BOUND = 2 ** 63
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")

INSTRUCTIONS = Path(__file__).resolve().parents[3] / "docs" / "standalone_comsalt_setup.md"
MSL_ROOT = Path(__file__).resolve().parents[3]

_SUMMARY_CACHE: dict[str, dict] = {}


# ----------------------------------------------------------------------------
# Runner access (lazy; never fabricated)
# ----------------------------------------------------------------------------
def load_runner():
    """Return (module, None) or (None, reason). Never substitutes a stub."""
    try:
        return importlib.import_module("masy.gui.calibration_runner"), None
    except ModuleNotFoundError as exc:
        if exc.name in ("masy.gui.calibration_runner",):
            return None, ("The calibration executor (masy.gui.calibration_runner) is not installed in this worker build. "
                          "Existing calibrations remain browsable; new campaigns cannot be checked, prepared or launched.")
        return None, f"The calibration executor could not be imported: {exc}"
    except Exception as exc:  # executor import failure is reported, not hidden
        return None, f"The calibration executor could not be imported: {type(exc).__name__}: {exc}"


def require_runner(operation):
    runner, reason = load_runner()
    if runner is None:
        raise GuiError("calibration_executor_unavailable", f"{operation} is unavailable: {reason}", 503)
    fn = getattr(runner, operation, None)
    if not callable(fn):
        raise GuiError("calibration_executor_unavailable",
                       f"The installed calibration executor does not provide {operation}(); nothing was started.", 503)
    return fn


def worker_name():
    return socket.gethostname()


def _checked_id(value, what):
    if not isinstance(value, str) or not _ID_RE.match(value):
        raise GuiError("calibration_id", f"Unknown {what}.", 404)
    return value


def _dict_result(value, operation):
    if not isinstance(value, dict):
        raise GuiError("calibration_executor", f"The calibration executor returned no result object from {operation}().", 502)
    return value


# ----------------------------------------------------------------------------
# Setup configuration (persisted as immutable revisioned library records)
# ----------------------------------------------------------------------------
def stored_config(service):
    latest = None
    for record in service.store.records("calibration_config"):
        if type(record.get("revision")) is int and (latest is None or record["revision"] > latest["revision"]):
            latest = record
    if latest is None:
        return {"revision": 0, "matlab_command": None, "main_path": DEFAULT_MAIN_PATH, "updated_at": None,
                "origin": "MSL default COMSALT main path (not yet saved in this library)"}
    return {k: latest.get(k) for k in ("revision", "matlab_command", "main_path", "updated_at")} | {"origin": "saved in this library"}


def get_config(service):
    config = stored_config(service)
    automatic = {"matlab_candidates": [], "main_candidates": [], "available": False}
    runner, reason = load_runner()
    status_fn = getattr(runner, "installation_status", None) if runner else None
    if callable(status_fn):
        try:
            status = status_fn(service, dict(config), probe=False)
            if isinstance(status, dict):
                for key in ("matlab_candidates", "main_candidates"):
                    value = status.get(key)
                    automatic[key] = value if isinstance(value, list) else []
                automatic["available"] = True
        except GuiError as exc:
            automatic["reason"] = exc.message
        except Exception as exc:
            automatic["reason"] = f"Discovery failed: {type(exc).__name__}: {exc}"
    else:
        automatic["reason"] = reason or "The executor provides no installation discovery."
    return {**config, "worker": worker_name(), "automatic": automatic,
            "instructions": "GET /api/calibration/setup-instructions",
            "scope": "Worker-side setup only. COMSALT and MATLAB stay external to MSL; nothing is installed or run by this page."}


def put_config(service, data):
    if not isinstance(data, dict) or set(data) - {"base_revision", "matlab_command", "main_path"}:
        raise GuiError("calibration_config", "Only base_revision, matlab_command and main_path can be saved.")
    current = stored_config(service)
    if type(data.get("base_revision")) is not int or data["base_revision"] != current["revision"]:
        raise GuiError("revision_conflict", "The calibration setup changed on the worker. Reload it before saving.", 409)
    matlab = data.get("matlab_command")
    if matlab is not None:
        if not isinstance(matlab, str) or len(matlab) > MAX_TEXT or any(ord(c) < 32 for c in matlab):
            raise GuiError("matlab_command", "MATLAB command must be a single-line path or command name.")
        matlab = matlab.strip() or None
    main = data.get("main_path")
    if not isinstance(main, str) or not main.strip() or len(main) > MAX_TEXT or any(ord(c) < 32 for c in main):
        raise GuiError("main_path", "Select the COMSALT entry script on the worker.")
    main = main.strip()
    from .comsalt_adapter import normal_path
    try:
        path = normal_path(main)
    except ValueError as exc:
        raise GuiError("main_path", str(exc)) from exc
    main = str(path)
    if path.name not in MAIN_NAMES:
        raise GuiError("main_path", f"The supported entry scripts are {', '.join(MAIN_NAMES)}.")
    try:
        inside = path.resolve(strict=False).is_relative_to(MSL_ROOT)
    except (OSError, RuntimeError):
        inside = False
    if inside:
        raise GuiError("main_path", "COMSALT must be installed outside the MSL checkout; program files are never part of MSL.")
    record = {"id": f"r{current['revision'] + 1}", "revision": current["revision"] + 1,
              "matlab_command": matlab, "main_path": main, "updated_at": now()}
    stored = service.store.record("calibration_config", record)
    if stored != record:
        raise GuiError("revision_conflict", "The calibration setup changed concurrently. Reload it before saving.", 409)
    return get_config(service)


def check_installation(service, data):
    if data not in ({}, None):
        raise GuiError("calibration_check", "The installation check takes no parameters.")
    fn = require_runner("installation_status")
    result = _dict_result(fn(service, dict(stored_config(service)), probe=True), "installation_status")
    return {**result, "worker": result.get("worker", worker_name()), "checked_at": result.get("checked_at", now())}


def browse(service, data):
    if not isinstance(data, dict) or set(data) - {"path", "kind"}:
        raise GuiError("calibration_browse", "Browse takes only path and kind.")
    if data.get("kind") not in BROWSE_KINDS:
        raise GuiError("calibration_browse", f"kind must be one of {BROWSE_KINDS}.")
    path = data.get("path")
    if path is not None and (not isinstance(path, str) or len(path) > MAX_TEXT or "\0" in path):
        raise GuiError("calibration_browse", "Path must be a worker path string.")
    fn = require_runner("browse_installation")
    return _dict_result(fn(service, dict(stored_config(service)), {"path": path, "kind": data["kind"]}), "browse_installation")


def setup_instructions():
    try:
        raw = INSTRUCTIONS.read_bytes()
    except OSError as exc:
        return {"available": False, "reason": f"Setup guide not found in this MSL checkout: {exc}", "path": str(INSTRUCTIONS)}
    if len(raw) > 262_144:
        return {"available": False, "reason": "Setup guide exceeds the display budget.", "path": str(INSTRUCTIONS)}
    return {"available": True, "path": str(INSTRUCTIONS), "markdown": raw.decode("utf-8", errors="replace")}


# ----------------------------------------------------------------------------
# Engines and field metadata
# ----------------------------------------------------------------------------
def _field_checked(field):
    if not isinstance(field, dict) or not isinstance(field.get("name"), str) or field.get("type") not in FIELD_TYPES:
        return None
    return field


def engine_status(service):
    runner, reason = load_runner()
    fn = getattr(runner, "engine_status", None) if runner else None
    result, failure = None, reason
    if callable(fn):
        try:
            result = fn(service, dict(stored_config(service)))
            if not isinstance(result, dict):
                result, failure = None, "The executor returned no engine status."
        except GuiError as exc:
            failure = exc.message
        except Exception as exc:
            failure = f"Engine status failed: {type(exc).__name__}: {exc}"
    elif runner is not None:
        failure = "The installed executor does not provide engine_status()."
    reported = {e.get("id"): e for e in (result or {}).get("engines", []) if isinstance(e, dict)}
    engines = []
    for ident, label in ENGINES:
        entry = reported.get(ident)
        if entry is None:
            engines.append({"id": ident, "label": label, "can_run": False, "source_identity": None,
                            "reason": failure or "Not reported by the calibration executor; unavailable."})
        else:
            engines.append({**entry, "id": ident, "label": entry.get("label") or label,
                            "can_run": entry.get("can_run") is True,
                            "reason": entry.get("reason") or (None if entry.get("can_run") is True else "Executor gave no reason.")})
    out = {"available": result is not None, "reason": None if result is not None else failure, "engines": engines,
           "worker": (result or {}).get("worker", worker_name())}
    for key in ("campaign_fields", "reference_fields"):
        value = (result or {}).get(key, [])
        if isinstance(value, dict):  # per-engine descriptors
            out[key] = {k: [f for f in v if _field_checked(f)] for k, v in value.items() if isinstance(v, list)}
        else:
            out[key] = [f for f in value if _field_checked(f)] if isinstance(value, list) else []
    for key, value in (result or {}).items():
        out.setdefault(key, value)
    return out


def _fields_for(status, key, engine):
    value = status.get(key)
    if isinstance(value, dict):
        value = value.get(engine, [])
    return [f for f in (value or []) if _field_checked(f) and (not f.get("engines") or engine in f["engines"])]


# ----------------------------------------------------------------------------
# Case-derived defaults
# ----------------------------------------------------------------------------
def decimal_text(value):
    """Exact decimal text of a JSON/YAML number or decimal string."""
    if isinstance(value, bool):
        raise ValueError("boolean is not a number")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("not finite")
        d = Decimal(repr(value))
    elif isinstance(value, int):
        d = Decimal(value)
    elif isinstance(value, str):
        text = value.strip()
        if not re.fullmatch(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?", text):
            raise ValueError("not a decimal number")
        d = Decimal(text)
    else:
        raise ValueError("not a number")
    if not d.is_finite():
        raise ValueError("not finite")
    return d


def plain_decimal(d):
    d = d.normalize()
    text = format(d, "f")
    return "0" if text in ("-0", "") else text


def m_to_um(value):
    return plain_decimal(decimal_text(value).scaleb(6))


def case_grains(case):
    """(grains, warnings) resolved from the saved case documents only."""
    warnings = []
    try:
        doc = parse(case["files"].get("case.yaml", "{}"))
    except GuiError as exc:
        return [], [f"case.yaml cannot be read: {exc.message}"]
    classes = doc.get("grain_classes")
    if isinstance(classes, dict):
        classes = classes.get("classes")
    if not isinstance(classes, list) or not classes:
        return [], ["The saved case has no grain_classes list (or grain_classes.classes). Enter grain rows explicitly."]
    mixture = doc.get("grain_mixture")
    fractions = mixture.get("fractions") if isinstance(mixture, dict) else None
    if mixture is None:
        warnings.append("The saved case authors no grain_mixture; mass fractions are left blank for explicit entry.")
    elif not isinstance(fractions, dict):
        warnings.append("grain_mixture has no per-class fractions mapping this editor can read; mass fractions are left blank.")
        fractions = None
    rows, seen = [], set()
    for i, item in enumerate(classes):
        if not isinstance(item, dict):
            warnings.append(f"grain_classes[{i}] is not a mapping and was not used.")
            continue
        cid = item.get("class_id")
        row = {"class_id": cid if isinstance(cid, str) else None, "diameter_um": None,
               "particle_density_kg_m3": None, "mass_fraction": None, "source": f"case.yaml grain_classes[{i}]"}
        try:
            row["diameter_um"] = m_to_um(item.get("diameter_m"))
        except (ValueError, InvalidOperation):
            warnings.append(f"grain_classes[{i}].diameter_m is missing or not a finite number.")
        density = item.get("particle_density_kg_m3")
        if isinstance(density, (int, float)) and not isinstance(density, bool) and math.isfinite(density):
            row["particle_density_kg_m3"] = density
        else:
            warnings.append(f"grain_classes[{i}].particle_density_kg_m3 is missing or not a finite number.")
        if fractions is not None:
            f = fractions.get(cid) if isinstance(cid, str) else None
            if isinstance(f, (int, float)) and not isinstance(f, bool) and math.isfinite(f):
                row["mass_fraction"] = f
            else:
                warnings.append(f"No mixture fraction is authored for class {cid!r}.")
        for extra in sorted(set(item) - {"class_id", "diameter_m", "particle_density_kg_m3"}):
            row.setdefault("other_case_fields", {})[extra] = item[extra]
        seen.add(cid)
        rows.append(row)
    if fractions:
        unknown = sorted(str(k) for k in fractions if k not in seen)
        if unknown:
            warnings.append(f"grain_mixture.fractions names classes not in grain_classes: {', '.join(unknown)}.")
    if any("other_case_fields" in r for r in rows):
        warnings.append("Some grain classes carry further native fields (e.g. aggregate/size bounds). They are shown for reference; "
                        "the calibration request carries only the four grain-row fields, and the executor decides whether the rest is supported.")
    return rows, warnings


def model_summary(case):
    try:
        model = parse(case["files"].get("model.yaml", "{}"))
    except GuiError as exc:
        return {"error": exc.message}
    get = lambda section: model.get(section) if isinstance(model.get(section), dict) else {}
    reduced = get("reduced_detachment")
    return {"aeolian_process_mode": get("aeolian_process_mode").get("mode"),
            "detachment_source": get("detachment_source").get("mode"),
            "reduced_detachment_authored": bool(reduced),
            "activation_policy": reduced.get("activation_policy"),
            "note": "Authored values only (absent = native default). The reduced C/u*it law in a case is the target closure, "
                    "not a detailed reference model for calibration."}


def defaults(service, case_id):
    case = service.store.get(case_id)
    grains, warnings = case_grains(case)
    status = engine_status(service)
    fields = {}
    for engine in ENGINE_IDS:
        campaign, reference = {}, {}
        for key, target in (("campaign_fields", campaign), ("reference_fields", reference)):
            for f in _fields_for(status, key, engine):
                if f.get("default") is not None:
                    target[f["name"]] = f["default"]
        fields[engine] = {"campaign": campaign, "reference": reference}
    if not status["available"]:
        warnings.append(f"Engine field metadata is unavailable: {status['reason']}")
    return {"source_case": {"id": case["id"], "revision_id": case["revision_id"], "revision": case["revision"], "name": case["name"]},
            "grains": grains, "campaign": {}, "reference": {}, "engine_defaults": fields, "warnings": warnings,
            "model_summary": model_summary(case),
            "defaults_scope": "Grains come from the saved case revision. Campaign/reference values are the executor's native "
                              "field defaults per engine where one exists; fields without a native default require entry."}


# ----------------------------------------------------------------------------
# Request validation and preparation
# ----------------------------------------------------------------------------
def _number(value, what, *, positive=False, unit_interval=False):
    try:
        d = decimal_text(value)
    except (ValueError, InvalidOperation):
        raise GuiError("calibration_request", f"{what} must be a finite decimal number.") from None
    if positive and d <= 0:
        raise GuiError("calibration_request", f"{what} must be positive.")
    if unit_interval and (d < 0 or d > 1):
        raise GuiError("calibration_request", f"{what} must lie between 0 and 1.")
    return d


def grains_checked(rows):
    if not isinstance(rows, list) or not rows:
        raise GuiError("calibration_request", "Enter at least one grain row.")
    if len(rows) > MAX_GRAIN_ROWS:
        raise GuiError("calibration_request", f"At most {MAX_GRAIN_ROWS} grain rows per request.")
    out, ids, total = [], set(), Decimal(0)
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) != GRAIN_KEYS:
            raise GuiError("calibration_request", f"Grain row {i + 1} must have exactly {sorted(GRAIN_KEYS)}.")
        cid = row["class_id"]
        if not isinstance(cid, str) or not cid.strip() or len(cid) > 160 or any(ord(c) < 32 for c in cid):
            raise GuiError("calibration_request", f"Grain row {i + 1}: class_id must be a non-empty name.")
        if cid in ids:
            raise GuiError("calibration_request", f"Grain class {cid!r} appears twice.")
        ids.add(cid)
        diameter = _number(row["diameter_um"], f"{cid} diameter (µm)", positive=True)
        density = _number(row["particle_density_kg_m3"], f"{cid} particle density (kg/m³)", positive=True)
        fraction = _number(row["mass_fraction"], f"{cid} mass fraction", unit_interval=True)
        total += fraction
        out.append({"class_id": cid, "diameter_um": plain_decimal(diameter),
                    "particle_density_kg_m3": float(density), "mass_fraction": float(fraction)})
    return out, total


def _scalar_ok(v):
    if v is None or isinstance(v, bool):
        return True
    if isinstance(v, int):
        return abs(v) < SEED_BOUND
    if isinstance(v, float):
        return math.isfinite(v)
    if isinstance(v, str):
        return len(v) <= MAX_TEXT and not any(ord(c) < 32 for c in v)
    return False


def settings_checked(value, what, fields):
    if value is None:
        value = {}
    if not isinstance(value, dict) or len(value) > MAX_FIELDS:
        raise GuiError("calibration_request", f"{what} must be a set of named settings.")
    names = {f["name"]: f for f in fields}
    for key, v in value.items():
        if not isinstance(key, str) or not key or len(key) > 160:
            raise GuiError("calibration_request", f"{what} has an invalid field name.")
        if names and key not in names:
            raise GuiError("calibration_request", f"{what}.{key} is not a field reported by the executor for this engine.")
        if isinstance(v, list):
            if len(v) > MAX_LIST_VALUES or not all(_scalar_ok(x) and x is not None for x in v):
                raise GuiError("calibration_request", f"{what}.{key} must be a bounded list of finite values.")
        elif not _scalar_ok(v):
            raise GuiError("calibration_request", f"{what}.{key} must be a finite number, integer, choice or list.")
        field = names.get(key)
        if field and v is None and field.get("nullable") is not True:
            raise GuiError("calibration_request", f"{what}.{key} requires a value.")
        if field and field["type"] == "integer" and v is not None and (type(v) is not int):
            raise GuiError("calibration_request", f"{what}.{key} must be an integer.")
        if field and field["type"] in ("number_list", "multi_select") and v is not None and not isinstance(v, list):
            raise GuiError("calibration_request", f"{what}.{key} must be a list.")
        if field and field["type"] == "select" and v is not None and isinstance(field.get("choices"), list) \
                and v not in [c.get("value") if isinstance(c, dict) else c for c in field["choices"]]:
            raise GuiError("calibration_request", f"{what}.{key} is not one of the executor's choices.")
    for name, field in names.items():
        if name not in value and field.get("default") is None and field.get("nullable") is not True and field.get("required", True):
            raise GuiError("calibration_request", f"{what}.{name} ({field.get('label') or name}) has no native default and requires entry.")
    return dict(value)


def request_checked(service, case, data):
    if not isinstance(data, dict):
        raise GuiError("calibration_request", "Request body must be an object.")
    extra = set(data) - REQUEST_KEYS
    if extra:
        raise GuiError("calibration_request", f"Unknown request fields: {', '.join(sorted(map(str, extra)))}.")
    if type(data.get("base_revision")) is not int or data["base_revision"] != case["revision"]:
        raise GuiError("revision_conflict", "The case changed since this calibration form was filled. Save/reload before preparing.", 409)
    engine = data.get("engine")
    if engine not in ENGINE_IDS:
        raise GuiError("calibration_request", f"engine must be one of {', '.join(ENGINE_IDS)}.")
    status = engine_status(service)
    entry = next(e for e in status["engines"] if e["id"] == engine)
    grains, total = grains_checked(data.get("grains"))
    campaign = settings_checked(data.get("campaign"), "campaign", _fields_for(status, "campaign_fields", engine))
    reference = settings_checked(data.get("reference"), "reference", _fields_for(status, "reference_fields", engine))
    turbulence = data.get("turbulence")
    if engine == STANDALONE:
        if type(turbulence) is not bool:
            raise GuiError("calibration_request", "Standalone COMSALT needs an explicit Turbulence On or Off choice; no default is assumed.")
    elif turbulence is not None and entry.get("turbulence_supported") is not True:
        raise GuiError("calibration_request", f"{ENGINE_LABELS[engine]} has no verified turbulence setting; leave turbulence unset.")
    elif turbulence is not None and type(turbulence) is not bool:
        raise GuiError("calibration_request", "turbulence must be true, false or null.")
    seed = data.get("seed")
    if seed is not None and (type(seed) is not int or abs(seed) >= SEED_BOUND):
        raise GuiError("calibration_request", "seed must be an integer or null.")
    warnings = []
    if total != 1:
        warnings.append(f"Grain mass fractions sum to {plain_decimal(total)}, not exactly 1. The executor/native validation decides whether this is admissible.")
    return {"engine": engine, "grains": grains, "campaign": campaign, "reference": reference,
            "turbulence": turbulence, "seed": seed, "base_revision": case["revision"],
            "source_case": {"id": case["id"], "revision_id": case["revision_id"], "revision": case["revision"], "name": case["name"]}}, warnings


def grain_differences(case_rows, request_rows):
    out = []
    case_by = {r["class_id"]: r for r in case_rows if r.get("class_id")}
    req_by = {r["class_id"]: r for r in request_rows}
    for cid in sorted(set(case_by) - set(req_by)):
        out.append({"field": f"grains.{cid}", "case": "present", "request": "absent", "origin": "msl"})
    for cid in sorted(set(req_by) - set(case_by)):
        out.append({"field": f"grains.{cid}", "case": "absent", "request": "present", "origin": "msl"})
    for cid in sorted(set(case_by) & set(req_by)):
        c, r = case_by[cid], req_by[cid]
        pairs = (("diameter_um", lambda v: None if v is None else decimal_text(v)),
                 ("particle_density_kg_m3", lambda v: None if v is None else decimal_text(v)),
                 ("mass_fraction", lambda v: None if v is None else decimal_text(v)))
        for key, conv in pairs:
            try:
                same = conv(c.get(key)) == conv(r.get(key))
            except (ValueError, InvalidOperation):
                same = False
            if not same:
                out.append({"field": f"grains.{cid}.{key}", "case": c.get(key), "request": r.get(key), "origin": "msl"})
    if [r["class_id"] for r in request_rows] != [r.get("class_id") for r in case_rows] and not out:
        out.append({"field": "grains.order", "case": [r.get("class_id") for r in case_rows],
                    "request": [r["class_id"] for r in request_rows], "origin": "msl"})
    return out


def case_snapshot(case):
    return {"case_id": case["id"], "revision": case["revision"], "revision_id": case["revision_id"], "name": case["name"],
            "mode": case["mode"], "files": dict(case["files"]),
            "assets": [{"name": a["name"], "sha256": a["sha256"], "bytes": a["bytes"]} for a in case["assets"]],
            "files_sha256": {k: digest(v.encode("utf-8")) for k, v in case["files"].items()}}


def public(record):
    return {k: v for k, v in record.items() if not k.startswith("_")}


def _job_list(service):
    runner, _ = load_runner()
    fn = getattr(runner, "list_jobs", None) if runner else None
    if not callable(fn):
        return []
    try:
        jobs = fn(service)
    except Exception:
        return []
    return [j for j in jobs if isinstance(j, dict)] if isinstance(jobs, list) else []


def enrich_matches(service, prepared):
    fingerprint = prepared.get("fingerprint")
    matches = prepared.get("matches") if isinstance(prepared.get("matches"), dict) else {}
    completed = [m for m in matches.get("completed", []) if isinstance(m, dict)]
    active = [m for m in matches.get("active", []) if isinstance(m, dict)]
    if isinstance(fingerprint, str) and fingerprint:
        known = {m.get("id") for m in completed}
        for record in service.store.records("calibration"):
            if record.get("request_fingerprint") == fingerprint and record.get("usable") is True and record["id"] not in known:
                completed.append({"id": record["id"], "name": record.get("name"), "status": record.get("status"),
                                  "native_supported": record.get("native_supported"), "origin": "MSL calibration library"})
                known.add(record["id"])
        known = {m.get("id") for m in active}
        for job in _job_list(service):
            if job.get("fingerprint") == fingerprint and job.get("status") in ACTIVE_JOB_STATES and job.get("id") not in known:
                active.append({"id": job.get("id"), "status": job.get("status"), "request_id": job.get("request_id"),
                               "origin": "calibration executor job list"})
                known.add(job.get("id"))
    return {"completed": completed, "active": active}


def prepare(service, case_id, data):
    case = service.store.get(case_id)
    request, warnings = request_checked(service, case, data)
    fn = require_runner("prepare_request")
    snapshot = case_snapshot(case)
    prepared = _dict_result(fn(service, {**request, "_case_snapshot": snapshot}, dict(stored_config(service))), "prepare_request")
    ident, fingerprint = prepared.get("id"), prepared.get("fingerprint")
    if not isinstance(ident, str) or not _ID_RE.match(ident) or not isinstance(fingerprint, str) or not fingerprint:
        raise GuiError("calibration_executor", "The executor's prepared request has no valid id/fingerprint; nothing was recorded.", 502)
    if prepared.get("engine") != request["engine"]:
        raise GuiError("calibration_executor", "The executor prepared a different engine than requested; nothing was recorded.", 502)
    source = prepared.get("source_case") or {}
    if source.get("id") != case["id"] or source.get("revision_id") != case["revision_id"]:
        raise GuiError("calibration_executor", "The executor prepared a different case revision; nothing was recorded.", 502)
    availability = prepared.get("availability") if isinstance(prepared.get("availability"), dict) else {}
    case_rows, _ = case_grains(case)
    differences = [d for d in prepared.get("differences", []) if isinstance(d, dict)] if isinstance(prepared.get("differences"), list) else []
    differences += grain_differences(case_rows, request["grains"])
    record = {**{k: v for k, v in prepared.items() if not k.startswith("_")},
              "availability": {"can_run": availability.get("can_run") is True, "reason": availability.get("reason")},
              "warnings": [*(w for w in prepared.get("warnings", []) if isinstance(w, str)), *warnings]
              if isinstance(prepared.get("warnings"), list) else warnings,
              "differences": differences, "matches": enrich_matches(service, prepared),
              "created_at": prepared.get("created_at") or now(),
              "submitted": {k: request[k] for k in ("engine", "grains", "campaign", "reference", "turbulence", "seed")},
              "_case_snapshot": snapshot}
    stored = service.store.record("calibration_request", record)
    # A stored request is immutable; matches and availability are refreshed views.
    return {**public(stored), "matches": record["matches"], "availability": record["availability"],
            "recorded": stored is record or stored == record}


def list_requests(service):
    out = []
    for record in service.store.records("calibration_request")[:MAX_SAVED_REQUESTS]:
        view = public(record)
        out.append({k: view.get(k) for k in ("id", "fingerprint", "engine", "source_case", "grains", "turbulence", "seed", "created_at", "availability")})
    return {"requests": out, "limit": MAX_SAVED_REQUESTS}


def get_request(service, request_id):
    record = service.store.get_record("calibration_request", _checked_id(request_id, "calibration request"))
    return {**public(record), "matches": enrich_matches(service, record)}


def run(service, request_id, data):
    if not isinstance(data, dict) or set(data) - {"repeat"} or type(data.get("repeat", False)) is not bool:
        raise GuiError("calibration_run", "Run takes only repeat: true/false.")
    record = service.store.get_record("calibration_request", _checked_id(request_id, "calibration request"))
    fn = require_runner("start_job")
    return _dict_result(fn(service, record, dict(stored_config(service)), repeat=data.get("repeat", False)), "start_job")


def jobs(service):
    runner, reason = load_runner()
    fn = getattr(runner, "list_jobs", None) if runner else None
    if not callable(fn):
        return {"jobs": [], "available": False, "reason": reason or "The executor provides no job list."}
    listed = fn(service)
    if not isinstance(listed, list):
        raise GuiError("calibration_executor", "The executor returned no job list.", 502)
    return {"jobs": listed, "available": True}


def job(service, job_id):
    return _dict_result(require_runner("job_status")(service, _checked_id(job_id, "calibration job")), "job_status")


def cancel(service, job_id, data):
    if data not in ({}, None):
        raise GuiError("calibration_cancel", "Cancel takes no parameters.")
    return _dict_result(require_runner("cancel_job")(service, _checked_id(job_id, "calibration job")), "cancel_job")


# ----------------------------------------------------------------------------
# Derived report summaries (read-only; no revalidation or native runs)
# ----------------------------------------------------------------------------
def _first(mapping, keys):
    for key in keys:
        if isinstance(mapping, dict) and key in mapping:
            return mapping[key]
    return None


def _finite(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def _containers(report):
    yield report
    for key in ("result", "fit", "summary", "inputs", "resolved_inputs", "request", "preset", "campaign", "settings", "provenance", "metadata"):
        value = report.get(key)
        if isinstance(value, dict):
            yield value


def report_engine(report, record):
    """Engine from explicit schema/metadata only; never from a file name."""
    for c in _containers(report):
        explicit = _first(c, ("engine_id", "engine"))
        if isinstance(explicit, dict):
            explicit = explicit.get("id")
        if explicit in ENGINE_IDS:
            return explicit, "report engine metadata"
    schema = _first(report, ("schema", "report_schema", "schema_id"))
    if isinstance(schema, str):
        s = schema.lower()
        if "comsalt" in s and "native" in s:
            return "maple_comsalt", f"report schema {schema}"
        if "comsalt" in s and ("standalone" in s or "matlab" in s):
            return STANDALONE, f"report schema {schema}"
    if record.get("native_supported") is True:
        # The committed native reader accepts only the coupled-reference report.
        return "maple_coupled", "accepted by the native MAPLE report reader (coupled reference)"
    return None, None


def report_grains(report):
    for c in _containers(report):
        rows = _first(c, ("grains", "grain_rows"))
        if isinstance(rows, list) and rows and all(isinstance(r, dict) for r in rows):
            out = []
            for r in rows:
                um = r.get("diameter_um")
                if um is None and r.get("diameter_m") is not None:
                    try:
                        um = m_to_um(r["diameter_m"])
                    except (ValueError, InvalidOperation):
                        um = None
                out.append({"class_id": r.get("class_id"), "diameter_um": um,
                            "particle_density_kg_m3": r.get("particle_density_kg_m3"), "mass_fraction": r.get("mass_fraction")})
            return out
        classes = c.get("grain_classes")
        if isinstance(classes, dict):
            classes = classes.get("classes")
        if isinstance(classes, list) and classes and all(isinstance(r, dict) for r in classes):
            mixture = c.get("grain_mixture")
            fractions = mixture.get("fractions") if isinstance(mixture, dict) and isinstance(mixture.get("fractions"), dict) else {}
            out = []
            for r in classes:
                try:
                    um = m_to_um(r.get("diameter_m"))
                except (ValueError, InvalidOperation):
                    um = None
                out.append({"class_id": r.get("class_id"), "diameter_um": um,
                            "particle_density_kg_m3": r.get("particle_density_kg_m3"),
                            "mass_fraction": r.get("mass_fraction", fractions.get(r.get("class_id")))})
            return out
    fidelity = report.get("fidelity")
    if isinstance(fidelity, dict):
        ids, diameters, densities = (fidelity.get(k) for k in ("grain_class_ids", "grain_diameters_m", "grain_densities_kg_m3"))
        if isinstance(ids, list) and isinstance(diameters, list) and len(ids) == len(diameters) and ids:
            rows = []
            for index, (class_id, diameter) in enumerate(zip(ids, diameters)):
                try: um = m_to_um(diameter)
                except (ValueError, InvalidOperation): um = None
                rows.append({"class_id": class_id, "diameter_um": um,
                             "particle_density_kg_m3": densities[index] if isinstance(densities, list) and len(densities) == len(ids) else None,
                             "mass_fraction": None})
            return rows
    return None


def summarize(service, record):
    sha = record.get("report_sha256")
    key = digest(canonical({"library": str(service.store.root), "record": record}))
    if key in _SUMMARY_CACHE:
        return _SUMMARY_CACHE[key]
    report = None
    try:
        path = service.store.root / "blobs" / str(sha)
        if isinstance(sha, str) and len(sha) == 64 and path.is_file() and path.stat().st_size <= service.limits["max_document_bytes"]:
            raw = path.read_bytes()
            if digest(raw) == sha:
                value = json.loads(raw)
                report = value if isinstance(value, dict) else None
    except (OSError, ValueError, RecursionError):
        report = None
    summary = {"engine_id": None, "engine_label": None, "engine_basis": None, "grains": None, "coefficient_c": None,
               "impact_threshold_m_s": None, "turbulence": None, "seed": None, "created_at": None,
               "source_versions": None, "usable": None, "report_schema": None, "unknown_fields": []}
    if report is None:
        summary["unknown_fields"] = ["report"]
        summary["note"] = "Original report could not be read within the display budget; nothing is inferred."
    else:
        engine, basis = report_engine(report, record)
        summary.update(engine_id=engine, engine_label=ENGINE_LABELS.get(engine), engine_basis=basis,
                       report_schema=_first(report, ("schema", "report_schema", "schema_id")), grains=report_grains(report))
        for c in _containers(report):
            if summary["coefficient_c"] is None:
                summary["coefficient_c"] = _finite(c.get("coefficient_c"))
            if summary["impact_threshold_m_s"] is None:
                summary["impact_threshold_m_s"] = _finite(c.get("impact_threshold_m_s"))
            if summary["turbulence"] is None and type(c.get("turbulence")) is bool:
                summary["turbulence"] = c["turbulence"]
            if summary["seed"] is None and type(c.get("seed")) is int:
                summary["seed"] = c["seed"]
            if summary["usable"] is None and type(c.get("usable")) is bool:
                summary["usable"] = c["usable"]
            if summary["created_at"] is None and isinstance(_first(c, ("created_at", "generated_at", "completed_at")), str):
                summary["created_at"] = _first(c, ("created_at", "generated_at", "completed_at"))
            if summary["source_versions"] is None:
                sv = _first(c, ("source_versions", "source_identity", "sources"))
                if isinstance(sv, dict) and sv:
                    summary["source_versions"] = sv
    # Top-level fields written by a newer publisher take precedence; old records are never rewritten.
    for k in ("engine_id", "turbulence", "usable", "seed", "created_at", "source_versions", "grains", "coefficient_c", "impact_threshold_m_s"):
        if record.get(k) is not None:
            summary[k] = record[k]
    if summary["engine_id"] in ENGINE_LABELS:
        summary["engine_label"] = ENGINE_LABELS[summary["engine_id"]]
    # A report validation receipt records the validator's sources, which can
    # differ from the historical campaign sources. Never label it as the latter.
    if record.get("source_identity"):
        summary["validation_sources"] = record["source_identity"]
    if summary["unknown_fields"] != ["report"]:
        summary["unknown_fields"] = [k for k in ("engine_id", "grains", "coefficient_c", "impact_threshold_m_s", "turbulence",
                                                  "created_at", "source_versions", "usable") if summary[k] is None]
    summary["scope"] = ("Derived display summary of the original report. It is not a native validation; preview/apply "
                        "through the native path remains authoritative. Unknown values are not inferred.")
    if isinstance(sha, str):
        if len(_SUMMARY_CACHE) >= 256:
            _SUMMARY_CACHE.pop(next(iter(_SUMMARY_CACHE)))
        _SUMMARY_CACHE[key] = summary
    return summary
