"""Explicit offline calibration requests and durable, finite owned jobs.

Saving, planning, source discovery and installation checks never advance a
model. A job is created only by start_job, behind the GUI's explicit Run route.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from .documents import GuiError, canonical
from .store import digest, now
from . import comsalt_adapter as comsalt
from datetime import datetime, timezone


VERSION = "msl-calibration-jobs-v1"
ENGINES = (("maple_coupled", "MAPLE legacy coupled reference"),
           ("maple_comsalt", "COMSALT — MAPLE native implementation"),
           ("comsalt_matlab", "COMSALT — standalone MATLAB program"))
ACTIVE = ("queued", "starting", "running", "cancelling")
RESOURCE_KEYS = frozenset(("host_memory_bytes", "max_output_bytes", "max_wall_s", "per_call_wall_s", "max_coupled_calls", "cleanup_wall_s"))
_METADATA = {}


def worker_name():
    return socket.gethostname() + " (" + platform.system() + "/" + platform.machine() + ")"


def _field(name, label, kind, default, help, units=None, nullable=None):
    return {"name": name, "label": label, "type": kind, "default": default,
            "nullable": default is None if nullable is None else nullable, "help": help, "units": units}


RESOURCE_FIELDS = [
    _field("cleanup_wall_s", "Process cleanup allowance", "integer", 90,
           "Time allowed after a stop signal to reap owned processes; may extend beyond the computation wall allowance. Standalone MATLAB requires at least 85 s for its bounded cross-platform cleanup chain.", "s"),
    _field("host_memory_bytes", "Worker address-space allowance", "integer", 8_589_934_592,
           "Linux campaign-child RLIMIT_AS; Windows MATLAB owned-tree working sets are sampled after each nominal 250 ms wait plus query time. Shared pages can be counted more than once; this is a sampled guard, not an OS job-object quota.", "bytes"),
    _field("max_output_bytes", "Job output allowance", "integer", 268_435_456,
           "Per-file RLIMIT_FSIZE and sampled sum of job outputs. The reserve and runtime bundle are admitted separately; a limit stop is incomplete.", "bytes"),
]
for _resource_field in RESOURCE_FIELDS:
    _resource_field["group"] = "Resource limits"
    _resource_field["origin"] = "MSL worker policy"
STANDALONE_FIELDS = [
    _field("threshold_initial_m_s", "Initial impact-threshold guess", "number", None, "Starting guess for the threshold search, which measures the threshold rather than overriding it.", "m/s", nullable=False),
    _field("t_max_s", "COMSALT native observation duration", "number", None, "Seconds of particle-orbit observation per native COMSALT iteration; the author's Earth-condition guidance starts at 10 seconds.", "s", nullable=False),
    _field("flux_winds_m_s", "Flux fitting winds", "number_list", [], "Friction velocities sampled to fit the flux law; at least two must exceed the measured threshold.", "m/s"),
    _field("flux_dt_s", "Flux trajectory time step", "number", .0075, "Author's threshold helper uses 0.0075 s; this setting applies to flux calls. Threshold helper timestep remains native and explicit.", "s"),
    _field("height_step_m", "Flux coarse-grid height spacing", "number", .001, "Author's threshold helper uses 0.001 m; this setting applies to flux calls.", "m"),
    _field("max_wall_s", "Whole-campaign wall allowance", "number", 7200., "Engineering limit including all threshold/flux calls. Does not change native convergence criteria.", "s"),
    _field("per_call_wall_s", "Per MATLAB call wall allowance", "number", 1800., "Finite owned-process guard; effective allowance is also bounded by the remaining campaign wall allowance.", "s"),
    *RESOURCE_FIELDS,
]
for _standalone_field in STANDALONE_FIELDS:
    _new_request_values = {"threshold_initial_m_s": .2, "t_max_s": 10., "flux_winds_m_s": [.35, .45, .55, .65]}
    if _standalone_field["name"] in _new_request_values:
        _standalone_field["new_request_default"] = _new_request_values[_standalone_field["name"]]
    if _standalone_field["name"] in RESOURCE_KEYS:
        _standalone_field["origin"] = "MSL worker policy"
        _standalone_field["group"] = "Resource limits"


def _forbidden(service):
    roots = [Path(__file__).resolve().parents[3], service.store.root]
    # A linked worktree is still inside MSL's main checkout for this rule.
    result = subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "--git-common-dir"], capture_output=True, text=True, timeout=10)
    if result.returncode == 0:
        common = Path(result.stdout.strip())
        if not common.is_absolute(): common = Path(__file__).parent / common
        if common.resolve().name == ".git": roots.append(common.resolve().parent)
    return roots


def _discovery():
    candidates = []
    found = shutil.which("matlab")
    if found: candidates.append(str(Path(found).resolve()))
    for pattern in ("/usr/local/MATLAB/*/bin/matlab", "/opt/MATLAB/*/bin/matlab", "/mnt/c/Program Files/MATLAB/*/bin/matlab.exe"):
        import glob
        candidates.extend(sorted(glob.glob(pattern), reverse=True))
    mains = []
    for value in ("/home/okin/MAPLE/COMSALTv1.14/v1.14R/COMSALT_main.m",):
        if Path(value).is_file(): mains.append(value)
    return list(dict.fromkeys(candidates)), mains


def _runtime_key(command):
    path = Path(command); stat = path.stat()
    return {"command": str(path.resolve()), "executable_sha256": comsalt.sha(path),
            "bytes": stat.st_size, "worker": socket.gethostname()}


def installation_status(service, config, probe=False):
    candidates, mains = _discovery()
    out = {"worker": worker_name(), "matlab_candidates": candidates, "main_candidates": mains,
           "ready": False, "can_run": False, "checked_at": now(), "probe_executed": False,
           "instructions": "/api/calibration/setup-instructions"}
    try:
        command = comsalt.matlab_command(config.get("matlab_command") or (candidates[0] if candidates else ""))
        source = comsalt.installation(config.get("main_path") or (mains[0] if mains else ""), _forbidden(service))
        key = _runtime_key(command)
        previous = next((r for r in service.store.records("matlab_runtime_check") if r.get("key") == key), None)
        if probe:
            # Startup/version/architecture only, never add the COMSALT folder
            # to MATLAB's path and never call any function from it.
            with tempfile.TemporaryDirectory(prefix="msl-matlab-check-") as tmp:
                work = Path(tmp)
                expression = "fid=fopen('version.json','wt');fprintf(fid,'%s',jsonencode(struct('version',version,'release',version('-release'),'architecture',computer)));fclose(fid);"
                execution = comsalt.run_matlab(command, work, expression, wall_s=min(60, service.limits["native_timeout_s"]), max_bytes=8_388_608)
                result = work / "version.json"
                if execution["returncode"] != 0 or not result.exists() or result.stat().st_size > 16_384:
                    raise ValueError("MATLAB startup/version probe failed or reached its finite allowance. No calibration was run.")
                runtime = json.loads(result.read_text())
                if not all(isinstance(runtime.get(k), str) and runtime[k] for k in ("version", "release", "architecture")):
                    raise ValueError("MATLAB version probe returned incomplete runtime identity.")
                receipt = {"key": key, "runtime": runtime, "checked_at": now(), "execution": execution}
                receipt["id"] = digest(canonical(receipt))
                previous = service.store.record("matlab_runtime_check", receipt)
                out["probe_executed"] = True
        out.update(matlab_command=command, main_path=source["main_path"], source=source,
                   runtime=previous.get("runtime") if previous else None, runtime_identity=key,
                   ready=previous is not None, can_run=previous is not None,
                   reason=None if previous else "Click Check installation to verify MATLAB startup and record its version; no model runs during this check.")
    except (OSError, ValueError, subprocess.SubprocessError, RuntimeError) as exc:
        out["reason"] = str(exc)
    return out


def browse_installation(service, config, data):
    kind = data.get("kind")
    if kind not in ("matlab", "comsalt_main"):
        raise GuiError("calibration_browse", "Choose MATLAB or COMSALT entrypoint browsing.")
    candidates, mains = _discovery()
    initial = config.get("matlab_command") or (candidates[0] if candidates else "/") if kind == "matlab" else config.get("main_path") or (mains[0] if mains else "/")
    try:
        path = comsalt.normal_path(data.get("path") or initial)
        if path.is_file(): path = path.parent
        if not path.is_dir(): raise ValueError("The directory does not exist on this worker.")
        entries = []
        # No file contents are returned, and special files are never offered.
        for item in sorted(path.iterdir(), key=lambda p: (not p.is_dir(), p.name.casefold())):
            if len(entries) >= 500: break
            if item.name.startswith("."): continue
            directory = item.is_dir()
            selected = item.is_file() and (item.name in ("COMSALT_main.m", "main.m") if kind == "comsalt_main" else item.name.lower() in ("matlab", "matlab.exe"))
            if directory or selected: entries.append({"name": item.name, "path": str(item), "is_directory": directory, "selectable": selected})
        return {"path": str(path), "parent": str(path.parent), "entries": entries, "worker": worker_name(), "entry_limit": 500}
    except (OSError, ValueError) as exc:
        raise GuiError("calibration_browse", str(exc)) from exc


def _sources(service):
    return {name: service.native.snapshot(name) for name in ("maple", "syrup")}


def _public_sources(sources):
    return {name: {k: v for k, v in entry["identity"].items() if k != "files"} for name, entry in sources.items()}


def _env(work):
    value = os.environ.copy()
    value.update(PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="", NUMBA_DISABLE_CUDA="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                 MPLCONFIGDIR=str(Path(work) / "matplotlib"), NUMBA_CACHE_DIR=str(Path(work) / "numba"))
    return value


def _worker(service, mode, spec, *, directory=None):
    def invoke(work):
        request, output = work / "request.json", work / "response.json"
        request.write_bytes(canonical(spec))
        with (work / "stdout.txt").open("wb") as out, (work / "stderr.txt").open("wb") as err:
            try:
                process = subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).with_name("calibration_worker.py")), mode, str(request), str(output)],
                                         cwd=work, env=_env(work), stdout=out, stderr=err, timeout=service.limits["native_timeout_s"])
            except subprocess.TimeoutExpired as exc:
                raise GuiError("calibration_timeout", "Pure calibration setup exceeded the visible native-check timeout; no campaign was launched.", 422) from exc
        if not output.exists() or output.stat().st_size > service.limits["max_native_result_bytes"]:
            raise GuiError("calibration_worker", "Calibration setup did not return a bounded result.", 422)
        result = json.loads(output.read_text())
        if process.returncode or result.get("error"):
            raise GuiError("calibration_plan", result.get("error") or "Calibration setup failed.", 422)
        return result
    if directory:
        return invoke(Path(directory))
    with tempfile.TemporaryDirectory(dir=service.store.root / "scratch", prefix="calibration-plan-") as tmp:
        return invoke(Path(tmp))


def _implementation():
    return {name: comsalt.sha(Path(__file__).with_name(name)) for name in ("calibration_runner.py", "calibration_worker.py", "comsalt_adapter.py", "comsalt_supported_sources.json")}


def _distribution():
    try:
        dist = importlib.metadata.distribution("maple")
        root = Path(dist._path)
        return {"version": dist.version, "files": {p.name: comsalt.sha(p) for p in root.iterdir() if p.name in ("METADATA", "WHEEL", "entry_points.txt", "top_level.txt")}}
    except (importlib.metadata.PackageNotFoundError, OSError) as exc:
        raise GuiError("calibration_runtime", "Use the existing MAPLE interpreter; genuine installed distribution metadata is required for the owning bundle exporter.", 409) from exc


def _metadata(service, sources):
    root = service.native.roots["maple"]
    if subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--", "pyproject.toml"]):
        raise GuiError("native_source_dirty", "MAPLE runtime project metadata has uncommitted edits; qualify those separately.", 409)
    pyproject = subprocess.check_output(["git", "-C", str(root), "show", sources["maple"]["identity"]["head"] + ":pyproject.toml"], text=True)
    candidates = [{"directory": str(Path(importlib.metadata.distribution("maple")._path))}]
    pins_path = Path(root).parent / "maple_pins.json"
    if pins_path.is_file() and pins_path.stat().st_size <= 1_048_576:
        try:
            pins = json.loads(pins_path.read_text())
            if isinstance(pins.get("target"), str): candidates.append({"bundle": pins["target"]})
        except (ValueError, OSError): pass
    # A deployment can point to a genuine existing bundle without copying or
    # installing a package. It must still match every committed package blob.
    if os.environ.get("MSL_CALIBRATION_MAPLE_BUNDLE"):
        candidates.append({"bundle": os.environ["MSL_CALIBRATION_MAPLE_BUNDLE"]})
    identity = {"sources": _public_sources(sources), "pyproject": digest(pyproject.encode()), "installed": _distribution(),
                "candidates": candidates, "implementation": _implementation()}
    key = digest(canonical(identity))
    if key not in _METADATA:
        _METADATA[key] = _worker(service, "describe", {"sources": sources, "pyproject": pyproject, "distribution_candidates": candidates})
    return _METADATA[key]


def engine_status(service, config):
    reason, sources, metadata = None, {}, {"campaign_fields": [], "reference_fields": []}
    try:
        if sys.platform != "linux": raise GuiError("calibration_platform", "Owned offline job supervision is currently qualified on Linux/WSL workers; this client can connect to a Linux worker.", 409)
        sources = _sources(service)
        metadata = _metadata(service, sources)
    except (GuiError, OSError) as exc:
        reason = str(exc)
    standalone = installation_status(service, config, probe=False)
    native_fields = list(metadata.get("campaign_fields", [])) + RESOURCE_FIELDS
    # New-request starting grids from MAPLE's documented command example.
    # Authored and frozen request values always take precedence.
    starting_grids = {"threshold_winds_m_s": [.10, .16, .20, .24],
                      "flux_winds_m_s": [.35, .45, .55, .65]}
    native_fields = [dict(field, new_request_default=starting_grids[field["name"]])
                     if field.get("name") in starting_grids and field.get("default") is None else field
                     for field in native_fields]
    comsalt_native = metadata.get("native_comsalt", {})
    comsalt_reason = (
        "This committed MAPLE source includes native COMSALT and its separate campaign schema. "
        "MSL's native-COMSALT reference-case/executor adapter is not yet qualified, and the committed MAPLE report-application path still accepts the legacy coupled-reference schema only. "
        "No other engine is substituted."
        if comsalt_native.get("campaign_api_present") is True else
        "The configured committed MAPLE source does not expose the native COMSALT campaign schema. Uncommitted upstream work is not used and no other engine is substituted.")
    return {"engines": [
        {"id": ENGINES[0][0], "label": ENGINES[0][1], "can_run": reason is None,
         "reason": reason, "source_identity": _public_sources(sources), "reference": "native standard-flat fixture with case-derived grains; not the target landscape"},
        {"id": ENGINES[1][0], "label": ENGINES[1][1], "can_run": False,
         "reason": reason or comsalt_reason, "native_api_present": comsalt_native.get("campaign_api_present") is True,
         "native_report_schema": comsalt_native.get("report_schema"),
         "source_identity": _public_sources(sources)},
        {"id": ENGINES[2][0], "label": ENGINES[2][1], "can_run": reason is None and standalone["ready"],
         "reason": reason or standalone.get("reason"), "source_identity": standalone.get("source"), "turbulence_supported": True,
         "application_supported": False, "application_reason": "MAPLE's committed report application API does not yet accept standalone COMSALT reports."}],
        "campaign_fields": {"maple_coupled": native_fields, "maple_comsalt": [], "comsalt_matlab": STANDALONE_FIELDS},
        "reference_fields": {"maple_coupled": metadata.get("reference_fields", []), "maple_comsalt": [], "comsalt_matlab": []},
        "worker": worker_name(), "transport_executed": False, "installation": standalone, "distribution": metadata.get("distribution")}


def _default_settings(fields, authored):
    if set(authored) - {f["name"] for f in fields}:
        raise GuiError("calibration_settings", "Unknown calibration fields are not accepted.")
    result = {}
    for field in fields:
        name = field["name"]
        if name in authored:
            result[name] = authored[name]
        elif field.get("default") is not None:
            result[name] = field["default"]
    return result


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise GuiError("calibration_settings", name + " must be a finite positive number.")
    return value


def _jobs_table(store):
    with store.connect() as db:
        db.execute("CREATE TABLE IF NOT EXISTS calibration_jobs (id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, status TEXT NOT NULL, payload TEXT NOT NULL)")
        db.execute("CREATE INDEX IF NOT EXISTS calibration_job_fingerprint ON calibration_jobs(fingerprint)")


def prepare_request(service, request, config):
    status = engine_status(service, config)
    selected = next((e for e in status["engines"] if e["id"] == request.get("engine")), None)
    if selected is None: raise GuiError("calibration_engine", "Choose a known calibration engine.")
    engine = selected["id"]
    campaign = _default_settings(status["campaign_fields"][engine], request.get("campaign", {}))
    reference = _default_settings(status["reference_fields"][engine], request.get("reference", {}))
    for key in ("max_wall_s", "host_memory_bytes", "max_output_bytes", "cleanup_wall_s"):
        if key in campaign: _positive(campaign[key], key)
    for key in ("host_memory_bytes", "max_output_bytes", "cleanup_wall_s"):
        if key in campaign and type(campaign[key]) is not int: raise GuiError("calibration_settings", key + " must be an integer.")
    rows = request.get("grains", [])
    if not rows or abs(math.fsum(float(r["mass_fraction"]) for r in rows) - 1) > 1e-9:
        raise GuiError("calibration_grains", "All grain fractions are required and must sum to one; they are never renormalized.")
    resolved = {**request, "campaign": campaign, "reference": reference}
    out = {k: v for k, v in resolved.items() if not k.startswith("_")}
    out.update(created_at=now(), availability={"can_run": selected["can_run"], "reason": selected.get("reason")},
               source_identity=selected.get("source_identity"), warnings=[], differences=[], adapter=VERSION,
               implementation=_implementation(), distribution=status.get("distribution") or _distribution())
    sources = _sources(service)
    out["fitting_sources"] = _public_sources(sources)
    out["environment"] = {"python": sys.version, "packages": {k: importlib.metadata.version(k) for k in ("numpy", "scipy", "numba", "PyYAML")}}
    if engine == "maple_coupled":
        if request.get("seed") not in (None, 0):
            raise GuiError("calibration_seed", "The native standard-flat preset fixes its seed at 0; its API has no seed override. Leave seed unset or use 0.")
        native = {k: v for k, v in campaign.items() if k not in {f["name"] for f in RESOURCE_FIELDS}}
        plan = _worker(service, "plan", {"sources": sources, "request": {**resolved, "campaign": native}})
        out["plan"], out["reference_preset"] = plan["plan"], plan["preset"]
        # Native defaults/fallbacks, not GUI approximations, form the identity.
        out["campaign"] = {**native, "max_wall_s": plan["plan"]["max_wall_s"], **{f["name"]: campaign[f["name"]] for f in RESOURCE_FIELDS}}
        out["seed"] = 0
        out["warnings"].append("Uses MAPLE's standardized dry, bare, flat, periodic reference fixture. Only the authored grains and supported reference parameters match the case; the target terrain, plants and water are not calibrated.")
        out["differences"].append({"field": "reference_geometry_and_physics", "case": "saved target case", "request": plan["preset"], "origin": "native standard-flat preset"})
        if not plan["within_call_budget"]:
            out["availability"] = {"can_run": False, "reason": "The native planned call count exceeds the selected call allowance; raise the engineering allowance or reduce the campaign explicitly."}
    elif engine == "comsalt_matlab":
        if campaign["cleanup_wall_s"] < 85:
            raise GuiError("calibration_cleanup", "Standalone MATLAB needs at least 85 s of process cleanup allowance so its owned caller can finish its stop/reap chain.")
        if type(request.get("turbulence")) is not bool: raise GuiError("calibration_turbulence", "Choose turbulence On or Off explicitly.")
        if type(request.get("seed")) is not int or not 0 <= request["seed"] < 2**32 - 10_001:
            raise GuiError("calibration_seed", "Choose an explicit MATLAB integer seed from 0 through 4294957294.")
        for key in ("threshold_initial_m_s", "t_max_s", "flux_dt_s", "height_step_m", "per_call_wall_s"):
            _positive(campaign.get(key), key)
        winds = campaign.get("flux_winds_m_s")
        if not isinstance(winds, list) or len(winds) < 2 or len(winds) > 10000 or len(set(winds)) != len(winds):
            raise GuiError("calibration_winds", "Enter at least two distinct fitting winds, with no more than 10000 values.")
        for wind in winds: _positive(wind, "flux wind")
        if any(float(r["particle_density_kg_m3"]) != 2650. for r in rows):
            raise GuiError("calibration_density", "The supplied COMSALT fixes particle density at 2650 kg/m³. Another density requires a qualified upstream input extension.")
        if len(rows) == 1 and float(rows[0]["diameter_um"]) * 1e-6 in (1., 2., 3., 4.):
            raise GuiError("calibration_grains", "This monodisperse size collides with COMSALT's named PSD selector values and cannot be passed through its scalar-size interface.")
        install = status["installation"]
        out["external_source"] = install.get("source")
        out["matlab_runtime"] = {"runtime": install.get("runtime"), "identity": install.get("runtime_identity")}
        out["warnings"].extend(["The supplied COMSALT retains its fixed material/environment (g=9.8 m/s² and its native 300 K air properties), native threshold timestep 0.0075 s and height spacing 0.001 m.",
                                "Mixtures use the exact discrete bed mass fractions at equal density; the characteristic diameter and native roughness use the existing mass-weighted size mapping.",
                                "Turbulence is passed to BOTH the author's threshold search and flux calls. The original installation stays unchanged; hashed input adapters live in an external job working copy.",
                                selected["application_reason"]])
    # Identity includes all resolved inputs, exact native reference, full source
    # and environment identity and turbulence. A case label/path or identical
    # filename alone never establishes reuse. Geometry not used by a standardized
    # reference is intentionally not a reason to recompute that same reference.
    identity = {k: v for k, v in out.items() if k not in ("id", "created_at", "source_case", "base_revision", "warnings", "differences", "availability", "matches", "source_identity")}
    if "external_source" in identity and identity["external_source"]:
        identity["external_source"] = {k: v for k, v in identity["external_source"].items() if k not in ("main_path", "directory")}
    if identity.get("matlab_runtime"):
        identity["matlab_runtime"] = {**identity["matlab_runtime"], "identity": {k: v for k, v in (identity["matlab_runtime"].get("identity") or {}).items() if k != "command"}}
    identity["campaign"] = {k: v for k, v in identity["campaign"].items() if k not in RESOURCE_KEYS}
    if identity.get("distribution"):
        identity["distribution"] = {k: v for k, v in identity["distribution"].items() if k not in ("directory", "origin")}
    if identity.get("plan"):
        identity["plan"] = {k: v for k, v in identity["plan"].items() if k not in RESOURCE_KEYS | {"max_coupled_calls_explicit", "within_call_budget", "adaptive_preload_within_budget"}}
    out["fingerprint"] = digest(canonical(identity))
    out["policy_fingerprint"] = digest(canonical({k: v for k, v in out["campaign"].items() if k in RESOURCE_KEYS}))
    out["id"] = digest(canonical({"fingerprint": out["fingerprint"], "source_case": request["source_case"], "policy": out["policy_fingerprint"]}))
    out["matches"] = {"completed": [], "active": []}
    for job in list_jobs(service):
        if job["fingerprint"] != out["fingerprint"]: continue
        if job["status"] == "completed" and job.get("usable") is True and job.get("report_id"):
            out["matches"]["completed"].append({"id": job["report_id"], "job_id": job["id"], "status": "usable", "request_id": job["request_id"]})
        elif job["status"] in ACTIVE:
            out["matches"]["active"].append({k: job.get(k) for k in ("id", "status", "request_id")})
    return out


def _birth(pid):
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return state[19] if state[0] != "Z" else None
    except (OSError, IndexError):
        return None


def _job_id(value):
    if not isinstance(value, str) or len(value) != 32 or any(c not in "0123456789abcdef" for c in value):
        raise GuiError("calibration_job", "Unknown calibration job.", 404)
    return value


def _read_job(store, ident):
    with store.connect() as db:
        row = db.execute("SELECT payload FROM calibration_jobs WHERE id=?", (_job_id(ident),)).fetchone()
    if not row: raise GuiError("calibration_job", "Unknown calibration job.", 404)
    return json.loads(row[0])


def job_status(service, ident, *, include_request=True):
    _jobs_table(service.store)
    value = _read_job(service.store, ident)
    work = service.store.root / "calibration-jobs" / ident
    if value["status"] in ACTIVE:
        process = value.get("supervisor") or {}
        alive = process.get("pid") and _birth(process["pid"]) == process.get("birth")
        model = value.get("model_process") or {}
        alive = alive or (model.get("pid") and _birth(model["pid"]) == model.get("birth"))
        windows_guard = False
        spec_path = work / "spec.json"
        if not alive and spec_path.exists():
            spec = json.loads(spec_path.read_text())
            external = Path(spec.get("external_work", "/nonexistent"))
            if external.exists():
                for receipt in external.glob("*/matlab.receipt.json"):
                    try:
                        state = json.loads(receipt.read_text(encoding="utf-8-sig"))
                        if state.get("state") == "running":
                            try:
                                age = time.time() - datetime.fromisoformat(state["started_utc"]).timestamp()
                                expired = age > float(state["wall_s"]) + 60
                            except (ValueError, KeyError, TypeError):
                                expired = True
                            # A stale receipt is not proof that its process is
                            # still live. Query the actual recorded identity;
                            # uncertainty continues to block duplicate work.
                            live = comsalt.windows_owned_process(state) if expired else True
                            if live is not False: windows_guard = True
                    except (OSError, ValueError):
                        # A torn or unreadable guard receipt is uncertainty,
                        # never proof of exit or permission for a duplicate.
                        windows_guard = True
            if windows_guard:
                (work / "cancel.request").touch(exist_ok=True)
                value.update(status="cancelling", reason="Linux supervisor is gone; requesting cancellation through the still-owned Windows MATLAB guard. No duplicate is allowed until it reports exit.")
        try: elapsed = time.time() - datetime.fromisoformat(value["created_at"]).timestamp()
        except (ValueError, KeyError, TypeError): elapsed = 0
        if not alive and not windows_guard and elapsed > 60:
            value.update(status="interrupted", reason="The owned calibration supervisor is no longer alive. Saved request and completed arm evidence remain; no result is assumed usable.", updated_at=now())
            with service.store.connect() as db:
                db.execute("UPDATE calibration_jobs SET status=?,payload=? WHERE id=? AND status IN ('queued','starting','running','cancelling')", (value["status"], canonical(value).decode(), ident))
    log = work / "progress.jsonl"
    if log.is_file():
        with log.open("rb") as handle:
            handle.seek(max(0, log.stat().st_size - 65_536)); data = handle.read(65_536)
        rows = []
        for line in data.splitlines()[-20:]:
            try: rows.append(json.loads(line))
            except ValueError: pass
        value["progress"] = rows
    value["worker_directory"] = str(work)
    request = service.store.get_record("calibration_request", value["request_id"])
    value["source_case"] = request.get("source_case")
    value["result_id"] = value.get("report_id")
    value["cancellable"] = value["status"] in ACTIVE
    if include_request:
        value["request"] = {k: v for k, v in request.items() if not k.startswith("_")}
    return value


def list_jobs(service):
    _jobs_table(service.store)
    with service.store.connect() as db:
        ids = [r[0] for r in db.execute("SELECT id FROM calibration_jobs ORDER BY rowid DESC LIMIT 200")]
    return [job_status(service, ident, include_request=False) for ident in ids]


def start_job(service, prepared, config, repeat=False):
    if type(repeat) is not bool: raise GuiError("calibration_repeat", "Repeat must be true or false.")
    submitted = prepared.get("submitted", {k: prepared[k] for k in ("engine", "grains", "campaign", "reference", "turbulence", "seed")})
    current = prepare_request(service, {**submitted, "source_case": prepared["source_case"], "base_revision": prepared.get("base_revision"), "_case_snapshot": prepared["_case_snapshot"]}, config)
    if current["fingerprint"] != prepared["fingerprint"] or current["policy_fingerprint"] != prepared["policy_fingerprint"]:
        raise GuiError("calibration_changed", "Calibration inputs, source or runtime identity changed after preparation. Prepare a fresh request before launching.", 409)
    if not current["availability"]["can_run"]: raise GuiError("calibration_unavailable", current["availability"]["reason"] or "The selected engine cannot run.", 409)
    store = service.store
    _jobs_table(store)
    sources = _sources(service)
    root = service.native.roots["maple"]
    if subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--", "pyproject.toml"]):
        raise GuiError("native_source_dirty", "MAPLE runtime metadata has uncommitted edits; qualify those separately.", 409)
    pyproject = subprocess.check_output(["git", "-C", str(root), "show", sources["maple"]["identity"]["head"] + ":pyproject.toml"], text=True)
    ident = uuid.uuid4().hex
    work = store.root / "calibration-jobs" / ident
    campaign = current["campaign"]
    store.require_space(campaign["max_output_bytes"] + service.limits["max_source_snapshot_bytes"] * 4)
    value = {"id": ident, "request_id": prepared["id"], "fingerprint": current["fingerprint"], "engine": current["engine"],
             "status": "queued", "created_at": now(), "updated_at": now(), "repeat": repeat, "usable": False,
             "limits": {k: campaign[k] for k in ("max_wall_s", "host_memory_bytes", "max_output_bytes", "cleanup_wall_s")},
             "restart_supported": False, "worker": worker_name(),
             "supervisor": {"pid": os.getpid(), "birth": _birth(os.getpid())}}
    # A single database claim gates all concurrent browser/worker requests.
    duplicate = None
    with store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        previous = [json.loads(r[0]) for r in db.execute("SELECT payload FROM calibration_jobs WHERE fingerprint=? ORDER BY rowid DESC", (current["fingerprint"],))]
        if not repeat:
            match = next((r for r in previous if r["status"] in ACTIVE or (r["status"] == "completed" and r.get("usable") is True)), None)
            if match: duplicate = match["id"]
        if duplicate is None:
            db.execute("INSERT INTO calibration_jobs VALUES(?,?,?,?)", (ident, current["fingerprint"], "queued", canonical(value).decode()))
    if duplicate is not None:
        return {**job_status(service, duplicate), "reused": True}
    try:
        work.mkdir(parents=True, exist_ok=False)
        frozen = work / "worker"; frozen.mkdir()
        worker_files = {}
        for name in ("calibration_worker.py", "comsalt_adapter.py", "comsalt_supported_sources.json"):
            data = Path(__file__).with_name(name).read_bytes()
            (frozen / name).write_bytes(data); worker_files[name] = digest(data)
        if _implementation() != current["implementation"]:
            raise GuiError("calibration_changed", "Worker implementation changed while staging; no campaign launched.", 409)
        runtime_work = work / "runtime"; runtime_work.mkdir()
        runtime = _worker(service, "bundle", {"sources": sources, "pyproject": pyproject, "distribution": current["distribution"]}, directory=runtime_work)
        if _public_sources(_sources(service)) != current["fitting_sources"]:
            raise GuiError("native_source_changed", "Native sources changed during runtime staging; no campaign launched.", 409)
        external_base = Path(tempfile.gettempdir()) / ("msl-comsalt-" + str(os.getuid()))
        if any(external_base.resolve().is_relative_to(Path(root).resolve()) for root in _forbidden(service)):
            raise GuiError("calibration_work", "The temporary program working directory must be outside MSL and its saved library. Set TMPDIR to an external worker directory.", 409)
        external_base.mkdir(mode=0o700, exist_ok=True)
        if external_base.is_symlink() or external_base.stat().st_uid != os.getuid():
            raise GuiError("calibration_work", "The external calibration working directory is not owned by this worker user.", 409)
        if shutil.disk_usage(external_base).free < campaign["max_output_bytes"] + service.limits["min_free_disk_bytes"]:
            raise GuiError("calibration_disk", "External COMSALT work cannot fit its output allowance and visible free-disk reserve on the temporary volume.", 413)
        spec = {"job_id": ident, "prepared": current, "database": str(store.db), "library": str(store.root),
                "sources": sources, "runtime": runtime, "worker_files": worker_files,
                "external_work": str(external_base / ident), "cancel_path": str(work / "cancel.request"),
                "forbidden_program_roots": [str(p) for p in _forbidden(service)],
                "matlab_command": installation_status(service, config, False).get("matlab_command")}
        spec_path = work / "spec.json"
        staging_spec = work / "spec.json.tmp"
        with staging_spec.open("xb") as handle:
            handle.write(canonical(spec)); handle.flush(); os.fsync(handle.fileno())
        os.replace(staging_spec, spec_path)
        # Native physics imports happen later, in the frozen owned process.
        with (work / "supervisor.stdout.txt").open("xb") as out, (work / "supervisor.stderr.txt").open("xb") as err:
            process = subprocess.Popen([sys.executable, "-I", "-B", str(frozen / "calibration_worker.py"), "execute", str(spec_path), str(work / "supervisor-result.json")],
                                       cwd=work, env=_env(work), stdout=out, stderr=err, start_new_session=True)
        birth = _birth(process.pid)
        with store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT payload FROM calibration_jobs WHERE id=?", (ident,)).fetchone()
            saved = json.loads(row[0]); saved["supervisor"] = {"pid": process.pid, "birth": birth}
            db.execute("UPDATE calibration_jobs SET payload=? WHERE id=?", (canonical(saved).decode(), ident))
        threading.Thread(target=process.wait, name="msl-calibration-reaper-" + ident[:8], daemon=True).start()
    except Exception as exc:
        value.update(status="failed", reason=str(exc), finished_at=now())
        with store.connect() as db:
            db.execute("UPDATE calibration_jobs SET status=?,payload=? WHERE id=?", (value["status"], canonical(value).decode(), ident))
        raise
    return {**job_status(service, ident), "reused": False}


def cancel_job(service, ident):
    value = job_status(service, ident)
    if value["status"] not in ACTIVE: return value
    work = service.store.root / "calibration-jobs" / _job_id(ident)
    if not work.exists():
        raise GuiError("calibration_job", "The job has not created its working directory. Its durable claim will become interrupted if its owning process has gone; no unrelated process was signalled.", 409)
    (work / "cancel.request").touch(exist_ok=True)
    # If the Linux owner is gone, an expired Windows guard may have no reader
    # left for that file. Explicit Cancel can stop only its recorded identity.
    supervisor = value.get("supervisor") or {}
    if not supervisor.get("pid") or _birth(supervisor["pid"]) != supervisor.get("birth"):
        spec_path = work / "spec.json"
        if spec_path.exists():
            spec = json.loads(spec_path.read_text())
            external = Path(spec.get("external_work", "/nonexistent"))
            for receipt in external.glob("*/matlab.receipt.json"):
                try:
                    state = json.loads(receipt.read_text(encoding="utf-8-sig"))
                    if state.get("state") == "running": comsalt.windows_owned_process(state, stop=True)
                except (OSError, ValueError): pass
    with service.store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT payload FROM calibration_jobs WHERE id=?", (ident,)).fetchone()
        saved = json.loads(row[0])
        if saved["status"] in ACTIVE:
            saved.update(status="cancelling", cancel_requested_at=now())
            db.execute("UPDATE calibration_jobs SET status=?,payload=? WHERE id=?", (saved["status"], canonical(saved).decode(), ident))
    return job_status(service, ident)
