"""Isolated pure planning and owned calibration supervisor.

Invoked with -I -B from an existing MAPLE interpreter. Production entry is
reachable only through an explicit GUI Run action with a durable job claim.
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import traceback
import tomllib
from datetime import datetime, timezone


CALIBRATION_FIELD_HELP = {
    "threshold_winds_m_s": "Friction velocities tested to bracket the reference model's saltation threshold.",
    "flux_winds_m_s": "Friction velocities sampled above the threshold to fit the reduced flux law.",
    "seed_seconds": "Seed-loading durations tested when measuring saltation sustainment.",
    "threshold_dt_s": "Native time step in seconds during threshold measurements.",
    "threshold_observe_s": "Observation time in seconds at each candidate threshold wind.",
    "flux_dt_s": "Native time step in seconds during flux measurements.",
    "flux_observe_s": "Observation time in seconds used to measure the flux at each sampling wind.",
    "flux_histories": "Choose whether flux trials approach from below or from a higher-wind preload.",
    "flux_preload_seconds": "Duration of the higher-wind preparation for above-history flux trials.",
    "refinement_dt_s": "Additional smaller time steps used to check the fitted result's time-step sensitivity.",
    "refinement_winds_m_s": "Winds at which the additional time-step refinement checks are made.",
    "threshold_protocol": "Choose natural initiation or seeded impact-only sustainment for the threshold trials.",
    "threshold_seed_wind_m_s": "Wind used to prepare the initial airborne population for impact-only threshold trials.",
    "dilute_warmup_s": "Warmup time for preparing a dilute initial airborne population.",
    "dilute_loading_limit": "Limits how much airborne sediment the dilute threshold trials start with.",
    "smoke_calls": "Number of preliminary native solver calls used to check the campaign setup.",
    "max_coupled_calls": "Maximum number of native reference-model calls allowed for the campaign.",
    "max_wall_s": "Elapsed-time budget for the complete calibration campaign.",
    "flux_preload_max_attempts": "Maximum number of higher-wind preload extensions before reporting incomplete preparation.",
    "threshold_search": "Choose a fixed threshold-wind grid or a bounded adaptive threshold search.",
    "threshold_search_max_probes": "Maximum number of additional wind probes in the adaptive threshold search.",
    "threshold_search_target_width_m_s": "Requested width of the final threshold bracket, in friction-velocity units.",
    "threshold_search_upper_bound": "Rule used to set the upper wind bound for the adaptive threshold search.",
    "preload_wind_m_s": "Higher friction velocity used to prepare the reference saltation state before sampling.",
    "hop_median_m": "Median saltation hop distance in metres for the standard flat reference.",
    "hop_geometric_stddev": "Geometric standard deviation controlling the spread of reference hop distances.",
    "flight_speed_m_s": "Representative particle flight speed in the reference hop model.",
    "impact_speed_m_s": "Representative particle speed at bed impact in the reference model.",
    "impact_angle_deg": "Representative particle impact angle measured from the horizontal in degrees.",
    "air_speed_factor": "Optional air-speed scaling used by the standard reference configuration.",
}

def now():
    return datetime.now(timezone.utc).isoformat()


def safe(value):
    if dataclasses.is_dataclass(value):
        return safe(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return safe(value.tolist())
    return value


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w") as out:
        json.dump(safe(value), out, indent=2, allow_nan=False)
        out.write("\n"); out.flush(); os.fsync(out.fileno())
    os.replace(temp, path)


def adapter():
    path = Path(__file__).with_name("comsalt_adapter.py")
    spec = importlib.util.spec_from_file_location("msl_comsalt_adapter", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def imports(sources, *, bundle=None):
    """Use only the resolved snapshot or genuine frozen bundle, check origins."""
    path = str(Path(bundle) / "source/src") if bundle else sources["maple"]["path"]
    if bundle:
        sys.path.insert(0, str(Path(bundle) / "editable"))
    sys.path.insert(0, path)
    import maple
    if not Path(maple.__file__).resolve().is_relative_to(Path(path).resolve()):
        raise RuntimeError("MAPLE module origin differs from the bound calibration source.")
    return {"maple": str(Path(maple.__file__).resolve()), "python": sys.version, "executable": sys.executable,
            "packages": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "PyYAML", "numba")}}


def describe(spec):
    sources = spec["sources"]
    imports(sources)
    from maple.experiment import calibrate_detachment as native
    plan_calibration = native.plan_calibration
    from maple.experiment.calibration_preset import build_standard_flat_preset
    choices = {"threshold_protocol": list(native.THRESHOLD_PROTOCOLS), "flux_histories": ["below", "above"],
               "threshold_search": list(native.THRESHOLD_SEARCH_MODES), "threshold_search_upper_bound": list(native.THRESHOLD_SEARCH_UPPER_BOUNDS)}
    # Introspection supplies every native input/default. Explicit mappings
    # describe versioned native choice semantics; the pure planner validates.
    def fields(fn, exclude):
        result = []
        for name, param in inspect.signature(fn).parameters.items():
            if name in exclude:
                continue
            default = None if param.default is inspect.Parameter.empty else safe(param.default)
            is_list = name in ("threshold_winds_m_s", "flux_winds_m_s", "refinement_winds_m_s", "seed_seconds", "refinement_dt_s")
            kind = "number_list" if is_list else ("multi_select" if name == "flux_histories" else "select" if name in choices else "integer" if (isinstance(default, int) and not isinstance(default, bool)) or "int" in str(param.annotation) else "number")
            result.append({"name": name, "label": name.replace("_", " "), "type": kind, "default": default,
                           "nullable": param.default is None, "choices": choices.get(name, []),
                           "units": "m/s" if name.endswith("m_s") else "s" if name.endswith("_s") else None,
                           "help": CALIBRATION_FIELD_HELP.get(name, "Additional native calibration setting; consult the parameter documentation for this source version.")})
        return result
    sys.path.insert(0, sources["syrup"]["path"])
    from maple_syrup import dependency_bundle as tool
    project = tomllib.loads(spec["pyproject"])["project"]
    distribution = None; failures = []
    for candidate in spec["distribution_candidates"]:
        try:
            if candidate.get("bundle"):
                target = Path(candidate["bundle"])
                tool.verify_materialized(target)
                if (target / "source/pyproject.toml").read_text() != spec["pyproject"]:
                    raise ValueError("Frozen bundle project metadata differs from the configured committed MAPLE.")
                actual = {p.relative_to(target / "source").as_posix(): sha(p) for p in (target / "source/src/maple").rglob("*") if p.is_file()}
                if actual != sources["maple"]["identity"]["files"]:
                    raise ValueError("Frozen bundle source differs from configured committed MAPLE.")
                directory = target / "distribution"
            else:
                directory = Path(candidate["directory"])
            entries = tool._check_distribution(directory, project)
            distribution = {"directory": str(directory), "files": {name: digest for name, _size, digest, _data in entries},
                            "version": project["version"], "origin": "verified existing frozen bundle" if candidate.get("bundle") else "genuine installed distribution metadata"}
            break
        except (OSError, ValueError, tool.BundleError) as exc:
            failures.append(str(exc))
    if distribution is None:
        raise ValueError("No genuine MAPLE distribution metadata matches the configured committed project. Use its matching qualified frozen bundle or compatible existing MAPLE environment. " + "; ".join(failures))
    return {"campaign_fields": fields(plan_calibration, {"case_path"}),
            "reference_fields": fields(build_standard_flat_preset, {"grain_class_specs", "grain_fractions", "threshold_winds_m_s", "flux_winds_m_s", "refinement_winds_m_s", "threshold_seed_wind_m_s"}),
            "distribution": distribution,
            "native_comsalt": {"campaign_api_present": isinstance(getattr(native, "NATIVE_CALIBRATION_SCHEMA_VERSION", None), str)
                               and callable(getattr(native, "run_calibration", None)),
                               "report_schema": getattr(native, "NATIVE_CALIBRATION_SCHEMA_VERSION", None)}}


def preset_and_plan(request, work):
    from maple.experiment.calibrate_detachment import plan_calibration
    from maple.experiment.calibration_preset import build_standard_flat_preset
    campaign, reference = dict(request["campaign"]), dict(request["reference"])
    campaign = {k: v for k, v in campaign.items() if k in inspect.signature(plan_calibration).parameters and k != "case_path"}
    rows = request["grains"]
    specs = [f"{r['class_id']}:{float(r['diameter_um'])*1e-6:.17g}:{float(r['particle_density_kg_m3']):.17g}" for r in rows]
    fractions = ",".join(f"{r['class_id']}={float(r['mass_fraction']):.17g}" for r in rows)
    args = {k: campaign[k] for k in ("threshold_winds_m_s", "flux_winds_m_s", "refinement_winds_m_s", "threshold_seed_wind_m_s") if k in campaign}
    preset = build_standard_flat_preset(grain_class_specs=specs, grain_fractions=fractions, **args, **reference)
    case = preset.materialize(Path(work))
    plan = plan_calibration(case_path=str(case), **campaign)
    return preset, plan, case


def pure_plan(spec, work):
    provenance = imports(spec["sources"])
    preset, plan, case = preset_and_plan(spec["request"], work)
    value = safe(plan.to_dict())
    value.pop("case_path", None)  # transient location is not a scientific identity
    return {"plan": value, "preset": preset.to_dict(), "environment": provenance,
            "within_call_budget": plan.within_call_budget}


def build_bundle(spec, work):
    """Use SYRUP's actual exporter, genuine installed dist-info, no install."""
    sys.path.insert(0, spec["sources"]["syrup"]["path"])
    from maple_syrup import dependency_bundle as tool
    project = Path(work) / "project"; project.mkdir()
    import shutil
    shutil.copytree(Path(spec["sources"]["maple"]["path"]) / "maple", project / "src/maple")
    (project / "pyproject.toml").write_text(spec["pyproject"])
    origin = {"schema": tool.ORIGIN_SCHEMA, "description": "MSL explicitly launched offline calibration from exact clean committed MAPLE source; no model source changed or installed.",
              "original_source": {"kind": "committed_git_scope", "revision": spec["sources"]["maple"]["identity"]["head"],
                                  "revision_absence_reason": None, "dirty_snapshot_note": None},
              "patch_chain": [], "patch_chain_absence_reason": "Exact committed source."}
    origin_path = Path(work) / "origin.json"; write_json(origin_path, origin)
    dist = Path(spec["distribution"]["directory"])
    if any(sha(dist / name) != expected for name, expected in spec["distribution"]["files"].items()):
        raise ValueError("Bound genuine distribution metadata changed after preparation.")
    manifest = tool.export_bundle(project, dist, origin_path, Path(work) / "bundle")
    cache = Path(work) / "cache"; cache.mkdir()
    target = tool.materialize_bundle(Path(work) / "bundle", cache)
    tool.verify_materialized(target)
    return {"path": str(target), "bundle_id": manifest["bundle_id"], "manifest_sha256": sha(target / tool.MANIFEST_NAME)}


def verify_bundle(spec):
    sys.path.insert(0, spec["sources"]["syrup"]["path"])
    from maple_syrup import dependency_bundle as tool
    target = Path(spec["runtime"]["path"])
    manifest = tool.verify_materialized(target)
    if manifest["bundle_id"] != spec["runtime"]["bundle_id"] or sha(target / tool.MANIFEST_NAME) != spec["runtime"]["manifest_sha256"]:
        raise RuntimeError("Calibration runtime bundle identity changed.")
    return imports(spec["sources"], bundle=target)


def progress(path, entry, *, native=False):
    with Path(path).open("a") as out:
        # The owning native CLI preserves NaN in unused diagnostic arms. Raw
        # evidence stays local; the separate browser summary is strict JSON.
        out.write(json.dumps(safe(entry), allow_nan=native) + "\n"); out.flush(); os.fsync(out.fileno())


def comsalt_call_inputs(request, index, wind, threshold, psd_flag):
    campaign = request["campaign"]
    values = {"mode": "threshold" if wind is None else "flux", "seed": request["seed"] + index,
              "turbulence": int(request["turbulence"]), "psd_flag": psd_flag,
              "t_max_s": campaign["t_max_s"], "threshold_initial_m_s": campaign["threshold_initial_m_s"],
              "flux_dt_s": campaign["flux_dt_s"], "height_step_m": campaign["height_step_m"],
              "wind_m_s": wind, "impact_threshold_m_s": threshold,
              "matlab_version": request["matlab_runtime"]["runtime"]["version"]}
    # JSON null is an empty MATLAB array on round-trip; unused arguments are
    # omitted instead. This function contains only the native call's inputs.
    return {key: value for key, value in values.items() if value is not None}


def native_campaign(spec, work):
    origins = verify_bundle(spec)
    from maple.experiment.calibrate_detachment import run_calibration, write_calibration_artifacts
    from maple.experiment.calibration_preset import annotate_record
    preset, plan, case = preset_and_plan(spec["prepared"], work)
    log = Path(work) / "progress.jsonl"
    raw = Path(work) / "native.progress.jsonl"
    completed_arms = 0
    def on_progress(value):
        nonlocal completed_arms
        progress(raw, value, native=True)
        completed_arms += 1
        progress(log, {"kind": value.get("kind"), "label": value.get("label"), "completed_arms": completed_arms,
                       "message": f"{completed_arms} completed native arm(s); full evidence retained locally"})
    record = annotate_record(run_calibration(plan, on_progress=on_progress), preset=preset, case_dir=case)
    record["msl_provenance"] = {"request_fingerprint": spec["prepared"]["fingerprint"], "runtime": spec["runtime"],
                                "origins": origins, "source_case": spec["prepared"]["source_case"], "engine": "maple_coupled"}
    write_calibration_artifacts(record, Path(work) / "report.json")
    supported, application_reason = False, None
    try:
        from maple.experiment.apply_calibration import load_calibration_report
        load_calibration_report(Path(work) / "report.json")
        supported = True
    except Exception as exc:
        application_reason = str(exc)
    return {"report_path": str(Path(work) / "report.json"), "usable": record.get("usable") is True,
            "native_supported": supported, "application_reason": application_reason,
            "reason": None if record.get("usable") is True else "The native campaign produced an unusable report; inspect the retained native reasons."}


def standalone_campaign(spec, work):
    origins = verify_bundle(spec)  # fitting uses the owning MAPLE API
    glue = adapter()
    request = spec["prepared"]; campaign = request["campaign"]
    source = request["external_source"]
    # External source copies never enter the MSL checkout or library.
    external = Path(spec["external_work"])
    if any(external.resolve().is_relative_to(Path(root).resolve()) for root in spec["forbidden_program_roots"]):
        raise RuntimeError("External COMSALT work cannot be inside the MSL checkout or saved library.")
    external.mkdir(exist_ok=False)
    results = []
    threshold = None
    start = time.monotonic()
    winds = campaign["flux_winds_m_s"]
    for index, wind in enumerate([None, *winds]):
        if Path(spec["cancel_path"]).exists():
            raise RuntimeError("Calibration cancelled before the next reference call.")
        remaining = campaign["max_wall_s"] - (time.monotonic() - start)
        if remaining <= 0:
            raise RuntimeError("Whole-campaign wall allowance exhausted; this is incomplete work.")
        stage = external / ("threshold" if wind is None else f"flux-{index:04d}")
        mapped = glue.stage_program(source, stage, request)
        config = comsalt_call_inputs(request, index, wind, threshold, mapped["psd_flag"])
        glue.write_driver(stage, config)
        input_sha256 = sha(stage / "input.json")
        if any(glue.sha(stage / n) != expected for n, expected in mapped["manifest"]["working_files"].items()):
            raise RuntimeError("Staged COMSALT program changed before its call.")
        prior_bytes = glue.tree_bytes(external, exclude=(stage,))
        remaining_bytes = campaign["max_output_bytes"] - prior_bytes
        if remaining_bytes <= 0:
            raise RuntimeError("Whole-campaign output allowance exhausted before the next call; retained calls remain incomplete evidence.")
        outcome = glue.run_matlab(spec["matlab_command"], stage, "run('msl_driver.m');", wall_s=min(remaining, campaign["per_call_wall_s"]),
                                  cancel_path=spec["cancel_path"], max_bytes=remaining_bytes, max_memory_bytes=campaign["host_memory_bytes"])
        if outcome["returncode"] != 0:
            raise RuntimeError(f"MATLAB reference call failed or stopped: {outcome['receipt'].get('state')}; retained call {stage.name}.")
        path = stage / "result.json"
        if not path.is_file() or path.stat().st_size > 1_048_576:
            raise RuntimeError("COMSALT did not return a bounded result JSON.")
        value = json.loads(path.read_text())
        if sha(stage / "input.json") != input_sha256:
            raise RuntimeError("COMSALT call input bytes changed while running.")
        if any(glue.sha(stage / n) != expected for n, expected in mapped["manifest"]["working_files"].items()):
            raise RuntimeError("Staged COMSALT program changed while running; no result is accepted.")
        if any(value["settings"].get(k) != config[k] for k in ("mode", "seed", "turbulence")):
            raise RuntimeError("COMSALT returned different call mode, seed or turbulence evidence.")
        if value.get("matlab_version") != request["matlab_runtime"]["runtime"]["version"]:
            raise RuntimeError("MATLAB runtime version differs from the bound prepared request.")
        physical = value["physical"]
        if any(not isinstance(v, (float, int)) or not math.isfinite(v) or v <= 0 for v in physical.values()):
            raise RuntimeError("COMSALT returned invalid physical parameter evidence.")
        if wind is None:
            threshold = value["values"]["impact_threshold_m_s"]
            if not isinstance(threshold, (float, int)) or not math.isfinite(threshold) or threshold <= 0:
                raise RuntimeError("COMSALT did not return a positive finite impact threshold.")
        else:
            flux = value["values"]["massflux_kg_m_s"]
            log_ejecta = value["values"]["log_ejecta"]
            # COMSALT_main returns only after its own convergence tests pass;
            # its native error path is a failed call. Do not impose the
            # threshold helper's separate ejecta test on flux measurements.
            if (isinstance(flux, bool) or not isinstance(flux, (int, float)) or not math.isfinite(flux) or flux <= 0
                    or isinstance(log_ejecta, bool) or not isinstance(log_ejecta, (int, float)) or not math.isfinite(log_ejecta)):
                raise RuntimeError("COMSALT returned an invalid flux/diagnostic; no usable fit published.")
        if any(glue.sha(Path(source["directory"]) / n) != h for n, h in source["files"].items()):
            raise RuntimeError("External installation changed while running the calibration.")
        results.append({"wind_m_s": wind, **value, "input_sha256": input_sha256, "execution": outcome, "working_sources": mapped["manifest"]})
        progress(Path(work) / "progress.jsonl", {"kind": "threshold" if wind is None else "flux", "index": index, "wind_m_s": wind,
                                                "impact_threshold_m_s": threshold, "elapsed_s": time.monotonic() - start})
    from maple.experiment.phase22a_qsat_wind import fit_normalized_forms
    air = results[0]["physical"]["air_density_kg_m3"]; gravity = results[0]["physical"]["gravity_m_s2"]
    if any(r["physical"] != results[0]["physical"] for r in results[1:]):
        raise RuntimeError("COMSALT physical parameters differ between threshold and flux calls.")
    fluxes = [r["values"]["massflux_kg_m_s"] for r in results[1:]]
    fit = fit_normalized_forms(winds, fluxes, threshold_m_s=threshold, air_density_kg_m3=air, gravity_m_s2=gravity)["B"]
    if not math.isfinite(fit.coefficient) or fit.coefficient <= 0:
        raise RuntimeError("Native Form B fitting did not produce a positive finite C.")
    record = {"schema": glue.REPORT_SCHEMA, "engine": "comsalt_matlab", "usable": True, "created_at": now(),
              "grains": request["grains"], "turbulence": request["turbulence"], "seed": request["seed"],
              "coefficient_c": fit.coefficient, "impact_threshold_m_s": threshold, "fit": safe(fit),
              "request_fingerprint": request["fingerprint"], "source_case": request["source_case"],
              "external_source": source, "runtime": spec["runtime"], "origins": origins,
              "matlab_runtime": request["matlab_runtime"], "campaign": campaign, "measurements": results,
              "native_application_supported": False,
              "application_reason": "The configured MAPLE application API accepts legacy v8 standard-flat reports only; this standalone report requires a qualified owning MAPLE schema extension.",
              "approximation": "Native dry bare COMSALT reference; exact discrete equal-density bed fractions, native material/environment and mass-weighted characteristic size; no target terrain, water or vegetation is run."}
    write_json(Path(work) / "report.json", record)
    return {"report_path": str(Path(work) / "report.json"), "usable": True, "reason": None}


def update_job(spec, **updates):
    with sqlite3.connect(spec["database"], timeout=15) as db:
        row = db.execute("SELECT payload FROM calibration_jobs WHERE id=?", (spec["job_id"],)).fetchone()
        if not row:
            raise RuntimeError("The durable calibration job claim is missing.")
        value = json.loads(row[0]); value.update(updates, updated_at=now())
        db.execute("UPDATE calibration_jobs SET status=?,payload=? WHERE id=?", (value["status"], json.dumps(value, allow_nan=False), spec["job_id"]))
    return value


def windows_work_pending(spec):
    if spec["prepared"]["engine"] != "comsalt_matlab": return False
    glue = adapter()
    for path in Path(spec["external_work"]).glob("*/matlab.receipt.json"):
        try:
            receipt = json.loads(path.read_text(encoding="utf-8-sig"))
            if receipt.get("state") == "running" and glue.windows_owned_process(receipt) is not False: return True
        except (OSError, ValueError):
            return True
    return False


def execute(spec, work):
    """Own the actual worker. Browser/service lifetime is irrelevant."""
    for name, expected in spec["worker_files"].items():
        if sha(Path(__file__).parent / name) != expected:
            raise RuntimeError("Frozen calibration worker source changed.")
    birth = Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")", 1)[1].split()[19]
    update_job(spec, status="running", supervisor={"pid": os.getpid(), "birth": birth}, started_at=now())
    campaign = spec["prepared"]["campaign"]
    # Resource policies are explicit request values; limits are engineering
    # guards and cannot turn a failed/incomplete campaign into completion.
    request = Path(work) / "spec.json"
    child_args = [sys.executable, "-I", "-B", str(Path(__file__)), "campaign", str(request), str(Path(work) / "result.json")]
    child = None
    try:
        with (Path(work) / "model.stdout.txt").open("xb") as out, (Path(work) / "model.stderr.txt").open("xb") as err:
            parent_pid = os.getpid()
            def child_limits():
                # This supervisor is single-threaded before fork. Keep the
                # library-writing owner outside the child's resource limits.
                import resource
                import ctypes
                if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
                    os._exit(125)
                if os.getppid() != parent_pid: os._exit(125)
                resource.setrlimit(resource.RLIMIT_AS, (campaign["host_memory_bytes"], campaign["host_memory_bytes"]))
                resource.setrlimit(resource.RLIMIT_FSIZE, (campaign["max_output_bytes"], campaign["max_output_bytes"]))
            child = subprocess.Popen(child_args, cwd=work, stdout=out, stderr=err, start_new_session=True, preexec_fn=child_limits)
            child_birth = Path(f"/proc/{child.pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
            update_job(spec, model_process={"pid": child.pid, "birth": child_birth}, parent_death_signal="SIGTERM")
            start = time.monotonic(); stop_reason = None
            while child.poll() is None:
                if Path(spec["cancel_path"]).exists():
                    stop_reason = "cancelled"
                if time.monotonic() - start > campaign["max_wall_s"]:
                    stop_reason = "wall_limit"
                total = adapter().tree_bytes(work, exclude=(Path(work) / "runtime",))
                ext = Path(spec["external_work"])
                if ext.exists(): total += adapter().tree_bytes(ext)
                if total > campaign["max_output_bytes"]:
                    stop_reason = "output_limit"
                if stop_reason:
                    Path(spec["cancel_path"]).touch(exist_ok=True)
                    if spec["prepared"]["engine"] == "comsalt_matlab":
                        # Windows supervisor gets its own cancellation file;
                        # give it time to reap MATLAB before its Linux caller.
                        try: child.wait(timeout=40)
                        except subprocess.TimeoutExpired: pass
                    if child.poll() is None:
                        os.killpg(child.pid, signal.SIGTERM)
                        try: child.wait(timeout=campaign["cleanup_wall_s"])
                        except subprocess.TimeoutExpired: os.killpg(child.pid, signal.SIGKILL)
                    break
                time.sleep(.5)
            code = child.wait()
        result_path = Path(work) / "result.json"
        result = json.loads(result_path.read_text()) if result_path.exists() and result_path.stat().st_size <= 2_097_152 else {}
        report_path = Path(work) / "report.json"
        pending = windows_work_pending(spec)
        usable = not pending and not stop_reason and code == 0 and result.get("usable") is True and report_path.is_file()
        report_id = None
        if report_path.is_file() and report_path.stat().st_size <= 16_777_216:
            data = report_path.read_bytes(); report_id = hashlib.sha256(data).hexdigest()
            blob = Path(spec["library"]) / "blobs" / report_id
            if not blob.exists():
                with blob.open("xb") as output: output.write(data)
            report = json.loads(data)
            record = {"id": report_id, "name": spec["prepared"]["engine"] + " " + spec["job_id"][:8], "report_sha256": report_id,
                      "bytes": len(data), "created_at": now(), "status": "usable" if usable else "incomplete",
                      "usable": usable, "engine": spec["prepared"]["engine"], "native_supported": result.get("native_supported") is True,
                      "reason": result.get("application_reason"),
                      "request_fingerprint": spec["prepared"]["fingerprint"], "job_id": spec["job_id"], "schema": report.get("schema"),
                      "source_versions": spec["prepared"]["fitting_sources"], "grains": spec["prepared"]["grains"],
                      "coefficient_c": report.get("coefficient_c"), "impact_threshold_m_s": report.get("impact_threshold_m_s"),
                      "turbulence": spec["prepared"].get("turbulence"), "seed": spec["prepared"].get("seed")}
            with sqlite3.connect(spec["database"], timeout=15) as db:
                db.execute("INSERT OR IGNORE INTO records VALUES(?,?,?)", ("calibration", report_id, json.dumps(record)))
        value = update_job(spec, status="cancelling" if pending else "completed" if usable else "cancelled" if stop_reason == "cancelled" else "failed",
                           usable=usable, report_id=report_id, finished_at=now(), exit_code=code, reaped=True,
                           reason=stop_reason or result.get("reason") or (None if usable else "Campaign did not publish a usable report; retained evidence is available."),
                           elapsed_s=time.monotonic() - start, restart_supported=False,
                           restart_reason="Completed native arm evidence is retained; physical solver continuation is not exposed by this offline calibration adapter.")
        with sqlite3.connect(spec["database"], timeout=15) as db:
            db.execute("INSERT OR IGNORE INTO records VALUES(?,?,?)", ("calibration_attempt", spec["job_id"], json.dumps(value)))
        return value
    except BaseException as exc:
        if child is not None and child.poll() is None:
            Path(spec["cancel_path"]).touch(exist_ok=True)
            if spec["prepared"]["engine"] == "comsalt_matlab":
                try: child.wait(timeout=40)
                except subprocess.TimeoutExpired: pass
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try: child.wait(timeout=campaign["cleanup_wall_s"])
            except subprocess.TimeoutExpired: os.killpg(child.pid, signal.SIGKILL); child.wait()
        pending = windows_work_pending(spec)
        update_job(spec, status="cancelling" if pending else "failed", reason=f"{type(exc).__name__}: {exc}" + ("; owned Windows exit is not confirmed, duplicate work remains blocked" if pending else ""), finished_at=now(), reaped=child is None or child.poll() is not None)
        raise


def main():
    mode, request, output = sys.argv[1:]
    spec = json.loads(Path(request).read_text()); work = Path(request).parent
    try:
        if mode == "describe": result = describe(spec)
        elif mode == "plan": result = pure_plan(spec, work)
        elif mode == "bundle": result = build_bundle(spec, work)
        elif mode == "execute": result = execute(spec, work)
        elif mode == "campaign":
            def terminate_campaign(_signal, _frame):
                # Ensures the owned MATLAB caller's finally runs on parent
                # death or cancellation of this Python campaign process.
                raise SystemExit("Campaign owner stopped")
            signal.signal(signal.SIGTERM, terminate_campaign)
            result = native_campaign(spec, work) if spec["prepared"]["engine"] == "maple_coupled" else standalone_campaign(spec, work)
        else: raise ValueError("Unknown calibration worker operation.")
        write_json(output, result)
        return 0
    except Exception as exc:
        write_json(output, {"error": f"{type(exc).__name__}: {exc}", "reason": f"{type(exc).__name__}: {exc}", "usable": False})
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
