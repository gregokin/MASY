"""Isolated native authoring operations. Never advances wind, water or growth."""
from __future__ import annotations

import dataclasses
import json
import math
import os
from pathlib import Path
import sys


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
    if value is None or type(value) in (str, int, bool):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return str(value)


def dispatch(request):
    import yaml
    import numpy as np
    for name, source in request["sources"].items():
        sys.path.insert(0, source["path"])
    import maple
    origin = Path(maple.__file__).resolve()
    if not origin.is_relative_to(Path(request["sources"]["maple"]["path"]).resolve()):
        raise ValueError("Unexpected MAPLE module origin")
    from maple.experiment.schema import resolve_case_package
    operation, limits = request["operation"], request["limits"]
    if operation == "capabilities":
        from maple.core.parameters.reduced_detachment import resolve_reduced_detachment, validate_reduced_detachment
        try:
            spec = resolve_reduced_detachment(dict(parameter_source="manual", coefficient_c=1., impact_threshold_m_s=.2, activation_policy="impact_only"))
            validate_reduced_detachment(spec)
            manual, reason = True, "Native prescribed reduced-parameter schema validates."
        except (ValueError, TypeError) as exc:
            manual, reason = False, str(exc)
        return {"manual_parameters": manual, "native_validation": True, "details": [reason], "module_origin": str(origin)}
    if operation == "report":
        from maple.experiment.apply_calibration import load_calibration_report
        try:
            report = load_calibration_report(request["report_path"])
            return {"native_supported": True, "status": "native-report-validated", "family_id": report.calibration_id,
                    "coefficient_c": report.coefficient_c, "impact_threshold_m_s": report.impact_threshold_m_s,
                    "report_schema": report.schema, "reason": "Native report reader accepted; target-case applicability is checked separately."}
        except Exception as exc:
            return {"native_supported": False, "status": "retained-unverified", "reason": str(exc)}
    path = Path(request["case_path"])
    files = {n: yaml.safe_load((path / n).read_text()) or {} for n in ("case.yaml", "model.yaml", "wind.yaml", "water.yaml", "leaf.yaml") if (path / n).exists()}
    if operation in ("calibration_preview", "calibration_apply"):
        from maple.experiment.apply_calibration import apply_calibration
        try:
            outcome = apply_calibration(request["report_path"], path, dry_run=operation == "calibration_preview")
            return {"compatible": True, "changes": [{"path": c.path, "old": None if c.added else safe(c.old), "new": None if c.removed else safe(c.new), "added": c.added, "removed": c.removed} for c in outcome.changes],
                    "notes": list(outcome.notes), "message": outcome.policy_statement, "already_applied": outcome.already_applied,
                    "candidate_text": outcome.candidate_text}
        except Exception as exc:
            return {"compatible": False, "changes": [], "message": str(exc)}
    findings, native, resolved, package = [], {}, {}, None
    def finding(severity, field, message):
        findings.append(dict(severity=severity, field=field, message=message))
    try:
        # This is the actual public native, pure resolver, not compilation.
        package = resolve_case_package(path)
        from maple.core.parameters import config_to_dict
        resolved = safe(config_to_dict(package.config))
        native["maple"] = {"status": "validated", "scope": "native case/schema resolution; no compiled bed or run qualification", "module_origin": str(origin)}
    except Exception as exc:
        native["maple"] = {"status": "refused", "message": str(exc)}
        finding("error", "case.yaml", str(exc))
    mode = request["mode"]
    water_on, growth = mode != "maple", mode in ("syrup_leaf", "msl")
    case_raw = files.get("case.yaml", {})
    vegetation = case_raw.get("vegetation", {})
    if mode == "maple_syrup" and vegetation.get("source", "none") != "none":
        finding("error", "case.yaml.vegetation", "MAPLE–SYRUP mode has no plants. Existing plant inputs were preserved; choose a compatible mode or explicitly edit them.")
    if growth and not case_raw.get("location", {}).get("latitude_deg") is not None:
        finding("error", "case.yaml.location.latitude_deg", "Growing-plant cases require explicit MAPLE case latitude.")
    water = files.get("water.yaml", {})
    layers = None
    if water_on:
        try:
            import maple_syrup
            if not Path(maple_syrup.__file__).resolve().is_relative_to(Path(request["sources"]["syrup"]["path"]).resolve()):
                raise ValueError("Unexpected SYRUP module origin")
            from maple_syrup import subsurface as ss
            if set(water) - {"soil_layers", "initial_theta", "profile"}:
                raise ValueError("water.yaml supports native soil_layers, initial_theta and profile; additional hydraulic case authoring requires an owning adapter.")
            profile = water.get("profile", "layered_subsurface")
            if profile != "layered_subsurface":
                raise ValueError("Select layered_subsurface for this authoring adapter. Other native hydraulic profiles require their explicit schema adapter; inputs remain saved.")
            layers = ss.soil_layers(**water.get("soil_layers", {}))
            column = ss.prepare_column(layers, np.ones(1, dtype=bool), 1., backend="numpy", available_bytes_fn=lambda: limits["native_memory_bytes"])
            ss.uniform_state(column, water.get("initial_theta", []))
            native["syrup"] = {"status": "validated", "scope": "native layer constructor and one-cell initial-moisture validation; no hydraulic event or combined profile qualification"}
        except Exception as exc:
            native["syrup"] = {"status": "refused", "message": str(exc)}
            finding("error", "water.yaml", str(exc))
    else:
        native["syrup"] = {"status": "inactive", "scope": "Stored water inputs are preserved."}
    if growth:
        try:
            import leaf
            if not Path(leaf.__file__).resolve().is_relative_to(Path(request["sources"]["leaf"]["path"]).resolve()):
                raise ValueError("Unexpected LEAF module origin")
            from leaf import traits, initialization
            biological = files.get("leaf.yaml", {})
            if set(biological) - {"species_catalog", "population"}:
                raise ValueError("leaf.yaml accepts native species_catalog and population generation configuration.")
            catalog = traits.SpeciesCatalog(biological.get("species_catalog", {}))
            pop = initialization.validate_generation_config(biological.get("population", {}), catalog)
            if layers is None or catalog.root_layers != len(layers.thickness_m):
                raise ValueError("LEAF root_layers must match the validated SYRUP layer count.")
            native["leaf"] = {"status": "validated", "catalog_hash": catalog.hash, "scope": "native catalog and generation-config validation; no population generation or growth"}
            # Native generation config owns its geometry; it must agree with
            # the shared MAPLE frame, not be silently resized by the GUI.
            if package:
                g, d = package.config.geometry, pop["domain"]
                if (d.nx != g.nx or d.ny != g.ny or d.dx_m != g.dx_m or d.dy_m != g.dy_m
                        or d.origin_x_m != 0 or d.origin_y_m != 0
                        or tuple(d.periodic) != (g.boundary_x.kind.value == "periodic", g.boundary_y.kind.value == "periodic")):
                    raise ValueError("LEAF population domain, origin and periodic axes must match the shared MAPLE geometry exactly.")
                if hasattr(d, "to_dict"):
                    domain_record = d.to_dict()
                    native["leaf"]["domain"] = domain_record
            finding("warning", "leaf.yaml", "Design validation covers biological inputs; shared initial-population publication and execution qualification remain explicit run-profile checks.")
        except Exception as exc:
            native["leaf"] = {"status": "refused", "message": str(exc)}
            finding("error", "leaf.yaml", str(exc))
    else:
        native["leaf"] = {"status": "inactive", "scope": "No growth; native prescribed-plant treatment is retained."}
    if request["mode"] in ("maple_syrup", "msl"):
        finding("info", "model.yaml", "Persistent-water wind profiles use the explicit dry-wind approximation: water inventories are retained; moisture suppression is missing. Legacy profiles keep their own contracts.")
    validation = dict(valid=not any(f["severity"] == "error" for f in findings), findings=findings, native=native,
                      resolved_config=resolved, execution_ready=False)
    if operation == "validate":
        return validation
    if operation != "preview":
        raise ValueError("Unsupported native authoring operation")
    if package is None:
        return {"available": False, "reason": "Native MAPLE resolution must pass before terrain preview.", "findings": findings}
    g = package.config.geometry
    if g.nx * g.ny > limits["max_preview_cells"]:
        return {"available": False, "reason": "Grid exceeds the configured native preview-cell allowance. Raise the worker preview budget explicitly or import a bounded case.", "findings": findings}
    try:
        from maple.case_tools.generators.topography import build_elevation_field
        imported = None
        if package.topography.base == "imported":
            from maple.case_tools.importers.field import build_imported_field
            imported = build_imported_field(package.case_import.elevation, g, path, package.config.seed, label="import.elevation").values
        terrain = build_elevation_field(package.topography, g, package.config.seed, imported_base_m=imported).elevation_m
        stride = max(1, math.ceil(max(g.nx, g.ny) / limits["preview_side_samples"]))
        cols, rows = np.arange(0, g.nx, stride), np.arange(0, g.ny, stride)
        plants = vegetation.get("plants", []) if mode != "maple_syrup" else []
        return {"available": True, "nx": g.nx, "ny": g.ny, "dx_m": g.dx_m, "dy_m": g.dy_m, "stride": stride,
                "x_m": ((cols + .5) * g.dx_m).tolist(), "y_m": ((rows + .5) * g.dy_m).tolist(),
                "elevation_m": terrain[np.ix_(rows, cols)].tolist(), "plants": safe(plants),
                "soil_edges_m": safe(layers.depth_edges_m) if layers else [],
                "label": "Native initial terrain; sampled for display, row 0 south. Plant overlay shows explicitly authored objects only.", "findings": findings}
    except Exception as exc:
        return {"available": False, "reason": str(exc), "findings": findings}


def main():
    # -B stops writes, but not reads of an old source-tree .pyc. Route all
    # bytecode lookup to this disposable operation's own unused prefix.
    sys.pycache_prefix = str(Path.cwd() / "isolated-pycache")
    request = json.loads(Path(sys.argv[1]).read_text())
    limits = request["limits"]
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (limits["native_memory_bytes"], limits["native_memory_bytes"]))
        resource.setrlimit(resource.RLIMIT_FSIZE, (limits["max_native_result_bytes"], limits["max_native_result_bytes"]))
    except (ImportError, ValueError, OSError):
        # Failure to enforce is truthful refusal; no hidden unbounded fallback.
        result = {"error": "Native child memory/output enforcement is unavailable on this worker platform."}
    else:
        try:
            result = dispatch(request)
        except Exception as exc:
            result = {"error": f"{type(exc).__name__}: {exc}"}
    result["native_environment"] = {name: getattr(sys.modules.get(name), "__version__", None) for name in ("numpy", "yaml", "maple", "maple_syrup", "leaf")}
    Path(sys.argv[2]).write_text(json.dumps(safe(result), allow_nan=False))


if __name__ == "__main__":
    main()
