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


# Narrow, source-version-aware adapter: authoring field -> owning native
# definition. Values are READ from the committed snapshot at call time; a
# missing definition is reported as an explicit gap, never replaced by a
# remembered list.
CHOICE_SOURCES = [
    ("case.yaml", "geometry.boundary_x", "maple.core.boundaries", "BoundaryKind", "enum"),
    ("case.yaml", "geometry.boundary_y", "maple.core.boundaries", "BoundaryKind", "enum"),
    ("case.yaml", "topography.base", "maple.core.parameters.case_initialization", "_VALID_TOPOGRAPHY_BASES", "set"),
    ("case.yaml", "topography.additional_bases[].base", "maple.core.parameters.case_initialization", "_TOPOGRAPHY_BASE_SECTION_NAMES", "set"),
    ("case.yaml", "vegetation.source", "maple.core.parameters.case_initialization", "_VALID_VEGETATION_SOURCES", "set"),
    ("case.yaml", "import.*.source.format", "maple.core.parameters.case_import", "VALID_IMPORT_FORMATS", "set"),
    ("case.yaml", "import.*.source.row_order", "maple.core.parameters.case_import", "VALID_ROW_ORDERS", "set"),
    ("case.yaml", "import.*.source.horizontal_units", "maple.core.parameters.case_import", "LENGTH_UNIT_FACTORS", "keys"),
    ("case.yaml", "import.domain.label", "maple.core.parameters.case_import", "VALID_EMPIRICAL_LABELS", "set"),
    # value_kind decides which native unit table applies (validate_imported_source).
    ("case.yaml", "import.*.source.value_kind", "maple.core.parameters.case_import", "_UNIT_TABLES", "keys"),
    ("case.yaml", "geometry.surface_edge_policy", "maple.core.parameters.geometry", "SURFACE_EDGE_POLICIES", "ordered"),
    ("model.yaml", "aeolian_process_mode.mode", "maple.core.parameters.aeolian_process_mode", "_VALID_MODES", "set"),
    ("model.yaml", "detachment_source.mode", "maple.core.parameters.detachment_source", "_VALID_MODES", "set"),
    ("model.yaml", "topographic_wind.model", "maple.core.parameters.topographic_wind", "_VALID_MODELS", "set"),
    ("model.yaml", "topographic_wind.filter.kind", "maple.core.parameters.topographic_wind", "_VALID_FILTER_KINDS", "set"),
    ("model.yaml", "topographic_wind.spectral.low_wavenumber_policy", "maple.core.parameters.topographic_wind", "_VALID_LOW_WAVENUMBER_POLICIES", "set"),
    ("model.yaml", "topographic_wind.update_policy.mode", "maple.core.parameters.topographic_wind", "_VALID_UPDATE_POLICY_MODES", "set"),
]
SCHEMA_SOURCES = [
    ("case.yaml", "geometry", "maple.core.parameters.geometry", "GeometrySpec"),
    ("case.yaml", "grain_classes[]", "maple.core.parameters.grain_classes", "GrainClass"),
    ("case.yaml", "topography", "maple.core.parameters.case_initialization", "TopographySpec"),
    ("case.yaml", "topography.perturbation", "maple.core.parameters.case_initialization", "RandomPerturbationSpec"),
    ("case.yaml", "topography.additional_bases[]", "maple.core.parameters.case_initialization", "SurfaceComponentSpec"),
    ("case.yaml", "grain_mixture", "maple.core.parameters.case_initialization", "GrainMixtureSpec"),
    ("case.yaml", "stratigraphy.layers[]", "maple.core.parameters.case_initialization", "StratigraphicLayerSpec"),
    ("case.yaml", "vegetation.plants[]", "maple.core.parameters.case_initialization", "PlantSpec"),
    ("case.yaml", "import.elevation", "maple.core.parameters.case_import", "ImportedFieldSpec"),
    ("case.yaml", "import.*.source", "maple.core.parameters.case_import", "ImportedSourceSpec"),
    ("case.yaml", "import.domain", "maple.core.parameters.case_import", "EmpiricalDomainSpec"),
    ("model.yaml", "topographic_wind", "maple.core.parameters.topographic_wind", "TopographicWindSpec"),
]
MAX_SCHEMA_FIELDS = 400

# SYRUP soil_layers value shapes, transcribed from the committed native
# source (maple_syrup.subsurface.soil_layers docstring and its use of
# _layer_array (length L), _interface_array (length L-1) and _real
# (scalar only)). Every name is checked against the live signature; a
# mismatch is reported as a gap instead of being trusted.
SYRUP_LAYER_SHAPES = {
    "theta_residual": "layer", "theta_field_capacity": "layer", "theta_saturation": "layer",
    "diffusivity_m2_s": "interface", "interface_conductivity_m_s": "interface",
    "theta_evaporation_stress": "scalar", "evaporation_factor": "scalar", "diffusion_coefficient": "scalar",
}
SYRUP_CHOICES = (("diffusion_mode", "DIFFUSION_MODES"), ("bottom_drainage", "BOTTOM_DRAINAGE_MODES"))

# Integer-only transform parameters: the keys passed to _need_int in
# maple.core.parameters.case_import.validate_transform_step. Hints only;
# native validation decides. Keys absent from the live schema are dropped.
TRANSFORM_INTEGER_HINTS = {
    "crop": ("row_start", "row_stop", "col_start", "col_stop"),
    "mark_core": ("row_start", "row_stop", "col_start", "col_stop"),
    "aggregate_conservative": ("target_ny", "target_nx"),
    "interpolate_refine": ("target_ny", "target_nx"),
    "pad": ("target_ny", "target_nx"),
    "periodicize": ("width_cells", "target_ny", "target_nx"),
    "gap_fill": ("search_radius_cells", "max_iterations"),
    "despike": ("window_cells",),
}


def _type_name(tp):
    text = getattr(tp, "__name__", None) if isinstance(tp, type) else None
    return text or str(tp).replace("typing.", "")


def describe_dataclass(cls, budget, depth=0):
    import typing
    try:
        hints = typing.get_type_hints(cls)
    except Exception:
        hints = {}
    out = {"type": cls.__qualname__, "module": cls.__module__, "fields": []}
    for f in dataclasses.fields(cls):
        budget[0] += 1
        if budget[0] > MAX_SCHEMA_FIELDS:
            out["truncated"] = True
            break
        tp = hints.get(f.name, f.type)
        item = {"name": f.name, "type": _type_name(tp)}
        if f.default is not dataclasses.MISSING:
            item.update(required=False, default=safe(getattr(f.default, "value", f.default)))
        elif f.default_factory is not dataclasses.MISSING:
            try:
                item.update(required=False, default=safe(f.default_factory()))
            except Exception as exc:
                # Never invent a default (e.g. None) for a factory that failed.
                item.update(required=False, default_unavailable=f"{type(exc).__name__}: {exc}")
        else:
            item["required"] = True
        if f.metadata and "dimension" in f.metadata:
            item["dimension"] = safe(getattr(f.metadata["dimension"], "value", f.metadata["dimension"]))
        args = [a for a in typing.get_args(tp) if a is not type(None)] or [tp]
        nested = next((a for a in args if dataclasses.is_dataclass(a) and isinstance(a, type)), None)
        if nested is None:
            for a in args:
                inner = next((b for b in typing.get_args(a) if dataclasses.is_dataclass(b) and isinstance(b, type)), None)
                if inner is not None:
                    nested, item["repeated"] = inner, True
                    break
        if nested is not None and depth < 3:
            item["schema"] = describe_dataclass(nested, budget, depth + 1)
        out["fields"].append(item)
    return out


def metadata(sources):
    """Authoring metadata read from the committed native snapshot only."""
    import importlib
    import inspect
    choices, schemas, gaps = [], [], []
    for document, path, module, name, kind in CHOICE_SOURCES:
        try:
            value = getattr(importlib.import_module(module), name)
            if kind == "enum":
                values = [m.value for m in value]
            elif kind in ("keys", "ordered"):
                values = list(value)
            else:
                values = sorted(value)
            if not all(isinstance(v, str) for v in values):
                raise TypeError("non-string native choice")
            choices.append({"file": document, "path": path, "choices": values, "source": f"{module}.{name}"})
        except Exception as exc:
            gaps.append({"file": document, "path": path, "source": f"{module}.{name}", "reason": f"{type(exc).__name__}: {exc}"})
    budget = [0]
    for document, path, module, name in SCHEMA_SOURCES:
        try:
            cls = getattr(importlib.import_module(module), name)
            schemas.append({"file": document, "path": path, "source": f"{module}.{name}", **describe_dataclass(cls, budget)})
        except Exception as exc:
            gaps.append({"file": document, "path": path, "source": f"{module}.{name}", "reason": f"{type(exc).__name__}: {exc}"})
    # Per-base parameter sections, resolved from the native TopographySpec
    # annotations rather than an authored list.
    bases = {}
    try:
        import typing
        ci = importlib.import_module("maple.core.parameters.case_initialization")
        hints = typing.get_type_hints(ci.TopographySpec)
        for section in ci._TOPOGRAPHY_BASE_SECTION_NAMES:
            cls = next(a for a in typing.get_args(hints[section]) if dataclasses.is_dataclass(a))
            bases[section] = {"source": f"{cls.__module__}.{cls.__qualname__}", **describe_dataclass(cls, budget)}
    except Exception as exc:
        gaps.append({"file": "case.yaml", "path": "topography.<base>", "source": "TopographySpec annotations", "reason": f"{type(exc).__name__}: {exc}"})
    transforms = None
    try:
        ci = importlib.import_module("maple.core.parameters.case_import")
        enums = {}
        for (step, key), values in ci._TRANSFORM_ENUMS.items():
            enums.setdefault(step, {})[key] = list(values)
        steps = {}
        for step, (req, opt) in ci.TRANSFORM_PARAMETER_SCHEMA.items():
            if step in ci.AUTOMATIC_TRANSFORMS:
                continue
            known = set(req) | set(opt)
            steps[step] = {"required": sorted(req), "optional": safe(opt), "choices": enums.get(step, {}),
                           "integer": [k for k in TRANSFORM_INTEGER_HINTS.get(step, ()) if k in known]}
        transforms = {"source": "maple.core.parameters.case_import.TRANSFORM_PARAMETER_SCHEMA",
                      "automatic": sorted(ci.AUTOMATIC_TRANSFORMS), "steps": steps,
                      "integer_source": "maple.core.parameters.case_import.validate_transform_step (_need_int keys)",
                      "forms": "Authored flat {name, key: value} and resolved {name, parameters: {...}} are both native; "
                               "parameters keys win (resolve_transform_step)."}
        # Unit names per value kind, read from the native kind -> table map.
        transforms["value_units_by_kind"] = {str(k): list(v) for k, v in ci._UNIT_TABLES.items()}
        transforms["value_units_source"] = "maple.core.parameters.case_import._UNIT_TABLES"
    except Exception as exc:
        gaps.append({"file": "case.yaml", "path": "import.*.transforms[]", "source": "case_import transform registry", "reason": f"{type(exc).__name__}: {exc}"})
    syrup = None
    if "syrup" in sources:
        try:
            from maple_syrup import subsurface as ss
            params = []
            signature = inspect.signature(ss.soil_layers).parameters
            for p in signature.values():
                entry = {"name": p.name, "required": p.default is inspect.Parameter.empty}
                if not entry["required"]:
                    entry["default"] = safe(p.default)
                if p.name in SYRUP_LAYER_SHAPES:
                    entry["shape"] = SYRUP_LAYER_SHAPES[p.name]
                params.append(entry)
            for name in sorted(set(SYRUP_LAYER_SHAPES) - set(signature)):
                gaps.append({"file": "water.yaml", "path": f"soil_layers.{name}", "source": "maple_syrup.subsurface.soil_layers",
                             "reason": "Shape adapter names a parameter absent from the native signature; not used."})
            syrup_choices = {}
            for key, const in SYRUP_CHOICES:
                try:
                    values = list(getattr(ss, const))
                    if not all(isinstance(v, str) for v in values):
                        raise TypeError("non-string native choice")
                    syrup_choices[key] = values
                    choices.append({"file": "water.yaml", "path": f"soil_layers.{key}", "choices": values,
                                    "source": f"maple_syrup.subsurface.{const}"})
                except Exception as exc:
                    gaps.append({"file": "water.yaml", "path": f"soil_layers.{key}", "source": f"maple_syrup.subsurface.{const}",
                                 "reason": f"{type(exc).__name__}: {exc}"})
            syrup = {"source": "maple_syrup.subsurface.soil_layers", "parameters": params, "choices": syrup_choices,
                     "shape_source": "maple_syrup.subsurface.soil_layers docstring; _layer_array (L), _interface_array (L-1), _real (scalar)",
                     "initial_theta": "maple_syrup.subsurface.uniform_state theta_by_layer (one value per layer)",
                     "diffusion_note": "diffusion_mode 'constant' requires diffusivity_m2_s and refuses interface_conductivity_m_s/diffusion_coefficient; "
                                       "'tietjen_donor_depth' requires both of those and refuses diffusivity_m2_s (native soil_layers)."}
        except Exception as exc:
            gaps.append({"file": "water.yaml", "path": "soil_layers", "source": "maple_syrup.subsurface.soil_layers", "reason": f"{type(exc).__name__}: {exc}"})
    gaps.append({"file": "leaf.yaml", "path": "species_catalog/population", "source": "leaf.traits / leaf.initialization",
                 "reason": "No dataclass/schema metadata adapter for LEAF catalogue/population; fields are edited generically and validated natively."})
    gaps.append({"file": "model.yaml", "path": "(other native sections)", "source": "maple.core.parameters",
                 "reason": "Only the sections listed in this metadata have native choice/schema adapters; other sections are preserved and edited generically."})
    return {"choices": choices, "schemas": schemas, "topography_bases": bases, "transforms": transforms,
            "syrup_soil_layers": syrup, "gaps": gaps,
            "scope": "Authoring metadata only; no compilation, transport or cross-field validation. Native validation remains authoritative."}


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
    if operation == "metadata":
        if "syrup" in request["sources"]:
            import maple_syrup
            if not Path(maple_syrup.__file__).resolve().is_relative_to(Path(request["sources"]["syrup"]["path"]).resolve()):
                raise ValueError("Unexpected SYRUP module origin")
        return metadata(request["sources"])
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
        # The seed the native resolver actually used for these submitted files.
        return {"available": True, "seed": safe(package.config.seed), "nx": g.nx, "ny": g.ny, "dx_m": g.dx_m, "dy_m": g.dy_m, "stride": stride,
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
