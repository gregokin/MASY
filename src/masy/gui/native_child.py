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


def native_error_fields(message):
    """Locate actual named fields in native error text, without evaluating rules."""
    import re
    case_roots = {"run_name", "seed", "geometry", "grain_classes", "topography", "grain_mixture",
                  "stratigraphy", "vegetation", "fixed_base", "location", "import", "domain", "requested_diagnostics"}
    model_roots = {"time_and_forcing", "numerics", "execution", "outputs_and_diagnostics", "topographic_commit",
                   "topographic_wind", "aeolian_process_mode", "detachment_source", "reduced_detachment",
                   "fluid_threshold", "aerodynamic_detachment", "prescribed_detachment", "particle_transport",
                   "wind_grain_feedback", "surface_creep", "avalanching", "water_coupling", "transport_accuracy",
                   "impact_rebound_splash", "process_scheduler", "stationary_continuation", "dormancy",
                   "physical_window_admission", "flow_separation", "vegetation_wake", "prescribed_external_shear",
                   "comsalt_mean_profile", "comsalt_numerics", "comsalt_diagnostics"}
    roots = case_roots | model_roots | {"wind_forcing", "regional_slope"}
    pattern = r"\b(" + "|".join(sorted(roots, key=lambda s: (-len(s), s))) + r")(?![A-Za-z0-9_])((?:\[\d+\]|\.[A-Za-z_]\w*)*)"
    fields = []
    for match in re.finditer(pattern, message):
        root, tail = match.groups()
        if not tail and match.start() > 4 and not message[match.end():].lstrip().startswith(":"):
            # A word in prose or an allowed-key list is not an offending field.
            continue
        owner = ("slope.yaml" if root == "regional_slope" else "wind.yaml" if root == "wind_forcing"
                 else "case.yaml" if root in case_roots else "model.yaml")
        path = re.sub(r"\[(\d+)\]", r".\1", root + tail)
        if root == "geometry" and not tail:
            # Some native messages say `geometry: nx ...` rather than dotted keys.
            part = message[match.end():]
            key = re.search(r"\b(nx|ny|dx_m|dy_m|voxel_dz_m|boundary_x|boundary_y)\b", part)
            if key:
                path += "." + key.group(1)
        fields.append(owner + "." + path)
    if not fields:
        aliases = {"nx": "case.yaml.geometry.nx", "ny": "case.yaml.geometry.ny",
                   "shear_velocity_m_s": "wind.yaml.wind_forcing.blocks",
                   "direction_deg": "wind.yaml.wind_forcing.blocks", "duration_s": "wind.yaml.wind_forcing.blocks"}
        for key, field in aliases.items():
            if re.search(r"\b" + key + r"\b", message):
                fields.append(field)
    return list(dict.fromkeys(fields))[:8]


def explained_finding(severity, field, message):
    """Explain an actual native refusal; never infer or relax acceptance rules."""
    import re
    out = dict(severity=severity, field=field, message=message)
    if severity != "error":
        return out
    out["blocking_for"] = ["case_validation"]
    if field == "case.yaml":
        out["blocking_for"].append("terrain_preview")
        located = native_error_fields(message)
        if located:
            out["field"] = located[0]
            if len(located) > 1:
                out["related_fields"] = located[1:]
    if "fixed_base.planar" in message and "periodic" in message:
        axes = list(dict.fromkeys(re.findall(r"boundary_([xy])", message))) or ["y"]
        axis_text = " and ".join(axis.upper() for axis in axes)
        out.update(field="case.yaml.fixed_base.planar", related_fields=[
            *[f"case.yaml.geometry.boundary_{axis}" for axis in axes], "case.yaml.fixed_base.planar.angle_deg",
            "case.yaml.fixed_base.planar.upslope_azimuth_deg"],
            explanation=f"The hard-bed plane changes height along {axis_text}, where periodic transport wraps opposite edges together. This MAPLE version refuses that combination.",
            suggestions=[f"Review the {axis_text} transport boundaries and the hard-bed slope controls together.",
                         "A finite nonperiodic domain can use Prescribed boundaries with their required inflow settings.",
                         "Keeping a sloping plane with periodic transport requires compatible native MAPLE detrending support; Closed surface edges control a different process."])
        if "aerodynamic detrending" in message or planar_periodic_metadata().get("available") is True:
            out["related_fields"] = list(dict.fromkeys([*out["related_fields"],
                "slope.yaml.regional_slope", *native_error_fields(message)]))
            out.update(explanation="The physical hard-bed plane is nonperiodic; MAPLE requires the complete explicit aerodynamic reference settings named in this refusal before admitting periodic sediment transport.",
                       suggestions=["In Terrain → Aerodynamic reference, review the native requirements and explicitly apply planar periodic detrending, then validate again.",
                                    "The reference changes wind sampling only; the physical bed, sediment cover and world surface keep their slope.",
                                    "Closed surface redistribution, open aerodynamic support, sediment transport boundaries and SYRUP water outlets remain separate settings."])
    elif "sediment thickness" in message and ("negative" in message or "nonnegative" in message):
        out.update(field="case.yaml.topography", related_fields=["case.yaml.fixed_base.sediment_input",
            "case.yaml.topography.nz", "case.yaml.geometry.voxel_dz_m"],
            explanation="The authored surface leaves negative sediment thickness above the hard bed; MAPLE refuses it without clipping or shifting the bed.",
            suggestions=["Read the native minimum, cell and cover-baseline details below, then review the surface relief and sediment input convention.",
                         "With thickness input, the hard-bed datum shifts the base and world surface together; raising it does not add cover."])
    elif field.startswith("water.yaml"):
        match = re.search(r"\b(depth_edges_m|theta_residual|theta_field_capacity|theta_saturation|theta_evaporation_stress|diffusivity_m2_s|interface_conductivity_m_s|diffusion_coefficient|diffusion_mode|bottom_drainage)\b", message)
        if match:
            out["field"] = "water.yaml.soil_layers." + match.group(1)
        if "theta_by_layer" in message or "initial_theta" in message:
            out.update(field="water.yaml.initial_theta", explanation="Starting water needs one numeric volumetric moisture fraction per soil layer, between zero and that layer's saturation.",
                       suggestions=["Review the layer values under Soil & water → Starting water."])
        elif "depth_edges_m" in message:
            out.update(explanation="Soil layer boundaries are depths below the surface in metres: start with 0, then enter increasing bottom depths; two boundaries define one layer.",
                       suggestions=["Enter the boundary depths in Soil & water → Soil layers, or apply a soil profile."])
        else:
            out.update(explanation="The water model could not construct the configured soil profile or its initial moisture.",
                       suggestions=["Review the highlighted Soil & water value and the other reported soil errors."])
    elif field.startswith("leaf.yaml") and "population domain" in message:
        out.update(field="leaf.yaml.population.domain", related_fields=["case.yaml.geometry"],
                   explanation="The plant-generation recipe uses a different grid, origin or boundary layout from the shared MAPLE landscape.",
                   suggestions=["In Grid, choose Match plant layout to grid to update the recipe; regenerate an existing plant layout explicitly afterward."])
    elif field.startswith("leaf.yaml") and "root_layers" in message:
        out.update(field="leaf.yaml.species_catalog.root_layers", related_fields=["water.yaml.soil_layers.depth_edges_m"],
                   explanation="The species' root-fraction layers must use the same layer count as the soil profile.",
                   suggestions=["Review soil boundaries and the species root profile together; changing only the count does not define new root fractions."])
    elif field.startswith("leaf.yaml") and "species catalog" in message:
        out.update(field="leaf.yaml.species_catalog", explanation="Growing plants need a complete species catalog with the native LEAF schema and traits.",
                   suggestions=["Review the species catalog in Plants; new cases include a starting catalog."])
    elif "latitude" in message.lower():
        out.update(field="case.yaml.location.latitude_deg", explanation=("Growing plants require an explicit case latitude in degrees, north positive and south negative."
                   if message.startswith("Growing-plant cases require") else "Case latitude must be a finite number from −90 to +90 degrees, with north positive and south negative."),
                   suggestions=["Enter latitude in the case settings and validate the current draft again."])
    return out


# Narrow, source-version-aware adapter: authoring field -> owning native
# definition. Values are READ from the committed snapshot at call time; a
# missing definition is reported as an explicit gap, never replaced by a
# remembered list.
CHOICE_SOURCES = [
    ("slope.yaml", "regional_slope.terrain.source", "maple.core.parameters.regional_slope", "VALID_TERRAIN_SOURCES", "set"),
    ("slope.yaml", "regional_slope.terrain.fit_region", "maple.core.parameters.regional_slope", "VALID_FIT_REGIONS", "set"),
    ("slope.yaml", "regional_slope.regional_wind.method", "maple.core.parameters.regional_slope", "VALID_REGIONAL_WIND_METHODS", "set"),
    ("slope.yaml", "regional_slope.runtime.padding_method", "maple.core.parameters.regional_slope", "VALID_PADDING_METHODS", "set"),
    ("slope.yaml", "regional_slope.runtime.aerodynamic_reference", "maple.core.parameters.regional_slope", "VALID_AERODYNAMIC_REFERENCES", "set"),
    ("slope.yaml", "regional_slope.runtime.physical_edge_policy", "maple.core.parameters.regional_slope", "VALID_PHYSICAL_EDGE_POLICIES", "set"),
    ("case.yaml", "fixed_base.sediment_input", "maple.core.parameters.fixed_base", "FIXED_BASE_SEDIMENT_INPUTS", "ordered"),
    ("case.yaml", "fixed_base.elevation_m.builder", "maple.core.parameters.fixed_base", "_ALLOWED_ELEVATION_BUILDERS", "ordered"),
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
    ("model.yaml", "reduced_detachment.activation_policy", "maple.core.parameters.reduced_detachment", "_VALID_ACTIVATION_POLICIES", "set"),
    ("model.yaml", "fluid_threshold.law", "maple.core.parameters.fluid_threshold", "_VALID_THRESHOLD_LAWS", "set"),
    ("model.yaml", "fluid_threshold.bulk_mixture_rule", "maple.core.parameters.fluid_threshold", "_VALID_BULK_MIXTURE_RULES", "set"),
    ("model.yaml", "fluid_threshold.modifiers.moisture_law", "maple.core.parameters.fluid_threshold", "_VALID_MOISTURE_LAWS", "set"),
    ("model.yaml", "particle_transport.routing_model", "maple.core.parameters.particle_transport", "_VALID_ROUTING_MODELS", "set"),
    ("model.yaml", "particle_transport.hop_distance_distribution", "maple.core.parameters.particle_transport", "_VALID_HOP_DISTRIBUTIONS", "set"),
]
SCHEMA_SOURCES = [
    ("slope.yaml", "regional_slope", "maple.core.parameters.regional_slope", "RegionalSlopeSpec"),
    ("case.yaml", "fixed_base", "maple.core.parameters.fixed_base", "FixedBaseSpec"),
    ("case.yaml", "fixed_base.planar", "maple.core.parameters.fixed_base", "FixedBasePlanarSpec"),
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
    # Selector defaults (e.g. the current native process-mode default) are
    # read from these dataclasses so an unset choice shows its effective
    # native value; nothing here authors that value.
    ("model.yaml", "aeolian_process_mode", "maple.core.parameters.aeolian_process_mode", "AeolianProcessModeSpec"),
    ("model.yaml", "detachment_source", "maple.core.parameters.detachment_source", "DetachmentSourceSpec"),
    # The computed fluid threshold's actual native controls (no u*ft value
    # override exists natively, so none is offered).
    ("model.yaml", "fluid_threshold", "maple.core.parameters.fluid_threshold", "FluidThresholdSpec"),
    ("model.yaml", "aerodynamic_detachment", "maple.core.parameters.aerodynamic_detachment", "AerodynamicDetachmentSpec"),
    ("model.yaml", "particle_transport", "maple.core.parameters.particle_transport", "ParticleTransportSpec"),
]

# Minimal raw configuration used only to PROBE what the production resolver
# (maple.core.parameters.resolve_config) gives an authored manual reduced
# block with no activation_policy key. Resolution only; nothing compiled,
# validated as a case or run. Geometry mirrors the GUI illustrative template.
ACTIVATION_PROBE = {
    "run_name": "msl-activation-default-probe", "seed": 0,
    "geometry": {"nx": 4, "ny": 4, "dx_m": .25, "dy_m": .25, "voxel_dz_m": .05,
                 "active_layer_thickness_m": .02, "boundary_x": "periodic", "boundary_y": "periodic"},
    "grain_classes": [{"class_id": "sand", "diameter_m": .00025, "particle_density_kg_m3": 2650., "is_aggregate": False}],
}
ACTIVATION_PROBE_BLOCK = {"parameter_source": "manual", "coefficient_c": 1., "impact_threshold_m_s": .2}


def reduced_activation_metadata():
    """Available reduced activation policies and the EFFECTIVE production
    default, read from the native snapshot. The production default is
    verified by running the native production resolver on an authored
    block without the key; if that probe fails the default is reported as
    unverified (never guessed)."""
    import importlib
    rd = importlib.import_module("maple.core.parameters.reduced_detachment")
    declared = sorted(rd._VALID_ACTIVATION_POLICIES)
    if not declared or not all(isinstance(p, str) for p in declared):
        raise TypeError("native activation policies are not strings")
    policies, refused = [], {}
    for policy in declared:
        try:
            rd.validate_reduced_detachment(rd.resolve_reduced_detachment(dict(ACTIVATION_PROBE_BLOCK, activation_policy=policy)))
            policies.append(policy)
        except (ValueError, TypeError) as exc:
            refused[policy] = str(exc)
    direct = rd.ReducedDetachmentSpec().activation_policy
    direct_resolved = rd.resolve_reduced_detachment(dict(ACTIVATION_PROBE_BLOCK)).activation_policy
    production, verified, reason = None, False, None
    try:
        params = importlib.import_module("maple.core.parameters")
        cfg = params.resolve_config(dict(ACTIVATION_PROBE, reduced_detachment=dict(ACTIVATION_PROBE_BLOCK)))
        production = cfg.reduced_detachment.activation_policy
        verified = isinstance(production, str) and production in policies
        if not verified:
            reason = f"production resolver returned {production!r}, not a validated native policy"
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
    record = {"available": bool(policies), "policies": policies,
              "production_default": production if verified else None, "production_default_verified": verified,
              "direct_construction_default": direct, "direct_resolver_default": direct_resolved,
              "declared_production_default": getattr(rd, "RESOLVED_DEFAULT_ACTIVATION_POLICY", None),
              "source": "maple.core.parameters.reduced_detachment._VALID_ACTIVATION_POLICIES; production default from "
                        "maple.core.parameters.resolve_config on an authored manual block without activation_policy",
              "scope": "Applies to an AUTHORED, configured reduced_detachment block resolved by the production resolver. "
                       "Direct dataclass/group-resolver construction keeps the direct default. An absent section stays unconfigured."}
    if refused:
        record["refused"] = refused
    if reason:
        record["production_default_reason"] = reason
    if not policies:
        record["reason"] = "no native activation policy validated"
    return record
MAX_SCHEMA_FIELDS = 400

# GUI-only display units. Each entry names a native field whose canonical
# unit is READ from the snapshot (field dimension -> maple.core.units
# CANONICAL_UNITS symbol). The conversion is offered only when that native
# unit is exactly the expected one; otherwise it is an explicit gap and the
# control keeps native units. Storage, YAML and API values stay native.
DISPLAY_UNITS = [
    # (file, schema path, field, expected native symbol, display symbol, decimal exponent shift native -> display)
    ("case.yaml", "grain_classes[]", "diameter_m", "m", "µm", 6),
    ("case.yaml", "grain_classes[]", "diameter_min_m", "m", "µm", 6),
    ("case.yaml", "grain_classes[]", "diameter_max_m", "m", "µm", 6),
]
DISPLAY_UNIT_CLASSES = {"grain_classes[]": ("maple.core.parameters.grain_classes", "GrainClass")}

# Cross-field wind rule, transcribed from the committed
# maple.core.parameters validation (detachment_source.mode == "reduced"
# requires aeolian_process_mode.mode == "detachment_transport_deposition" and
# a configured reduced_detachment block). Both values are checked against the
# live native choice sets; a drifted name is reported as a gap and not used.
# Presentation only: native validation remains authoritative.
WIND_RULES = [
    {"when": ("detachment_source.mode", "reduced"),
     "requires": ("aeolian_process_mode.mode", "detachment_transport_deposition"),
     "also": "a configured reduced_detachment block (saved calibration or manual parameter source)",
     "source": "maple.core.parameters (cross-field validation of detachment_source.mode == 'reduced')"},
]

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
# Mode-dependent requirements, transcribed from the committed native
# soil_layers docstring/validation. These parameters have a constructor
# default of None but no usable native value: the selected diffusion mode
# requires or refuses them. Every name and mode is checked against the live
# signature and DIFFUSION_MODES; any drift drops the rule and reports a gap.
SYRUP_MODE_RULES = {
    "selector": "diffusion_mode",
    "modes": {
        "constant": {"requires": ("diffusivity_m2_s",), "refuses": ("interface_conductivity_m_s", "diffusion_coefficient")},
        "tietjen_donor_depth": {"requires": ("interface_conductivity_m_s", "diffusion_coefficient"), "refuses": ("diffusivity_m2_s",)},
    },
}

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

# Presentation text verified against case_import.TRANSFORM_PARAMETER_SCHEMA
# and case_tools.transforms.empirical; only live registered names are emitted.
TRANSFORM_PARAMETER_HELP = {
    "row_start": "First included raster row, counted from zero.",
    "row_stop": "Row just after the last included raster row, counted from zero.",
    "col_start": "First included raster column, counted from zero.",
    "col_stop": "Column just after the last included raster column, counted from zero.",
    "offset_m": "Height offset added after removing the selected reference level, in metres.",
    "reference": "Choose the existing minimum, mean or maximum height to subtract before adding the offset.",
    "angle_deg": "Rotation angle in degrees about the raster centre.",
    "interpolation": "Choose how transformed grid cells sample values between source cells.",
    "power": "Distance exponent used to weight neighbouring cells during inverse-distance gap filling.",
    "search_radius_cells": "Neighbourhood search radius in cells for inverse-distance gap filling.",
    "max_iterations": "Maximum number of iterative gap-filling passes before reporting failure.",
    "residual_tolerance": "Numerical convergence tolerance for iterative gap filling.",
    "window_cells": "Side length in cells of the local neighbourhood used to identify spikes.",
    "deviation_threshold": "Local variability multiplier above which a cell is treated as a spike.",
    "max_slope_m_m": "Maximum local height gradient used by slope-based spike screening, in metres per metre.",
    "length_scale_m": "Physical length scale in metres of the Gaussian smoothing filter.",
    "factor_y": "Divide the current row count by this factor to obtain the target row count.",
    "factor_x": "Divide the current column count by this factor to obtain the target column count.",
    "target_ny": "Requested number of rows in the transformed raster.",
    "target_nx": "Requested number of columns in the transformed raster.",
    "constant_value": "Value assigned to added cells when constant padding is selected.",
    "relief_m": "Requested height variation in metres for synthetic padding.",
    "width_cells": "Width in cells of the edge bands used when periodicizing the raster.",
}
TRANSFORM_METHOD_HELP = {
    "detrend": "Remove the mean or fitted plane from the stored raster itself; this changes physical terrain rather than only the wind reference.",
    "gap_fill": "Choose how missing raster cells are filled from surrounding valid cells.",
    "despike": "Choose the local variability or slope rule used to replace raster spikes.",
    "pad": "Choose how values are generated outside the original raster edges.",
    "periodicize": "Choose how opposite raster edges are blended or extended for periodic support.",
}


def _type_name(tp):
    text = getattr(tp, "__name__", None) if isinstance(tp, type) else None
    return text or str(tp).replace("typing.", "")


def dataclass_field_help(cls):
    """Return owning-source field comments as a fallback for curated GUI help."""
    import ast
    import inspect
    import textwrap
    try:
        source = textwrap.dedent(inspect.getsource(cls))
        lines = source.splitlines()
        body = next(node for node in ast.parse(source).body if isinstance(node, ast.ClassDef)).body
    except (OSError, TypeError, SyntaxError, StopIteration):
        return {}
    out = {}
    for node in body:
        if not isinstance(node, ast.AnnAssign) or not isinstance(node.target, ast.Name):
            continue
        comments = []
        at = node.lineno - 2
        while at >= 0 and lines[at].lstrip().startswith("#"):
            comments.insert(0, lines[at].lstrip()[1:].lstrip(": ").strip())
            at -= 1
        suffix = lines[node.end_lineno - 1][node.end_col_offset:].lstrip()
        if suffix.startswith("#"):
            comments.append(suffix[1:].lstrip(": ").strip())
        if comments:
            out[node.target.id] = " ".join(comments)[:2000]
    return out


def literal_validator_choices(fn):
    """Read literal membership choices directly from an owning validator."""
    import ast
    import inspect
    import textwrap
    out = {}
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    except (OSError, TypeError, SyntaxError):
        return out
    for node in ast.walk(tree):
        if (isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.NotIn)
                and isinstance(node.left, ast.Attribute) and isinstance(node.left.value, ast.Name)
                and node.left.value.id == "spec" and isinstance(node.comparators[0], (ast.Tuple, ast.List, ast.Set))):
            try:
                values = ast.literal_eval(node.comparators[0])
            except (ValueError, TypeError):
                continue
            if values and all(isinstance(v, str) for v in values):
                out[node.left.attr] = list(values)
    return out


def describe_dataclass(cls, budget, depth=0):
    import typing
    try:
        hints = typing.get_type_hints(cls)
    except Exception:
        hints = {}
    out = {"type": cls.__qualname__, "module": cls.__module__, "fields": []}
    owning_help = dataclass_field_help(cls)
    for f in dataclasses.fields(cls):
        budget[0] += 1
        if budget[0] > MAX_SCHEMA_FIELDS:
            out["truncated"] = True
            break
        tp = hints.get(f.name, f.type)
        item = {"name": f.name, "type": _type_name(tp)}
        help_text = (f.metadata or {}).get("description") or owning_help.get(f.name)
        if isinstance(help_text, str) and help_text.strip():
            item["help"] = help_text.strip()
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
        if any(typing.get_origin(a) is dict for a in (tp, *typing.get_args(tp))):
            # A class-keyed mapping of dataclasses is not one dataclass object
            # or a list; preserve its keys through the generic object controls.
            out["fields"].append(item)
            continue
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


def display_units():
    """GUI display-unit mappings whose native unit is read from the snapshot.

    Returns (entries, gaps). A field whose native dimension/unit cannot be
    read, or differs from the expected native unit, gets no conversion.
    """
    import importlib
    entries, gaps = [], []
    try:
        canonical = importlib.import_module("maple.core.units").CANONICAL_UNITS
    except Exception as exc:
        return [], [{"file": d, "path": f"{p}.{n}", "source": "maple.core.units.CANONICAL_UNITS",
                     "reason": f"{type(exc).__name__}: {exc}; display conversion not offered"} for d, p, n, *_ in DISPLAY_UNITS]
    for document, path, name, expected, shown, shift in DISPLAY_UNITS:
        module, cls_name = DISPLAY_UNIT_CLASSES[path]
        source = f"{module}.{cls_name}.{name} dimension -> maple.core.units.CANONICAL_UNITS"
        try:
            cls = getattr(importlib.import_module(module), cls_name)
            field = {f.name: f for f in dataclasses.fields(cls)}[name]
            dimension = field.metadata.get("dimension") if field.metadata else None
            if dimension is None:
                raise ValueError("field carries no native dimension metadata")
            native = canonical[dimension].symbol
            if native != expected:
                raise ValueError(f"native unit is {native!r}, not {expected!r}")
            entries.append({"file": document, "path": path, "field": name, "native_unit": native, "display_unit": shown,
                            "decimal_shift": shift, "dimension": safe(getattr(dimension, "value", dimension)), "source": source,
                            "conversion": "Exact decimal-point shift of the typed or stored decimal text. Saved YAML, "
                                          "storage and API values remain in the native unit; unedited values are not rewritten."})
        except Exception as exc:
            gaps.append({"file": document, "path": f"{path}.{name}", "source": source,
                         "reason": f"{type(exc).__name__}: {exc}; display conversion not offered (native units shown)"})
    return entries, gaps


def wind_metadata():
    """Native wind selector defaults, resolved per-mode flags and transcribed
    cross-field rules (checked against the live choice sets). Returns
    (record_or_None, gaps)."""
    import importlib
    gaps = []
    apm = importlib.import_module("maple.core.parameters.aeolian_process_mode")
    ds = importlib.import_module("maple.core.parameters.detachment_source")
    valid = {"aeolian_process_mode.mode": set(apm._VALID_MODES), "detachment_source.mode": set(ds._VALID_MODES)}
    defaults = {"aeolian_process_mode.mode": apm.AeolianProcessModeSpec().mode,
                "detachment_source.mode": ds.DetachmentSourceSpec().mode}
    resolver = {"aeolian_process_mode.mode": apm.resolve_aeolian_process_mode({}).mode,
                "detachment_source.mode": ds.resolve_detachment_source({}).mode}
    for key, value in defaults.items():
        if resolver[key] != value:
            gaps.append({"file": "model.yaml", "path": key, "source": "native dataclass default vs resolver default",
                         "reason": f"dataclass default {value!r} differs from resolver default {resolver[key]!r}; the resolver value applies to absent keys"})
    flags = {}
    for mode in sorted(valid["aeolian_process_mode.mode"]):
        try:
            flags[mode] = safe(apm.resolve_process_mode_flags(apm.AeolianProcessModeSpec(mode=mode)))
        except Exception as exc:
            gaps.append({"file": "model.yaml", "path": f"aeolian_process_mode.mode={mode}", "source": "resolve_process_mode_flags",
                         "reason": f"{type(exc).__name__}: {exc}"})
    rules = []
    for rule in WIND_RULES:
        (wk, wv), (rk, rv) = rule["when"], rule["requires"]
        if wv in valid.get(wk, ()) and rv in valid.get(rk, ()):
            rules.append({"when": {"path": wk, "value": wv}, "requires": {"path": rk, "value": rv},
                          "also": rule["also"], "source": rule["source"]})
        else:
            gaps.append({"file": "model.yaml", "path": wk, "source": rule["source"],
                         "reason": "Transcribed wind rule names a value absent from the live native choices; not shown."})
    return {"defaults": resolver, "process_mode_flags": flags,
            "flags_source": "maple.core.parameters.aeolian_process_mode.resolve_process_mode_flags",
            "defaults_source": "resolve_aeolian_process_mode({}) / resolve_detachment_source({})",
            "rules": rules}, gaps


def syrup_mode_rules(signature, diffusion_modes):
    """Validated copy of SYRUP_MODE_RULES, or (None, reason) on any drift."""
    names = set(signature)
    modes = SYRUP_MODE_RULES["modes"]
    if SYRUP_MODE_RULES["selector"] not in names:
        return None, "selector parameter absent from the native signature"
    if set(modes) != set(diffusion_modes):
        return None, f"transcribed modes {sorted(modes)} differ from native DIFFUSION_MODES {list(diffusion_modes)}"
    missing = sorted({n for spec in modes.values() for n in (*spec["requires"], *spec["refuses"])} - names)
    if missing:
        return None, f"parameters {missing} absent from the native signature"
    return {"selector": SYRUP_MODE_RULES["selector"],
            "modes": {m: {"requires": list(s["requires"]), "refuses": list(s["refuses"])} for m, s in modes.items()},
            "source": "maple_syrup.subsurface.soil_layers docstring/validation (transcribed; names checked against the live signature)"}, None


def planar_periodic_metadata():
    """Expose the owning opt-in table, without transcribing acceptance rules."""
    source = "maple.core.parameters.fixed_base.PLANAR_PERIODIC_RAMP_REQUIRED_SETTINGS"
    margin = None
    try:
        from maple.core.parameters import fixed_base as fb
        from maple.core.parameters import regional_slope as rs
        margin = safe(getattr(rs, "DEFAULT_AERODYNAMIC_MARGIN_M", None))
        rows = []
        for field, value in fb.PLANAR_PERIODIC_RAMP_REQUIRED_SETTINGS:
            if field.startswith("regional_slope."):
                document = "slope.yaml"
            elif field.startswith("geometry."):
                document = "case.yaml"
            else:
                raise ValueError(f"No authoring control owner for native required field {field!r}")
            rows.append(dict(file=document, path=field.split("."), value=safe(value)))
        if not rows:
            raise ValueError("The native required-settings table is empty")
        return dict(available=True, admission_version=fb.PLANAR_PERIODIC_RAMP_ADMISSION_VERSION,
                    required_settings=rows, source=source, default_aerodynamic_margin_m=margin)
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        return dict(available=False, source=source, reason=f"{type(exc).__name__}: {exc}",
                    default_aerodynamic_margin_m=margin)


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
    try:
        pt = importlib.import_module("maple.core.parameters.particle_transport")
        for key, values in literal_validator_choices(pt.validate_particle_transport).items():
            choices.append({"file": "model.yaml", "path": "particle_transport." + key,
                            "choices": values, "source": "maple.core.parameters.particle_transport.validate_particle_transport literal membership"})
    except Exception as exc:
        gaps.append({"file": "model.yaml", "path": "particle_transport", "source": "validate_particle_transport",
                     "reason": f"{type(exc).__name__}: {exc}"})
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
                           "integer": [k for k in TRANSFORM_INTEGER_HINTS.get(step, ()) if k in known],
                           "help": {key: TRANSFORM_METHOD_HELP[step] if key == "method" else TRANSFORM_PARAMETER_HELP[key]
                                    for key in known if (key == "method" and step in TRANSFORM_METHOD_HELP)
                                    or key in TRANSFORM_PARAMETER_HELP}}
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
    units, unit_gaps = display_units()
    gaps.extend(unit_gaps)
    wind = None
    try:
        wind, wind_gaps = wind_metadata()
        gaps.extend(wind_gaps)
    except Exception as exc:
        gaps.append({"file": "model.yaml", "path": "aeolian_process_mode/detachment_source", "source": "maple.core.parameters",
                     "reason": f"{type(exc).__name__}: {exc}"})
    try:
        activation = reduced_activation_metadata()
    except Exception as exc:
        activation = {"available": False, "reason": f"{type(exc).__name__}: {exc}"}
    if not activation.get("available") or not activation.get("production_default_verified"):
        gaps.append({"file": "model.yaml", "path": "reduced_detachment.activation_policy",
                     "source": "maple.core.parameters.reduced_detachment / resolve_config",
                     "reason": activation.get("reason") or activation.get("production_default_reason") or "production default not verified"})
    if wind is not None:
        wind["reduced_activation"] = activation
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
                                       "'tietjen_donor_depth' requires both of those and refuses diffusivity_m2_s (native soil_layers).",
                     "defaults_scope": "Native constructor defaults remain authoritative for omitted values. New MSL cases "
                                       "and explicit profile resets author the documented editable starting inputs."}
            rules, reason = syrup_mode_rules(signature, syrup_choices.get("diffusion_mode", ()))
            if rules:
                syrup["mode_rules"] = rules
            else:
                gaps.append({"file": "water.yaml", "path": "soil_layers.diffusion_mode", "source": "SYRUP_MODE_RULES",
                             "reason": f"{reason}; mode-dependent requirement labels not shown."})
        except Exception as exc:
            gaps.append({"file": "water.yaml", "path": "soil_layers", "source": "maple_syrup.subsurface.soil_layers", "reason": f"{type(exc).__name__}: {exc}"})
    gaps.append({"file": "leaf.yaml", "path": "species_catalog/population", "source": "leaf.traits / leaf.initialization",
                 "reason": "No dataclass/schema metadata adapter for LEAF catalogue/population; fields are edited generically and validated natively."})
    gaps.append({"file": "model.yaml", "path": "(other native sections)", "source": "maple.core.parameters",
                 "reason": "Only the sections listed in this metadata have native choice/schema adapters; other sections are preserved and edited generically."})
    return {"choices": choices, "schemas": schemas, "topography_bases": bases, "transforms": transforms,
            "syrup_soil_layers": syrup, "display_units": units, "wind": wind, "gaps": gaps,
            "planar_periodic_ramp": planar_periodic_metadata(),
            "scope": "Authoring metadata only; no compilation, transport or cross-field validation. Native validation remains authoritative."}


def initial_surface(package, path, limits):
    """Bounded native initialization, before relaxation/voxelization.

    Follow the compiler's fixed-base/regional reference ordering using its
    owning functions. Footprint previews require a separate mask adapter.
    """
    from maple.case_tools.generators.topography import build_elevation_field
    from maple.case_tools.generators import fixed_base as fb
    g = package.config.geometry
    if g.nx * g.ny > limits["max_preview_cells"]:
        raise ValueError("Grid exceeds the configured native preview-cell allowance.")
    if package.domain.present:
        raise ValueError("Native footprint/masked terrain preview is not yet supported. Inputs remain preserved; no rectangular replacement is generated.")
    imported = None
    if package.topography.base == "imported":
        from maple.case_tools.importers.field import build_imported_field
        imported = build_imported_field(package.case_import.elevation, g, path, package.config.seed, label="import.elevation").values
    base = None
    if package.fixed_base.present:
        census = fb.fixed_base_compile_owner_census(g, package.fixed_base, regional_slope=package.regional_slope, case_dir=path)
        fb.admit_fixed_base_memory(census, context="MSL bounded authoring preview", available_memory_bytes_fn=lambda: limits["native_memory_bytes"])
    topo = build_elevation_field(package.topography, g, package.config.seed, imported_base_m=imported)
    thickness = topo.elevation_m
    if package.fixed_base.present:
        import inspect
        base_kwargs = {"case_dir": path}
        if "regional_slope" in inspect.signature(fb.build_fixed_base).parameters:
            base_kwargs["regional_slope"] = package.regional_slope
        base = fb.build_fixed_base(package.fixed_base, g, package.config.seed, **base_kwargs).state
        if package.fixed_base.sediment_input == "total_surface":
            thickness = fb.sediment_thickness_from_total_surface(thickness, base)
        elif hasattr(fb, "require_nonnegative_sediment_thickness"):
            fb.require_nonnegative_sediment_thickness(
                thickness, base,
                cover_baseline_m=(None if package.topography.base == "imported"
                                  else float(package.topography.reference_elevation_m(g))),
                nz=int(package.topography.nz), voxel_dz_m=float(g.voxel_dz_m),
                context="MSL initial preview: fixed base")
        if package.regional_slope.enabled:
            if fb.regional_fit_input_for_spec(package.regional_slope) == "total_initial_world_surface":
                fb.initialize_regional_slope_on_world_surface(package.regional_slope, base, thickness, topo.coordinates)
            else:
                base = fb.initialize_regional_slope_on_base(package.regional_slope, base, topo.coordinates).selected
        world = fb.world_surface_m(thickness, base)
    else:
        if package.regional_slope.enabled:
            from maple.case_tools.generators.regional_plane import initialize_regional_slope
            thickness = initialize_regional_slope(package.regional_slope, thickness, topo.coordinates).model_elevation_m
        world = thickness
    return world, base, thickness


def plant_overlay(vegetation, limit):
    obj = vegetation.objects
    if obj.n_plants > limit:
        raise ValueError("Plant overlay exceeds the configured max_generated_plants display allowance.")
    return [dict(x_m=float(obj.center_x_m[i]), y_m=float(obj.center_y_m[i]),
                 radius_m=float(max(obj.semi_major_m[i], obj.semi_minor_m[i])),
                 semi_major_m=float(obj.semi_major_m[i]), semi_minor_m=float(obj.semi_minor_m[i]),
                 orientation_deg=float(obj.orientation_deg[i]),
                 height_m=float(obj.height_m[i])) for i in range(obj.n_plants)]


def preview_data(package, world, base, thickness, limits, plants=()):
    import numpy as np
    g = package.config.geometry
    stride = max(1, math.ceil(max(g.nx, g.ny) / limits["preview_side_samples"]))
    cols, rows = np.arange(0, g.nx, stride), np.arange(0, g.ny, stride)
    sample = np.ix_(rows, cols)
    return dict(available=True, seed=safe(package.config.seed), nx=g.nx, ny=g.ny, dx_m=g.dx_m, dy_m=g.dy_m, stride=stride,
                x_m=((cols + .5) * g.dx_m).tolist(), y_m=((rows + .5) * g.dy_m).tolist(),
                elevation_m=world[sample].tolist(), sediment_thickness_m=thickness[sample].tolist(),
                fixed_base_m=base.elevation_m[sample].tolist() if base else None, plants=safe(plants), soil_edges_m=[],
                label="Native initial world surface, before relaxation/voxelization; row 0 south. Initial plant anchors are resolved only for this preview.")


def plant_catalog(path, files, selected=None):
    from leaf.traits import SpeciesCatalog
    if selected:
        return SpeciesCatalog.from_file(path / selected)
    biological = files.get("leaf.yaml", {})
    if biological.get("species_catalog"):
        return SpeciesCatalog(biological["species_catalog"])
    spec = files.get("case.yaml", {}).get("vegetation", {}).get("leaf", {}).get("species", {})
    if spec.get("path"):
        # Service references/staging already constrain this to source assets.
        return SpeciesCatalog.from_file(path / spec["path"])
    raise ValueError("Provide a native species catalog in leaf.yaml.species_catalog or select a species JSON source asset. No biological traits are supplied by MSL.")


def edge_buffer_supported(initialization):
    """True only when the committed LEAF generator advertises an edge_buffer
    configuration key. MSL never implements placement itself; Root maps the
    exact native field when LEAF provides it."""
    defaults = getattr(initialization, "DEFAULTS", None)
    keys = getattr(initialization, "TOP_KEYS", getattr(initialization, "GENERATION_CONFIG_KEYS", None))
    return bool((isinstance(defaults, dict) and "edge_buffer" in defaults)
                or (isinstance(keys, (tuple, list, set, frozenset)) and "edge_buffer" in keys))


def edge_buffer_config(config, supported):
    """Validate the GUI edge_buffer recipe key and return the config passed to
    native LEAF. Off with no native support preserves existing full-domain
    placement (the key is dropped); On without native support is refused."""
    if not isinstance(config, dict) or "edge_buffer" not in config:
        return config
    edge = config["edge_buffer"]
    if (not isinstance(edge, dict) or set(edge) != {"enabled", "distance_m"} or type(edge["enabled"]) is not bool
            or isinstance(edge["distance_m"], bool) or not isinstance(edge["distance_m"], (int, float))
            or not math.isfinite(edge["distance_m"]) or edge["distance_m"] < 0):
        raise ValueError("edge_buffer must be {enabled: true/false, distance_m: finite number >= 0 m}.")
    if supported:
        return config
    if edge["enabled"]:
        raise ValueError("The committed LEAF generator on this worker has no edge-buffer support. Turn Edge buffer off "
                         "(existing full-domain placement) or update LEAF; MSL does not place plants itself.")
    return {k: v for k, v in config.items() if k != "edge_buffer"}


def plant_design(request, package, path, files):
    import leaf
    if not Path(leaf.__file__).resolve().is_relative_to(Path(request["sources"]["leaf"]["path"]).resolve()):
        raise ValueError("Unexpected LEAF module origin")
    from leaf import initialization, state
    from maple.case_tools.importers.leaf_vegetation import leaf_domain, publish_leaf_vegetation
    payload = request.get("payload") or {}
    catalog = plant_catalog(path, files, payload.get("catalog_asset"))
    limits = request["limits"]
    if catalog.n_species > limits["max_generator_species"]:
        raise ValueError("Catalog exceeds the visible worker max_generator_species authoring allowance. Configure that budget explicitly; no species are silently dropped.")
    if request["operation"] == "plant_catalog":
        return {"species": list(catalog.species_ids), "catalog_hash": catalog.hash,
                "domain": leaf_domain(package.config.geometry).to_dict(),
                "config": files.get("leaf.yaml", {}).get("population", {}),
                "defaults": safe(initialization.DEFAULTS), "age_default": safe(initialization.DEFAULT_AGE_SPEC),
                "limits": safe(initialization.DEFAULT_LIMITS), "overlap_modes": list(initialization.OVERLAP_MODES),
                "gui_max_plants": limits["max_generated_plants"],
                "edge_buffer_supported": edge_buffer_supported(initialization)}
    config = edge_buffer_config(payload["config"], edge_buffer_supported(initialization))
    # Native domain and all scientific values are explicit. No silent resizing.
    resolved = initialization.validate_generation_config(config, catalog)
    if resolved["domain"].to_dict() != leaf_domain(package.config.geometry).to_dict():
        raise ValueError("Population domain must exactly match the MAPLE grid/boundaries; reopen the generator after changing the grid.")
    if resolved["limits"]["max_plants"] > limits["max_generated_plants"]:
        raise ValueError("Set the visible max_plants generation limit within the worker max_generated_plants allowance.")
    world, base, thickness = initial_surface(package, path, limits)
    pop, report = initialization.generate_population(catalog, config, surface=None)
    csv, companion = state.plant_files_text(pop, initial=True)
    preview_pop = pop.copy()
    preview_pop.resolve_establishment(world)
    published = publish_leaf_vegetation(preview_pop, catalog, package.config.geometry, world)
    preview = preview_data(package, world, base, thickness, limits, plant_overlay(published.vegetation, limits["max_generated_plants"]))
    return {"config": report["generation_config"], "report": safe(report), "preview": preview,
            "generated_text": {"plants.csv": csv, "plants.metadata.json": companion, "species.json": catalog.canonical_text()},
            "catalog": catalog.document, "anchors": "Unresolved SURFACE in saved CSV; resolved only in the display copy. No time or growth advanced."}


def water_case_admission(path, package, *, water_on, maple_commit=None):
    """Read-only owning file-case gates, separate from authoring/preview validity.

    No compilation, rasterization, plant removal, state conversion or transport.
    These preliminary checks never grant a runnable source/profile admission.
    """
    if not water_on:
        return {"status": "inactive", "findings": [], "execution_ready": False}
    try:
        from maple_syrup import native_case_profile as ncp
        profile = getattr(ncp, "CURRENT_TERRAIN_PROFILE_NAME", None)
        if maple_commit is not None:
            # Select only an owning, code-pinned profile for the actual verified
            # GUI source snapshot. A newer configured source must not inherit
            # an older source's preliminary eligibility label.
            profile = next((name for symbol in ("GRID_TERRAIN_PROFILE_NAME", "CURRENT_TERRAIN_PROFILE_NAME")
                            if isinstance(name := getattr(ncp, symbol, None), str)
                            and ncp._profile_pins(name)["commit"] == maple_commit), None)
        routes = getattr(ncp, "_FIXED_BASE_ROUTES_BY_PROFILE", {})
        if not isinstance(profile, str) or profile not in routes:
            return {"status": "unavailable", "findings": [], "execution_ready": False,
                    "reason": "The selected SYRUP source has no current file-case gate adapter."}
        checks = []
        def blocked(field, message, suggestion, related=()):
            checks.append({"severity": "error", "field": field, "message": str(message),
                           "blocking_for": ["water_case_setup"], "related_fields": list(related),
                           "explanation": "This blocks the current water case loader; case drafting and MAPLE terrain previews remain available.",
                           "suggestions": [suggestion]})
        try:
            ncp.inspect_headers(path, route="package", terrain=True)
        except (ncp.NativeCaseProfileError, ValueError, OSError) as exc:
            message = str(exc)
            fields = native_error_fields(message)
            if "imported elevation" in message:
                field = "case.yaml.import.elevation"
                suggestion = "Use an explicitly imported terrain asset for this loader; generated surfaces remain available for MAPLE authoring and previews."
                related = ("case.yaml.topography.base",)
            elif "bare/neutral vegetation" in message:
                field, related = "case.yaml.vegetation", ()
                suggestion = "The current loader starts from a bare bed; plants need the shared runtime adapter. Preserve plant inputs while designing the case."
            else:
                field, related = (fields[0] if fields else "case.yaml"), ()
                suggestion = "Review the named input and its native refusal before setting up a water run."
            blocked(field, message, suggestion, related)
        unavailable = None
        if package is not None:
            try:
                ncp._check_resolved_fixed_base_admission(package, profile, "MSL water case setup")
            except (ncp.NativeCaseProfileError, ValueError, OSError) as exc:
                blocked("case.yaml.fixed_base", str(exc),
                        "Review Terrain and transport boundaries; MAPLE wind detrending alone does not qualify this water case.",
                        ("case.yaml.geometry.boundary_x", "case.yaml.geometry.boundary_y", "slope.yaml.regional_slope"))
            except (ImportError, AttributeError, TypeError) as exc:
                unavailable = f"Fixed-base eligibility check unavailable: {type(exc).__name__}: {exc}"
        return {"status": "blocked" if checks else "unavailable" if unavailable else "inputs_checked" if package is not None else "pending_maple",
                "profile": profile, "findings": checks, "execution_ready": False,
                **({"reason": unavailable} if unavailable else {}),
                "scope": "Preliminary native file-case checks only; full native admission and execution qualification remain required."}
    except (ImportError, AttributeError, TypeError) as exc:
        return {"status": "unavailable", "findings": [], "execution_ready": False,
                "reason": f"Native file-case check unavailable: {type(exc).__name__}: {exc}"}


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
        try:
            activation = reduced_activation_metadata()
        except Exception as exc:
            activation = {"available": False, "reason": f"{type(exc).__name__}: {exc}"}
        return {"manual_parameters": manual, "native_validation": True, "details": [reason], "module_origin": str(origin),
                "reduced_activation": activation}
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
    if operation in ("plant_catalog", "plant_generate"):
        return plant_design(request, resolve_case_package(path), path, files)
    if operation in ("calibration_preview", "calibration_apply"):
        from maple.experiment.apply_calibration import apply_calibration
        try:
            outcome = apply_calibration(request["report_path"], path, dry_run=operation == "calibration_preview")
            return {"compatible": True, "changes": [{"path": c.path, "old": None if c.added else safe(c.old), "new": None if c.removed else safe(c.new), "added": c.added, "removed": c.removed} for c in outcome.changes],
                    "notes": list(outcome.notes), "message": outcome.policy_statement, "already_applied": outcome.already_applied,
                    "candidate_text": outcome.candidate_text}
        except Exception as exc:
            return {"compatible": False, "changes": [], "message": str(exc)}
    findings, native, resolved, package, admission = [], {}, {}, None, None
    def finding(severity, field, message):
        findings.append(explained_finding(severity, field, message))
    try:
        # This is the actual public native, pure resolver, not compilation.
        package = resolve_case_package(path)
        from maple.core.parameters import config_to_dict
        resolved = safe(config_to_dict(package.config))
        admission = safe(getattr(package, "fixed_base_admission", None))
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
        water_findings_start = len(findings)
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
            import inspect
            authored_layers = water.get("soil_layers", {})
            if not isinstance(authored_layers, dict):
                raise ValueError("soil_layers must be a mapping of soil-layer settings.")
            missing = [p.name for p in inspect.signature(ss.soil_layers).parameters.values()
                       if p.default is inspect.Parameter.empty
                       and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
                       and p.name not in authored_layers]
            if missing:
                for key in missing:
                    finding("error", "water.yaml.soil_layers." + key, f"Enter the required soil value {key} in Soil & water.")
                raise ValueError("Soil setup is missing required values: " + ", ".join(missing))
            layers = ss.soil_layers(**authored_layers)
            column = ss.prepare_column(layers, np.ones(1, dtype=bool), 1., backend="numpy", available_bytes_fn=lambda: limits["native_memory_bytes"])
            ss.uniform_state(column, water.get("initial_theta", []))
            native["syrup"] = {"status": "validated", "scope": "native layer constructor and one-cell initial-moisture validation; no hydraulic event or combined profile qualification"}
        except Exception as exc:
            native["syrup"] = {"status": "refused", "message": str(exc)}
            if len(findings) == water_findings_start:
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
            if layers is not None and catalog.root_layers != len(layers.thickness_m):
                raise ValueError("LEAF root_layers must match the validated SYRUP layer count.")
            native["leaf"] = {"status": "validated" if layers is not None else "pending_water_setup", "catalog_hash": catalog.hash,
                              "scope": "native catalog and generation-config validation; no population generation or growth"
                              + ("; root-layer agreement awaits a valid soil profile" if layers is None else "")}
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
    file_case = water_case_admission(path, package, water_on=water_on,
                                    maple_commit=request["sources"]["maple"]["identity"]["head"])
    validation = dict(valid=not any(f["severity"] == "error" for f in findings), findings=findings, native=native,
                      file_case_admission=file_case,
                      resolved_config=resolved, fixed_base_admission=admission, execution_ready=False)
    if operation == "validate":
        return validation
    if operation != "preview":
        raise ValueError("Unsupported native authoring operation")
    if package is None:
        cause = native.get("maple", {}).get("message", "Native MAPLE resolution must pass before terrain preview.")
        return {"available": False, "reason": cause, "findings": findings, "native": native, "fixed_base_admission": admission, "file_case_admission": file_case}
    g = package.config.geometry
    if g.nx * g.ny > limits["max_preview_cells"]:
        reason = "Grid exceeds the configured native preview-cell allowance. Raise the worker preview budget explicitly or import a bounded case."
        findings.append(dict(severity="error", field="case.yaml.geometry", message=reason, blocking_for=["terrain_preview"],
                             explanation=f"This grid has {g.nx * g.ny} cells; the preview allowance is {limits['max_preview_cells']} cells."))
        return {"available": False, "reason": reason, "findings": findings, "native": native, "fixed_base_admission": admission, "file_case_admission": file_case}
    try:
        terrain, base, thickness = initial_surface(package, path, limits)
        plants = vegetation.get("plants", []) if mode != "maple_syrup" else []
        if vegetation.get("leaf") and mode != "maple_syrup":
            from maple.case_tools.importers.leaf_vegetation import build_leaf_case_vegetation
            plants = plant_overlay(build_leaf_case_vegetation(package.vegetation.leaf, g, path, current_surface=terrain).vegetation, limits["max_generated_plants"])
        preview = preview_data(package, terrain, base, thickness, limits, plants)
        preview.update(soil_edges_m=safe(layers.depth_edges_m) if layers else [], findings=findings, native=native,
                       file_case_admission=file_case,
                       fixed_base_admission=admission)
        return preview
    except Exception as exc:
        item = explained_finding("error", "case.yaml", str(exc))
        if item["field"] == "case.yaml":
            item["field"] = "case.yaml.topography"
        findings.append(item)
        native["maple_terrain"] = {"status": "refused", "message": str(exc)}
        return {"available": False, "reason": str(exc), "findings": findings, "native": native, "fixed_base_admission": admission, "file_case_admission": file_case}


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
