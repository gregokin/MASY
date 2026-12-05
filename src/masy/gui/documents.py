"""Bounded authoring helpers; scientific validation belongs to native models."""
from __future__ import annotations

import json
import math
from pathlib import PurePosixPath

import yaml

FILES = ("case.yaml", "model.yaml", "wind.yaml", "water.yaml", "leaf.yaml", "slope.yaml")
REQUIRED_FILES = FILES[:3]
MODES = [
    dict(id="maple", label="MAPLE", wind=True, water=False, plants="prescribed", growth=False),
    dict(id="syrup", label="SYRUP", wind=False, water=True, plants="prescribed", growth=False),
    dict(id="maple_syrup", label="MAPLE–SYRUP", wind=True, water=True, plants="none", growth=False),
    dict(id="syrup_leaf", label="SYRUP–LEAF", wind=False, water=True, plants="growing", growth=True),
    dict(id="msl", label="MAPLE–SYRUP–LEAF", wind=True, water=True, plants="growing", growth=True),
]


class GuiError(ValueError):
    def __init__(self, code, message, status=400):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def plain(value, depth=0, counter=None):
    if counter is None:
        counter = [0]
    counter[0] += 1
    if depth > 35 or counter[0] > 100_000:
        raise GuiError("document_complexity", "Document exceeds 35 nested levels or 100,000 values.")
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if type(value) is list:
        return [plain(v, depth + 1, counter) for v in value]
    if type(value) is dict and all(type(k) is str for k in value):
        return {k: plain(v, depth + 1, counter) for k, v in value.items()}
    raise GuiError("document_value", "Use finite numbers, strings, booleans, lists and string-keyed mappings only.")


class AuthoringLoader(yaml.SafeLoader):
    pass


def _mapping(loader, node):
    result = {}
    for key, value in node.value:
        k = loader.construct_object(key)
        if type(k) is not str or k in result:
            raise GuiError("yaml_key", f"YAML mapping keys must be unique strings: {k!r}")
        result[k] = loader.construct_object(value)
    return result


AuthoringLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def parse(text, label="document", max_bytes=2_097_152):
    if not isinstance(text, str) or len(text.encode()) > max_bytes:
        raise GuiError("document_bytes", f"{label} must be UTF-8 text of at most {max_bytes} bytes.")
    try:
        # Refuse aliases before construction: no recursive or exponentially
        # expanded graphs, and no surprising shared mutation in the editor.
        for token in yaml.scan(text):
            if isinstance(token, (yaml.tokens.AliasToken, yaml.tokens.AnchorToken)):
                raise GuiError("yaml_alias", f"{label}: expand YAML aliases/anchors explicitly before import.")
        value = yaml.load(text, Loader=AuthoringLoader)
    except (yaml.YAMLError, RecursionError) as exc:
        raise GuiError("yaml_parse", f"{label}: {exc}") from exc
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise GuiError("yaml_mapping", f"{label} must contain a YAML mapping.")
    return plain(value)


def files_checked(files, max_bytes):
    if not isinstance(files, dict) or set(files) - set(FILES):
        raise GuiError("files", f"Authored documents must be named {', '.join(FILES)}.")
    if set(REQUIRED_FILES) - set(files):
        raise GuiError("files", "A case requires case.yaml, model.yaml and wind.yaml.")
    for name, text in files.items():
        parse(text, name, max_bytes)
    return dict(files)


def mode_checked(mode):
    for value in MODES:
        if value["id"] == mode:
            return value
    raise GuiError("mode", "Choose one of the five supported MSL model modes.")


def name_checked(name):
    if not isinstance(name, str) or not name.strip() or len(name) > 160 or any(ord(c) < 32 for c in name):
        raise GuiError("name", "Name must contain 1–160 printable characters.")
    return name.strip()


def asset_name(name):
    if not isinstance(name, str) or "\\" in name or "\0" in name or any(ord(c) < 32 for c in name):
        raise GuiError("asset_path", "Asset names must be ordinary relative POSIX paths under source/.")
    path = PurePosixPath(name)
    if (path.is_absolute() or len(path.parts) < 2 or path.parts[0] != "source"
            or any(p in (".", "..", "") or p.startswith(".") or ":" in p for p in path.parts)
            or str(path) != name or len(name) > 500):
        raise GuiError("asset_path", "Asset names must remain under source/ without traversal, hidden components or aliases.")
    return name


def references(documents):
    """Conservative pre-read fence, not a replacement for native schemas."""
    result = []
    def visit(value, path):
        if isinstance(value, dict):
            for key, item in value.items():
                field = path + [key]
                if (key in ("path", "file", "filename") or key.endswith("_path") or key.endswith("_file")) and isinstance(item, str):
                    result.append((".".join(field), asset_name(item)))
                visit(item, field)
        elif isinstance(value, list):
            for i, item in enumerate(value):
                visit(item, path + [str(i)])
    for name, value in documents.items():
        visit(value, [name])
    return result


def render_edits(files, edits, max_bytes):
    files = files_checked(files, max_bytes)
    if not isinstance(edits, list) or len(edits) > 100:
        raise GuiError("edits", "Supply a list of at most 100 structured edits.")
    docs, changed = {}, set()
    for edit in edits:
        if not isinstance(edit, dict) or set(edit) != {"file", "path", "value"}:
            raise GuiError("edit", "An edit requires file, path and value.")
        name, path, value = edit["file"], edit["path"], plain(edit["value"])
        if name not in FILES or not isinstance(path, list) or not path or len(path) > 20:
            raise GuiError("edit", "Use a known document and nonempty field path.")
        if not all(type(k) in (int, str) and (not isinstance(k, int) or k >= 0) for k in path):
            raise GuiError("edit_path", "Field paths require strings or nonnegative list indices.")
        if name not in docs:
            docs[name] = parse(files.get(name, "{}\n"), name, max_bytes)
        current = docs[name]
        for key in path[:-1]:
            if isinstance(current, dict) and isinstance(key, str):
                current = current.setdefault(key, {})
            elif isinstance(current, list) and type(key) is int and key < len(current):
                current = current[key]
            else:
                raise GuiError("edit_path", "Field path does not match the existing document structure.")
        key = path[-1]
        if isinstance(current, dict) and isinstance(key, str):
            current[key] = value
        elif isinstance(current, list) and type(key) is int and key < len(current):
            current[key] = value
        else:
            raise GuiError("edit_path", "Field path does not match the existing document structure.")
        changed.add(name)
    for name in changed:
        files[name] = "# Structured edit; unedited native fields are retained.\n" + yaml.safe_dump(docs[name], sort_keys=False, allow_unicode=True)
    return files_checked(files, max_bytes)


def template(name, mode):
    """Explicitly illustrative authoring start; no scientific acceptance claim."""
    mode = mode_checked(mode)
    case = {
        "run_name": name, "seed": 42,
        "geometry": {"nx": 32, "ny": 32, "dx_m": .25, "dy_m": .25, "voxel_dz_m": .05,
                     "active_layer_thickness_m": .02, "boundary_x": "periodic", "boundary_y": "periodic"},
        "grain_classes": [{"class_id": "sand", "diameter_m": .00025, "particle_density_kg_m3": 2650., "is_aggregate": False}],
        "topography": {"base": "flat", "nz": 20, "perturbation": {"relief_m": 0., "correlation_length_m": .5}},
        "grain_mixture": {"fractions": {"sand": 1.0}},
        "vegetation": {"source": "none"},
    }
    if mode["plants"] == "prescribed":
        case["vegetation"] = {"source": "objects", "plants": [{"x_m": 4., "y_m": 4., "height_m": .5,
            "semi_major_m": .3, "semi_minor_m": .3, "orientation_deg": 0., "porosity": .2, "drag_coefficient": 1.}]}
    model = {"numerics": {"mass_resolution_kg": 1e-10}, "topographic_wind": {"enabled": False}}
    wind = {"wind_forcing": {"blocks": [{"shear_velocity_m_s": .6, "direction_deg": 90., "duration_s": 1.}]}}
    # No guessed water or biological response parameters. The worker invokes
    # their owning validators when supplied and reports missing inputs.
    water = {"soil_layers": {}, "initial_theta": []}
    leaf = {"species_catalog": {}, "population": {}}
    docs = {"case.yaml": case, "model.yaml": model, "wind.yaml": wind, "water.yaml": water, "leaf.yaml": leaf}
    return {k: "# Illustrative starting inputs. Review scientific settings before use.\n" + yaml.safe_dump(v, sort_keys=False) for k, v in docs.items()}
