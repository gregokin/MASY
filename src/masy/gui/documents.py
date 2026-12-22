"""Bounded authoring helpers; scientific validation belongs to native models."""
from __future__ import annotations

import json
import math
from pathlib import PurePosixPath

import yaml

FILES = ("case.yaml", "model.yaml", "wind.yaml", "water.yaml", "leaf.yaml", "slope.yaml", "coupling.yaml")
REQUIRED_FILES = FILES[:3]
# Wrapper-owned (not native) authoring file; strictly validated on every
# accepted file set. Absent means the native default (preserve).
WRAPPER_FILES = ("coupling.yaml",)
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
    if "coupling.yaml" in files:
        coupling_checked(files["coupling.yaml"])
    return dict(files)


def coupling_checked(text):
    """Strict masy.coupling_controls.v1 check of authored coupling.yaml text."""
    from ..coupling_controls import CouplingControlsError, parse_coupling_controls_text
    try:
        return parse_coupling_controls_text(text)
    except CouplingControlsError as exc:
        raise GuiError("coupling_controls", str(exc)) from None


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


# Structured edit operations. The original strict {file, path, value} form
# remains a "set". Other operations are explicit; none invents values.
MAX_EDIT_PATH = 35
EDIT_KEYS = {
    "set": ({"file", "path", "value"}, {"op", "expect"}),
    "remove": ({"file", "path", "op"}, {"expect"}),
    "insert": ({"file", "path", "value", "op"}, set()),
    "move": ({"file", "path", "op", "to"}, {"expect"}),
}


def _edit_checked(edit):
    if not isinstance(edit, dict):
        raise GuiError("edit", "An edit requires file, path and value.")
    op = edit.get("op", "set")
    if op not in EDIT_KEYS:
        raise GuiError("edit", "Edit op must be set, remove, insert or move.")
    required, optional = EDIT_KEYS[op]
    if not required <= set(edit) or set(edit) - required - optional:
        raise GuiError("edit", "An edit requires file, path and value." if op == "set" else f"Malformed {op} edit fields.")
    name, path = edit["file"], edit["path"]
    # Same depth bound as plain(): every value the parser accepts is reachable.
    if name not in FILES or not isinstance(path, list) or not path or len(path) > MAX_EDIT_PATH:
        raise GuiError("edit", "Use a known document and nonempty field path.")
    if not all(type(k) in (int, str) and (not isinstance(k, int) or k >= 0) for k in path):
        raise GuiError("edit_path", "Field paths require strings or nonnegative list indices.")
    if op == "move" and (type(edit["to"]) is not int or edit["to"] < 0):
        raise GuiError("edit_path", "Move target must be a nonnegative list index.")
    return op, name, path


def _walk(current, keys, create):
    for key in keys:
        if isinstance(current, dict) and isinstance(key, str):
            if key not in current:
                if not create:
                    raise GuiError("edit_path", "Field path does not match the existing document structure.")
                current[key] = {}
            current = current[key]
        elif isinstance(current, list) and type(key) is int and key < len(current):
            current = current[key]
        else:
            raise GuiError("edit_path", "Field path does not match the existing document structure.")
    return current


def _same_edit_value(expected, actual):
    # Browser JSON has one numeric type: 2650.0 arrives back as 2650.
    # Compare finite numeric values without changing hashes or stored types;
    # booleans remain distinct from 0/1, including inside rows and lists.
    if type(expected) in (int, float) and type(actual) in (int, float):
        return expected == actual
    if type(expected) is not type(actual):
        return False
    if isinstance(expected, dict):
        return expected.keys() == actual.keys() and all(_same_edit_value(expected[k], actual[k]) for k in expected)
    if isinstance(expected, list):
        return len(expected) == len(actual) and all(_same_edit_value(a, b) for a, b in zip(expected, actual))
    return expected == actual


def _expect(edit, actual):
    # Optimistic row/field guard: an edit prepared against an older view of
    # a list is refused rather than applied to whichever item now sits there.
    if "expect" in edit and not _same_edit_value(plain(edit["expect"]), actual):
        raise GuiError("edit_stale", "The field changed since this edit was prepared. Review the current values and retry.", 409)


def apply_edit(doc, edit):
    op, _, path = _edit_checked(edit)
    key = path[-1]
    if op == "set":
        value = plain(edit["value"])
        parent = _walk(doc, path[:-1], create=True)
        if isinstance(parent, dict) and isinstance(key, str):
            _expect(edit, parent.get(key))
            parent[key] = value
        elif isinstance(parent, list) and type(key) is int and key < len(parent):
            _expect(edit, parent[key])
            parent[key] = value
        else:
            raise GuiError("edit_path", "Field path does not match the existing document structure.")
    elif op == "remove":
        # Removing a field whose mapping parent is absent is a no-op (there
        # is nothing to remove); a path that contradicts the structure that
        # does exist (wrong container type, index outside a list) is refused.
        parent = doc
        for part in path[:-1]:
            if isinstance(parent, dict) and isinstance(part, str):
                if part not in parent:
                    return
                parent = parent[part]
            elif isinstance(parent, list) and type(part) is int and part < len(parent):
                parent = parent[part]
            else:
                raise GuiError("edit_path", "Field path does not match the existing document structure.")
        if isinstance(parent, dict) and isinstance(key, str):
            if key in parent:
                _expect(edit, parent[key])
                del parent[key]
        elif isinstance(parent, list) and type(key) is int and key < len(parent):
            _expect(edit, parent[key])
            del parent[key]
        else:
            raise GuiError("edit_path", "Field path does not match the existing document structure.")
    elif op == "insert":
        value = plain(edit["value"])
        if type(key) is not int:
            raise GuiError("edit_path", "Insert requires a list index as the last path element.")
        container_path = path[:-1]
        if not container_path:
            raise GuiError("edit_path", "Insert requires a list inside the document.")
        parent, last = _walk(doc, container_path[:-1], create=True), container_path[-1]
        if isinstance(parent, dict) and isinstance(last, str):
            if last not in parent and key == 0:
                parent[last] = []
            target = parent.get(last)
        elif isinstance(parent, list) and type(last) is int and last < len(parent):
            target = parent[last]
        else:
            target = None
        if not isinstance(target, list) or key > len(target):
            raise GuiError("edit_path", "Insert target is not a list or the index is outside it.")
        target.insert(key, value)
    else:
        target = _walk(doc, path[:-1], create=False)
        if not isinstance(target, list) or type(key) is not int or key >= len(target) or edit["to"] >= len(target):
            raise GuiError("edit_path", "Move requires existing list positions.")
        _expect(edit, target[key])
        target.insert(edit["to"], target.pop(key))


def render_edits(files, edits, max_bytes):
    files = files_checked(files, max_bytes)
    if not isinstance(edits, list) or len(edits) > 100:
        raise GuiError("edits", "Supply a list of at most 100 structured edits.")
    docs, changed = {}, set()
    for edit in edits:
        _, name, _ = _edit_checked(edit)
        if name not in docs:
            docs[name] = parse(files.get(name, "{}\n"), name, max_bytes)
        apply_edit(docs[name], edit)
        changed.add(name)
    for name in changed:
        files[name] = "# Structured edit; unedited native fields are retained.\n" + yaml.safe_dump(docs[name], sort_keys=False, allow_unicode=True)
    return files_checked(files, max_bytes)


def template(name, mode):
    """A complete editable starting case, independently checked by native APIs."""
    from .starting_defaults import soil_defaults, plant_defaults, model_defaults
    mode = mode_checked(mode)
    case = {
        "run_name": name, "seed": 42,
        "geometry": {"nx": 32, "ny": 32, "dx_m": .25, "dy_m": .25, "voxel_dz_m": .05,
                     "active_layer_thickness_m": .02, "boundary_x": "periodic", "boundary_y": "periodic",
                     "surface_edge_policy": "closed"},
        "grain_classes": [{"class_id": "sand", "diameter_m": .00025, "particle_density_kg_m3": 2650., "is_aggregate": False}],
        "topography": {"base": "flat", "nz": 20, "perturbation": {"relief_m": 0., "correlation_length_m": .5}},
        "grain_mixture": {"fractions": {"sand": 1.0}},
        "vegetation": {"source": "none"},
        "location": {"latitude_deg": 32.590520},
    }
    if mode["plants"] == "prescribed":
        case["vegetation"] = {"source": "objects", "plants": [{"x_m": 4., "y_m": 4., "height_m": .5,
            "semi_major_m": .3, "semi_minor_m": .3, "orientation_deg": 0., "porosity": .2, "drag_coefficient": 1.}]}
    model = {"numerics": {"mass_resolution_kg": 1e-10}, "topographic_wind": {"enabled": False},
             "aeolian_process_mode": {"mode": "detachment_transport_deposition"}}
    model.update(model_defaults())
    wind = {"wind_forcing": {"blocks": [{"shear_velocity_m_s": .6, "direction_deg": 90., "duration_s": 1.}]}}
    water = soil_defaults()
    leaf = plant_defaults(case["geometry"], case["seed"])
    docs = {"case.yaml": case, "model.yaml": model, "wind.yaml": wind, "water.yaml": water, "leaf.yaml": leaf}
    return {k: "# MSL case inputs.\n" + yaml.safe_dump(v, sort_keys=False) for k, v in docs.items()}
