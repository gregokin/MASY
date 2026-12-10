"""Strict reader/validator for the wrapper-owned ``coupling.yaml`` controls.

``coupling.yaml`` is a MASY authoring file, separate from every native
document. It never changes the native ``water.yaml`` schema, launches
nothing and contains no physics. It records ONE explicit MASY input choice
that a separately qualified runtime profile may consume after its own
source/input hash checks:

``wind_soil_water_policy``
    ``preserve`` (native default; also what an ABSENT file means): completed
    wind leaves the SYRUP soil-water inventories untouched.

    ``remove_net_erosion``: after a genuinely completed native wind interval,
    water is removed from the net-eroded top strip of each active cell,
    using the accepted PREWIND layer moisture. It adds no water on
    deposition, removes no surface water, carries no water with sediment
    (no water cargo), is not ET and does not suppress wind entrainment by
    moisture. Supported ONLY for the bare MAPLE-SYRUP mode on the separately
    qualified resident Dense CUDA shallow wind-water-wind profile. The NumPy
    wind handoff refuses it natively; no plant/growing-mode or generic
    hydraulic claim is made.

The reader is read-only and deterministic. It never migrates, rewrites or
drops an authored value: anything outside the closed schema is refused.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

FILE_NAME = "coupling.yaml"
SCHEMA = "masy.coupling_controls.v1"
POLICY_KEY = "wind_soil_water_policy"
POLICY_PRESERVE = "preserve"
POLICY_REMOVE_NET_EROSION = "remove_net_erosion"
#: Ordered: the native default first.
POLICIES = (POLICY_PRESERVE, POLICY_REMOVE_NET_EROSION)
DEFAULT_POLICY = POLICY_PRESERVE
#: Model modes (MSL GUI mode ids) for which the opt-in may be AUTHORED for
#: the qualified profile. Bare MAPLE-SYRUP only: no plants, no growth.
REMOVE_NET_EROSION_MODES = ("maple_syrup",)
REMOVE_NET_EROSION_PROFILE = "resident Dense CUDA shallow wind-water-wind (separately qualified)"
#: Bounded: the closed schema is two short scalars.
MAX_BYTES = 4096
_KEYS = frozenset(("schema", POLICY_KEY))

CAPABILITY = {
    "file": FILE_NAME,
    "schema": SCHEMA,
    "key": POLICY_KEY,
    "policies": list(POLICIES),
    "default": DEFAULT_POLICY,
    "absent_file_means": DEFAULT_POLICY,
    "remove_net_erosion_modes": list(REMOVE_NET_EROSION_MODES),
    "remove_net_erosion_profile": REMOVE_NET_EROSION_PROFILE,
    "explanations": {
        POLICY_PRESERVE: "Native default. Completed wind leaves SYRUP soil-water inventories unchanged.",
        POLICY_REMOVE_NET_EROSION: (
            "After each genuinely completed native wind interval, removes the water contained in the net-eroded "
            "top soil strip of each active cell, using accepted prewind layer moisture. No water is added on "
            "deposition; surface water is not removed; no water travels with sediment; it is not ET; wind "
            "entrainment is not moisture-suppressed."),
    },
    "limits": (
        "remove_net_erosion is limited to bare MAPLE-SYRUP on the separately qualified resident Dense CUDA "
        "shallow wind-water-wind profile. The NumPy wind handoff refuses it; plant/growing modes and generic "
        "hydraulic use are not supported or claimed. This file is MASY input metadata only: it never changes "
        "native water.yaml, never launches a run and makes no science-validity claim."),
}


class CouplingControlsError(ValueError):
    """An authored coupling.yaml outside the closed v1 schema."""


@dataclass(frozen=True)
class CouplingControls:
    wind_soil_water_policy: str = DEFAULT_POLICY
    #: False only for an ABSENT file (resolved to the native default).
    authored: bool = False
    schema: str = SCHEMA

    def canonical(self) -> dict[str, str]:
        return {"schema": self.schema, POLICY_KEY: self.wind_soil_water_policy}


def validate_coupling_controls(raw: Any) -> CouplingControls:
    """Validate an already-parsed authored mapping. ``None`` means the file is
    absent and resolves to the native default (``preserve``).

    Strict: exactly the keys ``schema`` and ``wind_soil_water_policy``, the
    exact schema string, and an exact policy string. No case folding,
    booleans, defaults for missing keys inside an authored file, or
    migration of unknown keys.
    """
    if raw is None:
        return CouplingControls()
    if type(raw) is not dict or not all(type(k) is str for k in raw):
        raise CouplingControlsError(f"{FILE_NAME} must be a mapping with string keys.")
    unknown = sorted(set(raw) - _KEYS)
    if unknown:
        raise CouplingControlsError(f"{FILE_NAME}: unknown key(s) {unknown}; valid keys are {sorted(_KEYS)}.")
    missing = sorted(_KEYS - set(raw))
    if missing:
        raise CouplingControlsError(f"{FILE_NAME}: missing required key(s) {missing}. An authored file states its schema and policy explicitly.")
    if type(raw["schema"]) is not str or raw["schema"] != SCHEMA:
        raise CouplingControlsError(f"{FILE_NAME}: schema must be exactly {SCHEMA!r}, got {raw['schema']!r}.")
    policy = raw[POLICY_KEY]
    if type(policy) is not str or policy not in POLICIES:
        raise CouplingControlsError(f"{FILE_NAME}: {POLICY_KEY} must be one of {list(POLICIES)}, got {policy!r}.")
    return CouplingControls(wind_soil_water_policy=policy, authored=True)


class _StrictLoader:
    """Lazily built yaml SafeLoader refusing duplicate keys and aliases."""
    _cls = None

    @classmethod
    def get(cls):
        if cls._cls is None:
            import yaml

            class Loader(yaml.SafeLoader):
                pass

            def mapping(loader, node):
                out = {}
                for key_node, value_node in node.value:
                    key = loader.construct_object(key_node)
                    if type(key) is not str or key in out:
                        raise CouplingControlsError(f"{FILE_NAME}: mapping keys must be unique strings, got {key!r}.")
                    out[key] = loader.construct_object(value_node)
                return out

            Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
            cls._cls = Loader
        return cls._cls


def parse_coupling_controls_text(text: str) -> CouplingControls:
    """Parse and validate authored ``coupling.yaml`` text (strict)."""
    import yaml
    if not isinstance(text, str) or len(text.encode("utf-8")) > MAX_BYTES:
        raise CouplingControlsError(f"{FILE_NAME} must be UTF-8 text of at most {MAX_BYTES} bytes.")
    try:
        for token in yaml.scan(text):
            if isinstance(token, (yaml.tokens.AliasToken, yaml.tokens.AnchorToken)):
                raise CouplingControlsError(f"{FILE_NAME}: YAML aliases/anchors are not accepted.")
        value = yaml.load(text, Loader=_StrictLoader.get())
    except yaml.YAMLError as exc:
        raise CouplingControlsError(f"{FILE_NAME}: {exc}") from exc
    if value is None:
        raise CouplingControlsError(f"{FILE_NAME} is empty. Delete the file to use the native default, or author schema and {POLICY_KEY}.")
    return validate_coupling_controls(value)


def read_coupling_controls(case_dir: str | Path) -> dict[str, Any]:
    """Read-only canonical reader for a case directory.

    Returns ``{"controls": canonical mapping, "authored": bool,
    "file_sha256": hex or None}``. An absent file resolves to ``preserve``
    with ``file_sha256 None``. A symlink, non-regular file or oversized file
    is refused rather than followed or truncated.
    """
    path = Path(case_dir) / FILE_NAME
    if not path.exists() and not path.is_symlink():
        controls = CouplingControls()
        return {"controls": controls.canonical(), "authored": False, "file_sha256": None}
    if path.is_symlink() or not path.is_file():
        raise CouplingControlsError(f"{FILE_NAME} must be an ordinary file in the case directory.")
    raw = path.read_bytes()
    if len(raw) > MAX_BYTES:
        raise CouplingControlsError(f"{FILE_NAME} exceeds {MAX_BYTES} bytes.")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CouplingControlsError(f"{FILE_NAME} must be UTF-8.") from exc
    controls = parse_coupling_controls_text(text)
    return {"controls": controls.canonical(), "authored": True, "file_sha256": hashlib.sha256(raw).hexdigest()}


def controls_sha256(controls: CouplingControls) -> str:
    """Hash of the canonical resolved controls (independent of YAML layout)."""
    return hashlib.sha256(json.dumps(controls.canonical(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def mode_findings(controls: CouplingControls, mode: str) -> list[dict[str, str]]:
    """Authoring findings for a model mode. Never alters the controls."""
    if controls.wind_soil_water_policy == POLICY_REMOVE_NET_EROSION and mode not in REMOVE_NET_EROSION_MODES:
        return [{"severity": "error", "field": f"{FILE_NAME}.{POLICY_KEY}",
                 "message": (f"{POLICY_REMOVE_NET_EROSION} is supported only for bare MAPLE–SYRUP "
                             f"({', '.join(REMOVE_NET_EROSION_MODES)}) on the {REMOVE_NET_EROSION_PROFILE} profile; "
                             f"mode {mode!r} is not supported. The authored value is kept unchanged; choose "
                             f"{POLICY_PRESERVE} or a compatible mode explicitly.")}]
    if controls.wind_soil_water_policy == POLICY_REMOVE_NET_EROSION:
        return [{"severity": "warning", "field": f"{FILE_NAME}.{POLICY_KEY}",
                 "message": (f"{POLICY_REMOVE_NET_EROSION} applies only on the {REMOVE_NET_EROSION_PROFILE} profile; "
                             "the NumPy wind handoff refuses it. Runtime qualification and input-hash checks are separate.")}]
    return []
