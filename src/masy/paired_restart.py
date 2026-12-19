"""Accepted-event restart envelope for the bare Dense CUDA paired runner.

The native SYRUP profile owns every physical field and its restoration. This
module seals only the schedule cursor, identities, exact scalar accounting and
receipt/output references. Inspection NPZs are not read by this loader.
"""
from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import uuid


SCHEMA = "masy.paired_accepted_restart.v1"
RECEIPTS_SCHEMA = "masy.paired_accepted_receipts.v1"
MAX_JSON_BYTES = 8 << 20
MAX_RECEIPTS_BYTES = 8 << 20
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_EVENTS = ("wind_1", "water_1", "wind_2", "water_2")
# Explicit three-event wind -> water -> wind family. An envelope belongs to it only when
# its profile, both schemas, exact rows and sequence digest all say so; every other
# envelope keeps the four historical events above, byte for byte.
WTW_PROFILE = "masy.paired_wtw_runner.cuda.v1"
WTW_INPUT_SCHEMA = "masy.paired_bare_inputs.wtw.v1"
SHALLOW_WTW_PROFILE = "masy.paired_shallow_wtw_runner.cuda.v1"
SHALLOW_WTW_INPUT_SCHEMA = "masy.paired_bare_inputs.shallow_wtw.v1"
SHALLOW_WIND_LOSS_WTW_PROFILE = "masy.paired_shallow_wind_loss_wtw_runner.cuda.v1"
TINY_SOIL_WIND_LOSS_WTW_PROFILE = "masy.paired_tiny_soil_wind_loss_wtw_runner.cuda.v1"
TRANSPORT_BALANCE_WTW_PROFILE = "masy.paired_transport_balance_wtw_runner.cuda.v1"
SHALLOW_WIND_LOSS_WTW_INPUT_SCHEMA = "masy.paired_bare_inputs.shallow_wind_loss_wtw.v1"
WTW_SEQUENCE_SCHEMA = "masy.bare_wind_water_wind_sequence.v1"
_WTW_ROWS = (("wind_1", "wind", "wind_1.yaml"), ("water_1", "water", ""), ("wind_2", "wind", "wind_2.yaml"))
_WTW_EVENTS = tuple(row[0] for row in _WTW_ROWS)
# Explicit four-event appended-water family of the transport-balance shallow wind-loss
# continuation: wind_1 -> water_1 -> wind_2 -> water_2. Its own profile, input schema and
# sequence schema are required together with the exact rows, sealed sequence digest, soil
# and wind-loss policy, bound purpose and original full-prefix epoch. It is never inferred
# from, mixed with or read as the three-event family or a historical four-event record.
TRANSPORT_BALANCE_WTWW_PROFILE = "masy.paired_transport_balance_wtww_runner.cuda.v1"
SHALLOW_WIND_LOSS_WTWW_INPUT_SCHEMA = "masy.paired_bare_inputs.shallow_wind_loss_wtww.v1"
WTWW_SEQUENCE_SCHEMA = "masy.bare_shallow_wind_water_wind_water_sequence.v1"
_WTWW_ROWS = (("wind_1", "wind", "wind_1.yaml"), ("water_1", "water", ""), ("wind_2", "wind", "wind_2.yaml"),
              ("water_2", "water", ""))
_WTWW_EVENTS = tuple(row[0] for row in _WTWW_ROWS)
_STATE_KEYS = frozenset({"accepted", "counters", "rain_m3", "drainage_m3", "export_m3",
    "water_export_exact", "sediment_export_exact", "wind_export_exact", "wind_input_exact"})
_WIND_LOSS_KEY = "wind_erosion_loss_m3"
_WIND_POLICY_KEYS = frozenset({"wind_soil_water_policy", "wind_soil_water_policy_record", "wind_soil_water_policy_sha256"})
_ENVELOPE_KEYS = frozenset({"schema", "identity", "native", "receipts", "next_event_index", "head",
    "state", "setup", "initial_inventory_hex", "epoch", "outputs", "parent_envelope_sha256"})


class RestartError(ValueError):
    pass


def wind_loss_profile(profile):
    """The closed original, explicit numerical-source and appended-water wind-loss families."""
    return profile in (SHALLOW_WIND_LOSS_WTW_PROFILE, TINY_SOIL_WIND_LOSS_WTW_PROFILE,
                       TRANSPORT_BALANCE_WTW_PROFILE, TRANSPORT_BALANCE_WTWW_PROFILE)


def numerical_wind_loss_profile(profile):
    """Only the two explicitly named numerical-source continuation families."""
    return profile in (TINY_SOIL_WIND_LOSS_WTW_PROFILE, TRANSPORT_BALANCE_WTW_PROFILE)


def _require(ok, message):
    if not ok:
        raise RestartError(message)


def _pack(value, depth=0):
    """Exact scalar tree; diagnostic nonfinite floats are encoded, never JSON NaN."""
    _require(depth <= 40, "restart scalar nesting exceeds the layout")
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        return {"float_hex": value.hex()}
    if isinstance(value, Fraction):
        return {"fraction": f"{value.numerator}/{value.denominator}"}
    if isinstance(value, (tuple, list)):
        return [_pack(x, depth + 1) for x in value]
    if isinstance(value, Mapping):
        _require(all(type(k) is str for k in value), "restart mappings require string keys")
        _require(set(value) not in ({"float_hex"}, {"fraction"}), "reserved scalar encoding key")
        return {k: _pack(v, depth + 1) for k, v in value.items()}
    raise RestartError(f"non-scalar value in restart envelope: {type(value).__name__}")


def _unpack(value, depth=0):
    _require(depth <= 40, "restart scalar nesting exceeds the layout")
    if type(value) is dict:
        if set(value) == {"float_hex"}:
            s = value["float_hex"]
            _require(type(s) is str and len(s) <= 64, "malformed hexadecimal float")
            try:
                x = float.fromhex(s)
            except (ValueError, OverflowError):
                raise RestartError("malformed hexadecimal float") from None
            _require(x.hex() == s, "noncanonical hexadecimal float")
            return x
        if set(value) == {"fraction"}:
            s = value["fraction"]
            _require(type(s) is str and len(s) <= 4096, "malformed exact fraction")
            try:
                x = Fraction(s)
            except (ValueError, ZeroDivisionError):
                raise RestartError("malformed exact fraction") from None
            _require(s == f"{x.numerator}/{x.denominator}", "noncanonical exact fraction")
            return x
        return {k: _unpack(v, depth + 1) for k, v in value.items()}
    if type(value) is list:
        return [_unpack(v, depth + 1) for v in value]
    _require(value is None or type(value) in (str, bool, int), "unencoded number in restart record")
    return value


def canonical(value):
    return (json.dumps(_pack(value), sort_keys=True, ensure_ascii=True,
                       separators=(",", ":"), allow_nan=False) + "\n").encode("ascii")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _sha(value):
    _require(type(value) is str and _SHA.fullmatch(value) is not None, "external SHA256 required")
    return value


def read_record(path, expected_sha256, limit=MAX_JSON_BYTES):
    """Bounded no-symlink read, stable through hashing and parsing."""
    _sha(expected_sha256)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        st = os.fstat(fd)
        _require(stat.S_ISREG(st.st_mode) and st.st_size <= limit, "restart file exceeds its layout")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read(limit + 1)
        after = os.fstat(fd)
        _require((st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns) ==
                 (after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns), "restart changed while read")
    finally:
        os.close(fd)
    _require(len(raw) <= limit and len(raw) == st.st_size and digest(raw) == expected_sha256,
             "restart file SHA256 differs")
    try:
        parsed = json.loads(raw, parse_constant=lambda s: (_ for _ in ()).throw(RestartError("nonfinite JSON")))
    except (ValueError, UnicodeDecodeError) as exc:
        raise RestartError("restart JSON is malformed") from exc
    result = _unpack(parsed)
    _require(canonical(result) == raw, "restart record is not canonical")
    return result


def publish_record(path, value, limit=MAX_JSON_BYTES):
    return publish_bytes(path, canonical(value), limit=limit)


def publish_bytes(path, raw, limit=MAX_JSON_BYTES):
    """Exclusive atomic publication. Old records and failed staging are preserved."""
    target = Path(path)
    _require(not target.exists() and not target.is_symlink(), "restart record already exists")
    parent = target.parent.resolve(strict=True)
    _require(parent == target.parent.absolute(), "restart parent must be canonical")
    _require(type(raw) is bytes and len(raw) <= limit, "restart record exceeds its byte cap")
    temp = parent / ("." + target.name + ".staging_" + uuid.uuid4().hex)
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, "wb", closefd=False) as stream:
            stream.write(raw)
            stream.flush()
        os.fchmod(fd, 0o444)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.link(temp, target, follow_symlinks=False)  # no replacement, even during a race
    os.unlink(temp)
    fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return {"path": str(target), "sha256": digest(raw), "bytes": len(raw)}


def _child(parent, name):
    _require(type(name) is str and re.fullmatch(r"[A-Za-z0-9_.-]{1,160}", name) is not None
             and name not in (".", ".."), "restart child must be a local basename")
    p = parent / name
    _require(not p.is_symlink(), "symlinked restart child")
    return p


def schedule_events(value):
    """Event IDs of the schedule an envelope (or its identity/setup/epoch) belongs to.

    The four historical events unless the record carries a wind-water-wind marker.
    One marker demands all of them: the sealed profile and both schemas in the
    identity, the exact three rows in ``setup.sequence``, the identity's
    ``sequence_sha256`` equal to that sequence's canonical digest, and the original
    full-prefix accounting epoch. A partial or mixed marker set is refused, never
    read as either schedule.

    The appended-water four-event family has its own, disjoint marker set; see
    :func:`_appended_events`. A record carrying markers of both families is refused.
    """
    identity, setup = value.get("identity"), value.get("setup")
    if type(identity) is not dict or type(setup) is not dict:
        return _EVENTS  # the historical layout check refuses this record
    sequence = setup.get("sequence")
    listed = sequence.get("events") if type(sequence) is dict else None
    families = ((WTW_PROFILE, WTW_INPUT_SCHEMA), (SHALLOW_WTW_PROFILE, SHALLOW_WTW_INPUT_SCHEMA),
                (SHALLOW_WIND_LOSS_WTW_PROFILE, SHALLOW_WIND_LOSS_WTW_INPUT_SCHEMA),
                (TINY_SOIL_WIND_LOSS_WTW_PROFILE, SHALLOW_WIND_LOSS_WTW_INPUT_SCHEMA),
                (TRANSPORT_BALANCE_WTW_PROFILE, SHALLOW_WIND_LOSS_WTW_INPUT_SCHEMA))
    selected_family = (identity.get("profile"), identity.get("input_schema"))
    markers = (identity.get("profile") in tuple(p for p, _ in families),
               identity.get("input_schema") in tuple(s for _, s in families),
               identity.get("sequence_schema") == WTW_SEQUENCE_SCHEMA,
               type(sequence) is dict and sequence.get("schema") == WTW_SEQUENCE_SCHEMA)
    if not wind_loss_profile(identity.get("profile")):
        _require(not (_WIND_POLICY_KEYS & identity.keys()), "wind soil-water policy belongs only to its explicit restart family")
    appended = (identity.get("profile") == TRANSPORT_BALANCE_WTWW_PROFILE,
                identity.get("input_schema") == SHALLOW_WIND_LOSS_WTWW_INPUT_SCHEMA,
                identity.get("sequence_schema") == WTWW_SEQUENCE_SCHEMA,
                type(sequence) is dict and sequence.get("schema") == WTWW_SEQUENCE_SCHEMA)
    if any(appended):
        _require(not any(markers), "appended-water four-event markers are mixed with a three-event family")
        return _appended_events(value, identity, setup, sequence, listed, appended)
    if not any(markers):
        return _EVENTS
    _require(all(markers), "three-event restart profile/schema markers are incomplete or mixed")
    _require(selected_family in families, "three-event soil profile and input schema do not match")
    if selected_family[0] == SHALLOW_WTW_PROFILE or wind_loss_profile(selected_family[0]):
        from masy.paired_terrain_runner import SHALLOW_SOIL_CONTROLS
        _require(identity.get("soil_policy") == SHALLOW_SOIL_CONTROLS,
                 "shallow-soil restart does not bind the approved native soil policy")
    if wind_loss_profile(selected_family[0]):
        from masy.paired_terrain_runner import wind_soil_water_policy_record, PairedRunError
        try:
            record = wind_soil_water_policy_record(identity.get("wind_soil_water_policy"))
        except PairedRunError as exc:
            raise RestartError(str(exc)) from None
        _require(identity.get("wind_soil_water_policy_record") == record
                 and identity.get("wind_soil_water_policy_sha256") == digest(canonical(record)),
                 "wind soil-water restart policy record/hash differs")
        _require(all(setup.get(key) == identity.get(key) for key in _WIND_POLICY_KEYS),
                 "restart setup and identity name different wind soil-water policies")
        if numerical_wind_loss_profile(selected_family[0]):
            _require(identity.get("numerical_source_migration_purpose") in ("production", "qualification"),
                     "numerical-source profile requires an explicit bound execution purpose")
    _require(type(listed) is list and listed == [dict(event_id=a, event_type=b, event_file=c) for a, b, c in _WTW_ROWS],
             "three-event restart schedule is not exactly wind_1, water_1, wind_2")
    _require(identity.get("sequence_sha256") == digest(canonical(sequence)),
             "three-event restart schedule differs from its sealed sequence SHA256")
    epoch = value.get("epoch")
    _require(type(epoch) is dict and set(epoch) == {"kind", "prefix_accounting_complete"} and epoch["kind"] == "original"
             and epoch["prefix_accounting_complete"] is True,
             "three-event restart requires the original full-prefix accounting epoch")
    return _WTW_EVENTS


def _appended_events(value, identity, setup, sequence, listed, appended):
    """The closed appended-water family: every marker, binding and seal, or a refusal.

    Selected only by an explicit marker of its own; never by the historical row
    count. The same soil and wind-loss bindings as the transport-balance family, its
    explicit execution purpose, the exact four rows, the identity's sealed sequence
    digest and the original full-prefix accounting epoch are all required.
    """
    _require(all(appended), "appended-water four-event restart profile/schema markers are incomplete or mixed")
    from masy.paired_terrain_runner import SHALLOW_SOIL_CONTROLS, wind_soil_water_policy_record, PairedRunError
    _require(identity.get("soil_policy") == SHALLOW_SOIL_CONTROLS,
             "appended-water restart does not bind the approved native soil policy")
    try:
        record = wind_soil_water_policy_record(identity.get("wind_soil_water_policy"))
    except PairedRunError as exc:
        raise RestartError(str(exc)) from None
    _require(identity.get("wind_soil_water_policy_record") == record
             and identity.get("wind_soil_water_policy_sha256") == digest(canonical(record)),
             "appended-water restart wind soil-water policy record/hash differs")
    _require(all(setup.get(key) == identity.get(key) for key in _WIND_POLICY_KEYS),
             "appended-water restart setup and identity name different wind soil-water policies")
    purpose = identity.get("numerical_source_migration_purpose")
    _require(type(purpose) is str and purpose in ("production", "qualification"),
             "appended-water restart requires an explicit bound execution purpose")
    _require(type(listed) is list and listed == [dict(event_id=a, event_type=b, event_file=c) for a, b, c in _WTWW_ROWS],
             "appended-water restart schedule is not exactly wind_1, water_1, wind_2, water_2")
    _require(identity.get("sequence_sha256") == digest(canonical(sequence)),
             "appended-water restart schedule differs from its sealed sequence SHA256")
    epoch = value.get("epoch")
    _require(type(epoch) is dict and set(epoch) == {"kind", "prefix_accounting_complete"} and epoch["kind"] == "original"
             and epoch["prefix_accounting_complete"] is True,
             "appended-water restart requires the original full-prefix accounting epoch")
    return _WTWW_EVENTS


def check_schedule(envelope, sequence):
    """The accepted prefix of a validated envelope must be a prefix of the caller's resolved rows."""
    rows = [(row["event_id"], row["event_type"]) for row in sequence["events"]]
    cursor = envelope["next_event_index"]
    accepted = [(row["event_id"], row["event_type"]) for row in envelope["state"]["accepted"]]
    _require(tuple(row[0] for row in rows) == schedule_events(envelope),
             "restart envelope and resolved sequence name different schedules")
    # Equal event IDs are not enough: the appended-water family and the historical
    # four-event layouts share them, so each side must also name the same family.
    appended = type(envelope.get("identity")) is dict and envelope["identity"].get("profile") == TRANSPORT_BALANCE_WTWW_PROFILE
    _require(appended == (sequence.get("schema") == WTWW_SEQUENCE_SCHEMA),
             "restart envelope and resolved sequence name different schedule families")
    _require(cursor <= len(rows) and accepted == rows[:cursor], "restart accepted prefix is not a prefix of the schedule")


def validate_envelope(value):
    _require(type(value) is dict and set(value) == _ENVELOPE_KEYS and value["schema"] == SCHEMA,
             "unsupported restart envelope")
    events = schedule_events(value)
    cursor = value["next_event_index"]
    _require(type(cursor) is int and 0 <= cursor <= len(events), "invalid restart cursor")
    state = value["state"]
    wind_loss = type(value["identity"]) is dict and wind_loss_profile(value["identity"].get("profile"))
    keys = _STATE_KEYS | {_WIND_LOSS_KEY} if wind_loss else _STATE_KEYS
    _require(type(state) is dict and set(state) == keys, "invalid restart accounting layout")
    if wind_loss:
        loss = state[_WIND_LOSS_KEY]
        _require(type(loss) is float and math.isfinite(loss) and loss >= 0.0,
                 "invalid native wind-erosion loss total")
        if value["identity"]["wind_soil_water_policy"] == "preserve":
            _require(loss.hex() == (0.0).hex(), "preserve policy cannot carry a wind-erosion loss")
    accepted = state["accepted"]
    _require(type(accepted) is list and all(type(v) is dict and set(v) == {"event_id", "event_type", "clocks"}
             for v in accepted) and [v["event_id"] for v in accepted] == list(events[:cursor]),
             "restart cursor does not match accepted events")
    head = value["head"]
    _require(type(head) is dict and set(head) == {"role", "time_s_hex", "topology_sha256"}
             and head["role"] == "boundary", "only complete native boundaries may restart")
    try:
        t = float.fromhex(head["time_s_hex"])
    except (TypeError, ValueError):
        raise RestartError("invalid restart boundary clock") from None
    _require(math.isfinite(t) and t >= 0 and t.hex() == head["time_s_hex"], "invalid restart clock")
    previous = 0.0
    for index, row in enumerate(accepted):
        c = row["clocks"]
        _require(row["event_type"] == ("wind" if index % 2 == 0 else "water") and type(c) is dict
                 and set(c) == {"start_s", "end_s", "start_s_hex", "end_s_hex", "realized_elapsed_s"},
                 "restart event clock layout differs")
        start, end = c["start_s"], c["end_s"]
        _require(type(start) is float and type(end) is float and math.isfinite(start) and math.isfinite(end)
                 and start == previous and end >= start and start.hex() == c["start_s_hex"]
                 and end.hex() == c["end_s_hex"], "restart event clocks are not contiguous")
        delta = Fraction(end) - Fraction(start)
        _require(c["realized_elapsed_s"] == f"{delta.numerator}/{delta.denominator}", "restart elapsed interval differs")
        previous = end
    _require(previous.hex() == head["time_s_hex"], "restart head does not match accepted clock")
    for key in ("rain_m3", "drainage_m3", "export_m3"):
        _require(type(state[key]) is float and math.isfinite(state[key]) and state[key] >= 0,
                 "invalid cumulative water accounting")
    _require(isinstance(state["water_export_exact"], Fraction), "exact water-export ledger missing")
    for key in ("sediment_export_exact", "wind_export_exact", "wind_input_exact"):
        _require(type(state[key]) is list and len(state[key]) == 1 and
                 all(isinstance(x, Fraction) and x >= 0 for x in state[key]), "exact class-export ledger missing")
    _require(state["water_export_exact"] >= 0 and type(state["counters"]) is dict
             and all(type(k) is str and type(v) is int and v >= 0 for k, v in state["counters"].items()),
             "invalid exact export or work counters")
    _sha(head["topology_sha256"])
    if value["parent_envelope_sha256"] is not None:
        _sha(value["parent_envelope_sha256"])
    _require(type(value["native"]) is dict and set(value["native"]) == {"directory", "manifest_sha256"},
             "native checkpoint reference missing")
    _sha(value["native"]["manifest_sha256"])
    _require(type(value["receipts"]) is dict and set(value["receipts"]) == {"file", "sha256"},
             "restart receipt reference missing")
    _sha(value["receipts"]["sha256"])
    _require(type(value["epoch"]) is dict and type(value["identity"]) is dict
             and type(value["setup"]) is dict and type(value["outputs"]) is dict, "restart context missing")
    return value


def read_restart(path, expected_sha256, *, expected_identity=None):
    path = Path(path)
    value = validate_envelope(read_record(path, expected_sha256))
    if expected_identity is not None:
        _require(canonical(value["identity"]) == canonical(expected_identity), "restart sources/inputs/runtime identity differ")
    receipts = read_record(_child(path.parent, value["receipts"]["file"]), value["receipts"]["sha256"],
                           MAX_RECEIPTS_BYTES)
    _require(type(receipts) is dict and set(receipts) == {"schema", "occurrences", "winds", "closures", "closure_history"}
             and receipts["schema"] == RECEIPTS_SCHEMA, "restart receipt layout differs")
    if wind_loss_profile(value["identity"].get("profile")):
        mode = value["identity"]["wind_soil_water_policy"]
        saved_ledger = {_WIND_LOSS_KEY: value["state"][_WIND_LOSS_KEY]} if mode == "remove_net_erosion" else {}
        audit_wind_erosion_loss(saved_ledger, mode, receipts["winds"], value["state"]["accepted"])
    return value, receipts, _child(path.parent, value["native"]["directory"])


def audit_wind_erosion_loss(native_ledger, policy, winds, accepted):
    """Audit scalar native receipts only; never apply a water debit or replay work."""
    _require(policy in ("preserve", "remove_net_erosion") and type(policy) is str, "invalid bound wind policy")
    _require(type(winds) is list and type(accepted) is list
             and all(type(row) is dict for row in winds)
             and all(type(row) is dict and {"event_id", "event_type"} <= row.keys() for row in accepted),
             "invalid wind receipt sequence")
    wanted = [row["event_id"] for row in accepted if row["event_type"] == "wind"]
    _require([row.get("event_id") for row in winds] == wanted, "wind loss receipt sequence differs from accepted prefix")
    total = 0.0
    for row in winds:
        handoff = row.get("handoff_receipt")
        water = handoff.get("water") if type(handoff) is dict else None
        _require(type(water) is dict and water.get("soil_water_policy", "preserve") == policy,
                 "wind handoff receipt policy differs")
        if policy == "preserve":
            _require("wind_erosion_loss" not in water, "preserve receipt unexpectedly carries a water loss")
        else:
            receipt = water.get("wind_erosion_loss")
            loss = receipt.get("loss_m3") if type(receipt) is dict else None
            _require(type(loss) is float and math.isfinite(loss) and loss >= 0.0, "invalid native wind loss receipt")
            total += loss  # same accepted-order scalar additions as the owning native lifetime ledger
    if policy == "preserve":
        _require(_WIND_LOSS_KEY not in native_ledger, "preserve ledger unexpectedly carries a wind loss")
        native = 0.0
    else:
        native = native_ledger.get(_WIND_LOSS_KEY)
        _require(type(native) is float and math.isfinite(native) and native >= 0.0, "native wind loss total missing or invalid")
    _require(native.hex() == total.hex(), "native wind loss total differs from accepted receipts")
    return native


def check_wind_policy_context(wind_context, policy):
    record = wind_context.record()
    _require(type(record) is dict and record.get("soil_water_policy", "preserve") == policy,
             "native WindContext policy differs from the sealed wrapper policy")


def _field(value, name):
    return value[name] if isinstance(value, Mapping) else getattr(value, name)


def save_restart(run, root, *, next_event_index, initial_inventory, setup):
    """Write the genuine native file first; the envelope is the acceptance marker."""
    from maple_syrup import floating_boundary_checkpoint_cuda as native
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    root = root.resolve(strict=True)
    _require(next_event_index == len(run.accepted), "checkpoint cursor is not the accepted prefix")
    head = run.lineage.head
    _require(type(head).__name__ == "Boundary" and head.role == "boundary", "checkpoint needs accepted native boundary")
    events = schedule_events(dict(identity=run.restart_identity, setup=setup,
        epoch=getattr(run, "restart_epoch", {"kind": "original", "prefix_accounting_complete": True})))
    _require(type(next_event_index) is int and 0 <= next_event_index <= len(events),
             "checkpoint cursor is outside the schedule")
    wind_loss = wind_loss_profile(run.restart_identity.get("profile"))
    if wind_loss:
        mode = run.restart_identity["wind_soil_water_policy"]
        check_wind_policy_context(run.wind_context, mode)
        loss_total = audit_wind_erosion_loss(head.ledger, mode, run.winds, run.accepted)
    label = "initial" if next_event_index == 0 else events[next_event_index - 1]
    name = f"after_{next_event_index:02d}_{label}"
    closure_history = list(getattr(run, "closure_history", ()))
    if getattr(run, "prepared_migration_checkpoint", None) is None:
        saved = native.save_accepted_boundary_checkpoint_cuda(root / (name + ".native"), run.lineage,
            run.checkpoint_factory, run.restart_identity, original_topology=run.original_topology,
            wind_context=run.wind_context, closure_history=closure_history, terrain_source=run.terrain_source,
            **run.quota())
    else:
        from masy.paired_source_migration import consume_prepared_checkpoint
        saved = consume_prepared_checkpoint(run, root / (name + ".native"), next_event_index)
    receipts = dict(schema=RECEIPTS_SCHEMA, occurrences=run.occurrences, winds=run.winds,
                    closures=run.closures, closure_history=closure_history)
    receipt_ref = publish_record(root / (name + ".receipts.json"), receipts, MAX_RECEIPTS_BYTES)
    state = {key: getattr(run, key) for key in _STATE_KEYS}
    if wind_loss:
        state[_WIND_LOSS_KEY] = loss_total
    envelope = dict(schema=SCHEMA, identity=run.restart_identity,
        native=dict(directory=name + ".native", manifest_sha256=_field(saved, "manifest_sha256")),
        receipts=dict(file=Path(receipt_ref["path"]).name, sha256=receipt_ref["sha256"]),
        next_event_index=next_event_index,
        head=dict(role=head.role, time_s_hex=float(head.t_s).hex(), topology_sha256=head.routing[0].topology_sha256),
        state=state, setup=setup, initial_inventory_hex=[float(v).hex() for v in initial_inventory],
        epoch=getattr(run, "restart_epoch", {"kind": "original", "prefix_accounting_complete": True}),
        outputs=dict(current_directory=str(run.out.resolve()),
                     parent=getattr(run, "restart_parent_outputs", None), movie_frames=run.counters["movie_frames"]),
        parent_envelope_sha256=getattr(run, "parent_restart_sha256", None))
    validate_envelope(envelope)
    ref = publish_record(root / (name + ".json"), envelope)
    run.parent_restart_sha256 = ref["sha256"]
    return ref


def restore_restart(run, envelope, receipts, native_directory):
    """Restore native authority, then install wrapper counters without running events."""
    from maple_syrup import floating_boundary_checkpoint_cuda as native
    _require(canonical(envelope["identity"]) == canonical(run.restart_identity), "restart identity differs")
    loaded = native.load_accepted_boundary_checkpoint_cuda(native_directory, run.checkpoint_factory,
        run.restart_identity, envelope["native"]["manifest_sha256"], original_topology=run.original_topology,
        bed_context=run.context, terrain_source=run.terrain_source, expected_device_id=run.policy.device_id,
        **run.quota())
    return _install_loaded_restart(run, envelope, receipts, loaded)


def _install_loaded_restart(run, envelope, receipts, loaded):
    """Install accounting only after an owning native load/migration succeeded."""
    _require(canonical(envelope["identity"]) == canonical(run.restart_identity), "restart identity differs")
    lineage, head = _field(loaded, "lineage"), _field(loaded, "head")
    _require(lineage.head is head and head.role == "boundary"
             and float(head.t_s).hex() == envelope["head"]["time_s_hex"]
             and head.routing[0].topology_sha256 == envelope["head"]["topology_sha256"],
             "restored native boundary differs from wrapper envelope")
    if wind_loss_profile(envelope["identity"].get("profile")):
        mode = envelope["identity"]["wind_soil_water_policy"]
        check_wind_policy_context(_field(loaded, "wind_context"), mode)
        loss = audit_wind_erosion_loss(head.ledger, mode, receipts["winds"], envelope["state"]["accepted"])
        _require(loss.hex() == envelope["state"][_WIND_LOSS_KEY].hex(), "native and wrapper wind-loss totals differ")
    run.check_boundary(head)
    for native_key, wrapper_key in (("rain_m3", "rain_m3"), ("drainage_m3", "drainage_m3"),
                                     ("outlet_export_m3", "export_m3")):
        _require(float(head.ledger[native_key]).hex() == envelope["state"][wrapper_key].hex(),
                 "native and wrapper cumulative water ledgers differ")
    _require(int(head.ledger["n_occurrences"]) == envelope["state"]["counters"]["water_occurrences"],
             "native and wrapper occurrence counts differ")
    for name in _STATE_KEYS:
        setattr(run, name, envelope["state"][name])
    run.occurrences, run.winds, run.closures = receipts["occurrences"], receipts["winds"], receipts["closures"]
    run.closure_history = receipts["closure_history"]
    run.lineage, run.wind_context = lineage, _field(loaded, "wind_context")
    run.native = run.footprint_of(head)
    run.restart_epoch, run.restart_parent_outputs = envelope["epoch"], envelope["outputs"]
    return head
