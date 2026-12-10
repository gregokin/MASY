"""Versioned, data-only library of ordered `masy.dense_schedule.v1` schedules.

A schedule is an ordered list of wind and rain events in the existing
`masy.dense_schedule.v1` input form. Scientific meaning, numeric domains and
the canonical digest belong to `masy.dense_schedule.DenseSchedule`; this module
only stores authored drafts, versions them, and asks that validator.

Scope limits, stated so the GUI does not imply more:

* No fixed-calendar, nominal-daily, interevent or growth scheduling. Inputs are
  relative durations only; absolute/calendar keys are refused even in drafts.
* `recession_guard_s` is a finite guard after rainfall ends, NOT a planned
  event duration. Native water completion time and wind settlement time are
  unknown until a native run determines them. Nothing here sums durations
  into a timeline end.
* Attaching a schedule to a case stores MSL metadata (`schedule_binding`) on a
  new case revision. Native case documents (for example `wind.yaml` blocks)
  are not replaced, no source is rebound and nothing is executed;
  `execution_ready` is always False.
* No native model is imported here and no default forcing values are invented.

Storage uses the existing `records` table with two namespaced kinds:
`schedule_revision` (immutable, id ``<schedule_id>/<revision:010d>``) and
`schedule_head` (one mutable pointer per schedule id). Head guard and append
happen in one `BEGIN IMMEDIATE` transaction so concurrent writers in separate
processes cannot silently overwrite each other.
"""
from __future__ import annotations

import copy
import json
import sqlite3
import uuid
from pathlib import Path

from masy.dense_schedule import (EVENT_KINDS, SCHEDULE_SCHEMA, DenseSchedule, DenseScheduleError,
                                 _ABSOLUTE_TOKENS, _INTERVAL_KEYS, _RAIN_KEYS, _WIND_KEYS, _number)

from .documents import GuiError, canonical, mode_checked, name_checked, plain
from .store import digest, now

REVISION_KIND = "schedule_revision"
HEAD_KIND = "schedule_head"
REVISION_SCHEMA = "msl.schedule-revision.v1"
BINDING_SCHEMA = "msl.schedule-binding.v1"
VALIDATOR = "masy.dense_schedule.DenseSchedule.from_input"
REVISION_PAGE = 20
MAX_REVISION = 1_000_000_000
# GUI engineering budgets (not scientific limits); overridable via limits.
DEFAULT_MAX_EVENTS = 1000
DEFAULT_MAX_INTERVALS = 10_000

RECESSION_NOTE = ("recession_guard_s is a finite guard after rainfall ends, not a planned event duration. "
                  "Native water completion and wind settlement times are unknown until a native run determines them.")
BINDING_NOTE = ("Schedule binding is MSL case metadata only. Native case documents are unchanged, no source is "
                "rebound and no run is started or prepared; execution_ready is false.")
GROWTH_NOTE = ("masy.dense_schedule.v1 has no interevent, daily or growth periods; binding it to a growing-plant "
               "mode schedules no evapotranspiration or growth.")

_EVENT_KEYS = {"wind": _WIND_KEYS, "rain": _RAIN_KEYS}
_TOP_KEYS = frozenset({"schema", "events"})
_BINDING_IDENTITY = ("schedule_id", "schedule_revision", "revision_id", "schedule_sha256")


# --------------------------------------------------------------------------
# Small checks
# --------------------------------------------------------------------------

def _limits(limits):
    events = limits.get("max_schedule_events", DEFAULT_MAX_EVENTS)
    intervals = limits.get("max_schedule_intervals", DEFAULT_MAX_INTERVALS)
    for value in (events, intervals):
        if type(value) is not int or value <= 0:
            raise GuiError("limits", "Schedule event/interval budgets must be positive integers.")
    return events, intervals


def _check_id(value, code="schedule_id"):
    if type(value) is not str or len(value) != 32 or any(c not in "0123456789abcdef" for c in value):
        raise GuiError(code, "Unknown schedule.", 404)
    return value


def _check_revision(value, code="schedule_revision"):
    if type(value) is not int or not 1 <= value <= MAX_REVISION:
        raise GuiError(code, "Select an exact saved schedule revision (a positive integer).")
    return value


def _check_keys(data, allowed, required=()):
    if type(data) is not dict:
        raise GuiError("schedule_request", "Schedule requests must be JSON objects.")
    unknown = set(data) - set(allowed)
    if unknown:
        raise GuiError("schedule_request", f"Unsupported schedule request field(s): {sorted(map(str, unknown))[:10]}")
    missing = [k for k in required if k not in data]
    if missing:
        raise GuiError("schedule_request", f"Missing schedule request field(s): {missing}")
    return data


def _row_id(schedule_id, revision):
    return f"{schedule_id}/{revision:010d}"


def _scalar(value, where):
    """Draft field value: not yet entered (null) or a plain finite JSON number.

    Reuse the owning numeric primitive to refuse lossy browser JSON values
    (notably negative zero and inexact integers). Signs/ranges and complete
    event meaning remain the full validator's decision."""
    if value is None:
        return None
    try:
        _number(value, where)
    except (DenseScheduleError, OverflowError) as exc:
        raise GuiError("schedule_value", str(exc)) from None
    return value


def _fields(table, allowed, where):
    if type(table) is not dict:
        raise GuiError("schedule_shape", f"{where} must be an object.")
    unknown = [k for k in table if k not in allowed]
    if unknown:
        if any(type(k) is not str for k in unknown):
            raise GuiError("schedule_shape", f"{where} has a non-string key.")
        absolute = sorted(k for k in unknown if any(t in k.lower() for t in _ABSOLUTE_TOKENS))
        if absolute:
            raise GuiError("schedule_absolute_time",
                           f"{where} carries absolute/calendar/native time field(s) {absolute[:10]}; schedules use "
                           "relative durations only.")
        raise GuiError("schedule_key", f"{where} has unsupported field(s) {sorted(unknown)[:10]}.")
    return table


def document_checked(document, limits):
    """Structural draft check with budgets; returns a detached plain copy.

    Accepts drafts whose physical fields are missing or null. Refuses any
    unknown key (including absolute-time keys), unknown event kinds, nested
    values and budgets exceeded. Scientific validity is reported separately
    by the actual validator."""
    max_events, max_intervals = _limits(limits)
    _fields(document, _TOP_KEYS, "schedule")
    if document.get("schema") != SCHEDULE_SCHEMA:
        raise GuiError("schedule_schema", f"Only the {SCHEDULE_SCHEMA} ordered event-list meaning is supported.")
    events = document.get("events", [])
    if type(events) is not list:
        raise GuiError("schedule_shape", "schedule.events must be a list.")
    if len(events) > max_events:
        raise GuiError("schedule_events_budget", f"Schedule exceeds the configured {max_events} event budget.", 413)
    out, intervals_total = [], 0
    for index, event in enumerate(events):
        where = f"events[{index}]"
        if type(event) is not dict:
            raise GuiError("schedule_shape", f"{where} must be an object.")
        kind = event.get("kind")
        if type(kind) is not str or kind not in EVENT_KINDS:
            raise GuiError("schedule_event_kind", f"{where}.kind must be one of {list(EVENT_KINDS)}.")
        _fields(event, _EVENT_KEYS[kind], where)
        clean = {"kind": kind}
        for key, value in event.items():
            if key == "kind":
                continue
            if key == "intervals":
                if type(value) is not list:
                    raise GuiError("schedule_shape", f"{where}.intervals must be a list.")
                intervals_total += len(value)
                if intervals_total > max_intervals:
                    raise GuiError("schedule_intervals_budget",
                                   f"Schedule exceeds the configured {max_intervals} rain-interval budget.", 413)
                rows = []
                for i, item in enumerate(value):
                    _fields(item, _INTERVAL_KEYS, f"{where}.intervals[{i}]")
                    rows.append({k: _scalar(v, f"{where}.intervals[{i}].{k}") for k, v in item.items()})
                clean["intervals"] = rows
            else:
                clean[key] = _scalar(value, f"{where}.{key}")
        out.append(clean)
    result = {"schema": SCHEDULE_SCHEMA, "events": out}
    size = len(canonical(result))
    if size > limits["max_document_bytes"] or size > limits.get("max_request_bytes", size):
        raise GuiError("schedule_bytes", "Schedule exceeds the configured document byte budget.", 413)
    return result


def _counts(document):
    kinds = {kind: 0 for kind in EVENT_KINDS}
    intervals = 0
    for event in document["events"]:
        kinds[event["kind"]] += 1
        intervals += len(event.get("intervals", []))
    return kinds, intervals


def validate_document(document):
    """Ask the actual validator. Returns (summary, DenseSchedule-or-None).

    The validator stops at its first error, so at most one finding is
    reported per call; a draft may have further problems after fixing it."""
    kinds, intervals = _counts(document)
    summary = {"validator": VALIDATOR, "schedule_schema": SCHEDULE_SCHEMA, "valid": False, "findings": [],
               "schedule_sha256": None, "event_count": len(document["events"]), "interval_count": intervals,
               "event_kinds": kinds}
    try:
        schedule = DenseSchedule.from_input(copy.deepcopy(document))
    except DenseScheduleError as exc:
        summary["findings"] = [{"severity": "error", "code": exc.code, "message": exc.detail}]
        return summary, None
    summary["valid"], summary["schedule_sha256"] = True, schedule.digest
    return summary, schedule


def mode_findings(mode, kinds):
    """Event-kind compatibility with a native mode (wind/water flags only)."""
    flags = mode_checked(mode)
    findings = []
    if kinds.get("wind") and not flags["wind"]:
        findings.append({"severity": "error", "code": "schedule_mode",
                         "message": f"{flags['label']} has no wind; the schedule has {kinds['wind']} wind event(s)."})
    if kinds.get("rain") and not flags["water"]:
        findings.append({"severity": "error", "code": "schedule_mode",
                         "message": f"{flags['label']} has no water; the schedule has {kinds['rain']} rain event(s)."})
    return findings


# --------------------------------------------------------------------------
# Reads
# --------------------------------------------------------------------------

def _revision_id(payload):
    return digest(canonical({k: v for k, v in payload.items() if k != "revision_id"}))


def _decode_revision(text, schedule_id, revision):
    try:
        value = json.loads(text)
    except ValueError:
        value = None
    if (type(value) is not dict or value.get("schedule_id") != schedule_id or value.get("revision") != revision
            or value.get("schema") != REVISION_SCHEMA):
        raise GuiError("schedule_damaged", "The saved schedule revision is unreadable or misfiled.", 409)
    try:
        same = _revision_id(value) == value.get("revision_id")
    except (TypeError, ValueError):
        same = False
    if not same:
        raise GuiError("schedule_damaged", "The saved schedule revision identity no longer matches its contents.", 409)
    return value


def _head(db, schedule_id):
    row = db.execute("SELECT payload FROM records WHERE kind=? AND id=?", (HEAD_KIND, schedule_id)).fetchone()
    if row is None:
        return None
    try:
        head = json.loads(row[0])
    except ValueError:
        head = None
    if (type(head) is not dict or head.get("schedule_id") != schedule_id or type(head.get("revision")) is not int
            or type(head.get("revision_id")) is not str):
        raise GuiError("schedule_damaged", "The schedule head pointer is unreadable.", 409)
    return head


def _load(db, schedule_id, revision):
    row = db.execute("SELECT payload FROM records WHERE kind=? AND id=?",
                     (REVISION_KIND, _row_id(schedule_id, revision))).fetchone()
    if row is None:
        raise GuiError("schedule_id", "Unknown schedule or revision.", 404)
    return _decode_revision(row[0], schedule_id, revision)


def _read(store):
    db = store.connect()
    db.execute("BEGIN")
    return db


def get(store, schedule_id, revision=None):
    """Exact saved revision (head when `revision` is None), digest-verified."""
    _check_id(schedule_id)
    if revision is not None:
        _check_revision(revision)
    db = _read(store)
    try:
        head = _head(db, schedule_id)
        if head is None:
            raise GuiError("schedule_id", "Unknown schedule.", 404)
        value = _load(db, schedule_id, head["revision"] if revision is None else revision)
        if value["revision"] == head["revision"] and value["revision_id"] != head["revision_id"]:
            raise GuiError("schedule_damaged", "The schedule head does not match its saved revision.", 409)
    finally:
        db.rollback()
        db.close()
    return value


def _summary(value):
    validation = value.get("validation") or {}
    return {"id": value["schedule_id"], "name": value.get("name"), "revision": value["revision"],
            "revision_id": value["revision_id"], "updated_at": value.get("created_at"),
            "valid": validation.get("valid"), "event_count": validation.get("event_count"),
            "interval_count": validation.get("interval_count"), "event_kinds": validation.get("event_kinds"),
            "schedule_sha256": validation.get("schedule_sha256"),
            "origin": (value.get("provenance") or {}).get("relation"), "integrity": "ok"}


def list_schedules(store):
    """Latest revision summary per schedule id, newest first.

    A damaged head is listed with its integrity rather than hiding others."""
    db = _read(store)
    try:
        rows = db.execute("SELECT id FROM records WHERE kind=?", (HEAD_KIND,)).fetchall()
        out = []
        for (schedule_id,) in rows:
            try:
                head = _head(db, schedule_id)
                value = _load(db, schedule_id, head["revision"])
                if value["revision_id"] != head["revision_id"]:
                    raise GuiError("schedule_damaged", "head mismatch", 409)
                out.append(_summary(value))
            except GuiError as exc:
                out.append({"id": schedule_id, "integrity": exc.code, "updated_at": None})
    finally:
        db.rollback()
        db.close()
    out.sort(key=lambda item: item.get("updated_at") or "", reverse=True)
    return out


def list_revisions(store, schedule_id, page=0):
    """Bounded newest-first revision metadata; documents are not returned."""
    _check_id(schedule_id)
    if type(page) is not int or not 0 <= page <= 100_000:
        raise GuiError("revision_page", "Revision page must be a nonnegative integer.")
    low, high = schedule_id + "/", schedule_id + "0"  # "0" sorts directly after "/"
    db = _read(store)
    try:
        head = _head(db, schedule_id)
        if head is None:
            raise GuiError("schedule_id", "Unknown schedule.", 404)
        total, = db.execute("SELECT COUNT(*) FROM records WHERE kind=? AND id>=? AND id<?",
                            (REVISION_KIND, low, high)).fetchone()
        rows = db.execute("SELECT id, payload FROM records WHERE kind=? AND id>=? AND id<? ORDER BY id DESC "
                          "LIMIT ? OFFSET ?", (REVISION_KIND, low, high, REVISION_PAGE, page * REVISION_PAGE)).fetchall()
    finally:
        db.rollback()
        db.close()
    items = []
    for row_id, text in rows:
        try:
            number = int(row_id.rsplit("/", 1)[1])
        except ValueError:
            items.append({"row": row_id, "integrity": "damaged", "is_head": False})
            continue
        try:
            value = _decode_revision(text, schedule_id, number)
        except GuiError:
            items.append({"revision": number, "integrity": "damaged", "is_head": number == head["revision"]})
            continue
        item = _summary(value)
        item.pop("id")
        item.update(parent=value.get("parent"), previous_head=value.get("previous_head"),
                    is_head=number == head["revision"])
        if item["is_head"] and value["revision_id"] != head["revision_id"]:
            item["integrity"] = "damaged"
        items.append(item)
    return {"schedule_id": schedule_id, "head_revision": head["revision"], "total": total, "page": page,
            "page_size": REVISION_PAGE, "items": items}


# --------------------------------------------------------------------------
# Writes
# --------------------------------------------------------------------------

def _payload(schedule_id, revision, name, document, *, parent, previous_head, provenance):
    validation, normalized = validate_document(document)
    validator_identity = {n: digest((Path(__file__).parents[1] / n).read_bytes()) for n in ("dense_schedule.py", "clock.py")}
    payload = {"schema": REVISION_SCHEMA, "schedule_id": schedule_id, "revision": revision, "name": name,
               "document": document, "validation": validation, "parent": parent, "previous_head": previous_head,
               "provenance": provenance, "created_at": now(), "recession_note": RECESSION_NOTE,
               "validator_source_sha256": validator_identity,
               "normalized_record": normalized.as_record() if normalized else None}
    payload["revision_id"] = _revision_id(payload)
    return payload


def _publish(store, schedule_id, base_revision, build):
    """Append one immutable revision and move the head, in one transaction.

    `base_revision` None means the id must not exist yet. `build(head_value)`
    receives the verified current head revision (or None) and returns
    (name, document, parent, provenance), or None for "no change"."""
    db = store.connect()
    try:
        db.execute("BEGIN IMMEDIATE")
        head = _head(db, schedule_id)
        current = None
        if head is not None:
            current = _load(db, schedule_id, head["revision"])
            if current["revision_id"] != head["revision_id"]:
                raise GuiError("schedule_damaged", "The schedule head does not match its saved revision.", 409)
        if head is None and base_revision is not None:
            raise GuiError("schedule_id", "Unknown schedule.", 404)
        if (head["revision"] if head else None) != base_revision:
            raise GuiError("revision_conflict", "This schedule was changed elsewhere. Reopen it or save your draft "
                           "as a new schedule; nothing was overwritten.", 409)
        built = build(current)
        if built is None:
            db.rollback()
            return current
        name, document, parent, provenance = built
        revision = (head["revision"] if head else 0) + 1
        if revision > MAX_REVISION:
            raise GuiError("schedule_revision", "Schedule revision budget exhausted; duplicate the schedule.")
        previous = None if head is None else {"revision": head["revision"], "revision_id": head["revision_id"]}
        payload = _payload(schedule_id, revision, name, document, parent=parent, previous_head=previous,
                           provenance=provenance)
        encoded = canonical(payload).decode()
        if len(encoded) > 2 * store.limits["max_document_bytes"] + 65_536:
            raise GuiError("schedule_bytes", "Schedule revision exceeds the configured document byte budget.", 413)
        store.require_space(len(encoded) * 4 + 65_536)
        new_head = {"id": schedule_id, "schedule_id": schedule_id, "revision": revision,
                    "revision_id": payload["revision_id"], "name": name, "updated_at": payload["created_at"]}
        try:
            db.execute("INSERT INTO records VALUES(?,?,?)", (REVISION_KIND, _row_id(schedule_id, revision), encoded))
        except sqlite3.IntegrityError:
            raise GuiError("revision_conflict", "That schedule revision already exists; nothing was overwritten.",
                           409) from None
        head_text = canonical(new_head).decode()
        if head is None:
            db.execute("INSERT INTO records VALUES(?,?,?)", (HEAD_KIND, schedule_id, head_text))
        else:
            changed = db.execute("UPDATE records SET payload=? WHERE kind=? AND id=?",
                                 (head_text, HEAD_KIND, schedule_id)).rowcount
            if changed != 1:
                raise GuiError("revision_conflict", "The schedule head changed during save.", 409)
        db.commit()
        return payload
    except BaseException:
        db.rollback()
        raise
    finally:
        db.close()


def _identity(value):
    return {"schedule_id": value["schedule_id"], "revision": value["revision"], "revision_id": value["revision_id"]}


def create(service, data):
    """New schedule id with revision 1. Drafts are allowed and saved with
    valid=False plus the actual validator finding."""
    _check_keys(data, {"name", "schedule"}, ("name",))
    name = name_checked(data["name"])
    document = document_checked(data.get("schedule", {"schema": SCHEDULE_SCHEMA, "events": []}), service.limits)
    schedule_id = uuid.uuid4().hex
    return _publish(service.store, schedule_id, None,
                    lambda _: (name, document, None, {"relation": "created"}))


def save(service, schedule_id, data):
    """New revision guarded by the exact current head `base_revision`.

    Optional `loaded_revision` records which saved version the edits started
    from (default: the base head); the head guard is unaffected."""
    _check_id(schedule_id)
    _check_keys(data, {"base_revision", "name", "schedule", "loaded_revision"}, ("base_revision",))
    base = _check_revision(data["base_revision"], "base_revision")
    name = name_checked(data["name"]) if "name" in data else None
    document = document_checked(data["schedule"], service.limits) if "schedule" in data else None
    loaded = None
    if "loaded_revision" in data:
        loaded = get(service.store, schedule_id, _check_revision(data["loaded_revision"], "loaded_revision"))
        if loaded["revision"] > base:
            raise GuiError("loaded_revision", "The loaded revision cannot be newer than the base head.")

    def build(current):
        new_name = current["name"] if name is None else name
        new_doc = current["document"] if document is None else document
        origin = current if loaded is None else loaded
        if canonical([new_name, new_doc]) == canonical([current["name"], current["document"]]):
            return None  # nothing changed: no new revision
        return new_name, new_doc, _identity(origin), {"relation": "edited"}

    return _publish(service.store, schedule_id, base, build)


def _strategy_apply(base_events, chosen, strategy, insert_index, prefix=""):
    events = copy.deepcopy(base_events)
    if strategy != "insert" and insert_index is not None:
        raise GuiError(f"{prefix}insert_index", "An insertion position applies only to the insert strategy.")
    if strategy == "replace":
        events = chosen
    elif strategy == "append":
        events.extend(chosen)
    elif strategy == "insert":
        if type(insert_index) is not int or not 0 <= insert_index <= len(events):
            raise GuiError(f"{prefix}insert_index", "Choose an existing insertion position (including the end).")
        events[insert_index:insert_index] = chosen
    else:
        raise GuiError(f"{prefix}strategy", "Choose replace, append or insert for the selected schedule events.")
    return events


def _indices(value, count, code, *, default_all=False):
    if value is None and default_all:
        return list(range(count))
    if (type(value) is not list or not value or len(value) > count
            or any(type(i) is not int or not 0 <= i < count for i in value) or len(set(value)) != len(value)):
        raise GuiError(code, "Select distinct existing source event indices.")
    return list(value)


def import_events(service, schedule_id, data):
    """Copy selected donor events (in the given index order) into a new
    revision of the target schedule. The donor revision is only read."""
    _check_id(schedule_id)
    _check_keys(data, {"base_revision", "donor_schedule_id", "donor_revision", "indices", "strategy",
                       "insert_index"}, ("base_revision", "donor_schedule_id", "donor_revision", "indices", "strategy"))
    base = _check_revision(data["base_revision"], "base_revision")
    donor = get(service.store, _check_id(data["donor_schedule_id"], "donor_schedule_id"),
                _check_revision(data["donor_revision"], "donor_revision"))
    source = donor["document"]["events"]
    indices = _indices(data["indices"], len(source), "indices")
    chosen = [copy.deepcopy(source[i]) for i in indices]

    def build(current):
        events = _strategy_apply(current["document"]["events"], chosen, data["strategy"], data.get("insert_index"))
        document = document_checked({"schema": SCHEDULE_SCHEMA, "events": events}, service.limits)
        receipt = {"relation": "imported_events", "donor": _identity(donor), "indices": indices,
                   "strategy": data["strategy"], "insert_index": data.get("insert_index"),
                   "target_parent": _identity(current), "selected_sha256": digest(canonical(chosen))}
        return current["name"], document, _identity(current), receipt

    return _publish(service.store, schedule_id, base, build)


def preview(service, data):
    """Validate a draft without saving. Returns the actual validator digest
    and normalized record when valid; optional `mode` adds kind checks."""
    _check_keys(data, {"schedule", "mode"}, ("schedule",))
    document = document_checked(data["schedule"], service.limits)
    validation, schedule = validate_document(document)
    result = dict(validation, notes=[RECESSION_NOTE], record=None, input=None)
    if schedule is not None:
        result["record"], result["input"] = schedule.as_record(), schedule.as_input()
    if "mode" in data:
        result["mode_findings"] = mode_findings(data["mode"], validation["event_kinds"])
        if mode_checked(data["mode"])["growth"]:
            result["notes"].append(GROWTH_NOTE)
    return result


# --------------------------------------------------------------------------
# Case bindings
# --------------------------------------------------------------------------

def parse_text(service, data):
    """Parse uploaded JSON before browser binary64 conversion can lose data."""
    _check_keys(data, {"text"}, ("text",))
    text = data["text"]
    if type(text) is not str or len(text.encode("utf-8")) > service.limits["max_document_bytes"]:
        raise GuiError("schedule_bytes", "Schedule JSON exceeds the configured document allowance.", 413)
    def pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                raise GuiError("schedule_json", "Schedule JSON keys must be unique.")
            out[key] = value
        return out
    try:
        document = document_checked(plain(json.loads(text, object_pairs_hook=pairs)), service.limits)
    except GuiError:
        raise
    except (ValueError, RecursionError) as exc:
        raise GuiError("schedule_json", "Invalid or excessively nested schedule JSON.") from exc
    validation, _ = validate_document(document)
    return {"document": document, "validation": validation}


def _valid_schedule(value):
    validation, schedule = validate_document(value["document"])
    if schedule is None:
        detail = validation["findings"][0]["message"] if validation["findings"] else "invalid"
        raise GuiError("schedule_invalid", f"Schedule revision {value['revision']} is not valid: {detail}", 422)
    return validation, schedule


def _binding(value, validation, mode, provenance):
    findings = mode_findings(mode, validation["event_kinds"])
    if findings:
        raise GuiError("schedule_mode", " ".join(f["message"] for f in findings), 422)
    notes = [BINDING_NOTE, RECESSION_NOTE]
    if mode_checked(mode)["growth"]:
        notes.append(GROWTH_NOTE)
    return {"schema": BINDING_SCHEMA, "schedule_id": value["schedule_id"], "schedule_revision": value["revision"],
            "revision_id": value["revision_id"], "schedule_sha256": validation["schedule_sha256"],
            "schedule_schema": SCHEDULE_SCHEMA, "name": value["name"], "event_kinds": validation["event_kinds"],
            "event_count": validation["event_count"], "mode": mode, "provenance": provenance,
            "execution_ready": False, "notes": notes}


def resolve_binding(store, binding):
    """Exact schedule revision referenced by a binding, re-validated now."""
    if type(binding) is not dict or any(k not in binding for k in _BINDING_IDENTITY):
        raise GuiError("schedule_binding", "Malformed schedule binding.", 409)
    value = get(store, _check_id(binding["schedule_id"]), _check_revision(binding["schedule_revision"]))
    validation, schedule = _valid_schedule(value)
    if value["revision_id"] != binding["revision_id"] or schedule.digest != binding["schedule_sha256"]:
        raise GuiError("schedule_binding", "The bound schedule revision no longer matches its recorded identity.", 409)
    return value, validation, schedule


def binding_status(store, case):
    """Read-only check of a case's current binding (for example after a mode
    edit through the ordinary case save path). Never mutates or rebinds."""
    binding = case.get("schedule_binding")
    if not binding:
        return {"bound": False, "resolvable": None, "mode_findings": [], "execution_ready": False}
    try:
        _, validation, _ = resolve_binding(store, binding)
    except GuiError as exc:
        return {"bound": True, "resolvable": False, "error": {"code": exc.code, "message": exc.message},
                "mode_findings": [], "execution_ready": False}
    return {"bound": True, "resolvable": True, "mode_findings": mode_findings(case["mode"], validation["event_kinds"]),
            "execution_ready": False}


def _short(binding):
    return None if not binding else {k: binding.get(k) for k in _BINDING_IDENTITY}


def attach(service, case_id, data):
    """Bind an exact valid schedule revision to a new case revision."""
    _check_keys(data, {"base_revision", "schedule_id", "schedule_revision"},
                ("base_revision", "schedule_id", "schedule_revision"))
    base = data["base_revision"]
    if type(base) is not int:
        raise GuiError("revision_conflict", "Supply the exact case base revision.", 409)
    case = service.store.get(case_id)
    if case["revision"] != base:
        raise GuiError("revision_conflict", "This case was changed elsewhere. Reload before attaching a schedule.", 409)
    value = get(service.store, _check_id(data["schedule_id"]), _check_revision(data["schedule_revision"]))
    validation, _ = _valid_schedule(value)
    provenance = {"relation": "attached", "previous_binding": _short(case.get("schedule_binding"))}
    binding = _binding(value, validation, case["mode"], provenance)
    case["schedule_binding"] = binding
    saved = service.store.save(case, base)
    return {"case": saved, "schedule_binding": binding, "execution_ready": False, "note": BINDING_NOTE}


def _derived(store, schedule_id, name, document, provenance):
    """Insert revision 1 of a deterministic derived schedule, or reuse an
    identical existing one. Never touches any other schedule head."""
    db = store.connect()
    try:
        db.execute("BEGIN IMMEDIATE")
        head = _head(db, schedule_id)
        if head is not None:
            value = _load(db, schedule_id, 1)
            if canonical([value["name"], value["document"], value["provenance"]]) != canonical([name, document,
                                                                                                   provenance]):
                raise GuiError("schedule_collision", "A derived schedule id already holds different content.", 409)
            db.rollback()
            return value
        db.rollback()
    finally:
        db.close()
    try:
        return _publish(store, schedule_id, None, lambda _: (name, document, None, provenance))
    except GuiError as exc:
        if exc.code != "revision_conflict":
            raise
        return _derived(store, schedule_id, name, document, provenance)  # concurrent identical publication


def import_case_schedule(store, target, donor, data):
    """Candidate binding for components.preview; target case and every
    existing schedule head stay unchanged. A subset/merge is stored as an
    immutable derived schedule (deterministic id, reused if identical)."""
    if not donor.get("schedule_binding"):
        raise GuiError("schedule_missing", "The source case revision has no schedule binding to import.", 422)
    source, _, _ = resolve_binding(store, donor["schedule_binding"])
    events = source["document"]["events"]
    indices = _indices(data.get("schedule_indices"), len(events), "schedule_indices", default_all=True)
    strategy = data.get("schedule_strategy")
    chosen = [copy.deepcopy(events[i]) for i in indices]
    base_events, target_source = [], None
    if target.get("schedule_binding") and strategy in ("append", "insert"):
        target_source, _, _ = resolve_binding(store, target["schedule_binding"])
        base_events = target_source["document"]["events"]
    merged = _strategy_apply(base_events, chosen, strategy, data.get("schedule_insert_index"), "schedule_")
    receipt = {"relation": "case_import", "donor_case": {"case_id": donor["id"], "revision": donor["revision"],
                                                        "revision_id": donor["revision_id"]},
               "donor_schedule": _identity(source), "indices": indices, "strategy": strategy,
               "insert_index": data.get("schedule_insert_index"),
               "target_case": {"case_id": target["id"], "revision": target["revision"],
                               "revision_id": target["revision_id"]},
               "target_schedule": None if target_source is None else _identity(target_source),
               "previous_binding": _short(target.get("schedule_binding"))}
    document = document_checked({"schema": SCHEDULE_SCHEMA, "events": merged}, store.limits)
    validation, schedule = validate_document(document)
    if schedule is None:
        raise GuiError("schedule_invalid", f"The imported schedule is not valid: "
                       f"{validation['findings'][0]['message']}", 422)
    findings = mode_findings(target["mode"], validation["event_kinds"])
    if findings:  # refuse before any derived record is stored
        raise GuiError("schedule_mode", " ".join(f["message"] for f in findings), 422)
    if canonical(merged) == canonical(events):
        value = source  # full, unchanged import binds the donor's exact revision
    else:
        derived_id = digest(canonical({"derived": receipt, "document": document}))[:32]
        name = name_checked(source["name"][:140].rstrip() + " (case import)")
        value = _derived(store, derived_id, name, document, receipt)
    validation, _ = _valid_schedule(value)
    return _binding(value, validation, target["mode"], receipt)


def copy_bound_schedule(source_store, dest_store, binding):
    """Make a binding resolvable in `dest_store` without mutating any case.

    The exact referenced revision's document is published in the destination
    as revision 1 of a deterministic schedule id; source library, schedule
    identity, parent and provenance are recorded. Reused if already copied."""
    value, validation, _ = resolve_binding(source_store, binding)
    mode = mode_checked(binding.get("mode"))["id"]
    try:
        if resolve_binding(dest_store, binding)[0]["revision_id"] == value["revision_id"]:
            return binding  # identical revision already resolvable at the same identity
    except GuiError:
        pass
    origin = {"library": str(source_store.root), **_identity(value), "schedule_sha256": validation["schedule_sha256"]}
    # Provenance is copied one level deep only, so repeated copies stay bounded.
    record_provenance = {"relation": "library_copy", "source": origin, "source_parent": value.get("parent"),
                         "source_provenance": {k: v for k, v in (value.get("provenance") or {}).items()
                                               if k != "source_provenance"}}
    dest_id = digest(canonical({"copied": _identity(value)}))[:32]
    copied = _derived(dest_store, dest_id, value["name"], value["document"], record_provenance)
    validation, _ = _valid_schedule(copied)
    binding_provenance = {"relation": "library_copy", "source": origin,
                          "source_binding_provenance": {k: v for k, v in (binding.get("provenance") or {}).items()
                                                        if k != "source_binding_provenance"}}
    return _binding(copied, validation, mode, binding_provenance)
