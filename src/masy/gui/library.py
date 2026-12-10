"""Explicit worker-side library locations; no implicit migration or overwrite."""
from __future__ import annotations

import heapq
import json
from pathlib import Path
import sqlite3

from .documents import GuiError
from .store import Store, digest


class Libraries:
    PAGE = 40
    RESERVED = frozenset({".git", ".agents", ".codex", ".venv", ".venv-cupy", "blobs", "scratch", "native"})

    def __init__(self, initial, limits, allowed=(), source_roots=()):
        self.limits = limits
        self.allowed = tuple(dict.fromkeys(Path(p).expanduser().resolve(strict=True) for p in (allowed or [Path(initial).parent])))
        self.sources = tuple(Path(p).resolve() for p in source_roots)
        if not any(Path(initial).resolve().is_relative_to(p) for p in self.allowed):
            raise GuiError("library_root", "The initial library must be within a configured --library-root.")

    def path(self, raw, *, destination=True):
        if not isinstance(raw, str) or not raw.strip() or "\0" in raw:
            raise GuiError("library_path", "Choose an explicit directory on the worker.")
        authored = Path(raw).expanduser()
        if not authored.is_absolute():
            raise GuiError("library_path", "Use an absolute worker-side directory.")
        p = authored.resolve()
        root = next((r for r in self.allowed if p.is_relative_to(r)), None)
        if root is None:
            raise GuiError("library_path", "This directory is outside the configured library roots.", 403)
        if any(part.casefold() in self.RESERVED for part in p.relative_to(root).parts):
            raise GuiError("library_path", "Model caches, source and private control directories cannot contain a library.", 403)
        cursor = authored
        while cursor != cursor.parent:
            if cursor.is_symlink():
                raise GuiError("library_path", "Select the real directory rather than a symbolic link.", 403)
            if cursor == root:
                break
            cursor = cursor.parent
        if destination and any(p == s or p.is_relative_to(s) or s.is_relative_to(p) for s in self.sources):
            raise GuiError("library_path", "A library cannot overlap model or GUI source trees.", 403)
        return p

    def browse(self, data):
        raw = data.get("path")
        if raw is None:
            return {"roots": [str(r) for r in self.allowed], "location": "worker filesystem"}
        p = self.path(raw, destination=False)
        if not p.is_dir():
            raise GuiError("library_path", "Choose an existing directory to browse.")
        page = data.get("page", 0)
        if type(page) is not int or not 0 <= page < 256:
            raise GuiError("library_page", "Directory browser is limited to 256 pages; enter a specific child directory path for larger trees.")
        def directories():
            for child in p.iterdir():
                if child.name.startswith(".") or child.name.casefold() in self.RESERVED or child.is_symlink():
                    continue
                if child.is_dir() and not any(child.resolve() == s for s in self.sources):
                    yield child.name
        stop = (page + 1) * self.PAGE
        names = heapq.nsmallest(stop + 1, directories())
        return {"path": str(p), "parent": str(p.parent) if any(p.parent.is_relative_to(r) for r in self.allowed) else None,
                "page": page, "page_size": self.PAGE, "has_more": len(names) > stop,
                "items": [{"name": name, "path": str(p / name), "library": (p / name / "library.sqlite3").is_file()}
                          for name in names[page * self.PAGE:stop]], "location": "worker filesystem"}

    def open(self, raw, *, create=False):
        p = self.path(raw)
        dbpath = p / "library.sqlite3"
        if dbpath.is_symlink():
            raise GuiError("library_format", "The library database must be an ordinary file.")
        if dbpath.is_file():
            try:
                with sqlite3.connect(dbpath.as_uri() + "?mode=ro", uri=True) as db:
                    expected = {"cases": {"id", "revision", "name", "mode", "updated_at"},
                                "revisions": {"case_id", "revision", "revision_id", "payload"},
                                "records": {"kind", "id", "payload"}}
                    for table, columns in expected.items():
                        if {r[1] for r in db.execute(f'PRAGMA table_info("{table}")')} != columns:
                            raise GuiError("library_format", "This directory is not a compatible MSL case library.")
                    if db.execute("PRAGMA quick_check(1)").fetchone()[0] != "ok":
                        raise GuiError("library_format", "The selected library needs database recovery before opening.")
            except sqlite3.DatabaseError as exc:
                raise GuiError("library_format", "The selected database is not a readable MSL library.") from exc
        else:
            if not create:
                raise GuiError("library_missing", "No library exists here. Choose Create for an empty/new directory.")
            if p.exists() and (not p.is_dir() or next(p.iterdir(), None) is not None):
                raise GuiError("library_not_empty", "Create a library in a new or empty directory; existing files are preserved.")
            p.mkdir(parents=True, exist_ok=True)
        return Store(p, self.limits)


def copy_case(source, destination, case_id, revision, *, parameter_status=None):
    """Copy exact saved authoring inputs and bindings; never move the source."""
    old = source.get(case_id, revision)
    if old.get("parameter_set_id"):
        if parameter_status is None:
            from .parameter_binding import binding_status
            parameter_status = binding_status(old, source.get_record("parameters", old["parameter_set_id"]))
        if parameter_status["consistent"] is not True:
            old["parent_parameter_set_id"] = old["parameter_set_id"]
            old["parameter_set_id"] = None
    for item in old["assets"]:
        data = (source.root / "blobs" / item["sha256"]).read_bytes()
        if len(data) != item["bytes"] or digest(data) != item["sha256"]:
            raise GuiError("asset_changed", "A source asset changed; no case copy was published.", 409)
        destination.put_blob(data)
    calibration_ids = {old[k] for k in ("calibration_id", "parent_calibration_id") if old.get(k)}
    parameter_ids = {old[k] for k in ("parameter_set_id", "parent_parameter_set_id") if old.get(k)}
    for record_id in parameter_ids:
        record = source.get_record("parameters", record_id)
        if record.get("parent_calibration_id"):
            calibration_ids.add(record["parent_calibration_id"])
        destination.record("parameters", record)
    for record_id in calibration_ids:
        record = source.get_record("calibration", record_id)
        data = (source.root / "blobs" / record["report_sha256"]).read_bytes()
        if digest(data) != record["report_sha256"]:
            raise GuiError("report_changed", "The calibration report changed; no case copy was published.", 409)
        destination.put_blob(data)
        destination.record("calibration", record)
    # Keep historical native checks as evidence, not a refit or a new native
    # applicability decision. Stream metadata; saved simulation data is absent.
    if calibration_ids:
        with source.connect() as db:
            for (payload,) in db.execute("SELECT payload FROM records WHERE kind=? ORDER BY rowid", ("calibration_check",)):
                check = json.loads(payload)
                if check["report_id"] in calibration_ids:
                    destination.record("calibration_check", check)
    if old.get("schedule_binding"):
        from .schedules import copy_bound_schedule
        schedule_binding = copy_bound_schedule(source, destination, old["schedule_binding"])
    else:
        schedule_binding = None
    from .service import Service
    parent = {"library": str(source.root), "case_id": old["id"], "revision": old["revision"],
              "revision_id": old["revision_id"], "relation": "copied saved case"}
    lineage = {k: old[k] for k in Service.VARIANT_LINEAGE_KEYS if old.get(k) is not None}
    if lineage:
        parent["lineage"] = lineage
    new = destination.create(old["name"], old["mode"], files=old["files"], assets=old["assets"],
                             parent=parent,
                             parameter_set_id=old.get("parameter_set_id"), calibration_id=old.get("calibration_id"),
                             calibration_application=old.get("calibration_application"),
                             authoring_metadata={**{k: old[k] for k in ("component_origins", "plant_generation") if k in old},
                                                 **({"schedule_binding": schedule_binding} if schedule_binding else {})})
    return new
