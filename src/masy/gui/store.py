"""Durable immutable case revisions and content-addressed source assets."""
from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import shutil
import tempfile
import uuid
from datetime import datetime, timezone

from .documents import GuiError, canonical, files_checked, mode_checked, name_checked, asset_name, template


def digest(data):
    return hashlib.sha256(data).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


class Store:
    def __init__(self, root, limits):
        self.root, self.limits = Path(root).resolve(), limits
        self.root.mkdir(parents=True, exist_ok=True)
        for name in ("blobs", "scratch", "native", "library.sqlite3", "library.sqlite3-journal", "library.sqlite3-wal", "library.sqlite3-shm"):
            if (self.root / name).is_symlink():
                raise GuiError("library_path", "Library database, caches and asset directories must be ordinary contained paths.")
        for name in ("blobs", "scratch", "native"):
            (self.root / name).mkdir(exist_ok=True)
        self.db = self.root / "library.sqlite3"
        if self.db.exists() and self.db.stat().st_nlink != 1:
            raise GuiError("library_path", "A library database must have its own file; hard-linked database copies would change the original library.")
        with self.connect() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS cases (id TEXT PRIMARY KEY, revision INTEGER NOT NULL, name TEXT NOT NULL, mode TEXT NOT NULL, updated_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS revisions (case_id TEXT NOT NULL, revision INTEGER NOT NULL, revision_id TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(case_id, revision));
                CREATE TABLE IF NOT EXISTS records (kind TEXT NOT NULL, id TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(kind,id));
            ''')

    def connect(self):
        db = sqlite3.connect(self.db, timeout=15)
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def require_space(self, byte_allowance):
        if shutil.disk_usage(self.root).free < byte_allowance + self.limits["min_free_disk_bytes"]:
            raise GuiError("disk_budget", "Operation cannot fit its staging allowance and configured free-disk reserve. Previous saved revisions remain available.", 413)

    def list_cases(self):
        with self.connect() as db:
            rows = db.execute("SELECT r.payload FROM cases c JOIN revisions r ON c.id=r.case_id AND c.revision=r.revision ORDER BY c.updated_at DESC").fetchall()
        return [{k: v[k] for k in ("id", "name", "mode", "revision", "revision_id", "updated_at")} for (p,) in rows for v in [json.loads(p)]]

    def get(self, case_id, revision=None, db=None):
        if not isinstance(case_id, str) or len(case_id) != 32 or any(c not in "0123456789abcdef" for c in case_id):
            raise GuiError("case_id", "Unknown case.", 404)
        if db is None:
            with self.connect() as own:
                return self.get(case_id, revision, own)
        if revision is None:
            row = db.execute("SELECT r.payload FROM cases c JOIN revisions r ON c.id=r.case_id AND c.revision=r.revision WHERE c.id=?", (case_id,)).fetchone()
        else:
            row = db.execute("SELECT payload FROM revisions WHERE case_id=? AND revision=?", (case_id, revision)).fetchone()
        if row is None:
            raise GuiError("case_id", "Unknown case or revision.", 404)
        value = json.loads(row[0])
        if digest(canonical({k: v for k, v in value.items() if k != "revision_id"})) != value["revision_id"]:
            raise GuiError("revision_changed", "The saved case revision identity no longer matches its contents.", 409)
        for asset in value["assets"]:
            p = self.root / "blobs" / asset["sha256"]
            if not p.is_file() or p.stat().st_size != asset["bytes"]:
                raise GuiError("asset_missing", f"Saved asset is missing or changed: {asset['name']}", 409)
        return value

    REVISION_PAGE = 20

    @staticmethod
    def _check_id(case_id):
        if not isinstance(case_id, str) or len(case_id) != 32 or any(c not in "0123456789abcdef" for c in case_id):
            raise GuiError("case_id", "Unknown case.", 404)

    @contextlib.contextmanager
    def read_snapshot(self):
        """One consistent read transaction (head, totals and rows agree)."""
        db = self.connect()
        try:
            db.execute("BEGIN")
            yield db
        finally:
            db.rollback()
            db.close()

    def row_integrity(self, value):
        """Integrity of one stored revision row, reported rather than assumed.

        "ok" only when the content digest matches and every asset blob is
        present at its recorded size; never raises, so history stays listable
        when another revision (including the head) is damaged.
        """
        try:
            if digest(canonical({k: v for k, v in value.items() if k != "revision_id"})) != value.get("revision_id"):
                return "digest_mismatch"
            for asset in value.get("assets", []):
                p = self.root / "blobs" / asset["sha256"]
                if not p.is_file() or p.stat().st_size != asset["bytes"]:
                    return "asset_missing"
        except Exception:
            return "unreadable"
        return "ok"

    def list_revisions(self, case_id, page=0):
        """Bounded newest-first revision metadata; payload documents are not returned.

        Only the case row must exist: a damaged head (digest or asset) does not
        block listing, so intact earlier revisions stay recoverable. Each item
        reports its own verified integrity; exact loading still checks it.
        """
        self._check_id(case_id)
        if type(page) is not int or page < 0 or page > 100_000:
            raise GuiError("revision_page", "Revision page must be a nonnegative integer.")
        with self.read_snapshot() as db:
            row = db.execute("SELECT revision FROM cases WHERE id=?", (case_id,)).fetchone()
            if row is None:
                raise GuiError("case_id", "Unknown case.", 404)
            head = row[0]
            total, = db.execute("SELECT COUNT(*) FROM revisions WHERE case_id=?", (case_id,)).fetchone()
            rows = db.execute("SELECT revision, revision_id, payload FROM revisions WHERE case_id=? ORDER BY revision DESC LIMIT ? OFFSET ?",
                              (case_id, self.REVISION_PAGE, page * self.REVISION_PAGE)).fetchall()
        items = []
        for number, stored_id, p in rows:
            try:
                v = json.loads(p)
                if not isinstance(v, dict):
                    raise ValueError
            except ValueError:
                items.append({"revision": number, "revision_id": stored_id, "integrity": "unreadable", "is_head": number == head})
                continue
            items.append({"revision": number, "revision_id": stored_id, "updated_at": v.get("updated_at"),
                          "name": v.get("name"), "mode": v.get("mode"), "parent": v.get("parent"),
                          "calibration_id": v.get("calibration_id"), "parameter_set_id": v.get("parameter_set_id"),
                          "assets": len(v.get("assets", [])) if isinstance(v.get("assets"), list) else None,
                          "integrity": self.row_integrity(v) if v.get("revision_id") == stored_id else "digest_mismatch",
                          "is_head": number == head})
        return {"case_id": case_id, "head_revision": head, "total": total, "page": page,
                "page_size": self.REVISION_PAGE, "items": items}

    def head_revision(self, case_id):
        self._check_id(case_id)
        with self.connect() as db:
            row = db.execute("SELECT revision FROM cases WHERE id=?", (case_id,)).fetchone()
        if row is None:
            raise GuiError("case_id", "Unknown case.", 404)
        return row[0]

    def create(self, name, mode, *, files=None, assets=None, parent=None, parameter_set_id=None, calibration_id=None, calibration_application=None, authoring_metadata=None):
        name, mode = name_checked(name), mode_checked(mode)["id"]
        payload = dict(id=uuid.uuid4().hex, name=name, mode=mode, files=files if files is not None else template(name, mode),
                       assets=assets or [], parameter_set_id=parameter_set_id, calibration_id=calibration_id,
                       validation=None, parent=parent, template_notice="Starting examples are illustrative; native validation does not establish scientific calibration or runtime qualification.")
        if calibration_application:
            payload["calibration_application"] = calibration_application
        for key, value in (authoring_metadata or {}).items():
            if key not in ("schedule_binding", "component_origins", "plant_generation"):
                raise GuiError("authoring_metadata", "Unsupported case design metadata.")
            payload[key] = value
        return self.save(payload, None)

    def save(self, payload, base_revision):
        payload = dict(payload)
        payload["name"] = name_checked(payload["name"])
        mode_checked(payload["mode"])
        payload["files"] = files_checked(payload["files"], self.limits["max_document_bytes"])
        if len(payload.get("assets", [])) > self.limits["max_assets"]:
            raise GuiError("asset_count", "Case exceeds the configured asset count.")
        names = []
        total = 0
        for item in payload.get("assets", []):
            names.append(asset_name(item["name"]))
            if len(item["sha256"]) != 64 or any(c not in "0123456789abcdef" for c in item["sha256"]):
                raise GuiError("asset_identity", "Malformed asset identity.")
            p = self.root / "blobs" / item["sha256"]
            if not p.is_file() or p.stat().st_size != item["bytes"]:
                raise GuiError("asset_missing", "A referenced source blob is missing.", 409)
            total += item["bytes"]
        if len(names) != len(set(names)) or total > self.limits["max_case_asset_bytes"]:
            raise GuiError("asset_budget", "Duplicate source name or configured case asset budget exceeded.")
        self.require_space(len(canonical(payload)) * 4 + 65_536)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT revision FROM cases WHERE id=?", (payload["id"],)).fetchone()
            previous = row[0] if row else None
            if previous != base_revision or type(base_revision) not in (int, type(None)):
                raise GuiError("revision_conflict", "This case was changed elsewhere. Reopen or duplicate your draft before saving.", 409)
            if row:
                old = self.get(payload["id"], db=db)
                old_content = {k: v for k, v in old.items() if k not in ("revision", "revision_id", "updated_at", "validation")}
                new_content = {k: v for k, v in payload.items() if k not in ("revision", "revision_id", "updated_at", "validation")}
                if canonical(old_content) == canonical(new_content):
                    return old
            payload["revision"] = (previous or 0) + 1
            payload["updated_at"] = now()
            payload["validation"] = None
            payload.pop("revision_id", None)
            payload["revision_id"] = digest(canonical(payload))
            encoded = canonical(payload).decode()
            db.execute("INSERT INTO revisions VALUES(?,?,?,?)", (payload["id"], payload["revision"], payload["revision_id"], encoded))
            db.execute("INSERT INTO cases VALUES(?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET revision=excluded.revision,name=excluded.name,mode=excluded.mode,updated_at=excluded.updated_at",
                       (payload["id"], payload["revision"], payload["name"], payload["mode"], payload["updated_at"]))
        return payload

    def put_blob(self, data):
        if len(data) > self.limits["max_asset_bytes"]:
            raise GuiError("asset_bytes", "Asset exceeds the configured upload/source budget.", 413)
        identity = digest(data)
        target = self.root / "blobs" / identity
        if target.exists():
            if target.read_bytes() != data:
                raise GuiError("blob_changed", "Content-addressed blob has changed.", 409)
            return identity
        self.require_space(len(data))
        fd, tmp = tempfile.mkstemp(dir=self.root / "blobs", prefix=".new-")
        try:
            with os.fdopen(fd, "wb") as out:
                out.write(data); out.flush(); os.fsync(out.fileno())
            # Hard-link publication never replaces an existing object.
            try:
                os.link(tmp, target)
            except FileExistsError:
                if target.read_bytes() != data:
                    raise GuiError("blob_changed", "Concurrent blob publication disagreed.", 409)
            # Publish the directory entry durably before a SQLite revision
            # can reference it. The blob contents were fsynced above.
            if hasattr(os, "O_DIRECTORY"):
                fd_dir = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(fd_dir)
                finally:
                    os.close(fd_dir)
        finally:
            os.unlink(tmp)
        return identity

    def upload_assets(self, items):
        if not isinstance(items, list) or len(items) > self.limits["max_assets"]:
            raise GuiError("assets", "Too many source files.")
        out, total = [], 0
        for item in items:
            name = asset_name(item.get("name"))
            try:
                data = base64.b64decode(item["data_base64"], validate=True)
            except (ValueError, TypeError, KeyError) as exc:
                raise GuiError("asset_encoding", "Source upload must use valid base64.") from exc
            total += len(data)
            if total > self.limits["max_case_asset_bytes"]:
                raise GuiError("asset_bytes", "Source upload exceeds configured case budget.", 413)
            out.append({"name": name, "sha256": self.put_blob(data), "bytes": len(data)})
        return out

    def record(self, kind, record):
        with self.connect() as db:
            previous = db.execute("SELECT payload FROM records WHERE kind=? AND id=?", (kind, record["id"])).fetchone()
            if previous:
                return json.loads(previous[0])
            db.execute("INSERT INTO records VALUES(?,?,?)", (kind, record["id"], canonical(record).decode()))
        return record

    def records(self, kind):
        with self.connect() as db:
            return [json.loads(r[0]) for r in db.execute("SELECT payload FROM records WHERE kind=? ORDER BY rowid DESC", (kind,))]

    def get_record(self, kind, record_id):
        with self.connect() as db:
            row = db.execute("SELECT payload FROM records WHERE kind=? AND id=?", (kind, record_id)).fetchone()
        if not row:
            raise GuiError("record", "Unknown library record.", 404)
        return json.loads(row[0])

    @contextlib.contextmanager
    def stage(self, case):
        self.require_space(sum(a["bytes"] for a in case["assets"]) + sum(len(t.encode()) for t in case["files"].values()))
        with tempfile.TemporaryDirectory(dir=self.root / "scratch", prefix="case-") as tmp:
            path = Path(tmp)
            for name, text in case["files"].items():
                (path / name).write_bytes(text.encode("utf-8"))
            for asset in case["assets"]:
                target = path / asset_name(asset["name"])
                source = self.root / "blobs" / asset["sha256"]
                data = source.read_bytes()
                if digest(data) != asset["sha256"]:
                    raise GuiError("asset_changed", f"Saved source changed: {asset['name']}", 409)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            yield path
