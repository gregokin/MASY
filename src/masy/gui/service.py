"""Case authoring API; all writes stay in the selected worker library."""
from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path
import platform
import socket
import threading
import uuid
import zipfile

import yaml

from . import SCHEMA
from .documents import (FILES, REQUIRED_FILES, MODES, GuiError, canonical, parse, plain, files_checked,
                        mode_checked, references, render_edits, asset_name, name_checked)
from .native import Native
from .store import Store, digest, now
from .library import Libraries, copy_case


DEFAULT_LIMITS = {
    "max_request_bytes": 33_554_432, "max_document_bytes": 2_097_152,
    "max_asset_bytes": 16_777_216, "max_case_asset_bytes": 67_108_864, "max_assets": 128,
    "max_preview_cells": 262_144, "preview_side_samples": 128,
    "native_timeout_s": 45, "native_memory_bytes": 2_147_483_648,
    "max_native_result_bytes": 8_388_608, "max_source_snapshot_bytes": 67_108_864,
    "max_request_workers": 8, "request_timeout_s": 30, "min_free_disk_bytes": 67_108_864,
    "max_generated_plants": 10_000, "max_generator_species": 128,
    "max_schedule_events": 1_000, "max_schedule_intervals": 10_000,
    "yaml_max_depth": 35, "yaml_max_values": 100_000,
}


class Service:
    def __init__(self, root, roots, import_roots=(), limits=None, library_roots=()):
        self.limits = dict(DEFAULT_LIMITS)
        self.limits.update(limits or {})
        if any(type(v) is not int or v <= 0 for v in self.limits.values()):
            raise GuiError("limits", "Every configured GUI budget must be a positive integer.")
        # yaml bounds are documented format constraints, not adjustable model
        # budgets; their published effective values cannot silently disagree.
        if self.limits["yaml_max_depth"] != 35 or self.limits["yaml_max_values"] != 100_000:
            raise GuiError("limits", "YAML format constraints are depth35/100000values in this schema.")
        self.lock = threading.RLock()
        self.library_scope = uuid.uuid4().hex
        self.libraries = Libraries(root, self.limits, library_roots,
                                   [*roots.values(), Path(__file__).resolve().parents[2]])
        self.store = Store(root, self.limits)
        self.native = Native(self.store, roots, self.limits)
        self.import_roots = tuple(Path(p).resolve(strict=True) for p in import_roots)

    def bootstrap(self):
        from .schedules import list_schedules
        try:
            caps = self.native.call("capabilities")
            if caps.get("error"):
                raise GuiError("native", caps["error"])
        except GuiError as exc:
            caps = dict(manual_parameters=False, native_validation=False, details=[exc.message])
        return dict(schema=SCHEMA, machine=dict(hostname=socket.gethostname(), platform=platform.platform(),
                    location="worker filesystem", store=str(self.store.root)), modes=MODES, limits=self.limits,
                    library=dict(scope=self.library_scope, path=str(self.store.root),
                                 roots=[str(p) for p in self.libraries.allowed], format="MSL SQLite library with source assets"),
                    capabilities=caps, cases=self.store.list_cases(), calibrations=self.calibrations(),
                    parameter_sets=self.store.records("parameters"), import_roots=[str(p) for p in self.import_roots],
                    schedules=list_schedules(self.store),
                    scope="Case design and sequential schedule authoring only. No job submission, transport, growth, restart or execution qualification.")

    def check_library_scope(self, scope, *, required=False):
        if (required and not scope) or (scope is not None and scope != self.library_scope):
            raise GuiError("library_changed", "The selected library changed. Reload this page before saving; your browser draft has not been applied elsewhere.", 409)

    def open_library(self, data):
        if type(data.get("create", False)) is not bool:
            raise GuiError("library_create", "Create must be true or false.")
        source = self.store
        case_id = data.get("copy_case_id")
        if case_id:
            case = source.get(case_id)
            if type(data.get("base_revision")) is not int or case["revision"] != data["base_revision"]:
                raise GuiError("revision_conflict", "The case changed; save/reload before copying it to another library.", 409)
        destination = self.libraries.open(data.get("path"), create=data.get("create", False))
        copied = None
        if case_id and destination.root != source.root:
            copied = copy_case(source, destination, case_id, data["base_revision"])
        elif case_id:
            copied = case
        if destination.root != source.root:
            native = Native(destination, self.native.roots, self.limits)
            self.store, self.native = destination, native
            self.library_scope = uuid.uuid4().hex
        return {"bootstrap": self.bootstrap(), "case": copied,
                "note": "The previous library and its cases remain in their original directory."}

    def native_sources_match(self, identities):
        for name, identity in identities.items():
            current = self.native.snapshot(name)["identity"]
            if {k: v for k, v in current.items() if k != "files"} != identity:
                raise GuiError("native_source_changed", "Native sources changed after preview. Generate/preview again before applying.", 409)

    def calibrations(self):
        checks = {}
        for record in self.store.records("calibration_check"):
            previous = checks.get(record["report_id"])
            if previous is None or record.get("checked_at", "") > previous.get("checked_at", ""):
                checks[record["report_id"]] = record
        out = []
        for record in self.store.records("calibration"):
            value = dict(record)
            if value["id"] in checks:
                value.update(checks[value["id"]]["result"])
            out.append(value)
        return out

    def editable(self, case_id, data):
        case = self.store.get(case_id)
        if "files" in data:
            case["files"] = files_checked(data["files"], self.limits["max_document_bytes"])
        if "mode" in data:
            case["mode"] = mode_checked(data["mode"])["id"]
        return case

    def check_refs(self, case):
        docs = {n: parse(t, n, self.limits["max_document_bytes"]) for n, t in case["files"].items()}
        names = {a["name"] for a in case["assets"]}
        for field, name in references(docs):
            if name not in names:
                raise GuiError("source_missing", f"{field}: upload or import the referenced asset {name!r} before native validation.", 422)
        return docs

    def native_case(self, operation, case, *, calibration_id=None):
        self.check_refs(case)
        mode = mode_checked(case["mode"])
        names = ["maple"]
        if mode["water"] and operation in ("validate", "preview"):
            names.append("syrup")
        if mode["growth"] or parse(case["files"].get("case.yaml", "{}")).get("vegetation", {}).get("leaf"):
            names.append("leaf")
        report_path = None
        if calibration_id:
            record = self.store.get_record("calibration", calibration_id)
            report_path = self.store.root / "blobs" / record["report_sha256"]
            if digest(report_path.read_bytes()) != record["report_sha256"]:
                raise GuiError("report_changed", "Saved calibration report changed.", 409)
        with self.store.stage(case) as path:
            result = self.native.call(operation, case_path=path, mode=case["mode"], report_path=report_path, names=names)
        if result.get("error"):
            raise GuiError("native_refused", result["error"], 422)
        if operation == "validate":
            from .schedules import binding_status
            result["schedule_status"] = binding_status(self.store, case)
            result["findings"].extend(result["schedule_status"].get("mode_findings", []))
            if result["schedule_status"].get("error"):
                result["findings"].append({"severity": "error", "field": "schedule_binding", "message": result["schedule_status"]["error"]["message"]})
            result["valid"] = result["valid"] and not result["schedule_status"].get("mode_findings") and not result["schedule_status"].get("error")
        result["input_identity"] = digest(canonical({"mode": case["mode"], "files": case["files"], "assets": case["assets"]}))
        return result

    def validate(self, case_id, data):
        case = self.editable(case_id, data)
        try:
            return self.native_case("validate", case)
        except GuiError as exc:
            return dict(valid=False, findings=[dict(severity="error", field="case.yaml", message=exc.message)],
                        native={}, resolved_config={}, source_identity={}, execution_ready=False)

    def put(self, case_id, data):
        case = self.editable(case_id, data)
        if type(data.get("base_revision")) is not int or data["base_revision"] != case["revision"]:
            raise GuiError("revision_conflict", "This case was changed elsewhere. Reopen or duplicate your draft before saving.", 409)
        for key in ("calibration_id", "parameter_set_id"):
            if key in data and data[key] != case.get(key):
                raise GuiError("parameter_binding", "Use explicit native calibration application or manual-set attachment to change a parameter-source binding.", 409)
        allowed = {"base_revision", "name", "mode", "files", "parameter_set_id", "calibration_id"}
        if set(data) - allowed:
            raise GuiError("case_update", "Unknown case update fields.")
        for key in ("name", "parameter_set_id", "calibration_id"):
            if key in data:
                case[key] = data[key]
        if case.get("parameter_set_id"):
            record = self.store.get_record("parameters", case["parameter_set_id"])
            block = parse(case["files"]["model.yaml"]).get("reduced_detachment", {})
            if any(block.get(k) != record[k] for k in ("coefficient_c", "impact_threshold_m_s")) or block.get("parameter_source") != "manual":
                case["parent_parameter_set_id"] = case.pop("parameter_set_id")
                case["parameter_set_id"] = None
        self.reconcile_calibration(case)
        if case.get("calibration_id"):
            self.store.get_record("calibration", case["calibration_id"])
        return self.store.save(case, data.get("base_revision"))

    def reconcile_calibration(self, case):
        application = case.get("calibration_application")
        current = digest(canonical({"mode": case["mode"], "files": case["files"], "assets": case["assets"]}))
        if application and application["input_identity"] != current:
            case["previous_calibration_application"] = case.pop("calibration_application")
            case["parent_calibration_id"], case["calibration_id"] = case.get("calibration_id"), None

    def checked_path(self, path):
        if not isinstance(path, str) or not path:
            raise GuiError("import_path", "Supply an explicit worker-side path.")
        candidate = Path(path).resolve(strict=True)
        if not any(candidate.is_relative_to(root) for root in self.import_roots):
            raise GuiError("import_path", "Path is outside configured read-only import roots. Upload files or restart the worker with an explicit --import-root.", 403)
        return candidate

    def import_case(self, data):
        name, mode = name_checked(data.get("name", "Imported case")), mode_checked(data.get("mode", "maple"))["id"]
        if "path" not in data:
            files = files_checked(data.get("files", {}), self.limits["max_document_bytes"])
            assets = self.store.upload_assets(data.get("assets", []))
            return self.store.create(name, mode, files=files, assets=assets)
        root = self.checked_path(data["path"])
        if not root.is_dir():
            raise GuiError("import_path", "Case import requires a directory.")
        files = {}
        for name_ in FILES:
            p = root / name_
            if p.exists():
                if p.is_symlink() or not p.resolve().is_relative_to(root) or p.stat().st_size > self.limits["max_document_bytes"]:
                    raise GuiError("import_file", f"Unsafe or oversized authored file: {name_}")
                files[name_] = p.read_bytes().decode("utf-8", errors="strict")
        files = files_checked(files, self.limits["max_document_bytes"])
        docs = {n: parse(t) for n, t in files.items()}
        selected = {name_ for _, name_ in references(docs)}
        # Native LEAF automatically reads the companion, whose exact bytes
        # must remain part of the case even though it is not a YAML reference.
        for name_ in list(selected):
            p = Path(name_)
            companion = str(p.with_suffix(".metadata.json"))
            if p.suffix.lower() == ".csv" and (root / companion).is_file():
                selected.add(companion)
        if len(selected) > self.limits["max_assets"]:
            raise GuiError("asset_count", "Referenced source count exceeds the configured budget.")
        assets, total = [], 0
        for name_ in sorted(selected):
            path = root / asset_name(name_)
            resolved = path.resolve(strict=True)
            if not resolved.is_relative_to(root) or path.is_symlink() or not resolved.is_file():
                raise GuiError("import_source", f"Source is not a contained ordinary file: {name_}")
            size = resolved.stat().st_size
            total += size
            if size > self.limits["max_asset_bytes"] or total > self.limits["max_case_asset_bytes"]:
                raise GuiError("asset_bytes", "Referenced inputs exceed configured import budgets.", 413)
            raw = resolved.read_bytes()
            if len(raw) != size:
                raise GuiError("source_changed", "Source changed while importing; retry with stable inputs.", 409)
            assets.append(dict(name=name_, bytes=len(raw), sha256=self.store.put_blob(raw)))
        for name_, text in files.items():
            if (root / name_).read_bytes() != text.encode("utf-8"):
                raise GuiError("source_changed", "Authored inputs changed during import.", 409)
        return self.store.create(name, mode, files=files, assets=assets,
                                 parent={"imported_from": str(root), "input_files_sha256": {k: digest(v.encode()) for k, v in files.items()}})

    def export(self, case_id):
        case = self.store.get(case_id)
        output = io.BytesIO()
        with self.store.stage(case) as path, zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for name in case["files"]:
                z.write(path / name, name)
            for asset in case["assets"]:
                z.write(path / asset["name"], asset["name"])
            if case.get("schedule_binding"):
                from .schedules import resolve_binding
                schedule, _, _ = resolve_binding(self.store, case["schedule_binding"])
                z.writestr("msl_schedule.json", canonical(schedule["document"]))
            provenance = {"schema": SCHEMA, "case": case, "exported_at": now(),
                          "purpose": "Authored case, not a compiled landscape or restart checkpoint.",
                          "documents": {k: digest(v.encode()) for k, v in case["files"].items()}}
            for field, kind in (("calibration_id", "calibration"), ("parameter_set_id", "parameters")):
                if case.get(field):
                    provenance[kind] = self.store.get_record(kind, case[field])
            z.writestr("msl_case.json", canonical(provenance))
        return output.getvalue()

    def add_parameters(self, data):
        name = name_checked(data.get("name"))
        values, entered = {}, {}
        for key in ("coefficient_c", "impact_threshold_m_s"):
            value = data.get(key)
            if isinstance(value, bool) or not isinstance(value, (str, int, float)):
                raise GuiError("parameter", f"{key} must be a finite positive number.")
            try:
                numeric = float(value)
            except (ValueError, OverflowError):
                raise GuiError("parameter", f"{key} must be a finite positive number.") from None
            if not math.isfinite(numeric) or numeric <= 0:
                raise GuiError("parameter", f"{key} must be a finite positive native number.")
            values[key], entered[key] = numeric, str(value)
        parent = data.get("parent_calibration_id")
        if parent:
            self.store.get_record("calibration", parent)
        record = dict(parameter_source="manual", activation_policy="impact_only", entered_values=entered,
                      units={"coefficient_c": "dimensionless", "impact_threshold_m_s": "m/s"}, parent_calibration_id=parent, **values)
        record["id"] = digest(canonical(record))
        record.update(name=name, created_at=now(), evidence="User-prescribed. No fitted uncertainty, envelope or measured acceptance is claimed.")
        return self.store.record("parameters", record)

    def apply_parameters(self, case_id, data):
        case = self.store.get(case_id)
        if not mode_checked(case["mode"])["wind"]:
            raise GuiError("inactive_wind", "This mode has no wind. Manual wind parameters can be attached in a wind-bearing mode.")
        record = self.store.get_record("parameters", data.get("parameter_set_id"))
        model = parse(case["files"]["model.yaml"])
        if case.get("calibration_id"):
            case["parent_calibration_id"] = case["calibration_id"]
        # Native MAPLE owns validation and the impact-only law. Attaching a
        # prescribed set never creates fitted calibration evidence.
        model["reduced_detachment"] = {"parameter_source": "manual", "coefficient_c": record["coefficient_c"],
            "impact_threshold_m_s": record["impact_threshold_m_s"], "activation_policy": "impact_only"}
        case["files"]["model.yaml"] = yaml.safe_dump(model, sort_keys=False)
        case["parameter_set_id"], case["calibration_id"] = record["id"], None
        if case.get("calibration_application"):
            case["previous_calibration_application"] = case.pop("calibration_application")
        return self.store.save(case, data.get("base_revision"))

    def add_calibration(self, data):
        if "path" in data:
            path = self.checked_path(data["path"])
            if not path.is_file() or path.stat().st_size > self.limits["max_document_bytes"]:
                raise GuiError("report", "Calibration report must fit the configured document byte budget.")
            raw, name, location = path.read_bytes(), path.name, str(path)
        else:
            text = data.get("report_text")
            if not isinstance(text, str) or len(text.encode()) > self.limits["max_document_bytes"]:
                raise GuiError("report", "Supply a bounded JSON report.")
            raw, name, location = text.encode(), data.get("name", "Calibration report"), "uploaded to worker"
        try:
            # Native reports can retain NaN in unused diagnostic arms. Keep
            # original bytes; the owning report reader, not a generic document
            # finite-number rule, validates the science actually consumed.
            report = json.loads(raw)
            if not isinstance(report, dict):
                raise ValueError("report must be an object")
        except (ValueError, TypeError, RecursionError) as exc:
            raise GuiError("report", f"Invalid calibration JSON: {exc}") from exc
        sha = self.store.put_blob(raw)
        try:
            result = self.native.call("report", report_path=self.store.root / "blobs" / sha)
        except GuiError as exc:
            result = {"native_supported": False, "status": "retained-unverified", "reason": exc.message}
        family = result.get("family_id", report.get("calibration_id"))
        if not isinstance(family, str):
            family = None
        record = dict(id=sha, report_sha256=sha, name=name_checked(name), family_id=family,
                      status=result.get("status", "retained-unverified"), native_supported=result.get("native_supported", False),
                      reason=result.get("reason", result.get("error", "Native validation unavailable.")), location=location,
                      registered_at=now(), source_identity=result.get("source_identity", {}), request_fingerprint=None,
                      artifact_manifest=None, evidence_scope="Exact original report bytes retained. Missing campaign fingerprint/artifact provenance remains unknown; native support is not a target-case applicability decision.")
        stored = self.store.record("calibration", record)
        observed = {k: record[k] for k in ("status", "native_supported", "reason", "source_identity")}
        check = {"report_id": sha, "result": observed, "checked_at": now()}
        check["id"] = digest(canonical(check))
        self.store.record("calibration_check", check)
        return {**stored, **observed}

    def calibration_preview(self, case_id, data):
        case = self.store.get(case_id)
        report_id = data.get("calibration_id")
        result = self.native_case("calibration_preview", case, calibration_id=report_id)
        if result.get("compatible"):
            token = {"case_revision_id": case["revision_id"], "calibration_id": report_id,
                     "candidate_sha256": digest(result["candidate_text"].encode()), "source_identity": result["source_identity"]}
            result["preview_hash"] = digest(canonical(token))
        return result

    def calibration_apply(self, case_id, data):
        case = self.store.get(case_id)
        if data.get("base_revision") != case["revision"]:
            raise GuiError("revision_conflict", "Case changed after calibration preview.", 409)
        preview = self.calibration_preview(case_id, data)
        if not preview.get("compatible") or preview.get("preview_hash") != data.get("preview_hash"):
            raise GuiError("calibration_preview", "Preview no longer matches the case/report/native source. Preview again.", 409)
        result = self.native_case("calibration_apply", case, calibration_id=data["calibration_id"])
        if (not result.get("compatible") or result["candidate_text"] != preview["candidate_text"]
                or result["source_identity"] != preview["source_identity"]):
            raise GuiError("calibration_changed", "Native application disagreed with its preview.", 409)
        if result.get("already_applied") and case.get("calibration_id") == data["calibration_id"]:
            return case
        case["files"]["model.yaml"] = result["candidate_text"]
        if case.get("parameter_set_id"):
            case["parent_parameter_set_id"] = case["parameter_set_id"]
        case["calibration_id"], case["parameter_set_id"] = data["calibration_id"], None
        case["calibration_application"] = {"report_id": data["calibration_id"], "preview_hash": data["preview_hash"],
            "source_identity": result["source_identity"], "input_identity": digest(canonical({"mode": case["mode"], "files": case["files"], "assets": case["assets"]}))}
        return self.store.save(case, data["base_revision"])

    def metadata(self):
        """Form metadata read from the clean committed native snapshots.

        Never falls back to a remembered schema: on failure the client gets an
        explicit unavailable result and keeps ordinary text entry plus native
        validation.
        """
        syrup_gap = None
        try:
            try:
                result = self.native.call("metadata", names=["maple", "syrup"])
            except GuiError as exc:
                # SYRUP snapshot unavailable: MAPLE metadata is still exact;
                # the missing water metadata is an explicit gap.
                syrup_gap = {"file": "water.yaml", "path": "soil_layers", "source": "SYRUP committed snapshot", "reason": exc.message}
                result = self.native.call("metadata", names=["maple"])
            if result.get("error"):
                raise GuiError("native_metadata", result["error"], 422)
            if syrup_gap:
                result.setdefault("gaps", []).append(syrup_gap)
        except GuiError as exc:
            return {"available": False, "reason": exc.message, "choices": [], "schemas": [], "topography_bases": {},
                    "transforms": None, "syrup_soil_layers": None, "gaps": [], "source_identity": {}}
        result["available"] = True
        return result

    def revision(self, case_id, revision):
        # One read transaction; the requested revision is integrity-checked
        # exactly, while a damaged head does not block an intact older one.
        with self.store.read_snapshot() as db:
            value = self.store.get(case_id, revision, db)
            head = db.execute("SELECT revision FROM cases WHERE id=?", (case_id,)).fetchone()[0]
        return {"case": value, "is_head": value["revision"] == head, "head_revision": head, "integrity": "ok",
                "note": "Exact saved revision. Loading does not run transport or resume any checkpoint."}

    VARIANT_LINEAGE_KEYS = ("parent", "parent_calibration_id", "parent_parameter_set_id", "previous_calibration_application")

    @staticmethod
    def variant_name(name, revision, limit=160):
        suffix = f" (from revision {revision})"
        base = str(name)[:max(1, limit - len(suffix))].rstrip() or "Case"
        return base + suffix

    def variant(self, case_id, revision, data):
        """Open an earlier (or current) revision as an explicit new case.

        Old revisions, runs and the original case head are never rewritten.
        Calibration/parameter bindings and the input-identity-bound
        calibration application are retained because inputs are identical;
        later edits invalidate them through the normal save path.
        """
        old = self.store.get(case_id, revision)
        # Default name stays within the native/library name limit.
        name = data["name"] if "name" in data else self.variant_name(old["name"], old["revision"])
        parent = {"case_id": old["id"], "revision": old["revision"], "revision_id": old["revision_id"],
                  "relation": "variant of saved revision"}
        # Copy the source revision's own lineage so the variant record stands
        # on its own; the original revision is never rewritten.
        lineage = {k: old[k] for k in self.VARIANT_LINEAGE_KEYS if old.get(k) is not None}
        if lineage:
            parent["lineage"] = lineage
        return self.store.create(name, old["mode"], files=old["files"], assets=old["assets"], parent=parent,
                                 parameter_set_id=old.get("parameter_set_id"), calibration_id=old.get("calibration_id"),
                                 calibration_application=old.get("calibration_application"),
                                 authoring_metadata={k: old[k] for k in ("schedule_binding", "component_origins", "plant_generation") if k in old})

    def dispatch(self, method, route, data):
        with self.lock:
            return self._dispatch(method, route, data)

    def _dispatch(self, method, route, data):
        if route.startswith("/api/schedules"):
            from . import schedules
            parts = route.strip("/").split("/")
            if route == "/api/schedules":
                if method == "GET":
                    return {"schedules": schedules.list_schedules(self.store)}
                if method == "POST":
                    return schedules.create(self, data)
            if method == "POST" and route == "/api/schedules/preview":
                return schedules.preview(self, data)
            if method == "POST" and route == "/api/schedules/parse":
                return schedules.parse_text(self, data)
            if len(parts) >= 3:
                ident, action = parts[2], parts[3:]
                if not action and method in ("GET", "PUT"):
                    return schedules.get(self.store, ident) if method == "GET" else schedules.save(self, ident, data)
                if method == "POST" and action == ["import-events"]:
                    return schedules.import_events(self, ident, data)
                if method == "GET" and len(action) == 3 and action[:2] == ["revisions", "page"] and action[2].isdigit() and len(action[2]) < 7:
                    return schedules.list_revisions(self.store, ident, int(action[2]))
                if method == "GET" and len(action) == 2 and action[0] == "revisions" and action[1].isdigit() and len(action[1]) < 10:
                    return schedules.get(self.store, ident, int(action[1]))
        if method == "POST" and route == "/api/libraries/browse":
            return self.libraries.browse(data)
        if method == "POST" and route == "/api/libraries/open":
            return self.open_library(data)
        if method == "GET" and route == "/api/bootstrap":
            return self.bootstrap()
        if method == "GET" and route == "/api/metadata":
            return self.metadata()
        if method == "POST" and route == "/api/editor/parse":
            files = files_checked(data.get("files", {}), self.limits["max_document_bytes"])
            return {"documents": {n: parse(t) for n, t in files.items()}}
        if method == "POST" and route == "/api/editor/render":
            return {"files": render_edits(data.get("files", {}), data.get("edits"), self.limits["max_document_bytes"])}
        if method == "POST" and route == "/api/cases":
            return self.store.create(data.get("name"), data.get("mode"))
        if method == "POST" and route == "/api/import":
            return self.import_case(data)
        if method == "POST" and route == "/api/parameters":
            return self.add_parameters(data)
        if method == "POST" and route == "/api/calibrations":
            return self.add_calibration(data)
        parts = route.strip("/").split("/")
        if len(parts) >= 3 and parts[:2] == ["api", "cases"]:
            case_id, action = parts[2], "/".join(parts[3:])
            if method == "GET" and not action:
                return self.store.get(case_id)
            if method == "PUT" and not action:
                return self.put(case_id, data)
            if method == "POST" and action == "duplicate":
                old = self.store.get(case_id)
                return self.store.create(data.get("name", old["name"] + " copy"), old["mode"], files=old["files"], assets=old["assets"],
                                         parent={"case_id": old["id"], "revision_id": old["revision_id"]}, parameter_set_id=old.get("parameter_set_id"), calibration_id=old.get("calibration_id"),
                                         calibration_application=old.get("calibration_application"),
                                         authoring_metadata={k: old[k] for k in ("schedule_binding", "component_origins", "plant_generation") if k in old})
            sub = parts[3:]
            if method == "GET" and len(sub) == 3 and sub[:2] == ["revisions", "page"] and sub[2].isdigit() and len(sub[2]) < 7:
                return self.store.list_revisions(case_id, int(sub[2]))
            if len(sub) >= 2 and sub[0] == "revisions" and sub[1].isdigit() and len(sub[1]) < 10:
                number = int(sub[1])
                if method == "GET" and len(sub) == 2:
                    return self.revision(case_id, number)
                if method == "POST" and sub[2:] == ["variant"]:
                    return self.variant(case_id, number, data)
            if method == "POST" and action == "validate":
                return self.validate(case_id, data)
            if method == "POST" and action == "preview":
                return self.native_case("preview", self.editable(case_id, data))
            if method == "POST" and action == "parameters":
                return self.apply_parameters(case_id, data)
            if method == "POST" and action == "schedule":
                from .schedules import attach
                return attach(self, case_id, data)
            if method == "POST" and action == "schedule/detach":
                case = self.store.get(case_id)
                if type(data.get("base_revision")) is not int or case["revision"] != data["base_revision"]:
                    raise GuiError("revision_conflict", "Reload the case before detaching a schedule.", 409)
                case.pop("schedule_binding", None)
                return self.store.save(case, data["base_revision"])
            if method == "POST" and action == "calibration/preview":
                return self.calibration_preview(case_id, data)
            if method == "POST" and action == "calibration/apply":
                return self.calibration_apply(case_id, data)
            if method == "POST" and action == "assets":
                case = self.store.get(case_id)
                assets = self.store.upload_assets([data])
                existing = next((i for i, a in enumerate(case["assets"]) if a["name"] == assets[0]["name"]), None)
                if existing is None:
                    case["assets"].extend(assets)
                else:
                    case["assets"][existing] = assets[0]
                self.reconcile_calibration(case)
                return self.store.save(case, data.get("base_revision"))
            if method == "POST" and action in ("components/preview", "components/apply"):
                from . import components
                return (components.preview if action.endswith("preview") else components.apply)(self, case_id, data)
            if method == "POST" and action in ("plants/catalog", "plants/generate", "plants/apply"):
                from . import plants
                return plants.dispatch(self, case_id, action.split("/")[1], data)
        raise GuiError("route", "Unknown Phase 1 API operation.", 404)
