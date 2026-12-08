"""Read-only native design checks using committed, immutable source snapshots.

These are validator snapshots, not qualified transport runtimes. No old run or
checkpoint is rebound, and no model environment is installed or changed.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading

from .documents import GuiError, canonical
from .store import digest


PACKAGES = {"maple": "src/maple", "syrup": "src/maple_syrup", "leaf": "leaf"}


class Native:
    def __init__(self, store, roots, limits):
        self.store, self.roots, self.limits = store, {k: Path(v).resolve() for k, v in roots.items()}, limits
        self.lock = threading.RLock()

    def snapshot(self, name):
        root, package = self.roots[name], PACKAGES[name]
        def git(*args):
            try:
                return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.PIPE, timeout=15)
            except (OSError, subprocess.SubprocessError) as exc:
                raise GuiError("native_source", f"Cannot inspect committed {name} source: {exc}", 409) from exc
        head = git("rev-parse", "HEAD").decode().strip()
        dirty = git("status", "--porcelain=v1", "--untracked-files=all", "--", package).decode()
        if dirty:
            raise GuiError("native_source_dirty", f"{name} has runtime edits. Native checks use committed clean sources; finish or explicitly qualify that development separately.", 409)
        target = self.store.root / "native" / (name + "-" + head)
        if not target.exists():
            payload = git("archive", "--format=tar", head, package)
            if len(payload) > self.limits["max_source_snapshot_bytes"]:
                raise GuiError("native_snapshot_budget", f"{name} source snapshot exceeds the configured byte budget.", 413)
            self.store.require_space(len(payload) * 2)
            tmp = Path(tempfile.mkdtemp(dir=target.parent, prefix=".snapshot-"))
            try:
                manifest = {}
                with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
                    for item in archive:
                        path = Path(item.name)
                        if item.isdir():
                            continue
                        if (not item.isfile() or path.is_absolute() or ".." in path.parts
                                or not item.name.startswith(package + "/")):
                            raise GuiError("native_snapshot", "Native source archive contains an unsupported entry.", 409)
                        data = archive.extractfile(item).read()
                        dest = tmp / path
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(data)
                        manifest[item.name] = digest(data)
                identity = {"name": name, "head": head, "package": package, "files": manifest,
                            "package_sha256": digest(canonical(manifest)), "scope": "committed source-only authoring validation; not transport/runtime qualification"}
                (tmp / "identity.json").write_bytes(canonical(identity))
                try:
                    os.rename(tmp, target)
                except FileExistsError:
                    pass
            finally:
                if tmp.exists():
                    shutil.rmtree(tmp)
        identity = json.loads((target / "identity.json").read_text())
        if identity["head"] != head or identity["name"] != name or identity["package"] != package:
            raise GuiError("native_snapshot_identity", "Native snapshot identity is inconsistent.", 409)
        # Anchor the cache to Git's actual committed blobs, not merely to a
        # mutable manifest stored alongside that cache. Metadata repair must
        # never make edited validator code appear to be a committed source.
        committed = {}
        for row in git("ls-tree", "-rz", head, "--", package).split(b"\0"):
            if row:
                metadata, relative = row.split(b"\t", 1)
                mode, kind, blob = metadata.split()
                if kind != b"blob" or mode not in (b"100644", b"100755"):
                    raise GuiError("native_snapshot_entry", "Unsupported native committed source entry.", 409)
                committed[relative.decode()] = blob.decode()
        if set(identity["files"]) != set(committed) or identity["package_sha256"] != digest(canonical(identity["files"])):
            raise GuiError("native_snapshot_identity", "Snapshot manifest differs from the committed package tree.", 409)
        actual = {p.relative_to(target).as_posix() for p in (target / package).rglob("*") if p.is_file() or p.is_symlink()}
        if actual != set(committed):
            raise GuiError("native_snapshot_identity", "Snapshot contains missing or unexpected package files.", 409)
        for relative, sha in identity["files"].items():
            path = target / relative
            if path.is_symlink() or not path.resolve().is_relative_to(target.resolve()):
                raise GuiError("native_snapshot_path", "Native snapshot contains an unexpected file alias.", 409)
            data = path.read_bytes()
            algorithm = hashlib.sha1 if len(committed[relative]) == 40 else hashlib.sha256
            blob = algorithm(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
            if digest(data) != sha or blob != committed[relative]:
                raise GuiError("native_snapshot_changed", f"Native validation snapshot changed: {name}/{relative}", 409)
        if git("rev-parse", "HEAD").decode().strip() != head or git("status", "--porcelain=v1", "--untracked-files=all", "--", package).decode() != dirty:
            raise GuiError("native_source_changed", f"{name} source changed while resolving validation. Retry with a stable source.", 409)
        return {"path": str(target / ("src" if name != "leaf" else "")), "identity": identity}

    def call(self, operation, *, case_path=None, mode=None, report_path=None, names=None, payload=None):
        with self.lock:
            return self._call(operation, case_path=case_path, mode=mode, report_path=report_path, names=names, payload=payload)

    def _call(self, operation, *, case_path=None, mode=None, report_path=None, names=None, payload=None):
        names = names or ["maple"]
        sources = {name: self.snapshot(name) for name in names}
        request = dict(operation=operation, sources=sources, case_path=str(case_path) if case_path else None,
                       report_path=str(report_path) if report_path else None, mode=mode, limits=self.limits, payload=payload)
        with tempfile.TemporaryDirectory(dir=self.store.root / "scratch", prefix="native-") as tmp:
            work = Path(tmp)
            req = work / "request.json"
            result_path = work / "response.json"
            req.write_bytes(canonical(request))
            env = os.environ.copy()
            env.update(PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="", NUMBA_DISABLE_CUDA="1",
                       OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       MPLCONFIGDIR=str(work / "matplotlib"), NUMBA_CACHE_DIR=str(work / "numba"))
            try:
                # Native stdout/stderr go to bounded process files, never the
                # browser. The child's RLIMIT_FSIZE also bounds these outputs.
                with (work / "stdout.txt").open("wb") as out, (work / "stderr.txt").open("wb") as err:
                    process = subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).with_name("native_child.py")), str(req), str(result_path)],
                                             stdout=out, stderr=err, env=env, cwd=work,
                                             timeout=self.limits["native_timeout_s"])
            except subprocess.TimeoutExpired as exc:
                raise GuiError("native_timeout", "Native design check exceeded the configured timeout. No case was changed.", 422) from exc
            if process.returncode != 0 or not result_path.exists():
                raise GuiError("native_check_failed", "Native design check could not complete within its environment/budget. No case was changed.", 422)
            if result_path.stat().st_size > self.limits["max_native_result_bytes"]:
                raise GuiError("native_output_budget", "Native check response exceeds the configured result budget.", 413)
            result = json.loads(result_path.read_text())
            for name, source in sources.items():
                current = self.snapshot(name)
                if current["identity"] != source["identity"]:
                    raise GuiError("native_source_changed", "Native source changed during validation; discard the receipt and retry.", 409)
            result["source_identity"] = {name: {k: v for k, v in item["identity"].items() if k != "files"} for name, item in sources.items()}
            result["validation_environment"] = {"python": sys.version, "executable": sys.executable,
                                                "gpu": "disabled", "transport_executed": False}
            return result
