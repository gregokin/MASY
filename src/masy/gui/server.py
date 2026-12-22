"""Loopback-only browser service. Use a private SSH tunnel for remote access."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
import secrets
import threading
from urllib.parse import urlsplit

from .documents import GuiError, canonical, plain
from .service import Service, DEFAULT_LIMITS


def make_server(service, port=8765, static_dir=None):
    static = Path(static_dir or Path(__file__).with_name("static"))
    token = secrets.token_urlsafe(32)
    class Handler(BaseHTTPRequestHandler):
        server_version = "MSL-CaseDesigner/1"
        def log_message(self, fmt, *args):
            # Do not expose request paths/asset names or scientific payloads.
            logging.info("MSL request completed")

        def respond(self, status, body, mime="application/json", extra=None):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "same-origin")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def handle_request(self, method):
            # Keep the selected store stable for the complete request, including
            # exports which intentionally bypass the JSON dispatcher.
            with service.lock:
                return self._handle_request(method)

        def _handle_request(self, method):
            try:
                host = self.headers.get("Host", "")
                port_ = self.server.server_address[1]
                allowed = {f"127.0.0.1:{port_}", f"localhost:{port_}"}
                if host not in allowed:
                    raise GuiError("host", "Use this worker's loopback URL or a matching private SSH tunnel port.", 403)
                if method in ("POST", "PUT"):
                    origin = self.headers.get("Origin")
                    if origin and origin not in {"http://" + a for a in allowed}:
                        raise GuiError("origin", "Cross-origin changes are refused.", 403)
                    if not secrets.compare_digest(self.headers.get("X-MSL-Token", ""), token):
                        raise GuiError("token", "Refresh the MSL page before changing this library.", 403)
                parsed = urlsplit(self.path)
                if parsed.query or parsed.fragment:
                    raise GuiError("route", "Query/fragment parameters are not used by this API.", 404)
                route = parsed.path
                if route != "/api/bootstrap" and route not in ("/", "/index.html", "/app.css", "/app.js", "/parameter_help.js"):
                    service.check_library_scope(self.headers.get("X-MSL-Library"), required=method in ("POST", "PUT"))
                if method == "GET" and route in ("/", "/index.html", "/app.css", "/app.js", "/parameter_help.js"):
                    name = "index.html" if route == "/" else route[1:]
                    mime = {"index.html": "text/html; charset=utf-8", "app.css": "text/css; charset=utf-8", "app.js": "text/javascript; charset=utf-8", "parameter_help.js": "text/javascript; charset=utf-8"}[name]
                    return self.respond(200, (static / name).read_bytes(), mime)
                data = {}
                if method in ("POST", "PUT"):
                    if self.headers.get("Transfer-Encoding"):
                        raise GuiError("request", "Chunked API requests are not supported.", 400)
                    if self.headers.get_content_type() != "application/json":
                        raise GuiError("request_type", "API writes require application/json.", 415)
                    try:
                        size = int(self.headers.get("Content-Length", "-1"))
                    except ValueError:
                        raise GuiError("request_size", "Supply a bounded request length.") from None
                    if size < 0 or size > service.limits["max_request_bytes"]:
                        raise GuiError("request_size", "Request exceeds the configured GUI byte allowance.", 413)
                    raw = self.rfile.read(size)
                    if len(raw) != size:
                        raise GuiError("request", "Incomplete request body.")
                    data = plain(json.loads(raw, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c))))
                    if not isinstance(data, dict):
                        raise GuiError("request", "Request must be a JSON object.")
                if method == "GET" and route.startswith("/api/cases/") and route.endswith("/export"):
                    case_id = route[len("/api/cases/"):-len("/export")]
                    return self.respond(200, service.export(case_id), "application/zip", {"Content-Disposition": 'attachment; filename="msl-case.zip"'})
                result = service.dispatch(method, route, data)
                if route == "/api/bootstrap":
                    result["csrf_token"] = token
                self.respond(200, canonical(result))
            except GuiError as exc:
                self.respond(exc.status, canonical({"error": {"code": exc.code, "message": exc.message}}))
            except (ValueError, UnicodeError, KeyError, TypeError, OSError, RecursionError) as exc:
                self.respond(400, canonical({"error": {"code": "input", "message": str(exc)}}))
            except Exception:
                logging.exception("MSL internal authoring error")
                self.respond(500, canonical({"error": {"code": "internal", "message": "The authoring operation failed. Saved revisions remain available."}}))

        def do_GET(self):
            self.handle_request("GET")
        def do_POST(self):
            self.handle_request("POST")
        def do_PUT(self):
            self.handle_request("PUT")

    class BoundedServer(ThreadingHTTPServer):
        def __init__(self, *args, **kwargs):
            self.slots = threading.BoundedSemaphore(service.limits["max_request_workers"])
            super().__init__(*args, **kwargs)

        def process_request(self, request, address):
            if not self.slots.acquire(blocking=False):
                body = b'{"error":{"code":"worker_busy","message":"The configured request-worker allowance is in use. Retry after the active authoring operation completes."}}'
                try:
                    request.sendall(b"HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: " + str(len(body)).encode() + b"\r\nConnection: close\r\n\r\n" + body)
                finally:
                    self.shutdown_request(request)
                return
            try:
                super().process_request(request, address)
            except BaseException:
                self.slots.release()
                raise

        def process_request_thread(self, request, address):
            try:
                super().process_request_thread(request, address)
            finally:
                self.slots.release()

    server = BoundedServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    # Slow or abandoned requests cannot hold worker threads indefinitely.
    original_finish = server.finish_request
    def finish_request(request, client_address):
        request.settimeout(service.limits["request_timeout_s"])
        original_finish(request, client_address)
    server.finish_request = finish_request
    return server


def main(argv=None):
    parser = argparse.ArgumentParser(description="MSL Phase 1 case designer. Loopback only; no simulations are launched.")
    parser.add_argument("--data-dir", required=True, help="Worker-owned case/calibration library (persistent).")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--maple-root", default="/home/okin/MAPLE")
    parser.add_argument("--syrup-root", default="/home/okin/SYRUP")
    parser.add_argument("--leaf-root", default="/home/okin/LEAF")
    parser.add_argument("--import-root", action="append", default=[], help="Explicit read-only import directory; repeat as needed.")
    parser.add_argument("--library-root", action="append", default=[], help="Directory within which the GUI may open/create case libraries; defaults to data-dir's parent.")
    for name, value in DEFAULT_LIMITS.items():
        if name.startswith("yaml_"):
            continue
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=value)
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("port must be 0..65535")
    limits = {k: getattr(args, k) for k in DEFAULT_LIMITS if not k.startswith("yaml_")}
    root = Path(args.data_dir).resolve()
    roots = {"maple": args.maple_root, "syrup": args.syrup_root, "leaf": args.leaf_root}
    code = Path(__file__).resolve()
    for source in [*(Path(p).resolve() for p in roots.values()), code.parents[2]]:
        if root == source or root.is_relative_to(source) or source.is_relative_to(root):
            parser.error("data-dir must not overlap native source roots or the MASY source tree")
    service = Service(root, roots, args.import_root, limits, args.library_root)
    server = make_server(service, args.port)
    print(f"MSL Case and Calibration Designer: http://127.0.0.1:{server.server_address[1]}\nLibrary: {root}\nCase and schedule authoring; offline calibrations require an explicit Run action. Closing the browser leaves saved work and owned jobs intact.", flush=True)
    try:
        server.serve_forever(poll_interval=.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
