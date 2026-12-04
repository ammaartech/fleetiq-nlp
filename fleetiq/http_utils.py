"""Hardened JSON HTTP handler shared by every endpoint.

Security measures applied to every request:
  * only the HTTP methods a route declares are accepted (otherwise 405)
  * request body limited to 64 KB, must be JSON, must be a JSON object
  * all input validated in fleetiq/validation.py before use
  * errors return a generic message; stack traces are logged server-side, never sent
  * CORS is closed by default (same-origin only); trusted origins can be allowed
    with the ALLOWED_ORIGINS environment variable (comma-separated)
  * security headers on every response; responses are never cached
  * request bodies are never logged (they may contain operational data)
"""
from __future__ import annotations

import json
import logging
import os
from http.server import BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlparse

from .routes import resolve
from .validation import ApiError

MAX_BODY_BYTES = 64 * 1024
ALLOWED_ORIGINS = {o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o.strip()}

SECURITY_HEADERS = {
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
}

logger = logging.getLogger("fleetiq")


class JsonApiHandler(BaseHTTPRequestHandler):
    # Set by each Vercel function file. Left as None, the route is taken from the URL
    # (that is how the local dev server serves every endpoint from one process).
    route_path: str | None = None
    server_version = "FleetIQ"
    sys_version = ""

    def do_GET(self):
        self._dispatch("GET")

    def do_POST(self):
        self._dispatch("POST")

    def do_OPTIONS(self):
        self._send(204, None)

    def _dispatch(self, method: str) -> None:
        try:
            route = resolve(self.route_path or urlparse(self.path).path)
            if method not in route.methods:
                raise ApiError(405, f"Method not allowed. Use: {', '.join(route.methods)}")
            params = self._read_json_body() if method == "POST" else self._read_query()
            self._send(200, route.run(params))
        except ApiError as err:
            self._send(err.status, {"error": err.message})
        except Exception:  # never leak internals to the client
            logger.exception("Unhandled error on %s %s", method, urlparse(self.path).path)
            self._send(500, {"error": "Internal server error"})

    def _read_query(self) -> dict:
        query = parse_qs(urlparse(self.path).query, max_num_fields=20)
        return {key: values[0] for key, values in query.items()}

    def _read_json_body(self) -> dict:
        content_type = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if content_type != "application/json":
            raise ApiError(415, "Content-Type must be application/json")
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise ApiError(400, "Invalid Content-Length") from None
        if length <= 0:
            raise ApiError(400, "Request body is required")
        if length > MAX_BODY_BYTES:
            raise ApiError(413, f"Request body too large (max {MAX_BODY_BYTES // 1024} KB)")
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ApiError(400, "Request body must be valid JSON") from None
        if not isinstance(body, dict):
            raise ApiError(400, "Request body must be a JSON object")
        return body

    def _send(self, status: int, payload) -> None:
        data = b"" if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        for name, value in SECURITY_HEADERS.items():
            self.send_header(name, value)
        origin = self.headers.get("Origin")
        if origin and origin in ALLOWED_ORIGINS:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Vary", "Origin")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if data:
            self.wfile.write(data)

    def log_message(self, fmt, *args):
        # Log method, path and status only. Never log request bodies.
        logger.info("%s %s", self.address_string(), fmt % args)
