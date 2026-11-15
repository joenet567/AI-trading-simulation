"""The dashboard's web server: standard library only.

It serves one page, a few static files and read-only JSON endpoints. It binds to
127.0.0.1 by default and has no login, so reach it from another machine through an SSH
tunnel rather than opening it to a network.

Safety measures:

* the database is opened read-only (``mode=ro`` plus ``query_only``) for every request;
* only GET and HEAD are accepted;
* requests whose ``Host`` header is not an allowed name are refused, which blocks DNS
  rebinding from a malicious web page;
* every response carries a strict Content-Security-Policy (no inline scripts, no external
  resources), and the page inserts all data as text, never as HTML.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import math
import socket
import sqlite3
import webbrowser
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import date, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from ..config import Runtime
from ..redact import redact
from ..timeutil import utcnow
from . import queries as q

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).with_name("static")
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/static/style.css": ("style.css", "text/css; charset=utf-8"),
    "/static/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/static/charts.js": ("charts.js", "text/javascript; charset=utf-8"),
    "/static/dom.js": ("dom.js", "text/javascript; charset=utf-8"),
    "/static/format.js": ("format.js", "text/javascript; charset=utf-8"),
    "/static/favicon.svg": ("favicon.svg", "image/svg+xml"),
}
SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "connect-src 'self'; font-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Resource-Policy": "same-origin",
}
LOOPBACK_NAMES = frozenset({"localhost", "127.0.0.1", "::1"})
DEFAULT_PORT = 8050


class ApiError(Exception):
    def __init__(self, status: int, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.status, self.message, self.hint = status, message, hint


@dataclass
class Response:
    status: int
    content_type: str
    body: bytes
    headers: dict[str, str] = field(default_factory=dict)


def _clean(value: Any) -> Any:
    """Make data strict-JSON safe: NaN and infinities become null."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    return value


def _json_response(status: int, data: Any) -> Response:
    body = json.dumps(_clean(data), separators=(",", ":"), allow_nan=False, default=str).encode("utf-8")
    return Response(status, "application/json; charset=utf-8", body, {"Cache-Control": "no-store"})


def _date_param(params: dict[str, str], name: str) -> date | None:
    value = params.get(name)
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise ApiError(400, f"{name} must be a date like 2026-11-10") from None


def _int_param(params: dict[str, str], name: str, default: int, low: int, high: int) -> int:
    value = params.get(name)
    if value in (None, ""):
        return default
    try:
        number = int(value)
    except ValueError:
        raise ApiError(400, f"{name} must be a whole number") from None
    return max(low, min(high, number))


class DashboardApp:
    """Routes a request path to a static file or a JSON endpoint. No sockets here, so it is
    easy to test."""

    def __init__(self, runtime: Runtime, db_path: Path | None = None, clock: Callable[[], datetime] = utcnow) -> None:
        self.runtime = runtime
        self.db_path = Path(db_path) if db_path else runtime.db_path
        self.clock = clock
        self._api: dict[str, Callable[[sqlite3.Connection, dict[str, str], datetime], Any]] = {
            "overview": lambda conn, p, now: q.overview(conn, self.runtime, self.db_path, now),
            "metrics": lambda conn, p, now: q.metrics(conn, self.runtime.settings, _date_param(p, "start"), _date_param(p, "end")),
            "equity": lambda conn, p, now: q.equity(conn, _date_param(p, "start"), _date_param(p, "end")),
            "strategy": self._strategy,
            "stock": self._stock,
            "decisions": self._decisions,
            "decision": lambda conn, p, now: q.decision_detail(conn, self._id(p)),
            "replay": lambda conn, p, now: q.replay(conn, self._id(p), self.runtime.prompts_dir),
            "llm": lambda conn, p, now: q.llm_summary(conn, _date_param(p, "start"), _date_param(p, "end")),
            "risk": lambda conn, p, now: q.interventions(conn, _date_param(p, "start"), _date_param(p, "end")),
            "errors": lambda conn, p, now: q.errors(
                conn, start=_date_param(p, "start"), end=_date_param(p, "end"), kind=p.get("kind") or None,
                limit=_int_param(p, "limit", 100, 1, 500),
            ),  # fmt: skip
            "jobs": lambda conn, p, now: q.jobs_grid(conn, self.runtime.settings, now, _date_param(p, "start"), _date_param(p, "end")),
            "data": lambda conn, p, now: q.data_status(conn, self.runtime, self.db_path, now),
        }

    @staticmethod
    def _id(params: dict[str, str]) -> int:
        if not params.get("id"):
            raise ApiError(400, "id is required")
        return _int_param(params, "id", 0, 1, 2**62)

    def _strategy(self, conn: sqlite3.Connection, params: dict[str, str], now: datetime) -> Any:
        name = params.get("name")
        if not name:
            raise ApiError(400, "name is required")
        return q.strategy_detail(conn, self.runtime.settings, name, _date_param(params, "start"), _date_param(params, "end"))

    def _stock(self, conn: sqlite3.Connection, params: dict[str, str], now: datetime) -> Any:
        symbol = params.get("symbol")
        if not symbol:
            raise ApiError(400, "symbol is required")
        return q.stock(conn, self.runtime.settings, symbol, _date_param(params, "start"), _date_param(params, "end"))

    def _decisions(self, conn: sqlite3.Connection, params: dict[str, str], now: datetime) -> Any:
        return q.decisions(
            conn,
            strategy=params.get("strategy") or None,
            start=_date_param(params, "start"),
            end=_date_param(params, "end"),
            problems_only=params.get("problems") in ("1", "true", "yes"),
            limit=_int_param(params, "limit", 50, 1, 500),
            offset=_int_param(params, "offset", 0, 0, 10**9),
        )

    def handle(self, target: str) -> Response:
        parts = urlsplit(target)
        path = parts.path
        if path in STATIC_FILES:
            name, content_type = STATIC_FILES[path]
            return Response(200, content_type, (STATIC_DIR / name).read_bytes(), {"Cache-Control": "no-cache"})
        if not path.startswith("/api/"):
            return _json_response(404, {"error": "not found"})
        endpoint = path.removeprefix("/api/")
        handler = self._api.get(endpoint)
        if handler is None:
            return _json_response(404, {"error": f"unknown endpoint {endpoint!r}"})
        params = {k: v[-1] for k, v in parse_qs(parts.query, keep_blank_values=True).items()}
        try:
            return _json_response(200, self._call(handler, params))
        except ApiError as exc:
            return _json_response(exc.status, {"error": exc.message, "hint": exc.hint})
        except q.NotFound as exc:
            return _json_response(404, {"error": str(exc.args[0]) if exc.args else "not found"})
        except Exception as exc:
            log.exception("dashboard: %s failed", endpoint)
            return _json_response(500, {"error": redact(f"{type(exc).__name__}: {exc}")})

    def _call(self, handler: Callable[..., Any], params: dict[str, str]) -> Any:
        if not self.db_path.is_file():
            hint = "Run `python -m papertrade init-db`, or start the scheduler; this page fills in once the first job has run."
            dry = dry_run_hint(self.runtime, self.db_path)
            raise ApiError(503, f"No database at {self.db_path} yet.", f"{dry} {hint}" if dry else hint)
        try:
            conn = q.connect_readonly(self.db_path)
        except sqlite3.Error as exc:
            raise ApiError(503, f"Cannot open {self.db_path}: {exc}") from exc
        try:
            return handler(conn, params, self.clock())
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc) or "no such column" in str(exc):
                raise ApiError(
                    503, f"The database does not have the expected tables ({exc}).",
                    "It may be empty or from another version of the code. Run `python -m papertrade init-db`.",
                ) from exc  # fmt: skip
            raise
        finally:
            conn.close()


# --------------------------------------------------------------------------- HTTP


def _hostname(header: str) -> str:
    header = header.strip().lower()
    if header.startswith("["):  # [::1]:8050
        return header[1 : header.find("]")] if "]" in header else header
    return header.rsplit(":", 1)[0] if header.count(":") == 1 else header


class _Handler(BaseHTTPRequestHandler):
    app: DashboardApp
    allowed_hosts: frozenset[str]
    server_version = "papertrade-dashboard"
    sys_version = ""

    def _send(self, response: Response, head_only: bool = False) -> None:
        self.send_response(response.status)
        self.send_header("Content-Type", response.content_type)
        self.send_header("Content-Length", str(len(response.body)))
        for key, value in {**SECURITY_HEADERS, **response.headers}.items():
            self.send_header(key, value)
        self.end_headers()
        if not head_only:
            self.wfile.write(response.body)

    def _serve(self, head_only: bool) -> None:
        if _hostname(self.headers.get("Host", "")) not in self.allowed_hosts:
            self._send(_json_response(403, {"error": "host not allowed; start the dashboard with --allow-host NAME"}), head_only)
            return
        self._send(self.app.handle(self.path), head_only)

    def do_GET(self) -> None:  # noqa: N802
        self._serve(head_only=False)

    def do_HEAD(self) -> None:  # noqa: N802
        self._serve(head_only=True)

    def _refuse(self) -> None:
        response = _json_response(405, {"error": "the dashboard is read-only"})
        response.headers["Allow"] = "GET, HEAD"
        self._send(response)

    do_POST = do_PUT = do_PATCH = do_DELETE = _refuse  # noqa: N815

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        log.debug("dashboard %s - %s", self.address_string(), format % args)


def is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def allowed_host_names(host: str, extra: Iterable[str] = ()) -> frozenset[str]:
    names = set(LOOPBACK_NAMES)
    if host not in ("", "0.0.0.0", "::"):
        names.add(host.lower())
    names.update(name.strip().lower() for name in extra if name.strip())
    return frozenset(names)


def make_server(
    app: DashboardApp, host: str = "127.0.0.1", port: int = DEFAULT_PORT, allow_hosts: Iterable[str] = ()
) -> ThreadingHTTPServer:
    handler = type("DashboardHandler", (_Handler,), {"app": app, "allowed_hosts": allowed_host_names(host, allow_hosts)})
    server_class = ThreadingHTTPServer
    if ":" in host:
        server_class = type("DashboardServer6", (ThreadingHTTPServer,), {"address_family": socket.AF_INET6})
    server = server_class((host, port), handler)
    server.daemon_threads = True
    return server


def dry_run_hint(runtime: Runtime, db_path: Path) -> str | None:
    """A pointer to the dry-run database when the one being shown has nothing in it yet."""
    dry = runtime.resolve("data/dryrun.sqlite")
    if not dry.is_file() or dry.resolve() == Path(db_path).resolve():
        return None
    if Path(db_path).is_file():
        try:
            conn = q.connect_readonly(db_path)
            try:
                if conn.execute("SELECT COUNT(*) FROM job_runs").fetchone()[0]:
                    return None
            finally:
                conn.close()
        except sqlite3.Error:
            pass
    return "Nothing has run in this database yet. To look at your dry run instead, add `--db data/dryrun.sqlite`."


def serve(
    runtime: Runtime,
    db_path: Path | None = None,
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    allow_hosts: Iterable[str] = (),
    out: Callable[[str], None] = print,
    open_browser: bool = False,
) -> int:
    app = DashboardApp(runtime, db_path)
    try:
        server = make_server(app, host, port, allow_hosts)
    except OSError as exc:
        out(
            f"error: cannot listen on port {port} ({exc.strerror or exc}). Another program, or a dashboard that is "
            f"already running, may be using it. Close that, or use another port: --port {port + 1}"
        )
        return 2
    bound_port = server.server_address[1]
    shown_host = "127.0.0.1" if host in ("", "0.0.0.0") else ("[::1]" if host == "::" else (f"[{host}]" if ":" in host else host))
    url = f"http://{shown_host}:{bound_port}/"
    out(f"Dashboard running at {url}")
    out("Open that address in your browser. Keep this window open while you use it; press Ctrl-C here to stop it.")
    out(f"Showing {app.db_path}" + ("" if app.db_path.is_file() else " (this file does not exist yet)"))
    hint = dry_run_hint(runtime, app.db_path)
    if hint:
        out(hint.replace("`", ""))
    if not is_loopback(host):
        out(
            "Warning: the dashboard has no login. Anyone who can reach this address can see every decision, prompt and reply.\n"
            "An SSH tunnel is safer: ssh -L 8050:localhost:8050 <server>, then open http://localhost:8050/."
        )
        if host in ("0.0.0.0", "::"):
            out("Browsers must use one of these names in the address bar: " + ", ".join(sorted(allowed_host_names(host, allow_hosts)))
                + ". Add the machine's address with --allow-host.")  # fmt: skip
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:  # no browser available: the address is printed above
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        out("Dashboard stopped.")
    finally:
        server.server_close()
    return 0
