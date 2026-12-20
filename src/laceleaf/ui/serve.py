"""Lightweight stdlib mini-app server and in-process action/job runner for `laceleaf.ui`."""
from __future__ import annotations

import contextlib
import dataclasses
import datetime
import http.server
import inspect
import ipaddress
import math
import mimetypes
import threading
import uuid
import webbrowser
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlsplit

from ..errors import LaceleafError, Stop
from ..pipeline.calls import RunProgress
from .routes import (
    Response,
    _check_post_csrf,
    _error_response,
    _for_method,
    _http_headers,
    _json_response,
    _method_not_allowed,
    _no_store_error,
    _parse_json_body,
    _read_http_post_body,
    _serve_file,
    _strip_prefix,
    _with_connection_close,
    dispatch,
)

if TYPE_CHECKING:
    from ..bucket import Bucket

_STATIC_MIME_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".ico": "image/x-icon",
    ".txt": "text/plain; charset=utf-8",
    ".csv": "text/csv; charset=utf-8",
    ".wasm": "application/wasm",
}


_MAX_RETAINED_JOBS = 200
_TERMINAL_STATUSES = frozenset({"done", "error", "cancelled"})


class _CancelEvent(threading.Event):
    """Cancellation token passed as `stop` to action callables."""

    def check(self, reason: str = "cancelled") -> None:
        if self.is_set():
            raise Stop(reason)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat()


def _json_safe(value: Any, _seen: set[int] | None = None) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        return value.isoformat()
    seen = set() if _seen is None else _seen
    obj_id = id(value)
    if obj_id in seen:
        return "<cycle>"
    seen.add(obj_id)
    try:
        if isinstance(value, Mapping):
            out: Any = {str(k): _json_safe(v, seen) for k, v in value.items()}
        elif isinstance(value, (list, tuple)):
            out = [_json_safe(v, seen) for v in value]
        elif callable(getattr(value, "to_dict", None)):
            out = _json_safe(value.to_dict(), seen)
        elif dataclasses.is_dataclass(value) and not isinstance(value, type):
            out = {f.name: _json_safe(getattr(value, f.name), seen) for f in dataclasses.fields(value)}
        else:
            out = str(value)
    finally:
        seen.discard(obj_id)
    return out


def _serialize_progress(value: Any) -> dict[str, Any]:
    if isinstance(value, RunProgress):
        data = value.to_dict()
        data["elapsed"] = value.elapsed_s
        data["skipped"] = value.reused
        if value.layer is not None:
            data["stage"] = value.layer
        return data
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, str):
        return {"message": value}
    return {"message": str(value)}


def _bind_positional_params(
    pos_params: list[inspect.Parameter],
    available: Mapping[str, Any],
) -> tuple[list[Any], dict[str, Any], set[str]]:
    pos_order = ("bucket", "params", "on_progress", "stop")
    args: list[Any] = []
    kwargs: dict[str, Any] = {}
    used_roles: set[str] = set()
    for idx, param in enumerate(pos_params):
        if param.name in available:
            role = param.name
            if param.kind == inspect.Parameter.POSITIONAL_ONLY:
                args.append(available[role])
            else:
                kwargs[param.name] = available[role]
            used_roles.add(role)
        elif idx < len(pos_order):
            role = pos_order[idx]
            if not kwargs:
                args.append(available[role])
            else:
                kwargs[param.name] = available[role]
            used_roles.add(role)
    return args, kwargs, used_roles


def _invoke_action(
    fn: Callable[..., Any],
    bucket: Bucket,
    params: dict[str, Any],
    on_progress: Callable[[Any], None],
    stop: _CancelEvent,
) -> Any:
    p_list = list(inspect.signature(fn).parameters.values())
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in p_list)
    has_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in p_list)
    pos_params = [
        p
        for p in p_list
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    available: dict[str, Any] = {
        "bucket": bucket,
        "params": params,
        "on_progress": on_progress,
        "stop": stop,
    }
    args, kwargs, used_roles = _bind_positional_params(pos_params, available)

    for param in p_list:
        if param.kind == inspect.Parameter.KEYWORD_ONLY and param.name in available and param.name not in kwargs:
            kwargs[param.name] = available[param.name]
            used_roles.add(param.name)

    if not pos_params and has_var_pos:
        args = [bucket, params]
    if has_var_kw:
        extra_roles = ("on_progress", "stop") if (pos_params or has_var_pos) else ("bucket", "params", "on_progress", "stop")
        for role in extra_roles:
            if role not in used_roles:
                kwargs[role] = available[role]

    return fn(*args, **kwargs)


@dataclasses.dataclass
class _JobRecord:
    job_id: str
    action: str
    status: str
    stop: _CancelEvent
    done_event: threading.Event
    progress: dict[str, Any] | None = None
    result: Any = None
    error: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    revision: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "action": self.action,
            "status": self.status,
            "progress": dict(self.progress) if self.progress is not None else None,
            "result": self.result,
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "revision": self.revision,
        }


class ActionRunner:
    """In-process background action/progress/cancel runner for a Laceleaf bucket."""

    def __init__(
        self,
        bucket: Bucket,
        actions: Mapping[str, Callable[..., Any]] | None = None,
        *,
        max_jobs: int = _MAX_RETAINED_JOBS,
    ) -> None:
        self.bucket = bucket
        self._max_jobs = max(1, int(max_jobs))
        self._actions: dict[str, Callable[..., Any]] = {}
        for name, fn in (actions or {}).items():
            if not isinstance(name, str) or not name.strip() or "/" in name or "\\" in name:
                raise LaceleafError("invalid_argument", f"invalid action name: {name!r}")
            if not callable(fn):
                raise LaceleafError("invalid_argument", f"action {name!r} must be callable")
            self._actions[name] = fn
        self._state_lock = threading.Lock()
        self._run_lock = threading.Lock()
        self._jobs: dict[str, _JobRecord] = {}
        self._job_order: list[str] = []

    def _prune_completed_locked(self) -> None:
        if len(self._job_order) <= self._max_jobs:
            return
        excess = len(self._job_order) - self._max_jobs
        kept: list[str] = []
        for jid in self._job_order:
            job = self._jobs.get(jid)
            if excess > 0 and job is not None and job.status in _TERMINAL_STATUSES:
                self._jobs.pop(jid, None)
                excess -= 1
            else:
                kept.append(jid)
        self._job_order = kept

    def action_specs(self) -> list[dict[str, str]]:
        return [{"name": name, "doc": inspect.getdoc(fn) or ""} for name, fn in sorted(self._actions.items())]

    def _safe_revision(self) -> int | None:
        with contextlib.suppress(Exception):
            return int(self.bucket.revision)
        return None

    def start(self, name: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Start registered action `name` on a background thread and return its initial job dict."""
        fn = self._actions.get(name)
        if fn is None:
            raise LaceleafError("not_found", f"unknown action: {name!r}")
        params_dict = dict(params) if params is not None else {}
        job = _JobRecord(
            job_id=uuid.uuid4().hex[:16],
            action=name,
            status="queued",
            stop=_CancelEvent(),
            done_event=threading.Event(),
            revision=self._safe_revision(),
        )
        with self._state_lock:
            self._jobs[job.job_id] = job
            self._job_order.append(job.job_id)
            self._prune_completed_locked()
            snapshot = job.to_dict()

        worker = threading.Thread(
            target=self._run_job,
            args=(job, fn, params_dict),
            name=f"laceleaf-action-{name}-{job.job_id[:8]}",
            daemon=True,
        )
        worker.start()
        return snapshot

    def _run_job(self, job: _JobRecord, fn: Callable[..., Any], params: dict[str, Any]) -> None:
        def on_progress(value: Any) -> None:
            serialized = _serialize_progress(value)
            with self._state_lock:
                job.progress = serialized
            if job.stop.is_set():
                raise Stop("cancelled")

        try:
            with self._run_lock:
                if job.stop.is_set():
                    self._finish_job(job, status="cancelled")
                    return
                with self._state_lock:
                    if job.stop.is_set():
                        cancelled_early = True
                    else:
                        cancelled_early = False
                        job.status = "running"
                        job.started_at = _utc_now()
                if cancelled_early:
                    self._finish_job(job, status="cancelled")
                    return
                try:
                    raw_result = _invoke_action(fn, self.bucket, params, on_progress, job.stop)
                    safe_result = _json_safe(raw_result)
                except Stop:
                    self._finish_job(job, status="cancelled")
                    return
                except Exception as exc:
                    msg = exc.message if isinstance(exc, LaceleafError) else (
                        f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
                    )
                    self._finish_job(job, status="error", error=msg)
                    return

                self._finish_job(
                    job,
                    status="cancelled" if job.stop.is_set() else "done",
                    result=safe_result,
                )
        finally:
            job.done_event.set()

    def _finish_job(
        self,
        job: _JobRecord,
        *,
        status: str,
        result: Any = None,
        error: str | None = None,
    ) -> None:
        with contextlib.suppress(Exception):
            self.bucket._release_cached_handles(drop_warm_conn=True)
        rev = self._safe_revision()
        with self._state_lock:
            job.status = status
            if result is not None:
                job.result = result
            if error is not None:
                job.error = error
            job.finished_at = job.finished_at or _utc_now()
            job.revision = rev
            self._prune_completed_locked()

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._state_lock:
            job = self._jobs.get(job_id)
            return job.to_dict() if job is not None else None

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._state_lock:
            return [self._jobs[jid].to_dict() for jid in self._job_order]

    def cancel(self, job_id: str) -> dict[str, Any] | None:
        with self._state_lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            job.stop.set()
            if job.status == "queued":
                job.status = "cancelled"
                job.finished_at = _utc_now()
            return job.to_dict()

    def cancel_all(self) -> None:
        with self._state_lock:
            for job in self._jobs.values():
                job.stop.set()

    def wait(self, job_id: str, timeout: float | None = None) -> dict[str, Any] | None:
        with self._state_lock:
            job = self._jobs.get(job_id)
        if job is None:
            return None
        job.done_event.wait(timeout=timeout)
        return self.get(job_id)

    def _handle_start_action(
        self,
        action_name: str,
        headers: Mapping[str, str] | None,
        body: bytes,
    ) -> Response:
        csrf_err = _check_post_csrf(headers)
        if csrf_err is not None:
            return csrf_err
        params, parse_err = _parse_json_body(body) if body.strip() else ({}, None)
        if parse_err is not None:
            return parse_err
        assert params is not None
        try:
            job_dict = self.start(action_name, params)
        except LaceleafError as exc:
            return _no_store_error(404 if exc.code == "not_found" else 400, exc.code, exc.message)
        return _json_response(202, job_dict, extra_headers=(("Cache-Control", "no-store"),))

    def _dispatch_actions(
        self,
        verb: str,
        sep: str,
        rest: str,
        headers: Mapping[str, str] | None,
        body: bytes,
        *,
        path_is_decoded: bool,
    ) -> Response | None:
        if not sep:
            if verb not in ("GET", "HEAD"):
                return _for_method(_method_not_allowed(verb, "GET, HEAD"), verb)
            resp = _json_response(200, {"actions": self.action_specs()}, extra_headers=(("Cache-Control", "no-store"),))
            return _for_method(resp, verb)
        if "/" in rest:
            return None
        if verb != "POST":
            return _for_method(_method_not_allowed(verb, "POST"), verb)
        action_name = rest if path_is_decoded else unquote(rest)
        return self._handle_start_action(action_name, headers, body)

    def _handle_cancel_job(self, job_id: str, headers: Mapping[str, str] | None) -> Response:
        csrf_err = _check_post_csrf(headers)
        if csrf_err is not None:
            return csrf_err
        cancelled = self.cancel(job_id)
        if cancelled is None:
            return _no_store_error(404, "not_found", f"unknown job: {job_id!r}")
        return _json_response(200, cancelled, extra_headers=(("Cache-Control", "no-store"),))

    def _dispatch_jobs(
        self,
        verb: str,
        sep: str,
        rest: str,
        headers: Mapping[str, str] | None,
        *,
        path_is_decoded: bool,
    ) -> Response | None:
        if not sep:
            resp = (
                _json_response(200, {"jobs": self.list_jobs()}, extra_headers=(("Cache-Control", "no-store"),))
                if verb in ("GET", "HEAD")
                else _method_not_allowed(verb, "GET, HEAD")
            )
            return _for_method(resp, verb)
        parts = rest.split("/")
        job_id = parts[0] if path_is_decoded else unquote(parts[0])
        if len(parts) == 1:
            if verb not in ("GET", "HEAD"):
                return _for_method(_method_not_allowed(verb, "GET, HEAD"), verb)
            found = self.get(job_id)
            resp = (
                _no_store_error(404, "not_found", f"unknown job: {job_id!r}")
                if found is None
                else _json_response(200, found, extra_headers=(("Cache-Control", "no-store"),))
            )
            return _for_method(resp, verb)
        if len(parts) == 2 and parts[1] == "cancel":
            return (
                self._handle_cancel_job(job_id, headers)
                if verb == "POST"
                else _for_method(_method_not_allowed(verb, "POST"), verb)
            )
        return None

    def dispatch(
        self,
        method: str,
        path: str,
        headers: Mapping[str, str] | None = None,
        *,
        body: bytes = b"",
        prefix: str = "/laceleaf",
        path_is_decoded: bool = False,
    ) -> Response | None:
        """Handle `/actions` and `/jobs` routes under `prefix`, or return `None` if unmatched."""
        rel = _strip_prefix(path, prefix)
        if rel is None:
            return None
        verb = method.upper()
        route, sep, rest = rel.partition("/")
        if route == "actions":
            return self._dispatch_actions(verb, sep, rest, headers, body, path_is_decoded=path_is_decoded)
        if route == "jobs":
            return self._dispatch_jobs(verb, sep, rest, headers, path_is_decoded=path_is_decoded)
        return None


@dataclasses.dataclass(frozen=True, slots=True)
class _AppSource:
    mode: str
    inline_bytes: bytes = b""
    path: Path | None = None


def _resolve_app_source(app: str | Path) -> _AppSource:
    if isinstance(app, str) and app.lstrip().startswith("<"):
        return _AppSource(mode="inline", inline_bytes=app.encode("utf-8"))
    resolved = Path(app).resolve()
    if not resolved.exists():
        raise LaceleafError("not_found", f"app path does not exist: {app!r}")
    if resolved.is_file():
        return _AppSource(mode="file", path=resolved)
    if resolved.is_dir():
        return _AppSource(mode="dir", path=resolved)
    raise LaceleafError("invalid_argument", f"unsupported app path: {app!r}")


def _static_content_type(path: Path) -> str:
    return _STATIC_MIME_TYPES.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0] or "application/octet-stream"


def _has_path_traversal(raw_path: str) -> bool:
    for candidate in (raw_path, unquote(raw_path)):
        if "\x00" in candidate or "\\" in candidate or any(seg == ".." for seg in candidate.split("/")):
            return True
    return False


def _serve_dir_response(app_root: Path, decoded: str, req_headers: Mapping[str, str] | None) -> Response:
    rel = decoded.lstrip("/")
    resolved = (app_root / "index.html" if not rel else app_root / rel).resolve()
    if not resolved.is_relative_to(app_root):
        return _no_store_error(403, "forbidden", "path escapes app root")
    if resolved.is_dir():
        resolved = (resolved / "index.html").resolve()
        if not resolved.is_relative_to(app_root):
            return _no_store_error(403, "forbidden", "path escapes app root")
    if not resolved.is_file():
        return _no_store_error(404, "not_found", f"not found: {decoded}")
    return _serve_file(
        resolved,
        content_type=_static_content_type(resolved),
        cache_control="no-cache",
        req_headers=req_headers,
        allow_range=True,
    )


def _serve_app_response(
    source: _AppSource,
    raw_path: str,
    req_headers: Mapping[str, str] | None,
) -> Response:
    if _has_path_traversal(raw_path):
        return _no_store_error(403, "forbidden", "path traversal is forbidden")
    decoded = unquote(raw_path)
    if source.mode == "dir":
        assert source.path is not None
        return _serve_dir_response(source.path, decoded, req_headers)
    if decoded not in ("/", "/index.html"):
        return _no_store_error(404, "not_found", f"not found: {decoded}")
    if source.mode == "inline":
        return Response(
            status=200,
            headers=(
                ("Content-Type", "text/html; charset=utf-8"),
                ("Content-Length", str(len(source.inline_bytes))),
                ("Cache-Control", "no-store"),
                ("X-Content-Type-Options", "nosniff"),
            ),
            body=source.inline_bytes,
        )
    assert source.path is not None
    return _serve_file(
        source.path,
        content_type="text/html; charset=utf-8",
        cache_control="no-store",
        req_headers=req_headers,
        allow_range=False,
    )


class _QuietThreadingHTTPServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _make_request_handler(
    bucket: Bucket,
    source: _AppSource,
    runner: ActionRunner,
    *,
    prefix: str,
    allow_upload: bool,
    allowed_hosts: frozenset[str] = frozenset(),
) -> type[http.server.BaseHTTPRequestHandler]:
    class _Handler(http.server.BaseHTTPRequestHandler):
        def _send_response(self, resp: Response, *, close_conn: bool = False) -> None:
            if close_conn:
                resp = _with_connection_close(resp)
                self.close_connection = True
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                self.send_response(resp.status)
                for key, val in resp.headers:
                    self.send_header(key, val)
                self.end_headers()
                with contextlib.closing(resp.iter_chunks()) as chunks:
                    for chunk in chunks:
                        self.wfile.write(chunk)

        def _handle(self) -> None:
            parts = urlsplit(self.path)
            verb = self.command.upper()
            headers = _http_headers(self)
            name = _host_name(headers.get("host"))
            if name is None or not _host_allowed(name, allowed_hosts):
                shown = headers.get("host") or "(missing)"
                resp = _error_response(
                    403,
                    "forbidden",
                    f"Host {shown!r} is not allowed; pass allowed_hosts=[...] to ui.serve() to permit a host name",
                    extra_headers=(("Cache-Control", "no-store"),),
                )
                self._send_response(_for_method(resp, verb), close_conn=True)
                return
            body, body_err, close_conn = _read_http_post_body(self, headers) if verb == "POST" else (b"", None, False)
            if body_err is not None:
                self._send_response(body_err, close_conn=close_conn)
                return

            if _strip_prefix(parts.path, prefix) is not None:
                resp = runner.dispatch(verb, parts.path, headers, body=body, prefix=prefix)
                if resp is None:
                    resp = dispatch(
                        bucket,
                        verb,
                        parts.path,
                        parts.query,
                        headers,
                        body=body,
                        prefix=prefix,
                        allow_upload=allow_upload,
                    )
                assert resp is not None
                self._send_response(resp, close_conn=close_conn)
                return

            if verb not in ("GET", "HEAD"):
                self._send_response(_for_method(_method_not_allowed(verb, "GET, HEAD"), verb), close_conn=close_conn)
                return
            resp = _serve_app_response(source, parts.path, headers)
            self._send_response(_for_method(resp, verb), close_conn=close_conn)

        do_GET = _handle
        do_HEAD = _handle
        do_POST = _handle
        do_PUT = _handle
        do_DELETE = _handle
        do_PATCH = _handle

        def log_message(self, format: str, *args: Any) -> None:
            pass

    return _Handler



def _host_name(raw: str | None) -> str | None:
    """Return the lowercased name from a Host header, or None when it is missing, repeated, or malformed."""
    value = (raw or "").strip()
    if not value or any(c in value for c in ",/@\\?#") or any(c.isspace() for c in value):
        return None
    try:
        parts = urlsplit(f"//{value}")
        _ = parts.port
    except ValueError:
        return None
    name = (parts.hostname or "").rstrip(".")
    return name or None


def _host_allowed(name: str, allowed: frozenset[str]) -> bool:
    # A DNS-rebinding page reaches us under its own domain name, never an IP literal.
    if name == "localhost" or name in allowed:
        return True
    try:
        ipaddress.ip_address(name)
    except ValueError:
        return False
    return True


class ServedApp:
    """Handle for a running `ui.serve()` server; supports `.stop()` and context-manager use."""

    def __init__(
        self,
        *,
        server: http.server.ThreadingHTTPServer,
        thread: threading.Thread | None,
        url: str,
        host: str,
        port: int,
        bucket: Bucket,
        runner: ActionRunner,
        prefix: str,
    ) -> None:
        self._server = server
        self._thread = thread
        self._stopped = False
        self._stop_lock = threading.Lock()
        self.url = url
        self.host = host
        self.port = port
        self.bucket = bucket
        self.runner = runner
        self.prefix = prefix

    def stop(self) -> None:
        """Stop the HTTP server and signal cancellation to any active action jobs."""
        with self._stop_lock:
            if self._stopped:
                return
            self._stopped = True
        self.runner.cancel_all()
        with contextlib.suppress(Exception):
            self._server.shutdown()
        with contextlib.suppress(Exception):
            self._server.server_close()
        if self._thread is not None and self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=5.0)

    def __enter__(self) -> ServedApp:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def serve(
    bucket: Bucket,
    app: str | Path,
    *,
    actions: Mapping[str, Callable[..., Any]] | None = None,
    host: str = "127.0.0.1",
    port: int = 0,
    prefix: str = "/laceleaf",
    allow_upload: bool = True,
    open_browser: bool = False,
    block: bool = False,
    allowed_hosts: Iterable[str] = (),
) -> ServedApp:
    """Serve an HTML app, `/laceleaf/*` routes, and optional background `actions` over `bucket`.

    Requests are answered only when their Host is an IP address, `localhost`, or a name in
    `allowed_hosts` (for example a tailnet name), so a web page that rebinds its own domain to this
    server cannot read the bucket.
    """
    names = [allowed_hosts] if isinstance(allowed_hosts, str) else list(allowed_hosts)
    if not all(isinstance(h, str) and h.strip() for h in names):
        raise LaceleafError("invalid_argument", "allowed_hosts must be non-empty host names")
    hosts = frozenset(h.strip().lower().rstrip(".") for h in names)
    source = _resolve_app_source(app)
    runner = ActionRunner(bucket, actions)
    handler_cls = _make_request_handler(
        bucket, source, runner, prefix=prefix, allow_upload=allow_upload, allowed_hosts=hosts
    )
    server = _QuietThreadingHTTPServer((host, port), handler_cls)
    bound_host = str(server.server_address[0])
    bound_port = int(server.server_address[1])
    url_host = f"[{bound_host}]" if ":" in bound_host else bound_host
    url = f"http://{url_host}:{bound_port}/"

    thread = None if block else threading.Thread(
        target=server.serve_forever, name=f"laceleaf-ui-{bound_port}", daemon=True
    )
    served = ServedApp(
        server=server,
        thread=thread,
        url=url,
        host=bound_host,
        port=bound_port,
        bucket=bucket,
        runner=runner,
        prefix=prefix,
    )
    if thread is not None:
        thread.start()
    if open_browser:
        webbrowser.open(url)
    if block:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            served.stop()
    return served


__all__ = ["ActionRunner", "ServedApp", "serve"]
