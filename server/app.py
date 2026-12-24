"""FastAPI loopback application serving the GUI, inference, and explicit exports."""

from __future__ import annotations

import json
import secrets
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.staticfiles import StaticFiles

from .confirm import Confirmer, DenyConfirmer
from .core import CoreActionToken, CoreError
from .samples import SampleExporter, SampleExportError
from .security import RateLimiter, SecuritySettings, SessionManager

_CSRF_HEADER = "X-Deng-Client"
_CSRF_VALUE = "deng-web"
_SAVE_APPROVAL_TTL_S = 30.0
_SAVE_APPROVAL_LIMIT = 32
_SAVE_APPROVAL_HEADER = "X-Deng-Save-Approval"
_SAVE_APPROVAL_ERROR = "Save approval is invalid or expired. Approve the export again."
_STATUS_DEFAULTS = {
    "state": "error",
    "model": "",
    "elapsed_s": 0,
    "level": 0,
    "hotwords": False,
    "saved": False,
    "saved_path": None,
    "sample_count": None,
    "take_id": 0,
    "duration_s": None,
    "cpu_seconds": None,
    "copied": False,
    "notice": "",
    "error": "",
}


class EmptyInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class HotwordsInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    enabled: bool


class SaveSampleIntent(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    take_id: int = Field(ge=1)


class SaveSampleInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    take_id: int = Field(ge=1)
    sentence: str = Field(min_length=1, max_length=8_000)
    raw_prediction: str = Field(min_length=1, max_length=8_000)


def _public_status(
    status: dict[str, Any],
    *,
    include_transcript: bool = False,
) -> dict[str, Any]:
    """Allowlist output; transcript text requires an approved stop response."""
    public = {key: status.get(key, default) for key, default in _STATUS_DEFAULTS.items()}
    if include_transcript and status.get("state") == "review":
        public["raw_prediction"] = status.get("raw_prediction", "")
    return public


def _security_headers(response: Response, nonce: str) -> None:
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        f"script-src 'self' 'nonce-{nonce}'; "
        f"style-src 'self' 'nonce-{nonce}'; "
        "font-src 'self'; img-src 'self' data:; connect-src 'self'; "
        "media-src 'none'; object-src 'none'; base-uri 'none'; "
        "frame-ancestors 'none'; form-action 'none'; worker-src 'none'"
    )
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["X-DNS-Prefetch-Control"] = "off"


async def _read_json(
    request: Request,
    settings: SecuritySettings,
    model: type[BaseModel],
    *,
    allow_empty: bool = False,
) -> BaseModel | None:
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            declared = int(content_length)
        except ValueError as exc:
            raise HTTPException(400, "Invalid Content-Length") from exc
        if declared < 0:
            raise HTTPException(400, "Invalid Content-Length")
        if declared > settings.max_body_bytes:
            raise HTTPException(413, "Request body is too large")

    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > settings.max_body_bytes:
            raise HTTPException(413, "Request body is too large")
        chunks.append(chunk)
    body = b"".join(chunks)
    if not body and allow_empty:
        return None
    if not body:
        body = b"{}"
    try:
        return model.model_validate_json(body)
    except (ValidationError, ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(422, "Invalid request") from exc


def create_app(
    core: Any,
    static_dir: Path,
    *,
    settings: SecuritySettings | None = None,
    session_secret: str,
    clock=time.monotonic,
    confirmer: Confirmer | None = None,
    sample_exporter: SampleExporter | None = None,
) -> FastAPI:
    settings = settings or SecuritySettings()
    confirmer = confirmer if confirmer is not None else DenyConfirmer()
    static_dir = Path(static_dir).resolve()
    index_file = static_dir / "index.html"
    if index_file.is_symlink():
        raise RuntimeError("GUI index must not be a symlink")
    resolved_index = index_file.resolve(strict=True)
    if not resolved_index.is_file() or resolved_index.parent != static_dir:
        raise RuntimeError("GUI index escapes the GUI directory")
    index_html = resolved_index.read_bytes()
    save_approvals: dict[str, tuple[str, CoreActionToken, float]] = {}
    save_approvals_lock = threading.Lock()

    def invalidate_save_approvals():
        with save_approvals_lock:
            save_approvals.clear()

    def purge_private():
        invalidate_save_approvals()
        return core.purge_private()

    manager = SessionManager(
        settings,
        session_secret,
        clock,
        on_remove=purge_private,
    )
    limiter = RateLimiter(clock)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    def client_key(request: Request) -> str:
        return request.client.host if request.client else "local"

    def enforce_rate(request: Request, scope: str, limit: int, window: float) -> None:
        if not limiter.allow(client_key(request), scope, limit, window):
            raise HTTPException(429, "Too many requests. Wait and try again.")

    def session_id(request: Request) -> str:
        try:
            return manager.authenticate(request)
        except PermissionError as exc:
            raise HTTPException(401, "Session required") from exc

    def mutation(request: Request, sid: str = Depends(session_id)) -> str:
        host = request.headers.get("host", "").lower()
        origin = request.headers.get("origin", "")
        if origin != f"http://{host}" or host not in settings.allowed_hosts:
            raise HTTPException(403, "Same-origin request required")
        if request.headers.get(_CSRF_HEADER) != _CSRF_VALUE:
            raise HTTPException(403, "Deng client header required")
        if request.method == "POST":
            content_type = request.headers.get("content-type", "").split(";", 1)[0]
            if content_type != "application/json":
                raise HTTPException(415, "JSON request required")
        return sid

    async def confirm_action(action: str) -> None:
        allowed = await run_in_threadpool(confirmer.confirm, action)
        if not allowed:
            raise HTTPException(
                403,
                "Native confirmation was denied or unavailable. Approve the Deng desktop dialog and try again.",
            )

    def issue_save_approval(sid: str, token: CoreActionToken) -> str:
        approval = secrets.token_urlsafe(32)
        now = clock()
        with save_approvals_lock:
            expired = [
                key
                for key, entry in save_approvals.items()
                if entry[2] <= now
            ]
            for key in expired:
                del save_approvals[key]
            while len(save_approvals) >= _SAVE_APPROVAL_LIMIT:
                save_approvals.pop(next(iter(save_approvals)))
            save_approvals[approval] = (sid, token, now + _SAVE_APPROVAL_TTL_S)
        return approval

    def consume_save_approval(approval: str, sid: str) -> CoreActionToken:
        now = clock()
        with save_approvals_lock:
            entry = save_approvals.pop(approval, None)
            expired = [
                key
                for key, value in save_approvals.items()
                if value[2] <= now
            ]
            for key in expired:
                del save_approvals[key]
        if entry is None:
            raise CoreError(403, _SAVE_APPROVAL_ERROR)
        entry_sid, token, expires = entry
        if entry_sid != sid or expires <= now:
            raise CoreError(403, _SAVE_APPROVAL_ERROR)
        return token

    @app.middleware("http")
    async def boundary(request: Request, call_next):
        nonce = secrets.token_urlsafe(18)
        request.state.csp_nonce = nonce
        host = request.headers.get("host", "").lower()
        if host not in settings.allowed_hosts:
            response = JSONResponse({"error": "Invalid Host"}, status_code=421)
        else:
            try:
                response = await call_next(request)
            except Exception:
                response = JSONResponse(
                    {"error": "Internal server error"},
                    status_code=500,
                )
        _security_headers(response, nonce)
        return response

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException):
        return JSONResponse({"error": str(exc.detail)}, status_code=exc.status_code)

    @app.exception_handler(CoreError)
    async def core_error(_: Request, exc: CoreError):
        return JSONResponse({"error": exc.message}, status_code=exc.status_code)

    @app.exception_handler(SampleExportError)
    async def sample_export_error(_: Request, exc: SampleExportError):
        return JSONResponse({"error": exc.message}, status_code=exc.status_code)

    @app.get("/", include_in_schema=False)
    def index(request: Request):
        host = request.headers.get("host", "").lower()
        origin = request.headers.get("origin", "")
        fetch_site = request.headers.get("sec-fetch-site", "").lower()
        if (origin and origin != f"http://{host}") or (
            fetch_site and fetch_site not in {"none", "same-origin"}
        ):
            raise HTTPException(403, "Cross-site session issuance is forbidden")
        enforce_rate(
            request,
            "session-issue",
            settings.session_issue_limit,
            settings.session_rate_window_s,
        )
        manager.revoke_request(request)
        nonce = request.state.csp_nonce
        html = index_html.replace(b"__DENG_CSP_NONCE__", nonce.encode("ascii"))
        response = Response(html, media_type="text/html")
        manager.issue(response)
        return response

    @app.get("/api/state")
    def state(_: str = Depends(session_id)):
        return _public_status(core.status())

    @app.post("/api/record")
    async def record(request: Request, _: str = Depends(mutation)):
        enforce_rate(request, "record", settings.record_limit, settings.rate_window_s)
        await _read_json(request, settings, EmptyInput)
        token = await run_in_threadpool(core.action_token)
        stopping = token.state == "recording"
        await confirm_action(
            "Stop recording and reveal the transcript"
            if stopping
            else "Start microphone recording"
        )
        result = await run_in_threadpool(core.toggle_record, token)
        invalidate_save_approvals()
        if stopping and result.get("state") == "transcribing":
            result = await run_in_threadpool(
                core.wait_for_transcription,
                settings.transcription_timeout_s,
                token,
            )
        if stopping and result.get("state") == "review":
            result = await run_in_threadpool(core.consume_transcript, token)
        return _public_status(result, include_transcript=stopping)

    @app.post("/api/replay")
    async def replay(request: Request, _: str = Depends(mutation)):
        enforce_rate(request, "replay", settings.record_limit, settings.rate_window_s)
        await _read_json(request, settings, EmptyInput)
        token = await run_in_threadpool(core.action_token)
        result = await run_in_threadpool(core.replay, token)
        invalidate_save_approvals()
        return _public_status(result)

    @app.post("/api/hotwords")
    async def hotwords(request: Request, _: str = Depends(mutation)):
        enforce_rate(request, "hotwords", settings.record_limit, settings.rate_window_s)
        payload = await _read_json(request, settings, HotwordsInput)
        assert isinstance(payload, HotwordsInput)
        token = await run_in_threadpool(core.action_token)
        result = await run_in_threadpool(core.set_hotwords, payload.enabled, token)
        invalidate_save_approvals()
        return _public_status(result)

    @app.post("/api/clear")
    async def clear(request: Request, _: str = Depends(mutation)):
        enforce_rate(request, "clear", settings.record_limit, settings.rate_window_s)
        await _read_json(request, settings, EmptyInput)
        token = await run_in_threadpool(core.action_token)
        result = await run_in_threadpool(core.clear, token)
        invalidate_save_approvals()
        return _public_status(result)

    @app.post("/api/save-sample/approve")
    async def approve_save_sample(request: Request, sid: str = Depends(mutation)):
        enforce_rate(request, "save-sample", settings.record_limit, settings.rate_window_s)
        payload = await _read_json(request, settings, SaveSampleIntent)
        assert isinstance(payload, SaveSampleIntent)
        if sample_exporter is None:
            raise HTTPException(503, "Sample export is not configured")
        token = await run_in_threadpool(core.action_token)
        if token.state != "review" or payload.take_id != token.take_id:
            raise CoreError(409, "Record a clip before saving.")
        await confirm_action("Save current WAV and both transcripts for fine-tuning")
        current = await run_in_threadpool(core.action_token)
        if current != token:
            raise CoreError(409, "The action changed before confirmation completed. Try again.")
        return {"approval": issue_save_approval(sid, token)}

    @app.post("/api/save-sample")
    async def save_sample(request: Request, sid: str = Depends(mutation)):
        enforce_rate(request, "save-sample", settings.record_limit, settings.rate_window_s)
        if sample_exporter is None:
            raise HTTPException(503, "Sample export is not configured")
        approval = request.headers.get(_SAVE_APPROVAL_HEADER, "")
        if not 32 <= len(approval) <= 128:
            raise CoreError(403, _SAVE_APPROVAL_ERROR)
        token = consume_save_approval(approval, sid)
        current = await run_in_threadpool(core.action_token)
        if current != token:
            raise CoreError(409, "The action changed before confirmation completed. Try again.")
        payload = await _read_json(request, settings, SaveSampleInput)
        assert isinstance(payload, SaveSampleInput)
        if payload.take_id != token.take_id:
            raise CoreError(409, "Record a clip before saving.")
        result = await run_in_threadpool(
            core.save_sample,
            token,
            payload.sentence,
            payload.raw_prediction,
            sample_exporter,
        )
        invalidate_save_approvals()
        return _public_status(result)

    @app.delete("/api/session")
    async def delete_session(request: Request, sid: str = Depends(mutation)):
        enforce_rate(request, "session", settings.record_limit, settings.rate_window_s)
        await _read_json(request, settings, EmptyInput, allow_empty=True)
        manager.revoke(sid)
        response = Response(status_code=204)
        response.delete_cookie(
            "deng_session",
            path="/",
            secure=False,
            httponly=True,
            samesite="strict",
        )
        return response

    assets = static_dir / "assets"
    if assets.is_symlink():
        raise RuntimeError("Static assets directory must not be a symlink")
    if assets.exists():
        resolved_assets = assets.resolve(strict=True)
        if not resolved_assets.is_dir() or resolved_assets.parent != static_dir:
            raise RuntimeError("Static assets directory escapes the GUI directory")
        app.mount(
            "/assets",
            StaticFiles(directory=resolved_assets, follow_symlink=False),
            name="assets",
        )

    return app
