"""Loopback session, rate-limit, and request-boundary primitives."""

from __future__ import annotations

import secrets
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from itsdangerous import BadSignature, URLSafeSerializer
from starlette.requests import Request
from starlette.responses import Response


@dataclass(frozen=True)
class SecuritySettings:
    session_idle_s: float = 1_800
    session_absolute_s: float = 43_200
    session_issue_limit: int = 20
    record_limit: int = 20
    max_body_bytes: int = 16_384
    rate_window_s: float = 60
    session_rate_window_s: float = 900
    transcription_timeout_s: float = 60
    max_sessions: int = 128
    allowed_hosts: tuple[str, ...] = field(
        default=(
            "127.0.0.1:8765",
            "localhost:8765",
            "127.0.0.1:5173",
            "localhost:5173",
        )
    )


@dataclass
class _Session:
    created: float
    last_seen: float


class SessionManager:
    def __init__(
        self,
        settings: SecuritySettings,
        secret: str,
        clock=time.monotonic,
        on_remove: Callable[[], object] | None = None,
    ):
        self.settings = settings
        self.clock = clock
        self.on_remove = on_remove
        self._serializer = URLSafeSerializer(secret, salt="deng-session-v1")
        self._sessions: dict[str, _Session] = {}
        self._lock = threading.Lock()

    def _decode(self, token: str | None) -> str | None:
        if not token:
            return None
        try:
            value = self._serializer.loads(token)
        except (BadSignature, TypeError, ValueError):
            return None
        return value if isinstance(value, str) else None

    def _expired(self, session: _Session, now: float) -> bool:
        return (
            now - session.created >= self.settings.session_absolute_s
            or now - session.last_seen >= self.settings.session_idle_s
        )

    def _purge_locked(self, now: float) -> bool:
        expired = [
            sid
            for sid, session in self._sessions.items()
            if self._expired(session, now)
        ]
        for sid in expired:
            del self._sessions[sid]
        return bool(expired)

    def _removed(self, removed: bool) -> None:
        if removed and self.on_remove is not None:
            self.on_remove()

    def issue(self, response: Response) -> None:
        now = self.clock()
        sid = secrets.token_urlsafe(32)
        token = self._serializer.dumps(sid)
        with self._lock:
            removed = self._purge_locked(now)
            while len(self._sessions) >= self.settings.max_sessions:
                oldest = min(self._sessions, key=lambda key: self._sessions[key].created)
                del self._sessions[oldest]
                removed = True
            self._sessions[sid] = _Session(created=now, last_seen=now)
        try:
            self._removed(removed)
        except Exception:
            with self._lock:
                self._sessions.pop(sid, None)
            raise
        response.set_cookie(
            "deng_session",
            token,
            max_age=int(self.settings.session_absolute_s),
            path="/",
            secure=False,  # Explicit HTTP-loopback-only exception; never bind externally.
            httponly=True,
            samesite="strict",
        )

    def _request_token(self, request: Request) -> str | None:
        cookies = [
            part.strip()
            for part in request.headers.get("cookie", "").split(";")
            if part.strip().startswith("deng_session=")
        ]
        if len(cookies) != 1:
            return None
        return cookies[0].split("=", 1)[1]

    def authenticate(self, request: Request) -> str:
        sid = self._decode(self._request_token(request))
        if sid is None:
            raise PermissionError("Session required")
        now = self.clock()
        expired = False
        with self._lock:
            session = self._sessions.get(sid)
            if session is None:
                raise PermissionError("Session required")
            if self._expired(session, now):
                del self._sessions[sid]
                expired = True
            else:
                session.last_seen = now
        if expired:
            self._removed(True)
            raise PermissionError("Session expired")
        return sid

    def revoke(self, sid: str) -> None:
        with self._lock:
            removed = self._sessions.pop(sid, None) is not None
        self._removed(removed)

    def revoke_request(self, request: Request) -> None:
        sid = self._decode(self._request_token(request))
        if sid is not None:
            self.revoke(sid)


class RateLimiter:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self._events: dict[tuple[str, str], deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, scope: str, limit: int, window_s: float) -> bool:
        now = self.clock()
        map_key = (key, scope)
        with self._lock:
            events = self._events.setdefault(map_key, deque())
            while events and now - events[0] >= window_s:
                events.popleft()
            if len(events) >= limit:
                return False
            events.append(now)
            return True
