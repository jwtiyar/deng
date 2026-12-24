"""Native, fail-closed user confirmation for sensitive local API actions."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
from collections.abc import Callable
from typing import Any, Protocol

_ENV_KEYS = (
    "PATH",
    "HOME",
    "DISPLAY",
    "WAYLAND_DISPLAY",
    "XDG_RUNTIME_DIR",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_CACHE_HOME",
    "DBUS_SESSION_BUS_ADDRESS",
    "XDG_CURRENT_DESKTOP",
    "XDG_SESSION_TYPE",
    "DESKTOP_SESSION",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "GTK_THEME",
)


class Confirmer(Protocol):
    def confirm(self, action: str) -> bool:
        """Return True only after the person explicitly approves the action."""


class DenyConfirmer:
    """Secure default for tests or embedding without a native dialog adapter."""

    def confirm(self, action: str) -> bool:
        del action
        return False


class ZenityConfirmer:
    """Ask through the desktop, never through caller-controlled web content."""

    def __init__(
        self,
        *,
        executable: str | None = None,
        runner: Callable[..., Any] = subprocess.run,
        timeout_s: float = 30,
    ) -> None:
        self.executable = executable or shutil.which("zenity")
        self.runner = runner
        self.timeout_s = timeout_s
        self._busy = threading.Lock()

    def confirm(self, action: str) -> bool:
        if not self.executable or not self._busy.acquire(blocking=False):
            return False
        try:
            # Keep display/session basics, but do not pass credentials, loader
            # overrides, or agent-harness variables to the desktop process.
            env = {key: os.environ[key] for key in _ENV_KEYS if key in os.environ}
            completed = self.runner(
                [
                    self.executable,
                    "--question",
                    "--no-markup",
                    "--default-cancel",
                    "--title=Deng security confirmation",
                    "--text=Deng requested this action:\n\n"
                    f"{action}\n\nOnly allow it if you requested it.",
                    "--ok-label=Allow",
                    "--cancel-label=Deny",
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env,
                timeout=self.timeout_s,
                check=False,
            )
            return completed.returncode == 0
        except Exception:
            return False
        finally:
            self._busy.release()
