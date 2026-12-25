"""Deng native Qt 6 desktop application entrypoint (used by PyInstaller)."""

from __future__ import annotations

from deng.ui.app import main

if __name__ == "__main__":
    raise SystemExit(main())
