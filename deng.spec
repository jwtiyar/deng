# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller build for the Deng desktop app.

Produces a onedir bundle containing the FastAPI server, the built React
GUI, and the Python ML stack. The ASR checkpoint is not bundled here;
place ct2-ckb* under models/ before building to ship it inside the
installer, or let first-run download fetch it.
"""

from pathlib import Path

ROOT = Path(SPECPATH)

block_cipher = None

datas = [
    (str(ROOT / "dist"), "dist"),
    (str(ROOT / "server" / "assets"), "server/assets"),
    (str(ROOT / "desktop" / "deng.png"), "desktop"),
]

hiddenimports = [
    "webview",
    "webview.platforms.qt",
    "webview.platforms.gtk",
    "webview.platforms.edgechromium",
    "webview.platforms.winforms",
    "webview.platforms.cocoa",
    "uvicorn",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "faster_whisper",
    "ctranslate2",
    "av",
    "sounddevice",
    "onnxruntime",
    "tokenizers",
    "huggingface_hub",
    "qtpy",
    "PySide6",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWidgets",
    "PySide6.QtCore",
    "PySide6.QtGui",
]

a = Analysis(
    [str(ROOT / "desktop.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=["torch", "tensorflow", "pytest", "IPython", "jupyter"],
    cipher=block_cipher,
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Deng",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name="Deng",
)
