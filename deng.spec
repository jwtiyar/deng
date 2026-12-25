# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller build for the native Qt 6 Deng desktop app.

Produces a onedir bundle containing only QtCore/QtGui/QtWidgets
(PySide6-Essentials), bundled fonts, the offline tokenizer, and the
faster-whisper / CTranslate2 inference stack — zero WebView or Chromium.
Place ct2-ckb* under models/ before building to ship the model inside
the installer, or let first-run download fetch it.
"""

import ctypes.util
import sys
from pathlib import Path

ROOT = Path(SPECPATH)

block_cipher = None

datas = [
    (str(ROOT / "deng" / "assets"), "deng/assets"),
    (str(ROOT / "desktop" / "deng.png"), "desktop"),
]

binaries = []
if sys.platform.startswith("linux"):
    pa_path = ctypes.util.find_library("portaudio")
    if pa_path:
        # ctypes.util.find_library may return only a soname; resolve via ldconfig/common paths.
        resolved = Path(pa_path)
        if not resolved.is_file():
            for candidate in (
                Path("/usr/lib") / pa_path,
                Path("/usr/lib64") / pa_path,
                Path("/usr/lib/x86_64-linux-gnu") / pa_path,
                Path("/usr/lib/aarch64-linux-gnu") / pa_path,
            ):
                if candidate.is_file():
                    resolved = candidate
                    break
        if resolved.is_file():
            binaries.append((str(resolved), "."))

hiddenimports = [
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtWidgets",
    "faster_whisper",
    "ctranslate2",
    "av",
    "sounddevice",
    "onnxruntime",
    "tokenizers",
    "huggingface_hub",
]

excludes = [
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtWebChannel",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQuickControls2",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtNetwork",
    "PySide6.QtSql",
    "PySide6.QtOpenGL",
    "PySide6.QtOpenGLWidgets",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.Qt3DCore",
    "PySide6.QtDesigner",
    "PySide6.QtPrintSupport",
    "PySide6.QtTest",
    "PySide6.QtXml",
    "PySide6.QtSvg",
    "webview",
    "fastapi",
    "uvicorn",
    "starlette",
    "pydantic",
    "tkinter",
    "torch",
    "tensorflow",
    "pytest",
    "IPython",
    "jupyter",
]

a = Analysis(
    [str(ROOT / "desktop.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=excludes,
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
