"""Warm dark Take Sheet palette, bundled fonts, and QSS stylesheet."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtGui import QFontDatabase

from ..provision import resource_dir

# Palette matching Deng's Take Sheet design
BG = "#141210"
CARD = "#1e1b16"
CARD_BORDER = "#2b261e"
POPOVER = "#28241c"
POPOVER_HOVER = "#302b21"
BORDER = "#3b352a"
SWITCH_BORDER = "#5a5140"
FG = "#efeae0"
FG_BRIGHT = "#fff8e8"
TAPE_FG = "#f3efe6"
MUTED = "#a79e8d"
RAW_TEXT = "#b7ad9c"
PRIMARY = "#e5484d"
PRIMARY_HOVER = "#ef5b60"
PRIMARY_PRESSED = "#d13d42"
ACCENT = "#e8b04a"
ACCENT_HOVER = "#f0be60"
ACCENT_PRESSED = "#d69e38"
SUCCESS = "#9db88a"
DESTRUCTIVE = "#ff8a80"
RAW_BG = "#181511"
CORR_BG = "#242017"
CORR_BORDER = "#6b5b35"
PROGRESS_TRACK = "#2d281f"
SELECTION_BG = "#6b5b35"


@dataclass(frozen=True)
class FontFamilies:
    sans: str = "sans-serif"
    mono: str = "monospace"
    arabic: str = "serif"


def _fonts_dir() -> Path:
    bundled = resource_dir() / "deng" / "assets" / "fonts"
    if bundled.is_dir():
        return bundled
    return Path(__file__).resolve().parent.parent / "assets" / "fonts"


def load_fonts() -> FontFamilies:
    """Register bundled SIL OFL TrueType fonts with Qt and resolve names."""
    sans_candidates: list[str] = []
    mono_candidates: list[str] = []
    arabic_candidates: list[str] = []

    fonts_dir = _fonts_dir()
    if fonts_dir.is_dir():
        for path in sorted(fonts_dir.glob("*.ttf")):
            font_id = QFontDatabase.addApplicationFont(str(path))
            if font_id < 0:
                continue
            for family in QFontDatabase.applicationFontFamilies(font_id):
                lower = family.lower()
                if "mono" in lower:
                    mono_candidates.append(family)
                elif "naskh" in lower or "arabic" in lower:
                    arabic_candidates.append(family)
                elif "geist" in lower:
                    sans_candidates.append(family)

    def _pick(candidates: list[str], preferred: str, fallback: str) -> str:
        for name in candidates:
            if name.lower() == preferred:
                return name
        return min(candidates, key=len) if candidates else fallback

    return FontFamilies(
        sans=_pick(sans_candidates, "geist", "sans-serif"),
        mono=_pick(mono_candidates, "geist mono", "monospace"),
        arabic=_pick(arabic_candidates, "noto naskh arabic", "serif"),
    )


def build_stylesheet(fonts: FontFamilies) -> str:
    """Build the QSS theme for Deng's native widgets."""
    sans = fonts.sans
    mono = fonts.mono
    arabic = fonts.arabic
    return f"""
QMainWindow, QWidget#root {{
    background-color: {BG};
    color: {FG};
    font-family: "{sans}", sans-serif;
}}
QWidget {{
    color: {FG};
    font-family: "{sans}", sans-serif;
}}
QFrame#instrument {{
    background-color: {CARD};
    border: 1px solid {CARD_BORDER};
    border-radius: 18px;
}}
QFrame#loadingCard {{
    background-color: {CARD};
    border: 1px solid {CARD_BORDER};
    border-radius: 18px;
}}
QLabel#brandLatin {{
    color: {FG};
    font-family: "{sans}", sans-serif;
    font-size: 21px;
    font-weight: 700;
}}
QLabel#brandCkb {{
    color: {FG};
    font-family: "{arabic}", serif;
    font-size: 24px;
    font-weight: 500;
}}
QLabel#edition {{
    color: {MUTED};
    font-family: "{mono}", monospace;
    font-size: 10px;
}}
QLabel#localBadge {{
    color: {SUCCESS};
    font-family: "{mono}", monospace;
    font-size: 10px;
}}
QPushButton#paletteButton {{
    background-color: {POPOVER};
    color: {FG};
    border: 1px solid {BORDER};
    border-radius: 9px;
    padding: 6px 12px;
    font-family: "{sans}", sans-serif;
    font-size: 12px;
    font-weight: 500;
    min-height: 24px;
}}
QPushButton#paletteButton:hover {{
    border-color: {ACCENT};
    background-color: {POPOVER_HOVER};
}}
QPushButton#paletteButton:focus {{
    border-color: {ACCENT};
}}
QFrame#slugBar {{
    border-top: 1px solid {BORDER};
    border-bottom: 1px solid {BORDER};
    background: transparent;
}}
QLabel#slugTake {{
    color: {ACCENT};
    font-family: "{mono}", monospace;
    font-size: 10px;
}}
QLabel#slugModel {{
    color: {FG};
    font-family: "{mono}", monospace;
    font-size: 10px;
}}
QLabel#slugMeta {{
    color: {MUTED};
    font-family: "{mono}", monospace;
    font-size: 10px;
}}
QLabel#slugNotice {{
    color: {FG};
    font-family: "{mono}", monospace;
    font-size: 10px;
}}
QFrame#errorBanner {{
    background-color: rgba(255, 138, 128, 20);
    border: 1px solid rgba(255, 138, 128, 100);
    border-radius: 9px;
}}
QLabel#errorText {{
    color: {DESTRUCTIVE};
    font-family: "{sans}", sans-serif;
    font-size: 12px;
}}
QLabel#hotwordsTitle {{
    color: {FG};
    font-family: "{mono}", monospace;
    font-size: 10px;
    font-weight: 600;
}}
QLabel#hotwordsHint {{
    color: {MUTED};
    font-family: "{mono}", monospace;
    font-size: 9px;
}}
QLabel#privacyText {{
    color: {MUTED};
    font-family: "{mono}", monospace;
    font-size: 9px;
}}
QFrame#emptyProof {{
    background-color: {RAW_BG};
    border: 1px dashed {BORDER};
    border-radius: 12px;
}}
QLabel#emptyTitle {{
    color: {FG};
    font-family: "{sans}", sans-serif;
    font-size: 26px;
    font-weight: 600;
}}
QLabel#emptyBody {{
    color: {MUTED};
    font-family: "{sans}", sans-serif;
    font-size: 13px;
}}
QLabel#emptyFlow {{
    color: {ACCENT};
    font-family: "{mono}", monospace;
    font-size: 10px;
}}
QFrame#rawPane {{
    background-color: {RAW_BG};
    border: 1px solid {BORDER};
    border-radius: 12px;
}}
QFrame#correctedPane {{
    background-color: {CORR_BG};
    border: 1px solid {CORR_BORDER};
    border-radius: 12px;
}}
QFrame#correctedPane[edited="true"] {{
    border: 1px solid {ACCENT};
}}
QLabel#paneTitle {{
    color: {FG};
    font-family: "{mono}", monospace;
    font-size: 10px;
    font-weight: 700;
}}
QLabel#paneTag {{
    color: {MUTED};
    font-family: "{mono}", monospace;
    font-size: 10px;
}}
QLabel#paneFooter {{
    color: {MUTED};
    font-family: "{mono}", monospace;
    font-size: 9px;
}}
QPlainTextEdit#rawText {{
    background: transparent;
    border: none;
    color: {RAW_TEXT};
    font-family: "{arabic}", serif;
    font-size: 23px;
    selection-background-color: {SELECTION_BG};
    selection-color: {FG_BRIGHT};
}}
QPlainTextEdit#correctedText {{
    background: transparent;
    border: none;
    color: {FG_BRIGHT};
    font-family: "{arabic}", serif;
    font-size: 23px;
    selection-background-color: {SELECTION_BG};
    selection-color: {FG_BRIGHT};
}}
QPlainTextEdit#correctedText:disabled {{
    color: {MUTED};
}}
QFrame#diffStrip {{
    background-color: {BG};
    border: 1px dashed {BORDER};
    border-radius: 9px;
}}
QLabel#diffBadge {{
    color: {ACCENT};
    font-family: "{mono}", monospace;
    font-size: 10px;
    font-weight: 700;
}}
QLabel#diffCount {{
    color: {FG};
    font-family: "{mono}", monospace;
    font-size: 10px;
}}
QLabel#diffWords {{
    color: {MUTED};
    font-family: "{arabic}", "{mono}", monospace;
    font-size: 11px;
}}
QLabel#diffSaved {{
    color: {SUCCESS};
    font-family: "{mono}", monospace;
    font-size: 10px;
}}
QFrame#colophonBar {{
    border-top: 1px solid {BORDER};
    background: transparent;
}}
QLabel#colophonText {{
    color: {MUTED};
    font-family: "{mono}", monospace;
    font-size: 9px;
}}
QLabel#colophonOk {{
    color: {SUCCESS};
    font-family: "{mono}", monospace;
    font-size: 9px;
}}
QFrame#statusPill {{
    background-color: {CARD};
    border: 1px solid {BORDER};
    border-radius: 19px;
}}
QLabel#statusPillText {{
    color: {FG};
    font-family: "{mono}", monospace;
    font-size: 10px;
}}
QLabel#statusPillKey {{
    color: {MUTED};
    font-family: "{mono}", monospace;
    font-size: 10px;
}}
QLabel#loadingTitle {{
    color: {FG};
    font-family: "{sans}", sans-serif;
    font-size: 26px;
    font-weight: 600;
}}
QLabel#loadingBody {{
    color: {MUTED};
    font-family: "{sans}", sans-serif;
    font-size: 13px;
}}
QLabel#loadingError {{
    color: {DESTRUCTIVE};
    font-family: "{mono}", monospace;
    font-size: 11px;
}}
QProgressBar#loadingProgress {{
    background-color: {PROGRESS_TRACK};
    border: none;
    border-radius: 3px;
    max-height: 6px;
    min-height: 6px;
}}
QProgressBar#loadingProgress::chunk {{
    background-color: {ACCENT};
    border-radius: 3px;
}}
QPushButton#retryButton {{
    background-color: {PRIMARY};
    color: #ffffff;
    border: none;
    border-radius: 10px;
    padding: 10px 22px;
    font-size: 13px;
    font-weight: 600;
}}
QPushButton#retryButton:hover {{
    background-color: {PRIMARY_HOVER};
}}
QDialog#modalDialog {{
    background-color: {CARD};
    border: 1px solid {BORDER};
    border-radius: 14px;
}}
QLabel#dialogTitle {{
    color: {FG};
    font-family: "{sans}", sans-serif;
    font-size: 17px;
    font-weight: 600;
}}
QLabel#dialogBody {{
    color: {MUTED};
    font-family: "{sans}", sans-serif;
    font-size: 13px;
}}
QLineEdit#commandSearch {{
    background-color: {BG};
    color: {FG};
    border: 1px solid {ACCENT};
    border-radius: 9px;
    padding: 10px 12px;
    font-family: "{sans}", sans-serif;
    font-size: 13px;
    selection-background-color: {SELECTION_BG};
    selection-color: {FG_BRIGHT};
}}
QLineEdit#commandInput {{
    background-color: {BG};
    color: {FG};
    border: 1px solid {BORDER};
    border-radius: 9px;
    padding: 10px 12px;
    font-family: "{mono}", monospace;
    font-size: 12px;
    selection-background-color: {SELECTION_BG};
    selection-color: {FG_BRIGHT};
}}
QLineEdit#commandInput:focus {{
    border-color: {ACCENT};
}}
QLineEdit#commandInput:disabled {{
    color: {MUTED};
}}
QListWidget#commandList {{
    background: transparent;
    border: none;
    outline: none;
}}
QListWidget#commandList::item {{
    background: transparent;
    border: none;
    padding: 4px 6px;
}}
QListWidget#commandList::item:hover {{
    background: {POPOVER_HOVER};
    border-radius: 8px;
}}
QListWidget#commandList::item:selected {{
    background: {SELECTION_BG};
    border-radius: 8px;
    color: {FG_BRIGHT};
}}
QScrollArea {{
    background: transparent;
    border: none;
}}
QScrollArea > QWidget > QWidget {{
    background: transparent;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 8px;
    margin: 0 4px;
}}
QScrollBar::handle:horizontal {{
    background: {BORDER};
    border-radius: 4px;
    min-width: 24px;
}}
QScrollBar::handle:horizontal:hover {{
    background: {SWITCH_BORDER};
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0;
}}
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    background: transparent;
}}
QPushButton#dialogCancel {{
    background-color: {POPOVER};
    color: {FG};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 9px 16px;
    font-size: 12px;
    font-weight: 500;
    min-height: 20px;
}}
QPushButton#dialogCancel:hover, QPushButton#dialogCancel:focus {{
    border-color: {ACCENT};
    background-color: {POPOVER_HOVER};
}}
QPushButton#dialogDanger {{
    background-color: {PRIMARY};
    color: #ffffff;
    border: 1px solid {PRIMARY};
    border-radius: 8px;
    padding: 9px 16px;
    font-size: 12px;
    font-weight: 600;
    min-height: 20px;
}}
QPushButton#dialogDanger:hover {{
    background-color: {PRIMARY_HOVER};
}}
QPushButton#dialogDanger:focus {{
    border-color: {ACCENT};
}}
QPushButton#dialogConfirm {{
    background-color: {ACCENT};
    color: #1e1b16;
    border: none;
    border-radius: 8px;
    padding: 9px 20px;
    font-size: 12px;
    font-weight: 600;
    min-height: 20px;
}}
QPushButton#dialogConfirm:hover {{
    background-color: {ACCENT_HOVER};
}}
QPushButton#dialogConfirm:pressed {{
    background-color: {ACCENT_PRESSED};
}}
QPushButton#dialogConfirm:focus {{
    border: 1px solid {FG_BRIGHT};
}}
QScrollBar:vertical {{
    background: transparent;
    width: 8px;
    margin: 4px 0;
}}
QScrollBar::handle:vertical {{
    background: {BORDER};
    border-radius: 4px;
    min-height: 24px;
}}
QScrollBar::handle:vertical:hover {{
    background: {SWITCH_BORDER};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: transparent;
}}
"""
