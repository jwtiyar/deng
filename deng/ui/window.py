"""Main native Qt 6 Widgets window implementing Deng's Take Sheet UI."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QSignalBlocker, Qt
from PySide6.QtGui import QFont, QKeySequence, QShortcut, QTextCursor, QTextOption
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from ..diff import diff_words, format_take
from .controller import DengController
from .dialogs import ClearConfirmDialog, CommandEntry, CommandPaletteDialog
from .icons import make_icon, make_pixmap
from .models_dialog import ModelsDialog
from .settings_dialog import SettingsDialog
from .theme import ACCENT, DESTRUCTIVE, FG, PRIMARY, SUCCESS, FontFamilies
from .widgets import (
    EqualizerMini,
    RecordButton,
    StatusLamp,
    TapeWidget,
    TitleBar,
    ToggleSwitch,
    TransportButton,
)

_MAX_TRANSCRIPT_LEN = 8_000


def _shortcut_label(seq: str) -> str:
    return QKeySequence(seq).toString(QKeySequence.SequenceFormat.NativeText)


def _configure_rtl_editor(editor: QPlainTextEdit, arabic_font: str) -> None:
    editor.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
    font = QFont(arabic_font)
    font.setPixelSize(23)
    editor.setFont(font)
    option = QTextOption()
    option.setTextDirection(Qt.LayoutDirection.RightToLeft)
    option.setAlignment(Qt.AlignmentFlag.AlignRight)
    option.setWrapMode(QTextOption.WrapMode.WordWrap)
    editor.document().setDefaultTextOption(option)


class DengWindow(QMainWindow):
    """Deng's pure native Qt 6 Take Sheet window."""

    def __init__(
        self,
        controller: DengController,
        fonts: FontFamilies,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.controller = controller
        self._fonts = fonts
        self._status: dict = {
            "state": "loading",
            "model": "",
            "elapsed_s": 0.0,
            "level": 0.0,
            "hotwords": False,
            "saved": False,
            "saved_path": None,
            "take_id": 0,
            "duration_s": None,
            "cpu_seconds": None,
            "copied": False,
            "notice": "Starting…",
            "error": "",
        }
        self._pending = ""
        self._raw = ""
        self._corrected = ""
        self._feedback = ""
        self._local_error = ""

        self._hints = {
            "record": _shortcut_label("Ctrl+Shift+Space"),
            "replay": _shortcut_label("Ctrl+Shift+P"),
            "copy": _shortcut_label("Ctrl+Shift+C"),
            "save": _shortcut_label("Ctrl+S"),
            "clear": _shortcut_label("Ctrl+Shift+L"),
            "hotwords": _shortcut_label("Ctrl+Shift+H"),
            "palette": _shortcut_label("Ctrl+K"),
        }

        self.setWindowTitle("Deng — دەنگ")
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.WindowMaximizeButtonHint
            | Qt.WindowType.WindowSystemMenuHint
        )
        self.setMouseTracking(True)
        self.resize(1140, 780)
        self.setMinimumSize(860, 740)

        self._build_ui()
        self._bind_shortcuts()
        self._connect_controller()
        if self.controller.core is not None:
            self.controller.poll()
        else:
            self._refresh()

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        root.setMouseTracking(True)
        root.installEventFilter(self)
        self.setCentralWidget(root)

        outer = QVBoxLayout(root)
        outer.setContentsMargins(16, 6, 16, 12)
        outer.setSpacing(6)

        self.title_bar = TitleBar(self._fonts, self)
        self.title_bar.minimize_requested.connect(self.showMinimized)
        self.title_bar.toggle_maximize_requested.connect(self.toggle_maximize)
        self.title_bar.close_requested.connect(self.close)
        outer.addWidget(self.title_bar)

        self.stack = QStackedWidget()
        outer.addWidget(self.stack, 1)

        self.stack.addWidget(self._build_loading_page())
        self.stack.addWidget(self._build_studio_page())

    def _build_loading_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        card = QFrame()
        card.setObjectName("loadingCard")
        card.setMinimumWidth(520)
        card.setMaximumWidth(1140)
        card.setMinimumHeight(520)
        card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(40, 40, 40, 40)
        card_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        card_layout.setSpacing(14)

        brand = QHBoxLayout()
        brand.setAlignment(Qt.AlignmentFlag.AlignCenter)
        brand.setSpacing(10)
        self.loading_lamp = StatusLamp(9)
        self.loading_lamp.set_state("loading")
        latin = QLabel("DENG")
        latin.setObjectName("brandLatin")
        ckb = QLabel("دەنگ")
        ckb.setObjectName("brandCkb")
        ckb.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        brand.addWidget(self.loading_lamp)
        brand.addWidget(latin)
        brand.addWidget(ckb)
        card_layout.addLayout(brand)
        card_layout.addSpacing(10)

        wave_lbl = QLabel()
        wave_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        wave_lbl.setPixmap(make_pixmap("wave", PRIMARY, size=42, stroke=1.8))
        card_layout.addWidget(wave_lbl)

        self.loading_title = QLabel("Loading model…")
        self.loading_title.setObjectName("loadingTitle")
        self.loading_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        card_layout.addWidget(self.loading_title)

        self.loading_body = QLabel(
            "Opening the newest local Sorani checkpoint.\nAudio never leaves this machine."
        )
        self.loading_body.setObjectName("loadingBody")
        self.loading_body.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.loading_body.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        card_layout.addWidget(self.loading_body, 0, Qt.AlignmentFlag.AlignHCenter)

        self.loading_progress = QProgressBar()
        self.loading_progress.setObjectName("loadingProgress")
        self.loading_progress.setTextVisible(False)
        self.loading_progress.setRange(0, 0)
        self.loading_progress.setFixedWidth(340)
        card_layout.addSpacing(6)
        card_layout.addWidget(self.loading_progress, 0, Qt.AlignmentFlag.AlignHCenter)

        self.loading_error = QLabel("")
        self.loading_error.setObjectName("loadingError")
        self.loading_error.setWordWrap(True)
        self.loading_error.setMaximumWidth(520)
        self.loading_error.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.loading_error.hide()
        card_layout.addWidget(self.loading_error, 0, Qt.AlignmentFlag.AlignHCenter)

        self.retry_button = QPushButton("Retry")
        self.retry_button.setObjectName("retryButton")
        self.retry_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.retry_button.clicked.connect(self._on_retry)
        self.retry_button.hide()
        card_layout.addWidget(self.retry_button, 0, Qt.AlignmentFlag.AlignHCenter)

        layout.addWidget(card)
        return page

    def _build_studio_page(self) -> QWidget:
        page = QWidget()
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(0, 0, 0, 0)
        page_layout.setSpacing(14)
        page_layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)

        holder = QWidget()
        holder.setMaximumWidth(1180)
        holder.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        holder_layout = QVBoxLayout(holder)
        holder_layout.setContentsMargins(0, 0, 0, 0)
        holder_layout.setSpacing(14)

        instrument = QFrame()
        instrument.setObjectName("instrument")
        instrument.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        inst_layout = QVBoxLayout(instrument)
        inst_layout.setContentsMargins(18, 14, 18, 14)
        inst_layout.setSpacing(11)

        inst_layout.addLayout(self._build_toprail())
        inst_layout.addWidget(self._build_slug_bar())

        self.tape = TapeWidget(self._fonts)
        inst_layout.addWidget(self.tape)

        self.error_banner = QFrame()
        self.error_banner.setObjectName("errorBanner")
        err_layout = QHBoxLayout(self.error_banner)
        err_layout.setContentsMargins(12, 9, 12, 9)
        err_layout.setSpacing(9)
        err_icon = QLabel()
        err_icon.setPixmap(make_pixmap("alert", DESTRUCTIVE, size=16, stroke=1.8))
        self.error_text = QLabel("")
        self.error_text.setObjectName("errorText")
        self.error_text.setWordWrap(True)
        err_layout.addWidget(err_icon, 0, Qt.AlignmentFlag.AlignVCenter)
        err_layout.addWidget(self.error_text, 1)
        self.error_banner.hide()
        inst_layout.addWidget(self.error_banner)

        content = QHBoxLayout()
        content.setSpacing(16)
        content.addWidget(self._build_transport_rail())
        content.addWidget(self._build_review_area(), 1)
        inst_layout.addLayout(content, 1)

        inst_layout.addWidget(self._build_colophon())
        holder_layout.addWidget(instrument, 1)

        pill = self._build_status_pill()
        holder_layout.addWidget(pill, 0, Qt.AlignmentFlag.AlignHCenter)

        page_layout.addWidget(holder, 1)
        return page

    def _build_toprail(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setContentsMargins(2, 0, 2, 2)
        row.setSpacing(10)

        self.brand_lamp = StatusLamp(9)
        latin = QLabel("DENG")
        latin.setObjectName("brandLatin")
        ckb = QLabel("دەنگ")
        ckb.setObjectName("brandCkb")
        ckb.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        edition = QLabel("TAKE SHEET / LOCAL")
        edition.setObjectName("edition")
        self.version_label = QLabel(f"v{__version__}")
        self.version_label.setObjectName("edition")

        row.addWidget(self.brand_lamp)
        row.addWidget(latin)
        row.addWidget(ckb)
        row.addSpacing(4)
        row.addWidget(edition)
        row.addWidget(self.version_label)
        row.addStretch(1)

        local_lbl = QLabel("● LOCAL ONLY")
        local_lbl.setObjectName("localBadge")
        row.addWidget(local_lbl)
        row.addSpacing(6)

        self.models_button = QPushButton("Models")
        self.models_button.setObjectName("paletteButton")
        self.models_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.models_button.clicked.connect(self.open_models_dialog)
        row.addWidget(self.models_button)

        self.settings_button = QPushButton("Settings")
        self.settings_button.setObjectName("paletteButton")
        self.settings_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.settings_button.clicked.connect(self.open_settings_dialog)
        row.addWidget(self.settings_button)

        self.palette_button = QPushButton(f"Commands  {self._hints['palette']}")
        self.palette_button.setObjectName("paletteButton")
        self.palette_button.setIcon(make_icon("command", FG, size=14, stroke=1.7))
        self.palette_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.palette_button.clicked.connect(self.open_command_palette)
        row.addWidget(self.palette_button)
        return row

    def _build_slug_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("slugBar")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(2, 8, 2, 8)
        layout.setSpacing(14)

        self.slug_take = QLabel("TAKE 0000 · IDLE")
        self.slug_take.setObjectName("slugTake")
        self.slug_model = QLabel("")
        self.slug_model.setObjectName("slugModel")
        self.slug_meta = QLabel("int8 · CPU")
        self.slug_meta.setObjectName("slugMeta")
        self.slug_notice = QLabel("Ready")
        self.slug_notice.setObjectName("slugNotice")

        layout.addWidget(self.slug_take)
        layout.addWidget(self.slug_model)
        layout.addWidget(self.slug_meta)
        layout.addStretch(1)
        layout.addWidget(self.slug_notice)
        return bar

    def _build_transport_rail(self) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setFixedWidth(216)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }")
        scroll.viewport().setAutoFillBackground(False)

        rail = QWidget()
        rail.setMinimumWidth(200)
        layout = QVBoxLayout(rail)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.record_button = RecordButton(self._fonts, self._hints["record"])
        self.record_button.clicked.connect(self._on_toggle_record)
        layout.addWidget(self.record_button)

        grid_wrap = QWidget()
        grid_wrap.setFixedHeight(160)
        grid_wrap.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        grid = QGridLayout(grid_wrap)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)

        self.replay_button = TransportButton(
            "play", "Replay", self._hints["replay"], self._fonts
        )
        self.replay_button.clicked.connect(self.controller.replay)
        grid.addWidget(self.replay_button, 0, 0)

        self.copy_button = TransportButton(
            "copy", "Copy", self._hints["copy"], self._fonts
        )
        self.copy_button.clicked.connect(self._on_copy)
        grid.addWidget(self.copy_button, 0, 1)

        self.save_button = TransportButton(
            "save", "Save Sample", self._hints["save"], self._fonts
        )
        grid.addWidget(self.save_button, 1, 0, 1, 2)
        self.save_button.clicked.connect(self._on_save)

        self.clear_button = TransportButton(
            "trash", "Clear", self._hints["clear"], self._fonts, horizontal=True
        )
        self.clear_button.clicked.connect(self.request_clear)
        grid.addWidget(self.clear_button, 2, 0, 1, 2)

        layout.addWidget(grid_wrap)

        hw_row = QHBoxLayout()
        hw_row.setContentsMargins(2, 6, 2, 2)
        hw_row.setSpacing(10)
        hw_text = QVBoxLayout()
        hw_text.setSpacing(3)
        hw_title = QLabel("English dev hotwords")
        hw_title.setObjectName("hotwordsTitle")
        hw_hint = QLabel("API, commit, prompt · off for\npure Sorani")
        hw_hint.setObjectName("hotwordsHint")
        hw_text.addWidget(hw_title)
        hw_text.addWidget(hw_hint)
        self.hotwords_switch = ToggleSwitch()
        self.hotwords_switch.setAccessibleName("English dev hotwords")
        self.hotwords_switch.clicked.connect(self._on_hotwords_clicked)
        hw_row.addLayout(hw_text, 1)
        hw_row.addWidget(self.hotwords_switch, 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(hw_row)

        layout.addStretch(1)

        priv_row = QHBoxLayout()
        priv_row.setContentsMargins(2, 4, 2, 0)
        priv_row.setSpacing(8)
        shield_lbl = QLabel()
        shield_lbl.setPixmap(make_pixmap("shield", SUCCESS, size=15, stroke=1.7))
        priv_txt = QLabel(
            "Audio stays local. Nothing uploads. Save Sample is optional and writes "
            "WAV + both texts for fine-tuning."
        )
        priv_txt.setObjectName("privacyText")
        priv_txt.setWordWrap(True)
        priv_row.addWidget(shield_lbl, 0, Qt.AlignmentFlag.AlignTop)
        priv_row.addWidget(priv_txt, 1)
        layout.addLayout(priv_row)
        scroll.setWidget(rail)
        return scroll

    def _build_review_area(self) -> QStackedWidget:
        self.review_stack = QStackedWidget()
        self.review_stack.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        # Sub-page 0: empty / listening
        empty = QFrame()
        empty.setObjectName("emptyProof")
        el = QVBoxLayout(empty)
        el.setContentsMargins(36, 36, 36, 36)
        el.setAlignment(Qt.AlignmentFlag.AlignCenter)
        el.setSpacing(12)

        wave_lbl = QLabel()
        wave_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        wave_lbl.setPixmap(make_pixmap("wave", PRIMARY, size=36, stroke=1.8))
        el.addWidget(wave_lbl)
        el.addSpacing(4)

        self.empty_title = QLabel("Your voice, on the record.")
        self.empty_title.setObjectName("emptyTitle")
        self.empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        el.addWidget(self.empty_title)

        self.empty_body = QLabel(
            "Record a short Sorani phrase. Copy the correction for daily use,\n"
            "or Save Sample with the WAV and both texts for fine-tuning."
        )
        self.empty_body.setObjectName("emptyBody")
        self.empty_body.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_body.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        el.addWidget(self.empty_body, 0, Qt.AlignmentFlag.AlignHCenter)

        flow = QLabel("RAW PREDICTION → YOUR CORRECTION → COPY / SAVE")
        flow.setObjectName("emptyFlow")
        flow.setAlignment(Qt.AlignmentFlag.AlignCenter)
        el.addSpacing(12)
        el.addWidget(flow)

        self.review_stack.addWidget(empty)

        # Sub-page 1: raw + corrected + diff strip
        review = QWidget()
        rl = QVBoxLayout(review)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(12)

        panes = QHBoxLayout()
        panes.setSpacing(12)

        raw_pane = QFrame()
        raw_pane.setObjectName("rawPane")
        raw_l = QVBoxLayout(raw_pane)
        raw_l.setContentsMargins(16, 14, 16, 14)
        raw_l.setSpacing(10)
        raw_hdr = QHBoxLayout()
        rt = QLabel("MACHINE HEARD")
        rt.setObjectName("paneTitle")
        rtag = QLabel("raw · read only")
        rtag.setObjectName("paneTag")
        raw_hdr.addWidget(rt)
        raw_hdr.addStretch(1)
        raw_hdr.addWidget(rtag)
        raw_l.addLayout(raw_hdr)

        self.raw_edit = QPlainTextEdit()
        self.raw_edit.setObjectName("rawText")
        self.raw_edit.setReadOnly(True)
        self.raw_edit.setMinimumHeight(140)
        self.raw_edit.setAccessibleName("Raw model prediction")
        _configure_rtl_editor(self.raw_edit, self._fonts.arabic)
        raw_l.addWidget(self.raw_edit, 1)

        raw_ftr = QLabel("original model output · read only")
        raw_ftr.setObjectName("paneFooter")
        raw_ftr.setWordWrap(True)
        raw_l.addWidget(raw_ftr)

        self.corrected_pane = QFrame()
        self.corrected_pane.setObjectName("correctedPane")
        self.corrected_pane.setProperty("edited", False)
        corr_l = QVBoxLayout(self.corrected_pane)
        corr_l.setContentsMargins(16, 14, 16, 14)
        corr_l.setSpacing(10)
        corr_hdr = QHBoxLayout()
        ct = QLabel("YOUR TEXT")
        ct.setObjectName("paneTitle")
        self.corrected_tag = QLabel("matches raw")
        self.corrected_tag.setObjectName("paneTag")
        corr_hdr.addWidget(ct)
        corr_hdr.addStretch(1)
        corr_hdr.addWidget(self.corrected_tag)
        corr_l.addLayout(corr_hdr)

        self.corrected_edit = QPlainTextEdit()
        self.corrected_edit.setObjectName("correctedText")
        self.corrected_edit.setMinimumHeight(140)
        self.corrected_edit.setAccessibleName("Corrected transcript")
        _configure_rtl_editor(self.corrected_edit, self._fonts.arabic)
        self.corrected_edit.textChanged.connect(self._on_corrected_changed)
        corr_l.addWidget(self.corrected_edit, 1)

        corr_ftr = QHBoxLayout()
        corr_ftr.setSpacing(7)
        self.corrected_dot = QLabel("●")
        self.corrected_dot.setStyleSheet(f"color: {SUCCESS}; font-size: 9px;")
        self.corrected_footer = QLabel("no corrections yet")
        self.corrected_footer.setObjectName("paneFooter")
        self.corrected_footer.setWordWrap(True)
        corr_ftr.addWidget(self.corrected_dot)
        corr_ftr.addWidget(self.corrected_footer, 1)
        corr_l.addLayout(corr_ftr)

        panes.addWidget(raw_pane, 46)
        panes.addWidget(self.corrected_pane, 54)
        rl.addLayout(panes, 1)

        diff_strip = QFrame()
        diff_strip.setObjectName("diffStrip")
        dl = QHBoxLayout(diff_strip)
        dl.setContentsMargins(12, 9, 12, 9)
        dl.setSpacing(10)
        badge = QLabel("DIFF")
        badge.setObjectName("diffBadge")
        self.diff_count = QLabel("")
        self.diff_count.setObjectName("diffCount")
        self.diff_words = QLabel("Raw and corrected text match.")
        self.diff_words.setObjectName("diffWords")
        self.diff_saved = QLabel("not saved · Save Sample optional")
        self.diff_saved.setObjectName("diffSaved")
        dl.addWidget(badge)
        dl.addWidget(self.diff_count)
        dl.addWidget(self.diff_words, 1)
        dl.addWidget(self.diff_saved)
        rl.addWidget(diff_strip)

        self.review_stack.addWidget(review)
        return self.review_stack

    def _build_colophon(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("colophonBar")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(2, 10, 2, 0)
        layout.setSpacing(16)
        c1 = QLabel(f"{self._hints['palette']} · command palette")
        c1.setObjectName("colophonText")
        c2 = QLabel("latest ct2-ckb checkpoint · read only")
        c2.setObjectName("colophonText")
        c3 = QLabel("no network · no telemetry")
        c3.setObjectName("colophonOk")
        layout.addWidget(c1)
        layout.addWidget(c2)
        layout.addStretch(1)
        layout.addWidget(c3)
        return bar

    def _build_status_pill(self) -> QFrame:
        pill = QFrame()
        pill.setObjectName("statusPill")
        pill.setFixedHeight(38)
        pill.setMinimumWidth(360)
        pill.setMaximumWidth(540)
        pl = QHBoxLayout(pill)
        pl.setContentsMargins(14, 0, 16, 0)
        pl.setSpacing(10)
        self.pill_lamp = StatusLamp(8)
        self.pill_text = QLabel("Ready")
        self.pill_text.setObjectName("statusPillText")
        self.pill_key = QLabel(self._hints["record"])
        self.pill_key.setObjectName("statusPillKey")
        pl.addWidget(self.pill_lamp)
        pl.addWidget(self.pill_text, 1)
        pl.addWidget(EqualizerMini())
        pl.addWidget(self.pill_key)
        return pill

    def _bind_shortcuts(self) -> None:
        bindings = [
            ("Ctrl+Shift+Space", self._on_toggle_record),
            ("Ctrl+Shift+P", self._shortcut_replay),
            ("Ctrl+Shift+C", self._on_copy),
            ("Ctrl+S", self._on_save),
            ("Ctrl+Shift+L", self.request_clear),
            ("Ctrl+Shift+H", self._shortcut_hotwords),
            ("Ctrl+K", self.open_command_palette),
        ]
        self._shortcuts: list[QShortcut] = []
        for keys, handler in bindings:
            sc = QShortcut(QKeySequence(keys), self)
            sc.setContext(Qt.ShortcutContext.WindowShortcut)
            sc.activated.connect(handler)
            self._shortcuts.append(sc)

    def _connect_controller(self) -> None:
        self.controller.bootstrap_progress.connect(self._on_bootstrap_progress)
        self.controller.bootstrap_failed.connect(self._on_bootstrap_failed)
        self.controller.status_changed.connect(self._on_status_changed)
        self.controller.transcript_ready.connect(self._on_transcript_ready)
        self.controller.feedback_changed.connect(self._on_feedback_changed)
        self.controller.error_occurred.connect(self._on_error_occurred)
        self.controller.pending_changed.connect(self._on_pending_changed)

    def _on_bootstrap_progress(self, frac: float, message: str) -> None:
        self.loading_error.hide()
        self.retry_button.hide()
        self.loading_title.setText(message)
        if 0.0 < frac < 1.0:
            self.loading_progress.setRange(0, 100)
            self.loading_progress.setValue(int(frac * 100))
        else:
            self.loading_progress.setRange(0, 0)

    def _on_bootstrap_failed(self, message: str) -> None:
        self.stack.setCurrentIndex(0)
        self.loading_lamp.set_state("error")
        self.loading_title.setText("Could not start Deng")
        self.loading_progress.setRange(0, 100)
        self.loading_progress.setValue(0)
        self.loading_error.setText(message)
        self.loading_error.show()
        self.retry_button.show()

    def _on_retry(self) -> None:
        self.loading_lamp.set_state("loading")
        self.loading_error.hide()
        self.retry_button.hide()
        self.controller.retry_bootstrap()

    def _on_status_changed(self, status: dict) -> None:
        prev_state = self._status.get("state")
        self._status = status
        state = status.get("state", "loading")
        if prev_state == "review" and state == "idle":
            self._raw = ""
            self._corrected = ""
            with QSignalBlocker(self.raw_edit):
                self.raw_edit.setPlainText("")
            with QSignalBlocker(self.corrected_edit):
                self.corrected_edit.setPlainText("")
        elif prev_state != "recording" and state == "recording":
            self._raw = ""
            self._corrected = ""
            self._feedback = ""
            with QSignalBlocker(self.raw_edit):
                self.raw_edit.setPlainText("")
            with QSignalBlocker(self.corrected_edit):
                self.corrected_edit.setPlainText("")
        self._refresh()

    def _on_transcript_ready(self, take_id: int, raw_prediction: str) -> None:
        del take_id
        self._raw = raw_prediction
        self._corrected = raw_prediction
        self._feedback = ""
        with QSignalBlocker(self.raw_edit):
            self.raw_edit.setPlainText(raw_prediction)
        with QSignalBlocker(self.corrected_edit):
            self.corrected_edit.setPlainText(raw_prediction)
            cursor = self.corrected_edit.textCursor()
            cursor.movePosition(QTextCursor.MoveOperation.End)
            self.corrected_edit.setTextCursor(cursor)
        self._refresh()

    def _on_feedback_changed(self, text: str) -> None:
        self._feedback = text
        self._refresh()

    def _on_error_occurred(self, text: str) -> None:
        self._local_error = text
        self._refresh()

    def _on_pending_changed(self, pending: str) -> None:
        self._pending = pending
        self._refresh()

    def _on_corrected_changed(self) -> None:
        text = self.corrected_edit.toPlainText()
        if len(text) > _MAX_TRANSCRIPT_LEN:
            cursor = self.corrected_edit.textCursor()
            pos = min(cursor.position(), _MAX_TRANSCRIPT_LEN)
            with QSignalBlocker(self.corrected_edit):
                self.corrected_edit.setPlainText(text[:_MAX_TRANSCRIPT_LEN])
                cursor = self.corrected_edit.textCursor()
                cursor.setPosition(pos)
                self.corrected_edit.setTextCursor(cursor)
            text = text[:_MAX_TRANSCRIPT_LEN]
        self._corrected = text
        self._feedback = ""
        self._refresh()

    def _view_flags(self) -> dict[str, bool]:
        state = str(self._status.get("state") or "loading")
        busy = bool(self._pending) or state in ("transcribing", "loading")
        recording = state == "recording"
        saved = bool(self._status.get("saved"))
        saved_sentence = str(self._status.get("saved_sentence") or "")
        model_error = state == "error" and (
            str(self._status.get("notice") or "") == "Model unavailable"
            or str(self._status.get("error") or "").startswith("Model could not")
        )
        return {
            "busy": busy,
            "recording": recording,
            "record_disabled": busy or model_error,
            "can_replay": state == "review" and not busy and not saved,
            "can_copy": bool(self._corrected.strip()) and not busy,
            "can_save": (
                state == "review"
                and not busy
                and bool(self._corrected.strip())
                and bool(self._raw.strip())
                and (not saved or " ".join(self._corrected.split()) != saved_sentence)
            ),
            "can_clear": (
                state in ("review", "error") or bool(self._corrected)
            ) and not busy,
            "edited": state == "review" and self._corrected != self._raw,
        }

    def _refresh(self) -> None:
        state = str(self._status.get("state") or "loading")
        model = str(self._status.get("model") or "")
        if state == "loading":
            self.stack.setCurrentIndex(0)
            self.loading_lamp.set_state("loading")
            self.loading_title.setText(f"Loading model · {model}" if model else "Loading model…")
            self.loading_progress.setRange(0, 0)
            return

        self.stack.setCurrentIndex(1)
        flags = self._view_flags()
        recording = flags["recording"]
        busy = flags["busy"]

        self.brand_lamp.set_state(state)
        self.pill_lamp.set_state(state)

        take_id = int(self._status.get("take_id") or 0)
        cpu = self._status.get("cpu_seconds")
        cpu_str = f" {float(cpu):.1f}s" if cpu is not None else ""
        notice = self._feedback or str(self._status.get("notice") or "")

        self.slug_take.setText(f"TAKE {format_take(take_id)} · {state.upper()}")
        self.slug_model.setText(model)
        self.slug_meta.setText(f"int8 · CPU{cpu_str}")
        self.slug_notice.setText(notice)
        self.pill_text.setText(notice)

        time_val = (
            float(self._status.get("elapsed_s") or 0.0)
            if recording
            else float(
                self._status.get("duration_s")
                if self._status.get("duration_s") is not None
                else (self._status.get("elapsed_s") or 0.0)
            )
        )
        self.tape.set_status(state, time_val, float(self._status.get("level") or 0.0))

        err = self._local_error or str(self._status.get("error") or "")
        if err:
            self.error_text.setText(err)
            self.error_banner.show()
        else:
            self.error_banner.hide()

        self.record_button.set_recording(recording)
        self.record_button.setEnabled(not flags["record_disabled"])
        self.replay_button.setEnabled(flags["can_replay"])
        self.copy_button.setEnabled(flags["can_copy"])
        self.save_button.setEnabled(flags["can_save"])
        self.save_button.set_label(
            "Save again" if bool(self._status.get("saved")) and flags["can_save"] else "Save Sample"
        )
        self.clear_button.setEnabled(flags["can_clear"])

        with QSignalBlocker(self.hotwords_switch):
            self.hotwords_switch.setChecked(bool(self._status.get("hotwords")))
        self.hotwords_switch.setEnabled(not busy and not recording)

        show_review = state == "review" or bool(self._raw) or bool(self._corrected)
        if not show_review:
            self.review_stack.setCurrentIndex(0)
            if recording:
                self.empty_title.setText("Listening. Speak naturally.")
                self.empty_body.setText(
                    "Use 1–2 natural sentences, then Stop.\n"
                    "You can replay before reviewing the text."
                )
            else:
                self.empty_title.setText("Your voice, on the record.")
                self.empty_body.setText(
                    "Record a short Sorani phrase. Copy the correction for daily use,\n"
                    "or Save Sample with the WAV and both texts for fine-tuning."
                )
            return

        self.review_stack.setCurrentIndex(1)
        edited = flags["edited"]
        self.corrected_edit.setEnabled(state == "review" and not busy)
        if bool(self.corrected_pane.property("edited")) != edited:
            self.corrected_pane.setProperty("edited", edited)
            self.corrected_pane.style().unpolish(self.corrected_pane)
            self.corrected_pane.style().polish(self.corrected_pane)

        diff = diff_words(self._raw, self._corrected)
        if edited:
            self.corrected_tag.setText("edited")
            self.corrected_dot.setStyleSheet(f"color: {ACCENT}; font-size: 9px;")
            self.corrected_footer.setText(
                f"{diff.changes} changes · formal Sorani ھ preserved"
            )
            self.diff_count.setText(f"{diff.changes} changes")
            parts = []
            if diff.removed:
                parts.append(f"− {' · '.join(diff.removed)}")
            if diff.added:
                parts.append(f"+ {' · '.join(diff.added)}")
            self.diff_words.setText("    ".join(parts))
        else:
            self.corrected_tag.setText("matches raw")
            self.corrected_dot.setStyleSheet(f"color: {SUCCESS}; font-size: 9px;")
            self.corrected_footer.setText("no corrections yet")
            self.diff_count.setText("")
            self.diff_words.setText("Raw and corrected text match.")

        if self._status.get("saved"):
            saved_path = self._status.get("saved_path") or "sample"
            suffix = " · edited" if flags["can_save"] else ""
            self.diff_saved.setText(f"saved · {saved_path}{suffix}")
        else:
            self.diff_saved.setText("not saved · Save Sample optional")

    # --- Actions ---

    def _on_toggle_record(self) -> None:
        if self._view_flags()["record_disabled"]:
            return
        self.controller.toggle_record()

    def _shortcut_replay(self) -> None:
        if self._view_flags()["can_replay"]:
            self.controller.replay()

    def _on_copy(self) -> None:
        if self._view_flags()["can_copy"]:
            self.controller.copy_text(self._corrected)

    def _on_save(self) -> None:
        if self._view_flags()["can_save"]:
            self.controller.save_sample(self._corrected, self._raw)

    def _on_hotwords_clicked(self, checked: bool) -> None:
        if self._view_flags()["busy"] or self._view_flags()["recording"]:
            return
        if checked != bool(self._status.get("hotwords")):
            self.controller.set_hotwords(checked)

    def _shortcut_hotwords(self) -> None:
        flags = self._view_flags()
        if not flags["busy"] and not flags["recording"]:
            self.controller.set_hotwords(not bool(self._status.get("hotwords")))

    def request_clear(self) -> None:
        if not self._view_flags()["can_clear"]:
            return
        dialog = ClearConfirmDialog(self)
        if dialog.exec() == ClearConfirmDialog.DialogCode.Accepted:
            self.controller.clear()

    def open_command_palette(self) -> None:
        flags = self._view_flags()
        record_label = "Stop" if flags["recording"] else "Record"
        commands = [
            CommandEntry("record", "Transport", record_label, self._hints["record"], not flags["record_disabled"]),
            CommandEntry("replay", "Transport", "Replay", self._hints["replay"], flags["can_replay"]),
            CommandEntry("copy", "Transport", "Copy corrected text", self._hints["copy"], flags["can_copy"]),
            CommandEntry("save", "Review", "Save Sample for fine-tuning", self._hints["save"], flags["can_save"]),
            CommandEntry(
                "hotwords",
                "Review",
                "Toggle English dev hotwords",
                self._hints["hotwords"],
                not flags["busy"] and not flags["recording"],
            ),
            CommandEntry("clear", "Review", "Clear transcript", self._hints["clear"], flags["can_clear"]),
            CommandEntry("models", "Models", "Manage models (CT2 / GGUF)", "", not flags["busy"] and not flags["recording"]),
            CommandEntry("settings", "Settings", "Sample folder and sharing preferences", "", not flags["busy"] and not flags["recording"]),
        ]
        dialog = CommandPaletteDialog(commands, self._fonts, self)
        if dialog.exec() == CommandPaletteDialog.DialogCode.Accepted:
            action = dialog.selected_action
            dispatch = {
                "record": self._on_toggle_record,
                "replay": self._shortcut_replay,
                "copy": self._on_copy,
                "save": self._on_save,
                "hotwords": self._shortcut_hotwords,
                "clear": self.request_clear,
                "models": self.open_models_dialog,
                "settings": self.open_settings_dialog,
            }
            if action in dispatch:
                dispatch[action]()

    def open_settings_dialog(self) -> None:
        flags = self._view_flags()
        if flags["busy"] or flags["recording"]:
            return
        current_dir, default_dir = self.controller.sample_dir_paths()
        dialog = SettingsDialog(
            current_sample_dir=current_dir,
            default_sample_dir=default_dir,
            fonts=self._fonts,
            on_save_sample_dir=self.controller.set_sample_dir,
            on_reset_sample_dir=self.controller.reset_sample_dir,
            parent=self,
        )
        dialog.exec()

    def open_models_dialog(self) -> None:
        flags = self._view_flags()
        if flags["busy"] or flags["recording"]:
            return
        prior = getattr(self, "_models_dialog", None)
        if prior is not None and prior.has_active_downloads():
            # A cancelled download is still winding down in the background;
            # its worker owns this dialog, so reuse it instead of creating a
            # second one. exec() keeps the dialog modal like a fresh open.
            prior.exec()
            return
        entries, active_path = self.controller.list_available_models()
        models_dir, asr_root = self.controller.models_paths()
        dialog = ModelsDialog(
            entries=entries,
            active_path=active_path,
            fonts=self._fonts,
            models_dir=models_dir,
            asr_root=asr_root,
            on_import_ct2_dir=self.controller.import_ct2_folder,
            on_import_ct2_zip=self.controller.import_ct2_archive,
            on_import_gguf=self.controller.import_gguf,
            on_use=self.controller.switch_model,
            on_delete=self.controller.delete_model,
            on_refresh=self.controller.list_available_models,
            on_download=self.controller.download_preset,
            parent=self,
        )
        # Keep a reference: a cancelled download may still be running on a
        # hidden dialog, and its QThread is parented to it.
        self._models_dialog = dialog
        dialog.exec()

    def toggle_maximize(self) -> None:
        if self.isMaximized():
            self.showNormal()
        else:
            self.showMaximized()
        self.title_bar.set_maximized(self.isMaximized())

    def _resize_edges(self, pos) -> Qt.Edge:
        edges = Qt.Edge(0)
        if self.isMaximized():
            return edges
        margin = 6
        root = self.centralWidget()
        if root is None:
            return edges
        w = root.width()
        h = root.height()
        if pos.x() <= margin:
            edges |= Qt.Edge.LeftEdge
        elif pos.x() >= w - margin:
            edges |= Qt.Edge.RightEdge
        if pos.y() <= margin:
            edges |= Qt.Edge.TopEdge
        elif pos.y() >= h - margin:
            edges |= Qt.Edge.BottomEdge
        return edges

    def eventFilter(self, watched, event) -> bool:  # noqa: N802
        if watched is self.centralWidget():
            etype = event.type()
            if etype == QEvent.Type.MouseMove:
                edges = self._resize_edges(event.position().toPoint())
                horiz = bool(edges & (Qt.Edge.LeftEdge | Qt.Edge.RightEdge))
                vert = bool(edges & (Qt.Edge.TopEdge | Qt.Edge.BottomEdge))
                if (edges & Qt.Edge.LeftEdge and edges & Qt.Edge.TopEdge) or (
                    edges & Qt.Edge.RightEdge and edges & Qt.Edge.BottomEdge
                ):
                    self.setCursor(Qt.CursorShape.SizeFDiagCursor)
                elif (edges & Qt.Edge.RightEdge and edges & Qt.Edge.TopEdge) or (
                    edges & Qt.Edge.LeftEdge and edges & Qt.Edge.BottomEdge
                ):
                    self.setCursor(Qt.CursorShape.SizeBDiagCursor)
                elif horiz:
                    self.setCursor(Qt.CursorShape.SizeHorCursor)
                elif vert:
                    self.setCursor(Qt.CursorShape.SizeVerCursor)
                else:
                    self.unsetCursor()
            elif etype == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                edges = self._resize_edges(event.position().toPoint())
                handle = self.windowHandle()
                if edges and handle is not None and handle.startSystemResize(edges):
                    return True
        return super().eventFilter(watched, event)

    def changeEvent(self, event) -> None:  # noqa: N802
        if event.type() == QEvent.Type.WindowStateChange and hasattr(self, "title_bar"):
            self.title_bar.set_maximized(self.isMaximized())
        super().changeEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.controller.shutdown()
        super().closeEvent(event)
