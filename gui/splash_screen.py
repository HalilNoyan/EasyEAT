"""
EasyEAT — Splash screen with mandatory disclaimer confirmation.

Frameless QWidget (no QSplashScreen). The user must click "Agree"
before the main application window is shown. No auto-continue.
"""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QFont, QGuiApplication, QPainter, QPixmap
from PyQt6.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget

_ASSETS = Path(__file__).resolve().parent.parent / "assets"

# Mirror the main window's palette exactly
_BG_CARD  = "#2a2a3e"   # _PANEL_BG
_BG_INNER = "#1e1e2e"   # _BG (disclaimer inset)
_ACCENT   = "#5294e2"   # _ACCENT
_TEXT     = "#cdd6f4"   # _TEXT
_SUBTEXT  = "#6c7086"   # _SUBTEXT
_BORDER   = "#45475a"   # _BORDER


class SplashScreen(QWidget):
    """
    Frameless splash with a research-use disclaimer.
    The main window is shown only after the user clicks "Agree".
    """

    def __init__(self) -> None:
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._main_window = None

        self._build_ui()
        self._center_on_screen()

    def set_main_window(self, window) -> None:
        self._main_window = window

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        self.setFixedSize(500, 420)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        # Transparent container — white card is drawn in paintEvent
        card = QWidget(self)
        card.setObjectName("card")
        card.setStyleSheet("QWidget#card { background: transparent; }")
        outer.addWidget(card)

        lay = QVBoxLayout(card)
        lay.setContentsMargins(44, 40, 44, 32)
        lay.setSpacing(0)

        # ── Logo ─────────────────────────────────────────────────────
        self._logo_lbl = QLabel()
        self._logo_lbl.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self._logo_lbl.setFixedHeight(120)
        self._load_logo()
        lay.addWidget(self._logo_lbl)
        lay.addSpacing(24)

        # ── Divider ──────────────────────────────────────────────────
        div = QLabel()
        div.setFixedHeight(1)
        div.setStyleSheet(f"background: {_BORDER};")
        lay.addWidget(div)
        lay.addSpacing(20)

        # ── Disclaimer ───────────────────────────────────────────────
        disclaimer = QLabel(
            "This software is intended for research purposes only.\n"
            "It is not approved for clinical decision making or diagnostic use."
        )
        disclaimer.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        disclaimer.setWordWrap(True)
        disclaimer.setFont(QFont("Helvetica Neue", 11))
        disclaimer.setStyleSheet(
            f"color: {_TEXT};"
            f"background: {_BG_INNER};"
            f"border: 1px solid {_ACCENT};"
            "border-radius: 6px;"
            "padding: 10px 14px;"
        )
        lay.addWidget(disclaimer)
        lay.addSpacing(14)

        # ── Contact ──────────────────────────────────────────────────
        contact = QLabel(
            "Questions or support:<br>"
            f"<a href='mailto:halil.noyan@charite.de' "
            f"style='color:{_ACCENT}; text-decoration:none;'>halil.noyan@charite.de</a>"
        )
        contact.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        contact.setOpenExternalLinks(True)
        contact.setFont(QFont("Helvetica Neue", 10))
        contact.setStyleSheet(f"color: {_SUBTEXT};")
        lay.addWidget(contact)

        lay.addStretch()

        # ── Agree button ─────────────────────────────────────────────
        btn = QPushButton("Agree")
        btn.setFixedHeight(42)
        btn.setFont(QFont("Helvetica Neue", 12, QFont.Weight.Medium))
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setStyleSheet(
            f"QPushButton {{ background: {_ACCENT}; color: white; border: none; border-radius: 8px; }}"
            "QPushButton:hover { background: #6baaf5; }"
            "QPushButton:pressed { background: #3a7bd5; }"
        )
        btn.clicked.connect(self._on_agreed)
        lay.addWidget(btn)

    def _load_logo(self) -> None:
        logo_path = _ASSETS / "logo.png"
        if not logo_path.exists():
            self._logo_lbl.setFixedHeight(0)
            return

        pix = QPixmap(str(logo_path))
        if pix.isNull():
            self._logo_lbl.setFixedHeight(0)
            return

        screen = QGuiApplication.primaryScreen()
        dpr = screen.devicePixelRatio() if screen else 1.0

        pix = pix.scaled(
            int(240 * dpr),
            int(120 * dpr),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        pix.setDevicePixelRatio(dpr)
        self._logo_lbl.setPixmap(pix)

    # ------------------------------------------------------------------
    # Paint — white rounded card with subtle drop shadow
    # ------------------------------------------------------------------

    def paintEvent(self, _) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = self.rect().adjusted(10, 10, -10, -10)

        # Drop shadow
        for i in range(8, 0, -1):
            p.setBrush(QColor(0, 0, 0, int(4 * i / 8)))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(rect.adjusted(-i, -i, i, i), 16, 16)

        # Dark card
        p.setBrush(QColor(_BG_CARD))
        p.setPen(QColor(_BORDER))
        p.drawRoundedRect(rect, 14, 14)
        p.end()

    # ------------------------------------------------------------------
    # Centering
    # ------------------------------------------------------------------

    def _center_on_screen(self) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen:
            geo = screen.availableGeometry()
            self.move(
                geo.center().x() - self.width() // 2,
                geo.center().y() - self.height() // 2,
            )

    # ------------------------------------------------------------------
    # Agree handler
    # ------------------------------------------------------------------

    def _on_agreed(self) -> None:
        if self._main_window is not None:
            self._main_window.show()
        self.close()
