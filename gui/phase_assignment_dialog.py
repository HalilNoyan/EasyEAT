"""
Manual Dixon phase assignment dialog.

Lets the user override the automatic opp/in/fat/water → series mapping by
hand, for cases where automatic detection (text matching + acquisition-order
fallback, see core.dicom_processing) can't determine a phase, or gets it
wrong. The four channel slots and their nnUNet suffixes are fixed:
    Opposed-phase → _0000, In-phase → _0001, Fat → _0002, Water → _0003

Background work (series enumeration, thumbnail generation) runs on QThreads,
mirroring the pattern already used in gui/mpr_viewer.py — the dialog itself
builds its shell immediately and fills in results as signals arrive, so
scanning a large study (100+ series) never freezes the UI.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFormLayout, QGridLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QScrollArea,
    QVBoxLayout, QWidget,
)

from core.dicom_processing import (
    PHASE_TO_CHANNEL,
    REQUIRED_PHASES,
    SeriesInfo,
    auto_detect_phase_mapping,
    generate_thumbnail_array,
    list_all_series,
)

# ---------------------------------------------------------------------------
# Colour palette (matches gui/main_window.py — duplicated rather than
# imported to avoid a circular import between the two GUI modules, same
# convention already used in gui/mpr_viewer.py)
# ---------------------------------------------------------------------------
_BG        = "#1e1e2e"
_PANEL_BG  = "#2a2a3e"
_ACCENT    = "#5294e2"
_SUCCESS   = "#a6e3a1"
_ERROR     = "#f38ba8"
_TEXT      = "#cdd6f4"
_SUBTEXT   = "#6c7086"
_BORDER    = "#45475a"

_PHASE_LABELS: Dict[str, str] = {
    "opp": f"Opposed-phase ({PHASE_TO_CHANNEL['opp']})",
    "in":  f"In-phase ({PHASE_TO_CHANNEL['in']})",
    "fat": f"Fat ({PHASE_TO_CHANNEL['fat']})",
    "wat": f"Water ({PHASE_TO_CHANNEL['wat']})",
}

_THUMB_SIZE = 96


# ---------------------------------------------------------------------------
# Background workers
# ---------------------------------------------------------------------------

class SeriesEnumerationWorker(QThread):
    """Recursively discovers all DICOM series in a case folder."""

    finished_ok = pyqtSignal(list)   # list[SeriesInfo]
    failed      = pyqtSignal(str)

    def __init__(self, case_path: str, parent=None) -> None:
        super().__init__(parent)
        self._case_path = case_path

    def run(self) -> None:
        try:
            series = list_all_series(self._case_path)
            self.finished_ok.emit(series)
        except Exception as exc:
            self.failed.emit(str(exc))


class ThumbnailWorker(QThread):
    """
    Generates one thumbnail per series, emitting each as soon as it's ready
    so the dialog can fill placeholders in progressively rather than
    blocking until all of them (potentially 100+) are done.
    """

    thumbnail_ready = pyqtSignal(str, QImage)   # (series_uid, image)
    failed          = pyqtSignal(str, str)      # (series_uid, error message)

    def __init__(self, series: List[SeriesInfo], parent=None) -> None:
        super().__init__(parent)
        self._series = series
        self._stop_requested = False

    def stop(self) -> None:
        self._stop_requested = True

    def run(self) -> None:
        import numpy as np

        for s in self._series:
            if self._stop_requested:
                return
            try:
                arr = np.ascontiguousarray(generate_thumbnail_array(s))
                h, w = arr.shape
                # .copy() detaches the QImage from arr's memory before arr
                # (a purely local variable) goes out of scope.
                image = QImage(arr.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
                self.thumbnail_ready.emit(s.series_uid, image)
            except Exception as exc:
                self.failed.emit(s.series_uid, str(exc))


# ---------------------------------------------------------------------------
# One series "card" in the overview grid
# ---------------------------------------------------------------------------

class _SeriesCard(QWidget):
    def __init__(self, series: SeriesInfo, parent=None) -> None:
        super().__init__(parent)
        self.series = series

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(3)

        self._thumb_label = QLabel("…")
        self._thumb_label.setFixedSize(_THUMB_SIZE, _THUMB_SIZE)
        self._thumb_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._thumb_label.setStyleSheet(
            f"background:#11111b; color:{_SUBTEXT}; "
            f"border:1px solid {_BORDER}; border-radius:4px;"
        )
        lay.addWidget(self._thumb_label, alignment=Qt.AlignmentFlag.AlignCenter)

        number = series.series_number if series.series_number is not None else "?"
        info = QLabel(f"#{number}  ·  {series.n_slices} slices")
        info.setStyleSheet(f"color:{_SUBTEXT}; font-size:10px;")
        info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(info)

        desc = QLabel(series.description or "(no description)")
        desc.setWordWrap(True)
        desc.setFixedWidth(_THUMB_SIZE + 16)
        desc.setStyleSheet(f"color:{_TEXT}; font-size:10px;")
        desc.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(desc)

        self.setStyleSheet(f"""
            _SeriesCard {{ background:{_PANEL_BG}; border-radius:6px; }}
        """)

    def set_thumbnail(self, image: QImage) -> None:
        pixmap = QPixmap.fromImage(image).scaled(
            _THUMB_SIZE, _THUMB_SIZE,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._thumb_label.setPixmap(pixmap)

    def matches_filter(self, text: str) -> bool:
        if not text:
            return True
        haystack = f"{self.series.description or ''} {self.series.series_number or ''}".lower()
        return text.lower() in haystack


# ---------------------------------------------------------------------------
# Main dialog
# ---------------------------------------------------------------------------

class DixonPhaseAssignmentDialog(QDialog):
    """
    Overview of every DICOM series in the case folder (with thumbnails),
    plus four labeled slots (one dropdown each) for assigning exactly one
    series to each of the fixed Dixon channels.

    Args:
        case_path:          Case folder to scan.
        cached_series:      Series list from a previous scan of THIS SAME
                             case (avoids re-scanning on repeat opens).
                             Must be None when the case has changed.
        thumbnail_cache:    Shared series_uid → QImage cache, mutated in
                             place as new thumbnails are generated so the
                             caller can reuse it on the next open. Must be
                             cleared by the caller on case change.
        initial_assignment: Previously-chosen manual mapping for this case,
                             if any, to preselect instead of the automatic
                             suggestion.
    """

    def __init__(
        self,
        case_path: str,
        cached_series: Optional[List[SeriesInfo]] = None,
        thumbnail_cache: Optional[Dict[str, QImage]] = None,
        initial_assignment: Optional[Dict[str, SeriesInfo]] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Assign Phases")
        self.setMinimumSize(780, 640)
        self.setStyleSheet(f"background:{_BG}; color:{_TEXT};")

        self._case_path = case_path
        self._thumbnail_cache = thumbnail_cache if thumbnail_cache is not None else {}
        self._initial_assignment = initial_assignment or {}

        self._series: List[SeriesInfo] = []
        self._cards: Dict[str, _SeriesCard] = {}
        self._combos: Dict[str, QComboBox] = {}
        self._result_mapping: Optional[Dict[str, SeriesInfo]] = None

        self._enum_worker: Optional[SeriesEnumerationWorker] = None
        self._thumb_worker: Optional[ThumbnailWorker] = None

        self._build_ui()

        if cached_series is not None:
            self._on_series_ready(cached_series)
        else:
            self._start_enumeration()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(10)

        header = QLabel(
            "Assign one DICOM series to each of the four fixed Dixon channels below. "
            "Detected automatically as a starting suggestion — override anything that's wrong."
        )
        header.setWordWrap(True)
        header.setStyleSheet(f"color:{_SUBTEXT}; font-size:11px;")
        root.addWidget(header)

        # -- Search field ---------------------------------------------------
        search_row = QHBoxLayout()
        search_label = QLabel("Search:")
        search_label.setStyleSheet(f"color:{_SUBTEXT};")
        self._search_field = QLineEdit()
        self._search_field.setPlaceholderText("Filter by series description or number…")
        self._search_field.setStyleSheet(
            f"background:{_PANEL_BG}; color:{_TEXT}; border:1px solid {_BORDER}; "
            "border-radius:4px; padding:4px 8px;"
        )
        self._search_field.textChanged.connect(self._apply_filter)
        search_row.addWidget(search_label)
        search_row.addWidget(self._search_field)
        root.addLayout(search_row)

        # -- Series overview grid (scrollable) -------------------------------
        self._loading_label = QLabel("Scanning DICOM series — this can take a moment for large studies…")
        self._loading_label.setStyleSheet(f"color:{_SUBTEXT}; font-size:12px; padding: 20px;")
        self._loading_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        root.addWidget(self._loading_label)

        self._grid_widget = QWidget()
        self._grid_layout = QGridLayout(self._grid_widget)
        self._grid_layout.setSpacing(8)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self._grid_widget)
        scroll.setStyleSheet(f"background:{_BG}; border:1px solid {_BORDER}; border-radius:6px;")
        scroll.setMinimumHeight(280)
        scroll.hide()
        self._scroll_area = scroll
        root.addWidget(scroll, stretch=1)

        # -- Four fixed phase slots ------------------------------------------
        slots_box = QGroupBox("Channel Assignment")
        slots_box.setStyleSheet(f"""
            QGroupBox {{
                background:{_PANEL_BG}; border:1px solid {_BORDER};
                border-radius:6px; margin-top:8px; padding:10px;
                font-size:12px; color:{_SUBTEXT};
            }}
            QGroupBox::title {{ subcontrol-origin:margin; left:10px; padding:0 4px; }}
        """)
        form = QFormLayout(slots_box)
        form.setSpacing(8)

        for phase_key in REQUIRED_PHASES:
            combo = QComboBox()
            combo.setStyleSheet(
                f"background:{_BG}; color:{_TEXT}; border:1px solid {_BORDER}; "
                "border-radius:4px; padding:4px 8px;"
            )
            combo.setMinimumWidth(420)
            label = QLabel(_PHASE_LABELS[phase_key])
            label.setStyleSheet(f"color:{_TEXT}; font-size:12px;")
            form.addRow(label, combo)
            self._combos[phase_key] = combo

        root.addWidget(slots_box)

        # -- OK / Cancel ------------------------------------------------------
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.setStyleSheet(f"color:{_TEXT};")
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    # ------------------------------------------------------------------
    # Series enumeration
    # ------------------------------------------------------------------

    def _start_enumeration(self) -> None:
        self._enum_worker = SeriesEnumerationWorker(self._case_path, parent=self)
        self._enum_worker.finished_ok.connect(self._on_series_ready)
        self._enum_worker.failed.connect(self._on_enum_failed)
        self._enum_worker.start()

    def _on_enum_failed(self, message: str) -> None:
        self._loading_label.setText(f"Failed to scan DICOM series:\n{message}")

    def _on_series_ready(self, series: List[SeriesInfo]) -> None:
        self._series = series
        self._loading_label.hide()
        self._scroll_area.show()
        self._build_cards()
        self._populate_all_combos()
        self._start_thumbnails()

    # ------------------------------------------------------------------
    # Series overview grid
    # ------------------------------------------------------------------

    def _build_cards(self) -> None:
        columns = 5
        for i, s in enumerate(self._series):
            card = _SeriesCard(s)
            cached = self._thumbnail_cache.get(s.series_uid)
            if cached is not None:
                card.set_thumbnail(cached)
            self._grid_layout.addWidget(card, i // columns, i % columns)
            self._cards[s.series_uid] = card

    def _apply_filter(self, text: str) -> None:
        for card in self._cards.values():
            card.setVisible(card.matches_filter(text))

    # ------------------------------------------------------------------
    # Thumbnails
    # ------------------------------------------------------------------

    def _start_thumbnails(self) -> None:
        pending = [s for s in self._series if s.series_uid not in self._thumbnail_cache]
        if not pending:
            return
        self._thumb_worker = ThumbnailWorker(pending, parent=self)
        self._thumb_worker.thumbnail_ready.connect(self._on_thumbnail_ready)
        self._thumb_worker.start()

    def _on_thumbnail_ready(self, series_uid: str, image: QImage) -> None:
        self._thumbnail_cache[series_uid] = image
        card = self._cards.get(series_uid)
        if card:
            card.set_thumbnail(image)

    # ------------------------------------------------------------------
    # Combo population
    # ------------------------------------------------------------------

    def _populate_all_combos(self) -> None:
        try:
            auto_mapping = auto_detect_phase_mapping(self._series, log_fn=lambda _m: None)
        except ValueError:
            auto_mapping = {}

        for phase_key in REQUIRED_PHASES:
            preselect = self._initial_assignment.get(phase_key) or auto_mapping.get(phase_key)
            self._populate_combo(self._combos[phase_key], preselect)

    def _populate_combo(self, combo: QComboBox, preselect: Optional[SeriesInfo]) -> None:
        combo.clear()
        combo.addItem("— select series —", None)
        preselect_idx = 0
        for i, s in enumerate(self._series, start=1):
            number = s.series_number if s.series_number is not None else "?"
            label = f"{number:>4}  ·  {s.description or '(no description)'}  ({s.n_slices} slices)"
            combo.addItem(label, s)
            if preselect is not None and s.series_uid == preselect.series_uid:
                preselect_idx = i
        combo.setCurrentIndex(preselect_idx)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate_and_accept(self) -> None:
        missing: List[str] = []
        mapping: Dict[str, SeriesInfo] = {}

        for phase_key in REQUIRED_PHASES:
            combo = self._combos[phase_key]
            series = combo.currentData()
            if series is None:
                missing.append(_PHASE_LABELS[phase_key])
            else:
                mapping[phase_key] = series

        if missing:
            QMessageBox.warning(
                self, "Incomplete Assignment",
                "Please select a series for:\n\n" + "\n".join(f"  •  {m}" for m in missing)
            )
            return

        by_series: Dict[str, List[str]] = {}
        for phase_key, s in mapping.items():
            by_series.setdefault(s.series_uid, []).append(phase_key)
        duplicates = {uid: phases for uid, phases in by_series.items() if len(phases) > 1}

        if duplicates:
            lines = []
            for uid, phases in duplicates.items():
                desc = mapping[phases[0]].description or "(no description)"
                names = ", ".join(_PHASE_LABELS[p] for p in phases)
                lines.append(f"  •  '{desc}' is assigned to: {names}")
            QMessageBox.warning(
                self, "Duplicate Series Assignment",
                "The same series was assigned to more than one phase:\n\n"
                + "\n".join(lines)
                + "\n\nEach series may only be used for one phase."
            )
            return

        self._result_mapping = mapping
        self.accept()

    # ------------------------------------------------------------------
    # Results / lifecycle
    # ------------------------------------------------------------------

    def result_mapping(self) -> Optional[Dict[str, SeriesInfo]]:
        """The validated phase_key → SeriesInfo mapping, if the dialog was accepted."""
        return self._result_mapping

    def discovered_series(self) -> List[SeriesInfo]:
        """The full series list discovered for this case, for the caller to cache."""
        return self._series

    def closeEvent(self, event) -> None:
        # Block until any background worker from THIS dialog has fully
        # stopped before the dialog (and its signal connections) are torn
        # down — otherwise a late-arriving signal from a still-running
        # thread could touch a widget that no longer exists. Thumbnail
        # generation is asked to stop early (it checks between series);
        # enumeration is a single fast pass and is simply waited out.
        if self._thumb_worker is not None and self._thumb_worker.isRunning():
            self._thumb_worker.stop()
            self._thumb_worker.wait()
        if self._enum_worker is not None and self._enum_worker.isRunning():
            self._enum_worker.wait()
        super().closeEvent(event)
