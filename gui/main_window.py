"""
EasyEAT — Main application window.

Layout
------
┌─────────────┬──────────────────────┬──────────────┐
│  LEFT        │  CENTER              │  RIGHT       │
│  Case folder │  Run AI / Progress   │  EAT result  │
│  selection   │  Status text         │  Inspect btn │
├─────────────┴──────────────────────┴──────────────┤
│  BOTTOM — Live log output (collapsible)            │
└────────────────────────────────────────────────────┘
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import Qt, QFileSystemWatcher, QTimer
from PyQt6.QtGui import QFont, QPalette, QColor
from PyQt6.QtWidgets import (
    QMainWindow, QWidget,
    QHBoxLayout, QVBoxLayout, QSplitter,
    QPushButton, QLabel, QProgressBar,
    QPlainTextEdit, QFileDialog, QGroupBox,
    QDialog, QFormLayout, QLineEdit,
    QDialogButtonBox, QComboBox, QRadioButton, QSizePolicy,
    QFrame, QScrollArea, QMessageBox,
)

from utils.threading import PipelineWorker
from utils.logger import get_emitter, log
from core.model_detection import find_model, list_models
from core.device_utils import get_best_device, device_display_name
from core.volume_calc import compute_eat_metrics, write_scientific_report
from core.model_download import ModelDownloadWorker
from gui.phase_assignment_dialog import DixonPhaseAssignmentDialog
from slicer_integration import (
    find_slicer_executable,
    load_config,
    save_config,
    open_in_slicer,
    SlicerNotFoundError,
    slicer_display_name,
    _is_app_bundle,
    _bundle_to_executable,
)

# Resolve the models/ folder relative to this file's location (works whether
# the app is run from any working directory or bundled with PyInstaller).
_APP_ROOT   = Path(__file__).resolve().parent.parent
_MODELS_DIR = _APP_ROOT / "models"


def _find_current_segmentation_file(seg_dir: str) -> str:
    """
    Return the segmentation file to track in *seg_dir*.

    There is normally exactly one, but 3D Slicer's default Save behaviour
    can end up writing a differently-named file instead of overwriting the
    original in place (depending on Slicer version / what the user clicks in
    its Save dialog). Picking the most recently modified match means a
    Slicer save is still picked up as the current result even then, instead
    of silently being ignored because it doesn't match the exact original
    filename.
    """
    import glob as _glob
    hits = (
        _glob.glob(os.path.join(seg_dir, "*.nrrd")) or
        _glob.glob(os.path.join(seg_dir, "*.nii.gz"))
    )
    if not hits:
        return ""
    return max(hits, key=os.path.getmtime)


# ---------------------------------------------------------------------------
# Colour palette (clinical, minimal)
# ---------------------------------------------------------------------------
_BG        = "#1e1e2e"
_PANEL_BG  = "#2a2a3e"
_ACCENT    = "#5294e2"
_SUCCESS   = "#a6e3a1"
_ERROR     = "#f38ba8"
_TEXT      = "#cdd6f4"
_SUBTEXT   = "#6c7086"
_BORDER    = "#45475a"


def _style_button(btn: QPushButton, primary: bool = False) -> None:
    accent = _ACCENT if primary else _BORDER
    hover  = "#6baaf5" if primary else "#585b70"
    btn.setStyleSheet(f"""
        QPushButton {{
            background: {_PANEL_BG};
            color: {_TEXT};
            border: 1px solid {accent};
            border-radius: 6px;
            padding: 7px 16px;
            font-size: 13px;
        }}
        QPushButton:hover {{
            border-color: {hover};
            background: #313244;
        }}
        QPushButton:disabled {{
            color: {_SUBTEXT};
            border-color: {_BORDER};
        }}
    """)


# ---------------------------------------------------------------------------
# Model info dialog  (read-only — for advanced users who want to inspect
# what was auto-detected from the models/ folder)
# ---------------------------------------------------------------------------

class ModelInfoDialog(QDialog):
    """Model selection + fold selection dialog."""

    def __init__(
        self,
        models: list[dict],
        active_idx: int,
        active_fold: str,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Model & Fold Selection")
        self.setMinimumWidth(560)
        self.setStyleSheet(f"background:{_BG}; color:{_TEXT};")
        self._models      = models
        self._active_idx  = active_idx
        self._fold_radios: list[QRadioButton] = []

        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 20, 20, 20)
        lay.setSpacing(14)

        header = QLabel("Detected models in  EasyEAT/models/")
        header.setStyleSheet(f"color:{_SUBTEXT}; font-size:11px;")
        lay.addWidget(header)

        if not models:
            msg = QLabel(
                "No models found.\n\n"
                "Copy your model weights folder into:\n"
                f"  {_MODELS_DIR}\n\n"
                "Expected structure:\n"
                "  models/\n"
                "  └── Dataset001_<name>/\n"
                "      └── nnUNetTrainer__nnUNetPlans__<config>/\n"
                "          └── fold_0/\n"
                "              └── checkpoint_best.pth"
            )
            msg.setStyleSheet(f"color:{_ERROR}; font-size:12px;")
            msg.setWordWrap(True)
            lay.addWidget(msg)
        else:
            # ── Model selector ────────────────────────────────────────
            self._combo = QComboBox()
            self._combo.setStyleSheet(
                f"background:{_PANEL_BG}; color:{_TEXT}; "
                f"border:1px solid {_BORDER}; border-radius:4px; padding:4px 8px;"
            )
            for m in models:
                self._combo.addItem(
                    f"{m['_dataset_name']}  ·  {m['configuration']}"
                )
            self._combo.setCurrentIndex(active_idx)
            self._combo.currentIndexChanged.connect(self._refresh_folds)
            lay.addWidget(self._combo)

            # ── Fold selection ────────────────────────────────────────
            fold_box = QGroupBox("Inference Folds")
            fold_box.setStyleSheet(f"""
                QGroupBox {{
                    background:{_PANEL_BG}; border:1px solid {_BORDER};
                    border-radius:6px; margin-top:8px; padding:8px;
                    font-size:12px; color:{_SUBTEXT};
                }}
                QGroupBox::title {{
                    subcontrol-origin:margin; left:10px; padding:0 4px;
                }}
            """)
            self._fold_lay = QVBoxLayout(fold_box)
            self._fold_lay.setSpacing(6)
            lay.addWidget(fold_box)

            self._refresh_folds(active_idx, active_fold)

            # ── Detail panel ──────────────────────────────────────────
            self._detail = QPlainTextEdit()
            self._detail.setReadOnly(True)
            self._detail.setFixedHeight(80)
            self._detail.setStyleSheet(
                f"background:#11111b; color:{_SUBTEXT}; "
                f"border:1px solid {_BORDER}; border-radius:4px; font-size:11px;"
            )
            self._update_detail()
            lay.addWidget(self._detail)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.setStyleSheet(f"color:{_TEXT};")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    # ------------------------------------------------------------------

    def _refresh_folds(self, idx: int, preselect: str = "") -> None:
        """Rebuild fold radio buttons for the selected model."""
        # Clear existing radios
        for rb in self._fold_radios:
            rb.deleteLater()
        self._fold_radios.clear()

        if not self._models:
            return

        m          = self._models[idx]
        all_folds  = m["fold"].split()          # e.g. ["0","1","2","3","4"]
        rb_style   = f"color:{_TEXT}; font-size:12px;"

        # "All folds — ensemble" option
        rb_all = QRadioButton(
            f"All folds — ensemble  ({' · '.join(all_folds)})"
        )
        rb_all.setStyleSheet(rb_style)
        rb_all.setProperty("fold_value", " ".join(all_folds))
        rb_all.toggled.connect(self._update_detail)
        self._fold_lay.addWidget(rb_all)
        self._fold_radios.append(rb_all)

        # One radio per individual fold
        for f in all_folds:
            rb = QRadioButton(f"Fold {f} only")
            rb.setStyleSheet(rb_style)
            rb.setProperty("fold_value", f)
            rb.toggled.connect(self._update_detail)
            self._fold_lay.addWidget(rb)
            self._fold_radios.append(rb)

        # Select the appropriate radio based on preselect / current value
        target = preselect or m["fold"]
        matched = False
        for rb in self._fold_radios:
            if rb.property("fold_value") == target:
                rb.setChecked(True)
                matched = True
                break
        if not matched:
            self._fold_radios[0].setChecked(True)  # default to all folds

    def _update_detail(self) -> None:
        if not self._models or not hasattr(self, "_detail"):
            return
        m = self._models[self._combo.currentIndex()]
        self._detail.setPlainText(
            f"Dataset ID:     {m['dataset_id']}   ·   "
            f"Config: {m['configuration']}   ·   "
            f"Fold: {self.selected_fold()}"
        )

    def selected_index(self) -> int:
        return self._combo.currentIndex() if self._models else self._active_idx

    def selected_fold(self) -> str:
        """Return the fold string chosen by the user, e.g. '0 1 2 3 4' or '2'."""
        for rb in self._fold_radios:
            if rb.isChecked():
                return rb.property("fold_value")
        return self._models[self._active_idx]["fold"] if self._models else "0"


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("EasyEAT — Epicardial Adipose Tissue Analyser")
        self.setMinimumSize(1100, 700)
        self.resize(1280, 800)

        self._case_path:  str = ""
        self._work_dir:   str = ""
        self._seg_dir:    str = ""
        self._seg_path:   str = ""   # path to the actual segmentation file
        self._worker: PipelineWorker | None = None

        # Manual Dixon phase assignment — all scoped to the current case only.
        # _case_generation guards against any stale background result from a
        # previous case being applied after the case has since changed.
        self._case_generation: int = 0
        self._case_series: list | None = None       # cached SeriesInfo list
        self._thumbnail_cache: dict = {}             # series_uid -> QImage
        self._manual_phase_assignment: dict | None = None

        # Live segmentation-file watching (auto-refresh after editing in 3D
        # Slicer). self._current_metrics is the single shared source both the
        # volume label AND the Scientific Report read from — never a separate
        # re-read at report time, so both are always in sync.
        self._current_metrics: dict | None = None
        self._seg_watcher = QFileSystemWatcher(self)
        self._seg_watcher.fileChanged.connect(self._on_seg_file_changed)
        self._seg_watcher.directoryChanged.connect(self._on_seg_dir_changed)
        self._seg_stability_path: str = ""
        self._seg_stability_last_sample: tuple | None = None
        self._seg_stability_attempts: int = 0

        # Auto-detect model from the bundled models/ folder
        self._available_models: list[dict] = list_models(str(_MODELS_DIR))
        self._active_model_idx: int = 0
        self._active_fold: str = (
            self._available_models[0]["fold"] if self._available_models else ""
        )
        self._model_config: dict = self._build_model_config()

        self._build_ui()
        self._apply_stylesheet()

        # Route global log signals to the log panel
        get_emitter().message.connect(self._append_log)

        # Show model status after UI is up
        self._refresh_model_status()
        
        # Start background model download
        self._start_model_download()

        # Report the auto-detected compute device once, up front (CUDA > MPS > CPU)
        device = get_best_device()
        log(f"[Device] Using: {device_display_name(device)}")

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)

        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(12, 12, 12, 6)
        root_layout.setSpacing(8)

        # ── Title bar ─────────────────────────────────────────────────
        title = QLabel(
            f'<span style="color:{_ACCENT};">Easy</span>'
            f'<span style="color:#DAA500;">EAT</span>'
        )
        title.setTextFormat(Qt.TextFormat.RichText)
        title.setFont(QFont("Helvetica Neue", 22, QFont.Weight.Bold))
        subtitle = QLabel("3D Dixon CMR  ·  Ventricular Epicardial Adipose Tissue Analyzer")
        subtitle.setStyleSheet(f"color:{_SUBTEXT}; font-size:12px;")

        title_row = QHBoxLayout()
        title_row.addWidget(title)
        title_row.addWidget(subtitle)
        title_row.addStretch()

        # Model status indicator + advanced info button (top-right)
        self._lbl_model_status = QLabel()
        self._lbl_model_status.setStyleSheet(f"color:{_SUBTEXT}; font-size:11px;")
        title_row.addWidget(self._lbl_model_status)

        self._btn_model_info = QPushButton("⚙  Model")
        _style_button(self._btn_model_info)
        self._btn_model_info.setToolTip("View / select detected model")
        self._btn_model_info.clicked.connect(self._open_model_info)
        title_row.addWidget(self._btn_model_info)

        root_layout.addLayout(title_row)
        root_layout.addWidget(_hline())

        # ── Main 3-column panel + bottom log ──────────────────────────
        v_splitter = QSplitter(Qt.Orientation.Vertical)
        v_splitter.setHandleWidth(4)
        root_layout.addWidget(v_splitter, stretch=1)

        top_widget = QWidget()
        top_layout = QHBoxLayout(top_widget)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(10)
        v_splitter.addWidget(top_widget)

        # Left column
        top_layout.addWidget(self._build_left_panel(), stretch=2)

        # Vertical divider
        top_layout.addWidget(_vline())

        # Centre column
        top_layout.addWidget(self._build_centre_panel(), stretch=3)

        # Vertical divider
        top_layout.addWidget(_vline())

        # Right column
        top_layout.addWidget(self._build_right_panel(), stretch=2)

        # Bottom log panel
        v_splitter.addWidget(self._build_log_panel())
        v_splitter.setSizes([540, 200])

    # ---------- Left: folder selection -----------------------------------

    def _build_left_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(12)

        header = QLabel("Patient Case")
        header.setFont(QFont("Helvetica Neue", 14, QFont.Weight.Bold))
        header.setStyleSheet(f"color:{_TEXT};")
        lay.addWidget(header)

        self._btn_select = QPushButton("📂  Select Case Folder")
        _style_button(self._btn_select, primary=True)
        self._btn_select.setFixedHeight(40)
        self._btn_select.clicked.connect(self._select_folder)
        lay.addWidget(self._btn_select)

        # Selected path display
        path_box = QGroupBox("Selected Path")
        path_box.setStyleSheet(self._groupbox_style())
        path_lay = QVBoxLayout(path_box)
        self._lbl_path = QLabel("(none)")
        self._lbl_path.setWordWrap(True)
        self._lbl_path.setStyleSheet(f"color:{_SUBTEXT}; font-size:11px;")
        path_lay.addWidget(self._lbl_path)
        lay.addWidget(path_box)

        # Manual Dixon phase assignment (overrides auto-detection for this case)
        phase_box = QGroupBox("Dixon Phases")
        phase_box.setStyleSheet(self._groupbox_style())
        phase_lay = QVBoxLayout(phase_box)
        self._btn_assign_phases = QPushButton("Assign Phases")
        _style_button(self._btn_assign_phases)
        self._btn_assign_phases.setEnabled(False)
        self._btn_assign_phases.clicked.connect(self._open_phase_assignment)
        phase_lay.addWidget(self._btn_assign_phases)
        self._lbl_phase_status = QLabel("Auto-detect phases")
        self._lbl_phase_status.setWordWrap(True)
        self._lbl_phase_status.setStyleSheet(f"color:{_SUBTEXT}; font-size:11px;")
        phase_lay.addWidget(self._lbl_phase_status)
        lay.addWidget(phase_box)

        # Work-dir output
        wdir_box = QGroupBox("Output / Work Directory")
        wdir_box.setStyleSheet(self._groupbox_style())
        wdir_lay = QVBoxLayout(wdir_box)
        self._btn_work = QPushButton("📁  Set Work Directory")
        _style_button(self._btn_work)
        self._btn_work.clicked.connect(self._select_work_dir)
        self._lbl_work = QLabel("(defaults to case folder)")
        self._lbl_work.setWordWrap(True)
        self._lbl_work.setStyleSheet(f"color:{_SUBTEXT}; font-size:11px;")
        wdir_lay.addWidget(self._btn_work)
        wdir_lay.addWidget(self._lbl_work)
        lay.addWidget(wdir_box)

        lay.addStretch()
        return w

    # ---------- Centre: run + progress -----------------------------------

    def _build_centre_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(12)

        header = QLabel("Analysis Pipeline")
        header.setFont(QFont("Helvetica Neue", 14, QFont.Weight.Bold))
        header.setStyleSheet(f"color:{_TEXT};")
        lay.addWidget(header)

        self._btn_run = QPushButton("▶  Run AI")
        self._btn_run.setFixedHeight(52)
        self._btn_run.setFont(QFont("Helvetica Neue", 15, QFont.Weight.Bold))
        _style_button(self._btn_run, primary=True)
        self._btn_run.setEnabled(False)
        self._btn_run.clicked.connect(self._run_pipeline)
        lay.addWidget(self._btn_run)

        self._btn_stop = QPushButton("■  Stop")
        self._btn_stop.setFixedHeight(36)
        _style_button(self._btn_stop)
        self._btn_stop.setEnabled(False)
        self._btn_stop.clicked.connect(self._stop_pipeline)
        lay.addWidget(self._btn_stop)

        # Progress bar
        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setTextVisible(True)
        self._progress.setFixedHeight(22)
        self._progress.setStyleSheet(f"""
            QProgressBar {{
                background: {_PANEL_BG};
                border: 1px solid {_BORDER};
                border-radius: 5px;
                color: {_TEXT};
                font-size: 11px;
                text-align: center;
            }}
            QProgressBar::chunk {{
                background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                    stop:0 {_ACCENT}, stop:1 #7bbfff);
                border-radius: 4px;
            }}
        """)
        lay.addWidget(self._progress)

        # Status label
        self._lbl_status = QLabel("Ready — select a case folder to begin.")
        self._lbl_status.setWordWrap(True)
        self._lbl_status.setStyleSheet(f"color:{_SUBTEXT}; font-size:12px;")
        lay.addWidget(self._lbl_status)

        # Pipeline step indicators
        steps_box = QGroupBox("Steps")
        steps_box.setStyleSheet(self._groupbox_style())
        steps_lay = QVBoxLayout(steps_box)
        self._step_names = [
            "1. Extract Dixon phases",
            "2. Run nnUNet inference",
            "3. Compute EAT volume",
        ]
        self._step_labels = []
        for step in self._step_names:
            lbl = QLabel(f"○  {step}")
            lbl.setStyleSheet(f"color:{_SUBTEXT}; font-size:12px;")
            steps_lay.addWidget(lbl)
            self._step_labels.append(lbl)
        lay.addWidget(steps_box)

        lay.addStretch()
        return w

    # ---------- Right: result + inspect ----------------------------------

    def _build_right_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(12)

        header = QLabel("Results")
        header.setFont(QFont("Helvetica Neue", 14, QFont.Weight.Bold))
        header.setStyleSheet(f"color:{_TEXT};")
        lay.addWidget(header)

        # Volume display
        vol_box = QGroupBox("EAT Volume")
        vol_box.setStyleSheet(self._groupbox_style())
        vol_lay = QVBoxLayout(vol_box)

        self._lbl_volume = QLabel("—")
        self._lbl_volume.setFont(QFont("Helvetica Neue", 36, QFont.Weight.Bold))
        self._lbl_volume.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_volume.setStyleSheet(f"color:{_SUCCESS};")
        vol_lay.addWidget(self._lbl_volume)

        unit_lbl = QLabel("millilitres (ml)")
        unit_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        unit_lbl.setStyleSheet(f"color:{_SUBTEXT}; font-size:11px;")
        vol_lay.addWidget(unit_lbl)
        lay.addWidget(vol_box)

        # Inspect button — opens result in 3D Slicer
        self._btn_inspect = QPushButton("🔬  Open in 3D Slicer")
        self._btn_inspect.setFixedHeight(44)
        _style_button(self._btn_inspect, primary=True)
        self._btn_inspect.setEnabled(False)
        self._btn_inspect.clicked.connect(self._open_in_slicer)
        lay.addWidget(self._btn_inspect)

        # Slicer path config (small, secondary)
        self._btn_slicer_cfg = QPushButton("⚙  Set Slicer Path")
        self._btn_slicer_cfg.setFixedHeight(30)
        _style_button(self._btn_slicer_cfg)
        self._btn_slicer_cfg.setStyleSheet(
            self._btn_slicer_cfg.styleSheet() + "font-size:11px;"
        )
        self._btn_slicer_cfg.clicked.connect(self._configure_slicer_path)
        lay.addWidget(self._btn_slicer_cfg)
        self._lbl_slicer_status = QLabel()
        self._lbl_slicer_status.setWordWrap(True)
        self._lbl_slicer_status.setStyleSheet(f"color:{_SUBTEXT}; font-size:10px;")
        lay.addWidget(self._lbl_slicer_status)
        self._refresh_slicer_status()

        # Scientific Report button
        self._btn_report = QPushButton("📄  Scientific Report")
        self._btn_report.setFixedHeight(40)
        _style_button(self._btn_report)
        self._btn_report.setEnabled(False)
        self._btn_report.clicked.connect(self._save_scientific_report)
        lay.addWidget(self._btn_report)

        lay.addStretch()
        return w

    # ---------- Bottom: log panel ----------------------------------------

    def _build_log_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(4, 2, 4, 2)
        lay.setSpacing(4)

        header_row = QHBoxLayout()
        lbl = QLabel("Pipeline Log")
        lbl.setFont(QFont("Helvetica Neue", 12, QFont.Weight.Bold))
        lbl.setStyleSheet(f"color:{_SUBTEXT};")
        header_row.addWidget(lbl)
        header_row.addStretch()

        btn_clear = QPushButton("Clear")
        btn_clear.setFixedHeight(24)
        _style_button(btn_clear)
        btn_clear.setStyleSheet(btn_clear.styleSheet() + "padding: 2px 10px; font-size:11px;")
        btn_clear.clicked.connect(lambda: self._log_view.clear())
        header_row.addWidget(btn_clear)
        lay.addLayout(header_row)

        self._log_view = QPlainTextEdit()
        self._log_view.setReadOnly(True)
        self._log_view.setFont(QFont("Courier New", 11))
        self._log_view.setStyleSheet(f"""
            QPlainTextEdit {{
                background: #11111b;
                color: {_TEXT};
                border: 1px solid {_BORDER};
                border-radius: 4px;
            }}
        """)
        self._log_view.setMaximumBlockCount(5000)
        lay.addWidget(self._log_view)
        return w

    # ------------------------------------------------------------------
    # Styling helpers
    # ------------------------------------------------------------------

    def _apply_stylesheet(self) -> None:
        self.setStyleSheet(f"""
            QMainWindow, QWidget {{ background: {_BG}; color: {_TEXT}; }}
            QSplitter::handle {{ background: {_BORDER}; }}
            QLabel {{ color: {_TEXT}; }}
        """)

    @staticmethod
    def _groupbox_style() -> str:
        return f"""
            QGroupBox {{
                background: {_PANEL_BG};
                border: 1px solid {_BORDER};
                border-radius: 6px;
                margin-top: 8px;
                padding: 6px;
                font-size: 12px;
                color: {_SUBTEXT};
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 4px;
                color: {_SUBTEXT};
            }}
        """

    # ------------------------------------------------------------------
    # Slot handlers
    # ------------------------------------------------------------------

    def _select_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self, "Select Patient Case Folder", os.path.expanduser("~")
        )
        if not path:
            return
        self._case_path = path
        self._lbl_path.setText(path)
        self._lbl_path.setStyleSheet(f"color:{_TEXT}; font-size:11px;")

        # New case selected: nothing from the previous case may carry over.
        # A stale manual assignment, series list, or thumbnail here would
        # silently map the wrong series to a phase in the new case — so all
        # three are fully cleared, and the generation token is bumped as a
        # defense-in-depth guard against any late-arriving background result
        # from the previous case's dialog.
        self._case_generation += 1
        self._case_series = None
        self._thumbnail_cache = {}
        self._manual_phase_assignment = None
        self._btn_assign_phases.setEnabled(True)
        self._refresh_phase_status()

        # Same principle for the segmentation-file watcher: a lingering watch
        # on the previous case's file would otherwise silently feed a Slicer
        # edit made to Case A into Case B's now-current display, once Case B
        # is selected. Stop watching and drop the stale result entirely.
        watched = self._seg_watcher.files() + self._seg_watcher.directories()
        if watched:
            self._seg_watcher.removePaths(watched)
        self._seg_dir = ""
        self._seg_path = ""
        self._current_metrics = None
        self._lbl_volume.setText("—")
        self._lbl_volume.setStyleSheet(f"color:{_SUCCESS};")
        self._btn_inspect.setEnabled(False)
        self._btn_report.setEnabled(False)

        # Default work dir to case folder if not yet set
        if not self._work_dir:
            self._work_dir = os.path.join(path, "easyeat_output")
            self._lbl_work.setText(self._work_dir)
            self._lbl_work.setStyleSheet(f"color:{_TEXT}; font-size:11px;")

        self._btn_run.setEnabled(True)
        self._set_status("Case folder selected. Click 'Run AI' to start.")
        log(f"[UI] Case folder: {path}")

    def _select_work_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self, "Select Work / Output Directory", os.path.expanduser("~")
        )
        if path:
            self._work_dir = path
            self._lbl_work.setText(path)
            self._lbl_work.setStyleSheet(f"color:{_TEXT}; font-size:11px;")

    def _open_model_info(self) -> None:
        """Open the model / fold selection dialog."""
        dlg = ModelInfoDialog(
            self._available_models,
            self._active_model_idx,
            self._active_fold,
            parent=self,
        )
        if dlg.exec() == QDialog.DialogCode.Accepted and self._available_models:
            self._active_model_idx = dlg.selected_index()
            self._active_fold      = dlg.selected_fold()
            self._model_config     = self._build_model_config()
            self._refresh_model_status()
            log(
                f"[UI] Model: {self._model_config['_dataset_name']}  "
                f"config={self._model_config['configuration']}  "
                f"fold={self._active_fold}"
            )

    def _build_model_config(self) -> dict:
        """Build the model_config dict from the active model + selected fold."""
        if not self._available_models:
            return {}
        cfg = dict(self._available_models[self._active_model_idx])
        cfg["fold"] = self._active_fold
        return cfg

    def _refresh_model_status(self) -> None:
        """Update the model status label in the title bar."""
        if not self._available_models:
            self._lbl_model_status.setText("⚠  No model found in models/")
            self._lbl_model_status.setStyleSheet(f"color:{_ERROR}; font-size:11px;")
        else:
            m          = self._available_models[self._active_model_idx]
            fold_label = self._active_fold
            # Shorten "0 1 2 3 4" to "all folds" for display
            all_folds = m["fold"]
            if self._active_fold == all_folds:
                fold_label = "all folds"
            self._lbl_model_status.setText(
                f"✓  {m['_dataset_name']}  ·  {m['configuration']}  ·  {fold_label}"
            )
            self._lbl_model_status.setStyleSheet(f"color:{_SUCCESS}; font-size:11px;")

    def _start_model_download(self) -> None:
        self._lbl_model_status.setText("⏳ Downloading model weights...")
        self._lbl_model_status.setStyleSheet(f"color:{_ACCENT}; font-size:11px;")
        
        self._download_worker = ModelDownloadWorker(_MODELS_DIR)
        self._download_worker.progress.connect(self._on_download_progress)
        self._download_worker.finished.connect(self._on_download_finished)
        self._download_worker.start()

    def _on_download_progress(self, msg: str) -> None:
        log(f"[Download] {msg}")

    def _on_download_finished(self, success: bool) -> None:
        if success:
            log("[Download] Model weights downloaded successfully.")
        else:
            log("[Download] Model weights download failed.")
        
        # Re-scan models
        self._available_models = list_models(str(_MODELS_DIR))
        if self._available_models:
            self._active_model_idx = 0
            self._active_fold = self._available_models[0]["fold"]
            self._model_config = self._build_model_config()
            
        self._refresh_model_status()

    def _open_phase_assignment(self) -> None:
        """Open the manual Dixon phase assignment dialog for the current case."""
        if not self._case_path:
            QMessageBox.warning(self, "No Case Selected", "Please select a case folder first.")
            return

        generation = self._case_generation
        dlg = DixonPhaseAssignmentDialog(
            case_path=self._case_path,
            cached_series=self._case_series,
            thumbnail_cache=self._thumbnail_cache,
            initial_assignment=self._manual_phase_assignment,
            parent=self,
        )
        accepted = dlg.exec() == QDialog.DialogCode.Accepted

        # The dialog is modal, so a case switch can't happen while it's open —
        # this check is a defense-in-depth guard in case that ever changes.
        if generation != self._case_generation:
            return

        if dlg.discovered_series():
            self._case_series = dlg.discovered_series()
        if accepted:
            self._manual_phase_assignment = dlg.result_mapping()
            log(
                f"[UI] Manual phase assignment set for case: "
                f"{Path(self._case_path).name} ({len(self._manual_phase_assignment)}/4 phases)"
            )
        self._refresh_phase_status()

    def _refresh_phase_status(self) -> None:
        """Update the phase-assignment status label in the left panel."""
        if self._manual_phase_assignment:
            self._lbl_phase_status.setText(
                f"✓  Manual assignment ({len(self._manual_phase_assignment)}/4)"
            )
            self._lbl_phase_status.setStyleSheet(f"color:{_SUCCESS}; font-size:11px;")
        else:
            self._lbl_phase_status.setText("Auto-detect phases")
            self._lbl_phase_status.setStyleSheet(f"color:{_SUBTEXT}; font-size:11px;")

    def _run_pipeline(self) -> None:
        if not self._case_path:
            QMessageBox.warning(self, "No Case Selected", "Please select a case folder first.")
            return
        if not self._available_models:
            QMessageBox.critical(
                self, "No Model Found",
                "No model weights were found in:\n\n"
                f"  {_MODELS_DIR}\n\n"
                "Copy your nnUNet model folder there and restart the app.\n\n"
                "Expected structure:\n"
                "  models/\n"
                "  └── Dataset001_<name>/\n"
                "      └── nnUNetTrainer__nnUNetPlans__<config>/\n"
                "          └── fold_0/\n"
                "              └── checkpoint_best.pth"
            )
            return

        if not self._work_dir:
            self._work_dir = os.path.join(self._case_path, "easyeat_output")
            self._lbl_work.setText(self._work_dir)

        self._btn_run.setEnabled(False)
        self._btn_stop.setEnabled(True)
        self._btn_inspect.setEnabled(False)
        self._progress.setValue(0)
        self._lbl_volume.setText("—")
        self._reset_steps()

        self._worker = PipelineWorker(
            case_path=self._case_path,
            work_dir=self._work_dir,
            model_config=self._model_config,
            phase_assignment=self._manual_phase_assignment,
            parent=self,
        )
        self._worker.progress.connect(self._progress.setValue)
        self._worker.status.connect(self._set_status)
        self._worker.log_message.connect(self._append_log)
        self._worker.result.connect(self._on_pipeline_done)
        self._worker.error.connect(self._on_pipeline_error)
        self._worker.start()

        # Update step indicators as pipeline progresses
        self._worker.progress.connect(self._update_steps)

    def _stop_pipeline(self) -> None:
        if self._worker and self._worker.isRunning():
            self._worker.terminate()
            self._worker.wait()
            self._set_status("Pipeline stopped by user.")
            log("[UI] Pipeline stopped by user.")
        self._btn_run.setEnabled(bool(self._case_path))
        self._btn_stop.setEnabled(False)

    def _on_pipeline_done(self, volume_ml: float, seg_dir: str) -> None:
        self._seg_dir = seg_dir
        self._seg_path = _find_current_segmentation_file(seg_dir)

        # Populate self._current_metrics via the exact same function used for
        # every later re-read (see _recompute_and_display) rather than trusting
        # volume_ml as a separate value — one single source of truth for the
        # displayed volume and the report, from the very first result onward.
        if self._seg_path:
            self._recompute_and_display(self._seg_path)
            self._watch_segmentation_file(self._seg_path)
            self._watch_segmentation_dir(seg_dir)

        self._btn_run.setEnabled(True)
        self._btn_stop.setEnabled(False)
        self._btn_inspect.setEnabled(True)
        self._btn_report.setEnabled(bool(self._seg_path))
        self._set_status(f"Completed. EAT Volume = {volume_ml:.3f} ml")
        log(f"[UI] Pipeline complete. EAT = {volume_ml:.3f} ml")

    def _on_pipeline_error(self, message: str) -> None:
        self._lbl_volume.setText("Error")
        self._lbl_volume.setStyleSheet(f"color:{_ERROR}; font-size:36px; font-weight:bold;")
        self._btn_run.setEnabled(True)
        self._btn_stop.setEnabled(False)
        self._set_status(f"Error: {message}")
        log(f"[ERROR] {message}")
        QMessageBox.critical(self, "Pipeline Error", message)

    # ------------------------------------------------------------------
    # 3D Slicer integration
    # ------------------------------------------------------------------

    def _refresh_slicer_status(self) -> None:
        """Update the small Slicer status label below the config button."""
        cfg  = load_config()
        path = cfg.get("slicer_path") or find_slicer_executable()
        if path:
            self._lbl_slicer_status.setText(f"✓  {slicer_display_name(path)}")
            self._lbl_slicer_status.setStyleSheet(f"color:{_SUCCESS}; font-size:10px;")
        else:
            self._lbl_slicer_status.setText("⚠  Slicer not detected")
            self._lbl_slicer_status.setStyleSheet(f"color:{_SUBTEXT}; font-size:10px;")

    def _configure_slicer_path(self) -> None:
        """
        Let the user locate 3D Slicer and persist the path.

        On macOS the file dialog returns the .app bundle path — that is exactly
        what we want to store (we launch via 'open <App.app> --args ...').
        On Windows/Linux the user picks the Slicer.exe / Slicer binary directly.
        """
        import sys

        if sys.platform == "darwin":
            # The native macOS dialog treats .app bundles as files, so a
            # directory picker greys them out. A file picker can select them
            # and returns the path of the bundle.
            path, _ = QFileDialog.getOpenFileName(
                self,
                "Select 3D Slicer",
                "/Applications",
                "Applications (*.app)",
            )
            if not path:
                return

            # Accept either the .app bundle or the binary inside it
            if _is_app_bundle(path):
                if not _bundle_to_executable(path):
                    QMessageBox.warning(
                        self, "Invalid Bundle",
                        f"Could not find an executable inside:\n{path}\n\n"
                        "Please select the Slicer.app bundle."
                    )
                    return
            elif not (os.path.isfile(path) and os.access(path, os.X_OK)):
                QMessageBox.warning(
                    self, "Invalid Selection",
                    f"Not a valid Slicer app bundle or executable:\n{path}"
                )
                return

        elif sys.platform == "win32":
            path, _ = QFileDialog.getOpenFileName(
                self, "Locate Slicer.exe",
                r"C:\Program Files",
                "Slicer (Slicer.exe);;All Files (*)",
            )
            if not path:
                return
            if not os.path.isfile(path):
                QMessageBox.warning(self, "Invalid Path", f"File not found:\n{path}")
                return

        else:  # Linux
            path, _ = QFileDialog.getOpenFileName(
                self, "Locate Slicer Executable",
                os.path.expanduser("~"),
                "All Files (*)",
            )
            if not path:
                return
            if not os.path.isfile(path):
                QMessageBox.warning(self, "Invalid Path", f"File not found:\n{path}")
                return

        save_config({"slicer_path": path})
        self._refresh_slicer_status()
        log(f"[Slicer] Path saved: {path}")
        QMessageBox.information(
            self, "Slicer Path Saved",
            f"3D Slicer path saved:\n{path}\n\n"
            "This will be used for all future sessions."
        )

    # ------------------------------------------------------------------
    # Live segmentation-file watching (auto-refresh after Slicer edits)
    # ------------------------------------------------------------------

    def _watch_segmentation_file(self, path: str) -> None:
        """(Re)point the file watcher at the current case's segmentation file."""
        if self._seg_watcher.files():
            self._seg_watcher.removePaths(self._seg_watcher.files())
        if path and os.path.isfile(path):
            self._seg_watcher.addPath(path)

    def _watch_segmentation_dir(self, seg_dir: str) -> None:
        """
        Additionally watch the segmentation directory itself.

        A per-file watch alone misses the case where Slicer writes a
        differently-named file instead of overwriting the original in place
        (see _find_current_segmentation_file) — watching the directory
        catches that new file appearing at all, which a watch on the exact
        old path never would.
        """
        if self._seg_watcher.directories():
            self._seg_watcher.removePaths(self._seg_watcher.directories())
        if seg_dir and os.path.isdir(seg_dir):
            self._seg_watcher.addPath(seg_dir)

    def _on_seg_dir_changed(self, dir_path: str) -> None:
        """
        Fired when a file is added/removed/renamed inside the segmentation
        directory (e.g. Slicer saving under a different filename than the
        one originally loaded). Re-resolves which file is now "the" current
        segmentation and switches the per-file watch to it if it changed.
        """
        if dir_path not in self._seg_watcher.directories() and os.path.isdir(dir_path):
            self._seg_watcher.addPath(dir_path)

        current = _find_current_segmentation_file(dir_path)
        if not current:
            return

        if current != self._seg_path:
            log(f"[Slicer] New segmentation file detected: {os.path.basename(current)}")
            self._seg_path = current
            self._watch_segmentation_file(current)

        # Same debounce/stability handling as a direct file-change event.
        self._seg_stability_path = current
        self._seg_stability_last_sample = None
        self._seg_stability_attempts = 0
        QTimer.singleShot(300, self._check_seg_file_stability)

    def _on_seg_file_changed(self, path: str) -> None:
        """
        Fired by QFileSystemWatcher whenever the segmentation file is written.

        Some save patterns (write-to-temp-then-rename, which Slicer may use)
        drop the underlying OS-level watch on the original path once it's
        replaced rather than modified in place — so the path is re-added
        unconditionally on every event as a cheap, idempotent safeguard.
        """
        if path not in self._seg_watcher.files() and os.path.isfile(path):
            self._seg_watcher.addPath(path)

        # Debounce: a single "Save" in Slicer can trigger several rapid
        # change events. Restart the settle timer on every one so the file
        # is only read once things go quiet.
        self._seg_stability_path = path
        self._seg_stability_last_sample = None
        self._seg_stability_attempts = 0
        QTimer.singleShot(300, self._check_seg_file_stability)

    def _check_seg_file_stability(self) -> None:
        """
        Poll size+mtime a couple of times before trusting the file.

        Slicer's write is not guaranteed atomic, so the watcher can fire
        while the file is still being written (briefly empty or truncated).
        Only once two consecutive samples, taken ~150 ms apart, agree on a
        non-zero size and the same mtime is the file considered stable and
        safe to re-read. Bounded to a few seconds of retries so a genuinely
        stuck/locked file doesn't poll forever.
        """
        path = self._seg_stability_path
        self._seg_stability_attempts += 1

        if self._seg_stability_attempts > 30:  # ~a few seconds worst case
            log(f"[Slicer] Gave up waiting for a stable segmentation file: {path}")
            return

        try:
            stat = os.stat(path)
            sample = (stat.st_size, stat.st_mtime)
        except OSError:
            # Mid rename/delete dance — the file may not exist for an instant
            QTimer.singleShot(150, self._check_seg_file_stability)
            return

        if sample[0] == 0:
            self._seg_stability_last_sample = None
            QTimer.singleShot(150, self._check_seg_file_stability)
            return

        if sample == self._seg_stability_last_sample:
            self._recompute_and_display(
                path,
                on_success=lambda m: self._set_status(
                    f"Volume updated from Slicer edit — {m['volume_ml']:.3f} ml "
                    f"({datetime.now():%H:%M:%S})"
                ),
            )
            return

        self._seg_stability_last_sample = sample
        QTimer.singleShot(150, self._check_seg_file_stability)

    def _recompute_and_display(self, path: str, attempt: int = 0, on_success=None) -> None:
        """
        Re-read the segmentation file with compute_eat_metrics — the same
        function used for the very first result — and refresh both
        self._current_metrics and the volume label from it. This is the only
        place either of those is updated, so the label and the Scientific
        Report can never diverge or show a stale value.

        Runs entirely on the GUI thread (no QThread involved — the watcher
        and its timers all live here), so widget access is always safe.
        Retries briefly on transient read failures (e.g. file momentarily
        locked by Slicer) instead of raising.
        """
        try:
            metrics = compute_eat_metrics(path, log_fn=log)
        except Exception as exc:
            if attempt < 2:
                log(f"[Slicer] Segmentation read failed (attempt {attempt + 1}), retrying…")
                QTimer.singleShot(250, lambda: self._recompute_and_display(path, attempt + 1, on_success))
            else:
                log(f"[Slicer] Giving up re-reading segmentation after edit: {exc}")
            return

        self._current_metrics = metrics
        self._lbl_volume.setText(f"{metrics['volume_ml']:.3f}")
        if on_success:
            on_success(metrics)

    def _open_in_slicer(self) -> None:
        """Launch 3D Slicer and auto-load all phase volumes + segmentation."""
        if not self._seg_dir:
            return

        nrrd_input_dir = os.path.join(self._work_dir, "input")
        case_name      = Path(self._case_path).name

        try:
            open_in_slicer(
                nrrd_dir=nrrd_input_dir,
                seg_dir=self._seg_dir,
                case_name=case_name,
                log_fn=log,
            )
        except SlicerNotFoundError:
            # Slicer is not on this machine — offer to locate it
            reply = QMessageBox.question(
                self,
                "3D Slicer Not Found",
                "3D Slicer could not be found automatically.\n\n"
                "Would you like to locate the Slicer executable now?\n\n"
                "You can download 3D Slicer for free at  www.slicer.org",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.Yes:
                self._configure_slicer_path()
                # Retry once after user has set the path
                cfg = load_config()
                if cfg.get("slicer_path"):
                    self._open_in_slicer()
        except FileNotFoundError as exc:
            QMessageBox.warning(self, "Files Not Found", str(exc))
        except RuntimeError as exc:
            QMessageBox.critical(self, "Slicer Launch Error", str(exc))
        except Exception as exc:
            QMessageBox.critical(self, "Unexpected Error", str(exc))

    def _save_scientific_report(self) -> None:
        if not self._seg_path:
            return
        if self._current_metrics is None:
            QMessageBox.warning(
                self, "No Volume Available",
                "No segmentation metrics are available yet. Please wait for the "
                "pipeline (or a Slicer edit) to finish, then try again."
            )
            return
        try:
            # Read from the same shared, watcher-refreshed metrics the volume
            # label displays — never a separate, independently-timed re-read —
            # so the report can never contain a value older than what's shown.
            case_name = Path(self._case_path).name
            metrics   = self._current_metrics
            report_path = write_scientific_report(
                metrics=metrics,
                case_name=case_name,
                work_dir=self._work_dir,
                model_config=self._model_config,
            )
            log(f"[Report] Saved: {report_path}")
            QMessageBox.information(
                self, "Report Saved",
                f"Scientific report saved to:\n\n{report_path}"
            )
        except Exception as exc:
            QMessageBox.critical(self, "Report Error", str(exc))

    # ------------------------------------------------------------------
    # UI helpers
    # ------------------------------------------------------------------

    def _set_status(self, text: str) -> None:
        self._lbl_status.setText(text)

    def _append_log(self, text: str) -> None:
        self._log_view.appendPlainText(text)
        # Auto-scroll to bottom
        sb = self._log_view.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _reset_steps(self) -> None:
        for lbl, name in zip(self._step_labels, self._step_names):
            lbl.setStyleSheet(f"color:{_SUBTEXT}; font-size:12px;")
            lbl.setText(f"○  {name}")

    def _update_steps(self, pct: int) -> None:
        thresholds = [25, 85, 100]
        for i, (lbl, name, thresh) in enumerate(
            zip(self._step_labels, self._step_names, thresholds)
        ):
            prev = thresholds[i - 1] if i > 0 else 0
            if pct >= thresh:
                lbl.setText(f"✓  {name}")
                lbl.setStyleSheet(f"color:{_SUCCESS}; font-size:12px;")
            elif pct >= prev:
                lbl.setText(f"⟳  {name}")
                lbl.setStyleSheet(f"color:{_ACCENT}; font-size:12px;")
            else:
                lbl.setText(f"○  {name}")
                lbl.setStyleSheet(f"color:{_SUBTEXT}; font-size:12px;")


# ---------------------------------------------------------------------------
# Small widget helpers
# ---------------------------------------------------------------------------

def _hline() -> QFrame:
    line = QFrame()
    line.setFrameShape(QFrame.Shape.HLine)
    line.setStyleSheet(f"color:{_BORDER};")
    return line


def _vline() -> QFrame:
    line = QFrame()
    line.setFrameShape(QFrame.Shape.VLine)
    line.setStyleSheet(f"color:{_BORDER};")
    return line
