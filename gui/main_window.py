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
from pathlib import Path

from PyQt6.QtCore import Qt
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
        title = QLabel("EasyEAT")
        title.setFont(QFont("Helvetica Neue", 22, QFont.Weight.Bold))
        title.setStyleSheet(f"color:{_ACCENT};")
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

        # Locate the actual segmentation file for the report
        import glob as _glob
        seg_files = (
            _glob.glob(os.path.join(seg_dir, "*.nrrd")) or
            _glob.glob(os.path.join(seg_dir, "*.nii.gz"))
        )
        self._seg_path = seg_files[0] if seg_files else ""

        self._lbl_volume.setText(f"{volume_ml:.3f}")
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
            # On macOS use a directory picker — .app bundles are directories.
            # getExistingDirectory lets the user navigate to and select Slicer.app.
            path = QFileDialog.getExistingDirectory(
                self,
                "Select Slicer.app (navigate to /Applications and choose Slicer.app)",
                "/Applications",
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
        try:
            from core.volume_calc import compute_eat_metrics, write_scientific_report
            case_name = Path(self._case_path).name
            metrics   = compute_eat_metrics(self._seg_path, log_fn=log)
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
