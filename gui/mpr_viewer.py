"""
Multi-Planar Reconstruction (MPR) viewer — non-blocking, thread-safe.

Architecture
------------
NrrdLoaderThread   background I/O → vtkImageData objects, emitted via Qt signal
MeshBuilderThread  background marching-cubes+smooth → vtkPolyData, emitted via Qt signal
MPRViewer          main thread only; builds a GUI shell immediately, wires VTK only
                   after data arrives via signals — no blocking on the main thread

Why the old code froze
----------------------
* vtkSmartVolumeMapper initialisation on the main thread (5-60 s on real MRI data)
* vtkMarchingCubes + vtkSmoothPolyDataFilter on the main thread (another 5-30 s)
* vtkNrrdReader called synchronously (even inside a QTimer.singleShot)
All three have been moved to background threads; the main thread only does lightweight
renderer/widget setup once the heavy work is already done.
"""

from __future__ import annotations

import os
import glob
from typing import Dict, List, Optional

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox, QFrame, QGroupBox, QHBoxLayout, QLabel,
    QMainWindow, QPushButton, QRadioButton, QScrollArea,
    QSlider, QSplitter, QVBoxLayout, QWidget,
)

# -- VTK bootstrap (must happen before any other vtk imports) ------------------
try:
    import vtkmodules.qt
    vtkmodules.qt.PyQtImpl = "PyQt6"
    from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
    import vtkmodules.all as vtk
    VTK_AVAILABLE = True
except ImportError:
    VTK_AVAILABLE = False


# ---------------------------------------------------------------------------
# Colour palette (matches main_window.py)
# ---------------------------------------------------------------------------
_BG       = "#1e1e2e"
_PANEL_BG = "#2a2a3e"
_ACCENT   = "#5294e2"
_TEXT     = "#cdd6f4"
_SUBTEXT  = "#6c7086"
_BORDER   = "#45475a"
_ERROR    = "#f38ba8"

_PHASE_SUFFIXES: Dict[str, str] = {
    "opp": "_0000",
    "in":  "_0001",
    "fat": "_0002",
    "wat": "_0003",
}

# vtkResliceCursor plane-normal indices
_SAGITTAL = 0
_CORONAL  = 1
_AXIAL    = 2

_VIEW_LABELS = ["Axial", "Sagittal", "Coronal", "3D"]
_VIEW_PLANES = [_AXIAL, _SAGITTAL, _CORONAL]          # 2-D views only
_VIEW_BG     = [
    (0.05, 0.05, 0.10),   # axial     – dark blue
    (0.05, 0.08, 0.05),   # sagittal  – dark green
    (0.08, 0.05, 0.05),   # coronal   – dark red
    (0.05, 0.05, 0.12),   # 3-D       – dark navy
]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _style_button(btn: QPushButton, primary: bool = False) -> None:
    accent = _ACCENT if primary else _BORDER
    btn.setStyleSheet(f"""
        QPushButton {{
            background: {_PANEL_BG}; color: {_TEXT};
            border: 1px solid {accent}; border-radius: 5px;
            padding: 5px 10px; font-size: 12px;
        }}
        QPushButton:hover  {{ border-color: #6baaf5; background: #313244; }}
        QPushButton:checked {{ background: {_ACCENT}; color: #fff; border-color: {_ACCENT}; }}
        QPushButton:disabled {{ color: {_SUBTEXT}; }}
    """)


def _set_wl(rep: "vtk.vtkResliceCursorLineRepresentation",
            window: float, level: float) -> None:
    """Apply W/L to a reslice representation — handles VTK API differences."""
    try:
        rep.SetWindowLevel(window, level)
    except AttributeError:
        try:
            prop = rep.GetWindowLevelProperty()
            prop.SetColorWindow(window)
            prop.SetColorLevel(level)
        except AttributeError:
            pass


# ---------------------------------------------------------------------------
# Background thread 1 — NRRD / image I/O
# ---------------------------------------------------------------------------

class NrrdLoaderThread(QThread):
    """
    Reads phase NRRDs and the segmentation in a worker thread.
    Emits vtkImageData objects that are safe to hand to the main thread.
    """

    loaded = pyqtSignal(object, object)   # (phase_images: dict[str,vtkImageData], seg or None)
    error  = pyqtSignal(str)

    def __init__(self, nrrd_dir: str, seg_dir: str, parent=None) -> None:
        super().__init__(parent)
        self._nrrd_dir = nrrd_dir
        self._seg_dir  = seg_dir

    def run(self) -> None:
        try:
            phase_images: Dict[str, "vtk.vtkImageData"] = {}
            for key, suffix in _PHASE_SUFFIXES.items():
                hits = glob.glob(os.path.join(self._nrrd_dir, f"*{suffix}.nrrd"))
                if hits:
                    rdr = vtk.vtkNrrdReader()
                    rdr.SetFileName(hits[0])
                    rdr.Update()
                    img = vtk.vtkImageData()
                    img.DeepCopy(rdr.GetOutput())
                    phase_images[key] = img

            seg_image: Optional["vtk.vtkImageData"] = None
            seg_files = glob.glob(os.path.join(self._seg_dir, "*.nrrd"))
            if not seg_files:
                seg_files = glob.glob(os.path.join(self._seg_dir, "*.nii.gz"))
            if seg_files:
                fname = seg_files[0]
                rdr = (vtk.vtkNrrdReader()
                       if fname.endswith(".nrrd")
                       else vtk.vtkNIFTIImageReader())
                rdr.SetFileName(fname)
                rdr.Update()
                seg_image = vtk.vtkImageData()
                seg_image.DeepCopy(rdr.GetOutput())

            self.loaded.emit(phase_images, seg_image)

        except Exception as exc:
            self.error.emit(str(exc))


# ---------------------------------------------------------------------------
# Background thread 2 — slow mesh computation
# ---------------------------------------------------------------------------

class MeshBuilderThread(QThread):
    """
    Runs vtkMarchingCubes + vtkSmoothPolyDataFilter on the segmentation volume.
    These operations can take 5-30 s on real MRI data, so they must NOT run on
    the main thread.
    """

    built = pyqtSignal(object)   # vtkPolyData
    error = pyqtSignal(str)

    def __init__(self, seg_image: "vtk.vtkImageData", parent=None) -> None:
        super().__init__(parent)
        self._seg = seg_image

    def run(self) -> None:
        try:
            mc = vtk.vtkMarchingCubes()
            mc.SetInputData(self._seg)
            mc.SetValue(0, 0.5)
            mc.Update()

            smooth = vtk.vtkSmoothPolyDataFilter()
            smooth.SetInputConnection(mc.GetOutputPort())
            smooth.SetNumberOfIterations(15)
            smooth.SetRelaxationFactor(0.1)
            smooth.FeatureEdgeSmoothingOff()
            smooth.BoundarySmoothingOn()
            smooth.Update()

            out = vtk.vtkPolyData()
            out.DeepCopy(smooth.GetOutput())
            self.built.emit(out)
        except Exception as exc:
            self.error.emit(str(exc))


# ---------------------------------------------------------------------------
# Main viewer window
# ---------------------------------------------------------------------------

class MPRViewer(QMainWindow):
    """
    Thread-safe Multi-Planar Reconstruction viewer.

    Parameters
    ----------
    nrrd_dir : str   Folder with the four phase NRRD files (*_0000…_0003.nrrd).
    seg_dir  : str   Folder with the nnUNet segmentation output (*.nrrd or *.nii.gz).
    """

    def __init__(self, nrrd_dir: str, seg_dir: str, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("EasyEAT — MPR Viewer")
        self.setMinimumSize(1280, 820)

        if not VTK_AVAILABLE:
            self._show_no_vtk()
            return

        self._nrrd_dir = nrrd_dir
        self._seg_dir  = seg_dir

        # Populated after background loading
        self._phase_images: Dict[str, "vtk.vtkImageData"] = {}
        self._seg_image:    Optional["vtk.vtkImageData"]  = None
        self._active_phase: str                           = ""

        # VTK objects (populated in _setup_mpr_views)
        self._reslice_cursor: Optional["vtk.vtkResliceCursor"] = None
        self._reslice_reps:  List["vtk.vtkResliceCursorLineRepresentation"] = []
        self._reslice_wdgts: List["vtk.vtkResliceCursorWidget"]             = []
        self._renderers:     List["vtk.vtkRenderer"]                        = []
        self._seg_reslices:  List[Optional["vtk.vtkImageReslice"]]          = [None, None, None]
        self._seg_actors:    List[Optional["vtk.vtkImageActor"]]            = [None, None, None]
        self._vtk_widgets:   List[QVTKRenderWindowInteractor]               = []
        self._3d_renderer:   Optional["vtk.vtkRenderer"]                   = None
        self._mesh_actor:    Optional["vtk.vtkActor"]                      = None
        self._3d_placeholder: Optional["vtk.vtkTextActor"]                 = None

        # Build the GUI shell immediately (no VTK work here)
        self._build_ui()
        self._apply_stylesheet()

        # Start background NRRD loader
        self._loading_label.setText("Loading images… please wait")
        self._loader = NrrdLoaderThread(nrrd_dir, seg_dir, self)
        self._loader.loaded.connect(self._on_data_loaded)
        self._loader.error.connect(self._on_load_error)
        self._loader.start()

    # ------------------------------------------------------------------
    # GUI construction  (purely Qt, no VTK — must be fast)
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        root.addWidget(self._build_control_panel(), stretch=0)

        div = QFrame()
        div.setFrameShape(QFrame.Shape.VLine)
        div.setStyleSheet(f"color:{_BORDER};")
        root.addWidget(div)

        root.addWidget(self._build_view_grid(), stretch=1)

    def _build_control_panel(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(220)
        scroll.setStyleSheet(f"QScrollArea {{ border:none; background:{_BG}; }}")

        inner = QWidget()
        scroll.setWidget(inner)
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(10)

        # ── Phase selection ──────────────────────────────────────────
        phase_box = QGroupBox("Base Image")
        phase_box.setStyleSheet(self._groupbox_style())
        phase_lay = QVBoxLayout(phase_box)
        self._phase_buttons: Dict[str, QRadioButton] = {}
        for key, label in {"opp": "Opposed-phase", "in": "In-phase",
                           "fat": "Fat", "wat": "Water"}.items():
            rb = QRadioButton(label)
            rb.setStyleSheet(f"color:{_TEXT}; font-size:12px;")
            rb.setEnabled(False)
            rb.toggled.connect(
                lambda checked, k=key: self._on_phase_changed(k) if checked else None
            )
            phase_lay.addWidget(rb)
            self._phase_buttons[key] = rb
        lay.addWidget(phase_box)

        # ── Segmentation overlay ─────────────────────────────────────
        seg_box = QGroupBox("Segmentation Overlay")
        seg_box.setStyleSheet(self._groupbox_style())
        seg_lay = QVBoxLayout(seg_box)

        self._seg_visible = QCheckBox("Show segmentation")
        self._seg_visible.setChecked(True)
        self._seg_visible.setStyleSheet(f"color:{_TEXT}; font-size:12px;")
        self._seg_visible.setEnabled(False)
        self._seg_visible.toggled.connect(self._on_seg_visibility)
        seg_lay.addWidget(self._seg_visible)

        seg_lay.addWidget(self._small_label("Opacity"))
        self._seg_opacity = QSlider(Qt.Orientation.Horizontal)
        self._seg_opacity.setRange(0, 100)
        self._seg_opacity.setValue(50)
        self._seg_opacity.setEnabled(False)
        self._seg_opacity.valueChanged.connect(self._on_seg_opacity)
        self._seg_opacity.setStyleSheet(self._slider_style())
        seg_lay.addWidget(self._seg_opacity)
        lay.addWidget(seg_box)

        # ── Window / Level ───────────────────────────────────────────
        wl_box = QGroupBox("Window / Level")
        wl_box.setStyleSheet(self._groupbox_style())
        wl_lay = QVBoxLayout(wl_box)
        for attr, label, rng, default in [
            ("_wl_window", "Window", (1, 4000), 800),
            ("_wl_level",  "Level",  (-500, 3000), 200),
        ]:
            wl_lay.addWidget(self._small_label(label))
            sl = QSlider(Qt.Orientation.Horizontal)
            sl.setRange(*rng)
            sl.setValue(default)
            sl.setEnabled(False)
            sl.setStyleSheet(self._slider_style())
            sl.valueChanged.connect(self._on_wl_changed)
            setattr(self, attr, sl)
            wl_lay.addWidget(sl)
        lay.addWidget(wl_box)

        # ── View controls ────────────────────────────────────────────
        view_box = QGroupBox("View")
        view_box.setStyleSheet(self._groupbox_style())
        view_lay = QVBoxLayout(view_box)

        self._btn_crosshair = QPushButton("Crosshairs  ON")
        self._btn_crosshair.setCheckable(True)
        self._btn_crosshair.setChecked(True)
        self._btn_crosshair.setEnabled(False)
        _style_button(self._btn_crosshair)
        self._btn_crosshair.clicked.connect(self._toggle_crosshairs)
        view_lay.addWidget(self._btn_crosshair)

        self._btn_reset = QPushButton("Reset Views")
        self._btn_reset.setEnabled(False)
        _style_button(self._btn_reset)
        self._btn_reset.clicked.connect(self._reset_views)
        view_lay.addWidget(self._btn_reset)
        lay.addWidget(view_box)

        lay.addStretch()
        return scroll

    def _build_view_grid(self) -> QWidget:
        container = QWidget()
        outer = QVBoxLayout(container)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._loading_label = QLabel("Initialising…")
        self._loading_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._loading_label.setStyleSheet(
            f"color:{_SUBTEXT}; font-size:13px; padding:8px;"
        )
        outer.addWidget(self._loading_label)

        grid_w = QWidget()
        outer.addWidget(grid_w, stretch=1)

        grid = QHBoxLayout(grid_w)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(4)

        v_split = QSplitter(Qt.Orientation.Vertical)
        v_split.setHandleWidth(4)
        grid.addWidget(v_split)

        top = QWidget()
        top_lay = QHBoxLayout(top)
        top_lay.setContentsMargins(0, 0, 0, 0)
        top_lay.setSpacing(4)
        v_split.addWidget(top)

        bottom = QWidget()
        bot_lay = QHBoxLayout(bottom)
        bot_lay.setContentsMargins(0, 0, 0, 0)
        bot_lay.setSpacing(4)
        v_split.addWidget(bottom)
        v_split.setSizes([400, 400])

        self._vtk_widgets = []
        for i, label in enumerate(_VIEW_LABELS):
            pane = QWidget()
            pane_lay = QVBoxLayout(pane)
            pane_lay.setContentsMargins(0, 0, 0, 0)
            pane_lay.setSpacing(0)

            title = QLabel(label)
            title.setAlignment(Qt.AlignmentFlag.AlignCenter)
            title.setFixedHeight(20)
            title.setStyleSheet(
                f"background:{_PANEL_BG}; color:{_SUBTEXT}; "
                f"font-size:11px; border-bottom:1px solid {_BORDER};"
            )
            pane_lay.addWidget(title)

            vtk_w = QVTKRenderWindowInteractor(pane)
            pane_lay.addWidget(vtk_w)
            self._vtk_widgets.append(vtk_w)

            (top_lay if i < 2 else bot_lay).addWidget(pane)

        return container

    # ------------------------------------------------------------------
    # Data-ready slot  (runs on main thread via Qt signal)
    # ------------------------------------------------------------------

    def _on_data_loaded(self, phase_images: dict, seg_image) -> None:
        self._phase_images = phase_images
        self._seg_image    = seg_image

        if not phase_images:
            self._on_load_error("No NRRD phase files found in:\n" + self._nrrd_dir)
            return

        self._active_phase = list(phase_images.keys())[0]

        # Enable controls for available data
        first = True
        for key, btn in self._phase_buttons.items():
            enabled = key in phase_images
            btn.setEnabled(enabled)
            if enabled and first:
                btn.setChecked(True)
                first = False

        has_seg = seg_image is not None
        self._seg_visible.setEnabled(has_seg)
        self._seg_opacity.setEnabled(has_seg)
        self._wl_window.setEnabled(True)
        self._wl_level.setEnabled(True)
        self._btn_crosshair.setEnabled(True)
        self._btn_reset.setEnabled(True)

        self._loading_label.setText("Initialising viewer…")
        self._loading_label.repaint()

        # Fast VTK 2-D setup (< 200 ms on typical data)
        self._setup_mpr_views()

        # 3-D pane: placeholder text while the mesh builds in background
        self._setup_3d_placeholder()

        self._loading_label.setVisible(False)

        # Kick off slow mesh computation in background
        if seg_image is not None:
            self._mesh_builder = MeshBuilderThread(seg_image, self)
            self._mesh_builder.built.connect(self._on_mesh_built)
            self._mesh_builder.error.connect(lambda _: None)   # mesh failure is non-fatal
            self._mesh_builder.start()

    def _on_load_error(self, msg: str) -> None:
        self._loading_label.setText(f"Error loading data:\n{msg}")
        self._loading_label.setStyleSheet(
            f"color:{_ERROR}; font-size:13px; padding:8px;"
        )

    # ------------------------------------------------------------------
    # VTK setup (main thread, called only after data arrives — must be fast)
    # ------------------------------------------------------------------

    def _setup_mpr_views(self) -> None:
        """
        Wire up 3 synchronised reslice views.

        vtkResliceCursor is the shared 3-D state object; all three
        vtkResliceCursorWidget instances observe it, so moving the crosshair
        in any one view automatically propagates to the others.
        """
        active = self._phase_images[self._active_phase]
        sr     = active.GetScalarRange()
        centre = (sr[0] + sr[1]) / 2.0
        window = max(sr[1] - sr[0], 1.0)

        cursor = vtk.vtkResliceCursor()
        cursor.SetCenter(active.GetCenter())
        cursor.SetImage(active)
        cursor.SetThickMode(0)
        self._reslice_cursor = cursor

        for i, (plane, bg) in enumerate(zip(_VIEW_PLANES, _VIEW_BG[:3])):
            ren = vtk.vtkRenderer()
            ren.SetBackground(*bg)
            self._renderers.append(ren)

            vw = self._vtk_widgets[i]
            vw.GetRenderWindow().AddRenderer(ren)

            rep = vtk.vtkResliceCursorLineRepresentation()
            algo = rep.GetResliceCursorActor().GetCursorAlgorithm()
            algo.SetResliceCursor(cursor)
            algo.SetReslicePlaneNormal(plane)
            self._reslice_reps.append(rep)
            _set_wl(rep, window, centre)

            w = vtk.vtkResliceCursorWidget()
            w.SetInteractor(vw)
            w.SetRepresentation(rep)
            w.SetEnabled(1)
            w.AddObserver(vtk.vtkResliceCursorWidget.ResliceAxesChangedEvent,
                          self._on_cursor_changed)
            w.AddObserver(vtk.vtkResliceCursorWidget.WindowLevelEvent,
                          self._on_cursor_changed)
            self._reslice_wdgts.append(w)

        # Sync W/L sliders with auto-computed values
        self._wl_window.setValue(int(window))
        self._wl_level.setValue(int(centre))

        # Segmentation overlays (each has its own vtkImageReslice kept in sync via cursor)
        if self._seg_image is not None:
            for i in range(3):
                self._add_seg_overlay(i)
            # One observer fires for all 3 overlays whenever the cursor moves
            cursor.AddObserver(vtk.vtkCommand.ModifiedEvent, self._sync_seg_overlays)

        # Orient cameras, render, and initialize interactors
        for i, (ren, plane) in enumerate(zip(self._renderers, _VIEW_PLANES)):
            self._orient_camera(ren, plane, active)
            self._vtk_widgets[i].GetRenderWindow().Render()
            self._vtk_widgets[i].Initialize()

    def _add_seg_overlay(self, view_idx: int) -> None:
        """
        Build a segmentation colour overlay for a single 2-D view.

        The overlay uses its own vtkImageReslice.  Its reslice-axes matrix is
        copied from the primary representation's internal reslice each time the
        cursor moves (see _sync_single_seg_overlay), so the overlay tracks the
        crosshair correctly.
        """
        seg_rs = vtk.vtkImageReslice()
        seg_rs.SetInputData(self._seg_image)
        seg_rs.SetOutputDimensionality(2)
        seg_rs.SetInterpolationModeToNearestNeighbor()
        seg_rs.SetBackgroundLevel(0)
        self._seg_reslices[view_idx] = seg_rs

        lut = vtk.vtkLookupTable()
        lut.SetNumberOfTableValues(2)
        lut.SetRange(0, 1)
        lut.SetTableValue(0, 0, 0, 0, 0)          # label 0 → transparent
        lut.SetTableValue(1, 1, 0.2, 0.2, 0.7)   # label 1 → translucent red
        lut.Build()

        cmap = vtk.vtkImageMapToColors()
        cmap.SetInputConnection(seg_rs.GetOutputPort())
        cmap.SetLookupTable(lut)
        cmap.PassAlphaToOutputOn()

        actor = vtk.vtkImageActor()
        actor.GetMapper().SetInputConnection(cmap.GetOutputPort())
        actor.SetOpacity(self._seg_opacity.value() / 100.0)
        actor.SetVisibility(1 if self._seg_visible.isChecked() else 0)
        self._seg_actors[view_idx] = actor

        self._renderers[view_idx].AddActor(actor)
        self._sync_single_seg_overlay(view_idx)

    def _sync_seg_overlays(self, *_) -> None:
        """Cursor-modified observer — re-sync all 3 seg overlays then render."""
        for i in range(3):
            self._sync_single_seg_overlay(i)
        self._render_all()

    def _sync_single_seg_overlay(self, view_idx: int) -> None:
        """
        Copy the reslice-axes matrix from the primary representation's internal
        vtkImageReslice to the segmentation overlay's vtkImageReslice so that
        the overlay stays registered with the crosshair position.
        """
        seg_rs = self._seg_reslices[view_idx]
        if seg_rs is None:
            return
        try:
            primary_rs = self._reslice_reps[view_idx].GetReslice()
            if primary_rs is not None:
                axes = primary_rs.GetResliceAxes()
                if axes is not None:
                    seg_rs.SetResliceAxes(axes)
        except Exception:
            pass
        seg_rs.Modified()
        seg_rs.Update()

    def _setup_3d_placeholder(self) -> None:
        """
        Initialise the 3-D view immediately with a placeholder text label and
        a trackball interactor.  The real segmentation mesh is added later by
        _on_mesh_built() when MeshBuilderThread completes.
        """
        ren = vtk.vtkRenderer()
        ren.SetBackground(*_VIEW_BG[3])
        self._3d_renderer = ren
        self._renderers.append(ren)

        vw = self._vtk_widgets[3]
        vw.GetRenderWindow().AddRenderer(ren)

        txt = vtk.vtkTextActor()
        txt.SetInput("Building 3D mesh…")
        txt.GetTextProperty().SetColor(0.55, 0.55, 0.55)
        txt.GetTextProperty().SetFontSize(14)
        txt.GetTextProperty().SetJustificationToCentered()
        txt.SetDisplayPosition(120, 60)
        ren.AddActor2D(txt)
        self._3d_placeholder = txt

        # Orientation marker (small axes in corner)
        try:
            axes_actor = vtk.vtkAxesActor()
            om = vtk.vtkOrientationMarkerWidget()
            om.SetOrientationMarker(axes_actor)
            om.SetInteractor(vw)
            om.SetViewport(0.0, 0.0, 0.2, 0.2)
            om.SetEnabled(1)
            om.InteractiveOff()
            self._orient_marker = om
        except Exception:
            pass

        vw.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
        vw.GetRenderWindow().Render()
        vw.Initialize()

    def _on_mesh_built(self, polydata: "vtk.vtkPolyData") -> None:
        """Slot called on main thread when MeshBuilderThread finishes."""
        if self._3d_renderer is None:
            return

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(polydata)
        mapper.ScalarVisibilityOff()

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(1.0, 0.3, 0.3)
        actor.GetProperty().SetOpacity(self._seg_opacity.value() / 100.0 * 0.8)
        actor.SetVisibility(1 if self._seg_visible.isChecked() else 0)
        self._mesh_actor = actor

        if self._3d_placeholder is not None:
            self._3d_renderer.RemoveActor2D(self._3d_placeholder)
            self._3d_placeholder = None

        self._3d_renderer.AddActor(actor)
        self._3d_renderer.ResetCamera()
        self._vtk_widgets[3].GetRenderWindow().Render()

    # ------------------------------------------------------------------
    # Camera helper
    # ------------------------------------------------------------------

    def _orient_camera(self, renderer: "vtk.vtkRenderer",
                        plane: int, image: "vtk.vtkImageData") -> None:
        cam = renderer.GetActiveCamera()
        b   = image.GetBounds()
        cx  = (b[0] + b[1]) / 2
        cy  = (b[2] + b[3]) / 2
        cz  = (b[4] + b[5]) / 2
        ext = max(b[1]-b[0], b[3]-b[2], b[5]-b[4])

        if plane == _AXIAL:
            cam.SetPosition(cx, cy, cz + ext * 2); cam.SetViewUp(0, 1, 0)
        elif plane == _SAGITTAL:
            cam.SetPosition(cx + ext * 2, cy, cz); cam.SetViewUp(0, 0, 1)
        elif plane == _CORONAL:
            cam.SetPosition(cx, cy - ext * 2, cz); cam.SetViewUp(0, 0, 1)

        cam.SetFocalPoint(cx, cy, cz)
        cam.SetParallelProjection(1)
        renderer.ResetCamera()

    # ------------------------------------------------------------------
    # Interaction callbacks
    # ------------------------------------------------------------------

    def _on_cursor_changed(self, _caller, _event) -> None:
        self._render_all()

    def _on_phase_changed(self, phase_key: str) -> None:
        if phase_key not in self._phase_images or phase_key == self._active_phase:
            return
        self._active_phase = phase_key
        img = self._phase_images[phase_key]

        if self._reslice_cursor is not None:
            self._reslice_cursor.SetImage(img)

        sr     = img.GetScalarRange()
        centre = (sr[0] + sr[1]) / 2.0
        window = max(sr[1] - sr[0], 1.0)
        for rep in self._reslice_reps:
            _set_wl(rep, window, centre)
        self._wl_window.setValue(int(window))
        self._wl_level.setValue(int(centre))
        self._render_all()

    def _on_seg_visibility(self, visible: bool) -> None:
        v = 1 if visible else 0
        for actor in self._seg_actors:
            if actor is not None:
                actor.SetVisibility(v)
        if self._mesh_actor is not None:
            self._mesh_actor.SetVisibility(v)
        self._render_all()

    def _on_seg_opacity(self, value: int) -> None:
        opacity = value / 100.0
        for actor in self._seg_actors:
            if actor is not None:
                actor.SetOpacity(opacity)
        if self._mesh_actor is not None:
            self._mesh_actor.GetProperty().SetOpacity(opacity * 0.8)
        self._render_all()

    def _on_wl_changed(self) -> None:
        w = self._wl_window.value()
        l = self._wl_level.value()
        for rep in self._reslice_reps:
            _set_wl(rep, w, l)
        self._render_all()

    def _toggle_crosshairs(self) -> None:
        on = self._btn_crosshair.isChecked()
        self._btn_crosshair.setText("Crosshairs  ON" if on else "Crosshairs  OFF")
        for w in self._reslice_wdgts:
            w.SetEnabled(1 if on else 0)
        self._render_all()

    def _reset_views(self) -> None:
        if not self._phase_images or self._reslice_cursor is None:
            return
        img = self._phase_images[self._active_phase]
        self._reslice_cursor.SetCenter(img.GetCenter())
        for ren, plane in zip(self._renderers[:3], _VIEW_PLANES):
            self._orient_camera(ren, plane, img)
        if self._3d_renderer is not None:
            self._3d_renderer.ResetCamera()
        self._render_all()

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def _render_all(self) -> None:
        for vw in self._vtk_widgets:
            rw = vw.GetRenderWindow()
            if rw:
                rw.Render()

    def _small_label(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet(f"color:{_SUBTEXT}; font-size:11px;")
        return lbl

    def _show_no_vtk(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl = QLabel(
            "VTK is not installed.\n\nInstall with:\n    pip install vtk\n\nThen restart."
        )
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl.setStyleSheet(f"color:{_ERROR}; font-size:14px;")
        lay.addWidget(lbl)
        self.setCentralWidget(w)

    def _apply_stylesheet(self) -> None:
        self.setStyleSheet(f"QMainWindow, QWidget {{ background:{_BG}; color:{_TEXT}; }}")

    @staticmethod
    def _groupbox_style() -> str:
        return f"""
            QGroupBox {{
                background:{_PANEL_BG}; border:1px solid {_BORDER};
                border-radius:6px; margin-top:8px; padding:6px;
                font-size:12px; color:{_SUBTEXT};
            }}
            QGroupBox::title {{
                subcontrol-origin:margin; left:10px; padding:0 4px; color:{_SUBTEXT};
            }}
        """

    @staticmethod
    def _slider_style() -> str:
        return f"""
            QSlider::groove:horizontal {{
                background:{_BORDER}; height:4px; border-radius:2px;
            }}
            QSlider::handle:horizontal {{
                background:{_ACCENT}; width:14px; height:14px;
                margin:-5px 0; border-radius:7px;
            }}
            QSlider::sub-page:horizontal {{
                background:{_ACCENT}; border-radius:2px;
            }}
        """

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def closeEvent(self, event) -> None:
        for attr in ("_loader", "_mesh_builder"):
            t = getattr(self, attr, None)
            if t is not None and t.isRunning():
                t.quit()
                t.wait(2000)
        for vw in self._vtk_widgets:
            vw.Finalize()
        super().closeEvent(event)
