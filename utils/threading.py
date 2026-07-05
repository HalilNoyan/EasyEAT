"""
QThread-based pipeline worker.

Runs the full EasyEAT pipeline (DICOM extraction → nnUNet inference → volume
computation) in a background thread so the GUI never freezes.

Signals
-------
progress(int)            0–100 overall pipeline progress
status(str)              Short human-readable status string
log_message(str)         One log line (forwarded to the GUI log panel)
result(float, str)       (volume_ml, segmentation_output_dir) on success
error(str)               Error message on failure
"""

from __future__ import annotations

import os
import shutil
from typing import Dict

from PyQt6.QtCore import QThread, pyqtSignal

from core.dicom_processing import extract_dixon_phases
from core.inference import run_nnunet_inference
from core.volume_calc import compute_eat_volume
from core.device_utils import get_best_device, device_display_name


class PipelineWorker(QThread):
    """Runs the full EasyEAT analysis pipeline in a background thread."""

    progress    = pyqtSignal(int)
    status      = pyqtSignal(str)
    log_message = pyqtSignal(str)
    result      = pyqtSignal(float, str)   # (volume_ml, seg_dir)
    error       = pyqtSignal(str)

    def __init__(
        self,
        case_path: str,
        work_dir: str,
        model_config: Dict[str, str],
        phase_assignment: dict | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.case_path        = case_path
        self.work_dir         = work_dir
        self.model_config     = model_config
        self.phase_assignment = phase_assignment

    # ------------------------------------------------------------------
    # QThread entry point
    # ------------------------------------------------------------------

    def run(self) -> None:
        try:
            self._run_pipeline()
        except Exception as exc:
            self.error.emit(str(exc))

    def _run_pipeline(self) -> None:
        nrrd_dir = os.path.join(self.work_dir, "input")
        seg_dir  = os.path.join(self.work_dir, "segmentation")

        # The work directory can be reused across different case folders.
        # Without clearing it first, leftover files from a previous case
        # linger here: nnUNet then sees more "cases" than actually present
        # in this run, and the segmentation-file glob in _on_pipeline_done
        # could even pick up a stale result instead of the one just computed.
        for stale_dir in (nrrd_dir, seg_dir):
            if os.path.isdir(stale_dir):
                shutil.rmtree(stale_dir)

        # ── Step 1: Extract Dixon phases ──────────────────────────────
        self._emit_status("Extracting Dixon phases…", 5)
        phases = extract_dixon_phases(
            self.case_path,
            nrrd_dir,
            log_fn=self.log_message.emit,
            phase_assignment=self.phase_assignment,
        )
        self._emit_status(
            f"Extracted {len(phases)} phase(s): {', '.join(phases.keys())}",
            25,
        )

        # ── Step 2: nnUNet inference ───────────────────────────────────
        device = get_best_device()
        self.log_message.emit(
            f"[Device] Using: {device_display_name(device)}"
        )
        self.model_config["device"] = device
        self._emit_status(f"Running nnUNet inference on {device.upper()}…", 30)

        def _inference_progress(frac: float) -> None:
            # Map 0–1 fraction to the 30–85 range of the overall bar
            pct = 30 + int(frac * 55)
            self.progress.emit(pct)

        run_nnunet_inference(
            input_dir=nrrd_dir,
            output_dir=seg_dir,
            model_config=self.model_config,
            log_fn=self.log_message.emit,
            progress_fn=_inference_progress,
        )
        self._emit_status("Inference complete.", 85)

        # ── Step 3: Compute EAT volume ────────────────────────────────
        self._emit_status("Computing EAT volume…", 90)
        seg_files = [
            f for f in os.listdir(seg_dir)
            if f.endswith(".nrrd") and not f.endswith(".nii.gz")
        ]
        if not seg_files:
            # Also accept .nii.gz (nnUNet default in some configs)
            seg_files = [f for f in os.listdir(seg_dir) if f.endswith(".nii.gz")]
        if not seg_files:
            raise RuntimeError(
                "No segmentation output found in:\n" + seg_dir +
                "\nCheck that nnUNet ran successfully."
            )

        seg_path   = os.path.join(seg_dir, seg_files[0])
        volume_ml  = compute_eat_volume(seg_path, log_fn=self.log_message.emit)

        self._emit_status(f"Done. EAT Volume = {volume_ml:.2f} ml", 100)
        self.result.emit(volume_ml, seg_dir)

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def _emit_status(self, msg: str, progress: int) -> None:
        self.status.emit(msg)
        self.progress.emit(progress)
        self.log_message.emit(f"[Pipeline] {msg}")
