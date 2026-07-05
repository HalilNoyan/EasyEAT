"""
EAT volume computation and scientific report generation.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import SimpleITK as sitk


def compute_eat_volume(
    segmentation_path: str,
    label_value: int = 1,
    log_fn: Optional[Callable[[str], None]] = None,
) -> float:
    """Return EAT volume in ml (3 decimal places)."""
    return compute_eat_metrics(segmentation_path, label_value, log_fn)["volume_ml"]


def compute_eat_metrics(
    segmentation_path: str,
    label_value: int = 1,
    log_fn: Optional[Callable[[str], None]] = None,
) -> dict:
    """
    Compute full EAT metrics from a segmentation NRRD file.

    Returns a dict with keys:
        voxel_count     – int
        spacing_mm      – tuple (x, y, z) in mm
        voxel_volume_mm3 – float
        volume_mm3      – float  (≥ 3 decimal places)
        volume_ml       – float  = volume_cm3  (≥ 3 decimal places)
        label_value     – int
        segmentation_path – str
    """

    def _log(msg: str) -> None:
        if log_fn:
            log_fn(msg)
        else:
            print(msg)

    _log(f"Loading segmentation: {segmentation_path}")

    image   = sitk.ReadImage(segmentation_path)
    spacing = image.GetSpacing()                       # (x, y, z) in mm
    voxel_volume_mm3 = spacing[0] * spacing[1] * spacing[2]

    _log(
        f"Voxel spacing: {spacing[0]:.3f} × {spacing[1]:.3f} × {spacing[2]:.3f} mm  "
        f"→  {voxel_volume_mm3:.4f} mm³/voxel"
    )

    array       = sitk.GetArrayFromImage(image)        # shape (z, y, x)
    voxel_count = int(np.sum(array == label_value))

    volume_mm3 = voxel_count * voxel_volume_mm3        # mm³
    volume_ml  = volume_mm3 / 1000.0                   # ml = cm³

    _log(f"Voxels with label {label_value}: {voxel_count:,}")
    _log(f"EAT Volume: {volume_mm3:.3f} mm³  |  {volume_ml:.3f} ml")

    return {
        "voxel_count":        voxel_count,
        "spacing_mm":         tuple(spacing),
        "voxel_volume_mm3":   round(voxel_volume_mm3, 6),
        "volume_mm3":         round(volume_mm3, 3),
        "volume_ml":          round(volume_ml, 3),
        "label_value":        label_value,
        "segmentation_path":  segmentation_path,
    }


def write_scientific_report(
    metrics: dict,
    case_name: str,
    work_dir: str,
    model_config: dict,
) -> str:
    """
    Write a plain-text scientific report to <work_dir>/<case_name>_EAT_report.txt.

    Returns the absolute path of the written file.
    """
    spacing = metrics["spacing_mm"]
    now     = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")

    fold_raw   = model_config.get("fold", "")
    fold_label = (
        "all folds (ensemble)"
        if len(fold_raw.split()) > 1 or fold_raw == "all"
        else f"fold {fold_raw}"
    )

    lines = [
        "=" * 60,
        "  EasyEAT — Scientific Report",
        "  Ventricular Epicardial Adipose Tissue (vEAT)",
        "=" * 60,
        "",
        f"  Generated      :  {now}",
        f"  Case Name      :  {case_name}",
        "",
        "-" * 60,
        "  Model",
        "-" * 60,
        f"  Dataset        :  {model_config.get('_dataset_name', model_config.get('dataset_id', 'N/A'))}",
        f"  Configuration  :  {model_config.get('configuration', 'N/A')}",
        f"  Folds used     :  {fold_label}",
        "",
        "-" * 60,
        "  Segmentation",
        "-" * 60,
        f"  Label          :  {metrics['label_value']} (EAT)",
        f"  Voxel count    :  {metrics['voxel_count']:,}",
        f"  Voxel size     :  {spacing[0]:.3f} × {spacing[1]:.3f} × {spacing[2]:.3f} mm",
        f"  Voxel volume   :  {metrics['voxel_volume_mm3']:.6f} mm³",
        "",
        "-" * 60,
        "  Volume",
        "-" * 60,
        f"  Volume (mm³)   :  {metrics['volume_mm3']:.3f} mm³",
        f"  Volume (cm³)   :  {metrics['volume_ml']:.3f} cm³",
        f"  Volume (ml)    :  {metrics['volume_ml']:.3f} ml",
        "",
        "-" * 60,
        f"  Segmentation file:",
        f"  {metrics['segmentation_path']}",
        "=" * 60,
        "",
    ]

    os.makedirs(work_dir, exist_ok=True)
    report_path = os.path.join(work_dir, f"{case_name}_EAT_report.txt")
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))

    return report_path
