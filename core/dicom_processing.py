"""
DICOM processing pipeline for Dixon LGE MRI.

Scans a case folder recursively, identifies Dixon series by SeriesDescription,
detects the four phases (opp / in / fat / water), and converts each to NRRD
using the nnUNet v2 naming convention:
    <case_name>_0000.nrrd  ← opposed-phase
    <case_name>_0001.nrrd  ← in-phase
    <case_name>_0002.nrrd  ← fat
    <case_name>_0003.nrrd  ← water
"""

from __future__ import annotations

import locale
import os
import re
from pathlib import Path
from typing import Callable, Dict, Optional

import SimpleITK as sitk


# Maps detected phase key → nnUNet channel suffix
PHASE_TO_CHANNEL: Dict[str, str] = {
    "opp": "_0000",
    "in":  "_0001",
    "fat": "_0002",
    "wat": "_0003",
}

REQUIRED_PHASES = list(PHASE_TO_CHANNEL.keys())


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_dixon_phases(
    case_path: str,
    output_dir: str,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Dict[str, str]:
    """
    Find all Dixon series in *case_path*, convert each phase to NRRD.

    Args:
        case_path:  Root folder of the patient case (may contain sub-folders).
        output_dir: Destination folder for generated NRRD files.
        log_fn:     Optional callable that receives log strings.

    Returns:
        Dict mapping phase key (e.g. ``"opp"``) → absolute NRRD path.

    Raises:
        ValueError: If no Dixon series are detected.
    """

    def _log(msg: str) -> None:
        if log_fn:
            log_fn(msg)
        else:
            print(msg)

    case_path = str(case_path)
    output_dir = str(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    case_name = Path(case_path).name

    _log(f"[DICOM] Scanning: {case_path}")

    # --- 1. Discover all DICOM series ----------------------------------------
    series_map = _discover_series(case_path, _log)
    _log(f"[DICOM] Found {len(series_map)} series total")

    # --- 2. Filter to Dixon series -------------------------------------------
    dixon_series = {
        sid: (files, desc)
        for sid, (files, desc) in series_map.items()
        if desc and "dixon" in desc.lower()
    }

    if not dixon_series:
        raise ValueError(
            "No Dixon series found in the selected folder.\n"
            "Make sure the SeriesDescription (0008|103e) contains the word 'dixon'."
        )

    _log(f"[DICOM] Dixon series detected: {len(dixon_series)}")

    # --- 3. Map each series to a phase and convert ----------------------------
    output_files: Dict[str, str] = {}

    for sid, (files, desc) in dixon_series.items():
        phase_key = _detect_phase(desc)
        if phase_key is None:
            _log(f"[DICOM]   SKIP — cannot determine phase for: '{desc}'")
            continue

        channel_suffix = PHASE_TO_CHANNEL[phase_key]
        out_name = f"{case_name}{channel_suffix}.nrrd"
        out_path = os.path.join(output_dir, out_name)

        if phase_key in output_files:
            _log(f"[DICOM]   SKIP duplicate phase '{phase_key}': {desc}")
            continue

        _log(f"[DICOM]   Converting  '{desc}'  →  {out_name}  ({len(files)} slices)")
        _convert_series(files, out_path, _log)
        output_files[phase_key] = out_path

    # --- 4. Report missing phases ---------------------------------------------
    missing = [p for p in REQUIRED_PHASES if p not in output_files]
    if missing:
        _log(f"[DICOM] WARNING: Missing phases: {missing}")
    else:
        _log("[DICOM] All four Dixon phases converted successfully.")

    return output_files


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _discover_series(
    root: str,
    log_fn: Callable[[str], None],
) -> Dict[str, tuple]:
    """
    Walk *root* and collect all DICOM series.

    Returns dict: series_uid → (file_list, series_description).
    """
    reader = sitk.ImageSeriesReader()
    series_map: Dict[str, tuple] = {}

    for dirpath, _dirs, filenames in os.walk(root):
        # Only enter folders that contain at least one file that looks like DICOM
        dicom_files = [f for f in filenames if _is_dicom(os.path.join(dirpath, f))]
        if not dicom_files:
            continue

        try:
            series_ids = reader.GetGDCMSeriesIDs(dirpath)
        except Exception as exc:
            log_fn(f"[DICOM]   WARNING: Could not read series IDs in {dirpath}: {exc}")
            continue

        for sid in series_ids:
            if sid in series_map:
                continue
            try:
                files = list(reader.GetGDCMSeriesFileNames(dirpath, sid))
            except Exception:
                files = []
            if not files:
                continue

            desc = _read_tag(files[0], "0008|103e")
            series_map[sid] = (files, desc)

    return series_map


def _convert_series(
    files: list[str],
    output_path: str,
    log_fn: Callable[[str], None],
) -> None:
    """Read DICOM series and write to NRRD with C locale enforced.

    The C locale ensures '.' is used as the decimal separator in the NRRD
    header. Without this, systems configured with a comma-decimal locale
    (German, French, Dutch, …) produce malformed space-direction vectors
    that nnUNet's NRRD parser cannot read.
    """
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(files)
    reader.MetaDataDictionaryArrayUpdateOn()
    reader.LoadPrivateTagsOn()
    try:
        image = reader.Execute()
        # Snapshot the current numeric locale so we can restore it afterward.
        # On Windows, getlocale() may return (None, None) for the default C
        # locale, which cannot be passed back to setlocale() directly — so we
        # fall back to the "C" string in that case.
        old_locale = locale.getlocale(locale.LC_NUMERIC)
        old_locale_str = (
            old_locale[0]      # e.g. "en_US" or "de_DE"
            if old_locale and old_locale[0]
            else "C"           # Windows default / not set
        )
        try:
            locale.setlocale(locale.LC_NUMERIC, "C")
            sitk.WriteImage(image, output_path, useCompression=False)
        finally:
            try:
                locale.setlocale(locale.LC_NUMERIC, old_locale_str)
            except locale.Error:
                pass  # restoration best-effort; "C" locale stays in effect
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Failed to convert series to NRRD: {exc}") from exc


def _detect_phase(description: str) -> Optional[str]:
    """
    Return a phase key ('opp', 'in', 'fat', 'wat') from a series description string.
    Matching is case-insensitive. Order follows the standard Dixon acquisition order:
    opp → in → fat → water.
    """
    d = description.lower()

    # 1. Opposed-phase — checked first to avoid 'opp' being confused with other patterns
    if re.search(r"\bopp(osed)?\b|_opp\b", d):
        return "opp"

    # 2. In-phase
    if re.search(r"\bin[_\-\s]phase\b|[_\s]in[_\s]|[_\s]in$|\bin\b", d):
        return "in"

    # 3. Fat
    if re.search(r"\bfat\b|[_\s]f[_\s]|[_\s]f$", d):
        return "fat"

    # 4. Water
    if re.search(r"\bwater\b|[_\s]w[_\s]|[_\s]w$", d):
        return "wat"

    return None


def _read_tag(dicom_path: str, tag: str) -> str:
    """Read a single metadata tag from a DICOM file."""
    try:
        file_reader = sitk.ImageFileReader()
        file_reader.SetFileName(dicom_path)
        file_reader.LoadPrivateTagsOn()
        file_reader.ReadImageInformation()
        if file_reader.HasMetaDataKey(tag):
            return file_reader.GetMetaData(tag).strip()
    except Exception:
        pass
    return ""


def _is_dicom(filepath: str) -> bool:
    """Identify DICOM files via the 128-byte preamble + 'DICM' magic."""
    try:
        with open(filepath, "rb") as fh:
            fh.seek(128)
            return fh.read(4) == b"DICM"
    except OSError:
        return False
