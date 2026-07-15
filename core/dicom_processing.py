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
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np
import SimpleITK as sitk

# Guards the brief window where the process-wide LC_NUMERIC locale is forced
# to "C" for NRRD writing (see _convert_series). Locale is process-global, not
# thread-local, so concurrent phase conversions must serialize this part.
_locale_write_lock = threading.Lock()


# Maps detected phase key → nnUNet channel suffix
PHASE_TO_CHANNEL: Dict[str, str] = {
    "opp": "_0000",
    "in":  "_0001",
    "fat": "_0002",
    "wat": "_0003",
}

REQUIRED_PHASES = list(PHASE_TO_CHANNEL.keys())


@dataclass
class SeriesInfo:
    """
    Metadata + file list for one DICOM series.

    Used both by the automatic Dixon pipeline and the manual phase-assignment
    UI, so the UI can show literally every series found in a case folder, not
    just the ones the automatic 'dixon' keyword filter would pick up.
    """
    series_uid: str
    description: str
    series_number: Optional[int]
    n_slices: int
    echo_time: Optional[float]
    files: list[str]  # spatially sorted (GDCM series order)

    @property
    def representative_file(self) -> str:
        """Middle slice of the series — used for thumbnail generation."""
        return self.files[len(self.files) // 2]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_thumbnail_array(series: SeriesInfo) -> np.ndarray:
    """
    Build an 8-bit grayscale preview image from the middle slice of *series*,
    at native resolution (the caller resizes for display).

    Reads only the single representative file — not the whole volume — since
    a preview thumbnail doesn't need the reconstructed 3D series. Intended to
    run on a background thread (a full study can have 100+ series); this
    function itself has no GUI/Qt dependency so it stays independently
    testable.

    Normalizes via the 0.5th/99.5th percentile rather than naive min/max,
    which is robust against single hot/dark outlier pixels that would
    otherwise wash out the whole image.
    """
    reader = sitk.ImageFileReader()
    reader.SetFileName(series.representative_file)
    image = reader.Execute()
    arr = sitk.GetArrayFromImage(image).astype("float32")
    arr = np.squeeze(arr)  # some single-slice DICOMs carry a leading dim of 1

    lo, hi = np.percentile(arr, [0.5, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    normalized = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    return (normalized * 255).astype("uint8")


def list_all_series(
    case_path: str,
    log_fn: Optional[Callable[[str], None]] = None,
) -> list[SeriesInfo]:
    """
    Recursively discover every DICOM series under *case_path*, regardless of
    SeriesDescription.

    This is intentionally broader than the automatic Dixon pipeline's 'dixon'
    keyword filter — the manual phase-assignment UI needs to show everything
    the scanner produced, in case that filter would incorrectly exclude a
    relevant series (e.g. a differently-worded protocol).

    Returns SeriesInfo entries sorted by SeriesNumber ascending (series
    without a valid SeriesNumber sort last, in discovery order).
    """

    def _log(msg: str) -> None:
        if log_fn:
            log_fn(msg)
        else:
            print(msg)

    series_map = _discover_series(str(case_path), _log)

    result: list[SeriesInfo] = []
    for sid, (files, desc) in series_map.items():
        series_number = _parse_int(_read_tag(files[0], "0020|0011"))
        echo_time = _parse_float(_read_tag(files[0], "0018|0081"))
        result.append(SeriesInfo(
            series_uid=sid,
            description=desc,
            series_number=series_number,
            n_slices=len(files),
            echo_time=echo_time,
            files=files,
        ))

    result.sort(key=lambda s: (s.series_number is None, s.series_number or 0))
    return result


def auto_detect_phase_mapping(
    all_series: list[SeriesInfo],
    log_fn: Optional[Callable[[str], None]] = None,
) -> Dict[str, SeriesInfo]:
    """
    Resolve each of the four Dixon phases to a SeriesInfo, automatically.

    First filters to series whose SeriesDescription contains 'dixon', then
    resolves each to a phase via text matching (_detect_phase), falling back
    to the fixed acquisition order (opp → in → fat → water, by ascending
    SeriesNumber) for any series text-matching couldn't resolve — see
    _order_series_by_number for exactly when that fallback applies.

    Used both by the automatic pipeline and to pre-fill the manual
    phase-assignment dialog's starting suggestion.

    Raises:
        ValueError: if no series at all matches the 'dixon' keyword filter.
                    (If some do but their phase still can't be determined,
                    this returns a partial/empty mapping instead of raising —
                    the caller reports missing phases itself.)
    """

    def _log(msg: str) -> None:
        if log_fn:
            log_fn(msg)
        else:
            print(msg)

    dixon_series = [s for s in all_series if s.description and "dixon" in s.description.lower()]

    if not dixon_series:
        found_descriptions = ", ".join(
            repr(s.description) for s in all_series if s.description
        ) or "(no SeriesDescription found)"
        raise ValueError(
            "No Dixon series found in the selected folder.\n"
            "Make sure the SeriesDescription (0008|103e) contains the word 'dixon'.\n\n"
            f"Series found: {found_descriptions}\n\n"
            'Alternatively, use "Assign Phases" to map the four channels manually.'
        )

    _log(f"[DICOM] Dixon series detected: {len(dixon_series)}")

    mapping: Dict[str, SeriesInfo] = {}
    undetermined: list[SeriesInfo] = []

    for s in dixon_series:
        phase_key = _detect_phase(s.description)
        if phase_key is None:
            undetermined.append(s)
            continue
        if phase_key in mapping:
            _log(f"[DICOM]   SKIP duplicate phase '{phase_key}': {s.description}")
            continue
        mapping[phase_key] = s

    # Fallback: fixed acquisition order (opp → in → fat → water). Only
    # applied when the number of series left undetermined by text matching
    # exactly equals the number of phase slots still missing; if there's any
    # ambiguity in count, we don't guess.
    missing_phases = [p for p in REQUIRED_PHASES if p not in mapping]
    if undetermined and len(undetermined) == len(missing_phases):
        ordered = _order_series_by_number(undetermined, _log)
        if ordered is not None:
            for s, phase_key in zip(ordered, missing_phases):
                _log(
                    f"[DICOM]   Phase '{phase_key}' assumed from acquisition order "
                    f"(no phase keyword in SeriesDescription): '{s.description}'"
                )
                mapping[phase_key] = s
            undetermined = []

    for s in undetermined:
        _log(f"[DICOM]   SKIP — cannot determine phase for: '{s.description}'")

    return mapping


def extract_dixon_phases(
    case_path: str,
    output_dir: str,
    log_fn: Optional[Callable[[str], None]] = None,
    phase_assignment: Optional[Dict[str, SeriesInfo]] = None,
) -> Dict[str, str]:
    """
    Convert the four Dixon phases for *case_path* to NRRD.

    Args:
        case_path:  Root folder of the patient case (may contain sub-folders).
        output_dir: Destination folder for generated NRRD files.
        log_fn:     Optional callable that receives log strings.
        phase_assignment: Optional explicit phase_key → SeriesInfo mapping
                    (from the manual "Assign Phases" dialog). When given,
                    discovery and automatic phase detection are skipped
                    entirely and exactly these series are converted — this
                    takes the same path to NRRD as the automatic result, just
                    with the mapping supplied instead of computed.

    Returns:
        Dict mapping phase key (e.g. ``"opp"``) → absolute NRRD path.

    Raises:
        ValueError: If no Dixon series are detected (automatic mode only).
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

    if phase_assignment:
        _log(f"[DICOM] Using manual phase assignment ({len(phase_assignment)} phase(s))")
        mapping = phase_assignment
    else:
        _log(f"[DICOM] Scanning: {case_path}")

        all_series = list_all_series(case_path, _log)
        _log(f"[DICOM] Found {len(all_series)} series total")

        if not all_series:
            raise ValueError(
                "No DICOM series could be found in:\n"
                f"{case_path}\n\n"
                "The folder (including all sub-folders) was searched recursively but no "
                "readable DICOM files were found. Please check that this is the correct "
                "patient folder and that it actually contains DICOM files."
            )

        mapping = auto_detect_phase_mapping(all_series, _log)

    # --- Convert all mapped phases concurrently -------------------------------
    # The phases are independent (different series, different output files),
    # so converting them in parallel is safe and meaningfully faster than
    # doing so one at a time.
    to_convert: list[tuple[str, str, list[str], str]] = []  # (phase_key, desc, files, out_path)
    for phase_key, s in mapping.items():
        channel_suffix = PHASE_TO_CHANNEL[phase_key]
        out_name = f"{case_name}{channel_suffix}.nrrd"
        out_path = os.path.join(output_dir, out_name)
        to_convert.append((phase_key, s.description, s.files, out_path))

    if to_convert:
        for _phase_key, desc, files, out_path in to_convert:
            _log(f"[DICOM]   Converting  '{desc}'  →  {os.path.basename(out_path)}  ({len(files)} slices)")

        with ThreadPoolExecutor(max_workers=min(4, len(to_convert))) as pool:
            futures = {
                pool.submit(_convert_series, files, out_path, _log): (desc, out_path)
                for _phase_key, desc, files, out_path in to_convert
            }
            for future in as_completed(futures):
                desc, out_path = futures[future]
                future.result()  # re-raises if _convert_series failed
                _log(f"[DICOM]   Done  '{desc}'  →  {os.path.basename(out_path)}")

    output_files = {phase_key: out_path for phase_key, _desc, _files, out_path in to_convert}

    # --- Report missing phases ---------------------------------------------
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
        if not filenames:
            continue

        # Fast path: standard 128-byte-preamble + "DICM" magic check.
        dicom_files = [f for f in filenames if _is_dicom(os.path.join(dirpath, f))]

        # Fallback: some scanners/PACS export DICOM without the standard
        # preamble. If the fast check found nothing in a non-empty folder,
        # try to actually parse each file as DICOM before giving up on it.
        if not dicom_files:
            dicom_files = [
                f for f in filenames
                if _is_dicom_fallback(os.path.join(dirpath, f))
            ]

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
    # Neither per-slice metadata dictionaries nor private tags are read back
    # after Execute() — the NRRD write only needs pixel data + spatial info —
    # so both are left off to avoid parsing the full (incl. private) DICOM
    # header on every single slice.
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(files)
    try:
        # The expensive part (reading + decoding all slices) runs outside the
        # lock so concurrent phase conversions can actually overlap.
        image = reader.Execute()

        # Enhanced multi-frame DICOM (one file per series, all slices packed
        # as frames inside it — SOPClassUID 1.2.840.10008.5.1.4.1.1.4.1 and
        # similar) comes back from ImageSeriesReader as 4D with a trailing
        # singleton dimension, e.g. size (272, 272, 80, 1). nnUNet's IO only
        # accepts 3D volumes, so collapse that extra axis away here.
        if image.GetDimension() == 4 and image.GetSize()[-1] == 1:
            size = list(image.GetSize())
            size[-1] = 0
            image = sitk.Extract(image, size, [0] * image.GetDimension())

        # Locale is process-wide, not thread-local, so the set/write/restore
        # window below must be serialized across concurrently-converting
        # phases — otherwise one thread's restore could flip the locale back
        # to a comma-decimal one while another thread is still writing.
        with _locale_write_lock:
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


def _order_series_by_number(
    entries: list[SeriesInfo],
    log_fn: Callable[[str], None],
) -> Optional[list[SeriesInfo]]:
    """
    Sort SeriesInfo entries by DICOM SeriesNumber (0020,0011) ascending.

    Returns None — refusing to guess at all — if any entry lacks a valid,
    distinct SeriesNumber, since a partial/uncertain ordering is worse than
    leaving those phases undetermined.
    """
    for s in entries:
        if s.series_number is None:
            log_fn(
                f"[DICOM]   WARNING: series '{s.description}' has no valid SeriesNumber "
                "— cannot use acquisition-order fallback for this case."
            )
            return None

    numbers = [s.series_number for s in entries]
    if len(set(numbers)) != len(numbers):
        log_fn(
            "[DICOM]   WARNING: series have duplicate SeriesNumbers "
            "— cannot use acquisition-order fallback for this case."
        )
        return None

    return sorted(entries, key=lambda s: s.series_number)


def _detect_phase(description: str) -> Optional[str]:
    """
    Return a phase key ('opp', 'in', 'fat', 'wat') from a series description string.
    Matching is case-insensitive and token-based (split on any non-alphanumeric
    character) so that underscore/hyphen/space-separated descriptions such as
    "Dixon_LGE_fat" or "Dixon-LGE-water" are matched correctly — a plain regex
    '\\b' word boundary does not fire between two underscore-joined words,
    since '_' itself counts as a word character.

    Order follows the standard Dixon acquisition order: opp → in → fat → water.
    """
    tokens = [t for t in re.split(r"[^a-z0-9]+", description.lower()) if t]

    # 1. Opposed-phase — checked first to avoid 'opp' being confused with other patterns
    if "opp" in tokens or "opposed" in tokens:
        return "opp"

    # 2. In-phase
    if "in" in tokens:
        return "in"

    # 3. Fat
    if "fat" in tokens or "f" in tokens:
        return "fat"

    # 4. Water
    if "water" in tokens or "w" in tokens:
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


def _parse_int(raw: str) -> Optional[int]:
    try:
        return int(raw.strip())
    except (ValueError, AttributeError):
        return None


def _parse_float(raw: str) -> Optional[float]:
    try:
        return float(raw.strip())
    except (ValueError, AttributeError):
        return None


def _is_dicom(filepath: str) -> bool:
    """Identify DICOM files via the 128-byte preamble + 'DICM' magic."""
    try:
        with open(filepath, "rb") as fh:
            fh.seek(128)
            return fh.read(4) == b"DICM"
    except OSError:
        return False


def _is_dicom_fallback(filepath: str) -> bool:
    """
    Identify DICOM files that lack the standard 128-byte preamble.

    Some scanners/PACS export "raw" DICOM streams without the Part-10
    preamble, which _is_dicom() cannot detect. This is only used as a
    fallback for folders where the fast check found nothing, since actually
    parsing every file is much slower.
    """
    try:
        reader = sitk.ImageFileReader()
        reader.SetFileName(filepath)
        reader.ReadImageInformation()
        return True
    except Exception:
        return False
