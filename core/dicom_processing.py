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

import io
import locale
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Callable, Dict, Optional

import numpy as np
import SimpleITK as sitk
from pydicom import Dataset
from pydicom.filereader import read_partial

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
    files: list[str]  # spatially sorted, unless slice_order_known is False
    slice_order_known: bool = True  # False → GDCM must sort before converting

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

    result = _discover_series(str(case_path), _log)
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
        files = s.files if s.slice_order_known else _gdcm_slice_order(s, _log)
        to_convert.append((phase_key, s.description, files, out_path))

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
                try:
                    future.result()  # re-raises if _convert_series failed
                except Exception as exc:
                    raise RuntimeError(
                        f"Could not convert '{desc}' — one of its DICOM files may be "
                        f"damaged or incomplete.\n\n{exc}"
                    ) from exc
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

# Header tags needed to group, name and sort the files of a case folder. They
# all sit near the start of a DICOM file, so the scan stops reading there —
# before the per-frame headers and pixel data that make up almost the entire
# file size.
_TAG_SOP_CLASS = 0x00080016
_TAG_DESCRIPTION = 0x0008103E
_TAG_ECHO_TIME = 0x00180081
_TAG_SERIES_UID = 0x0020000E
_TAG_SERIES_NUMBER = 0x00200011
_TAG_INSTANCE_NUMBER = 0x00200013
_TAG_POSITION = 0x00200032
_TAG_ORIENTATION = 0x00200037
_TAG_ROWS = 0x00280010  # last one; only images have it (not reports, PDFs, …)
_HEADER_TAGS = [
    _TAG_SOP_CLASS, _TAG_DESCRIPTION, _TAG_ECHO_TIME, _TAG_SERIES_UID,
    _TAG_SERIES_NUMBER, _TAG_INSTANCE_NUMBER, _TAG_POSITION, _TAG_ORIENTATION,
    _TAG_ROWS,
]
_MR_IMAGE_STORAGE = "1.2.840.10008.5.1.4.1.1.4"  # classic MR, one slice per file
_MR_SPECTROSCOPY_STORAGE = "1.2.840.10008.5.1.4.1.1.4.2"  # has rows, but no image

# How much of each file the scan reads. All _HEADER_TAGS normally fit into a
# fraction of this; if not, _read_header() continues in the file itself.
_START_BYTES = 32 * 1024


@dataclass
class _FileHeader:
    """The few header values the scan needs from one DICOM image file."""
    path: str
    sop_class: str
    series_uid: str
    description: str
    series_number: Optional[int]
    instance_number: Optional[int]
    echo_time: Optional[float]
    position: Optional[np.ndarray]     # ImagePositionPatient (3 values)
    orientation: Optional[np.ndarray]  # ImageOrientationPatient (6 values)


def _discover_series(
    root: str,
    log_fn: Callable[[str], None],
) -> list[SeriesInfo]:
    """
    Walk *root* and collect all DICOM image series.

    Every file is opened once and only its first kilobytes are read. Which
    series a file belongs to is stored nowhere but in its own header — folders
    and file names are not reliable for that — so no file is skipped, and the
    scan does not stop early once four phases were found.
    """
    started = time.perf_counter()
    paths = [
        os.path.join(dirpath, name)
        for dirpath, _dirs, filenames in os.walk(root)
        for name in filenames
    ]

    unreadable = 0
    folders: Dict[str, Dict[str, list[_FileHeader]]] = {}  # folder → uid → files

    # Reading is waiting for the disk, so it runs in parallel. Parsing is pure
    # Python and would only be slowed down by threads. Batches limit memory.
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i in range(0, len(paths), 512):
            batch = paths[i:i + 512]
            for path, start in zip(batch, pool.map(_read_start, batch)):
                try:
                    header = _read_header(path, start)
                except Exception:
                    unreadable += 1
                    continue
                if header is not None:
                    by_uid = folders.setdefault(os.path.dirname(path), {})
                    by_uid.setdefault(header.series_uid, []).append(header)

    found: Dict[str, SeriesInfo] = {}
    repeated = 0
    for by_uid in folders.values():
        for uid in sorted(by_uid):
            if uid in found:
                repeated += 1
            else:
                found[uid] = _build_series(uid, by_uid[uid], log_fn)

    log_fn(f"[DICOM] Checked {len(paths)} files in {time.perf_counter() - started:.1f} s")
    if unreadable:
        log_fn(f"[DICOM]   WARNING: {unreadable} file(s) could not be read and were skipped")
    if repeated:
        log_fn(
            f"[DICOM]   WARNING: {repeated} series occur in more than one folder — "
            "only the files in the first folder are used"
        )
    return list(found.values())


def _build_series(
    uid: str,
    headers: list[_FileHeader],
    log_fn: Callable[[str], None],
) -> SeriesInfo:
    """Combine the files of one series into a SeriesInfo."""
    ordered = _sort_by_position(headers)
    order_known = ordered is not None
    if ordered is None:
        ordered = sorted(headers, key=lambda h: (h.instance_number or 0, h.path))

    # DICOM requires the description to be identical in all files of a series.
    descriptions = sorted({h.description for h in headers})
    if len(descriptions) > 1:
        log_fn(
            f"[DICOM]   WARNING: files of one series carry different descriptions "
            f"{descriptions} — using '{ordered[0].description}'"
        )

    first = ordered[0]
    return SeriesInfo(
        series_uid=uid,
        description=first.description,
        series_number=first.series_number,
        n_slices=len(ordered),
        echo_time=first.echo_time,
        files=[h.path for h in ordered],
        slice_order_known=order_known,
    )


def _sort_by_position(headers: list[_FileHeader]) -> Optional[list[_FileHeader]]:
    """
    Sort the files of one series along the slice normal, as GDCM does.

    Returns None if the headers leave any doubt about the order (missing or
    repeated positions, differing orientations, anything but classic MR
    images). Such a series is left to GDCM itself, see _gdcm_slice_order().
    """
    if len(headers) == 1:
        return list(headers)
    if any(
        h.sop_class != _MR_IMAGE_STORAGE or h.position is None or h.orientation is None
        for h in headers
    ):
        return None

    orientation = headers[0].orientation
    if any(np.abs(h.orientation - orientation).max() > 1e-4 for h in headers):
        return None
    normal = np.cross(orientation[:3], orientation[3:])
    if abs(np.linalg.norm(normal) - 1.0) > 1e-3:
        return None

    distances = np.array([h.position for h in headers]) @ normal
    order = np.argsort(distances, kind="stable")
    if np.diff(distances[order]).min() < 1e-3:  # mm
        return None
    return [headers[i] for i in order]


def _gdcm_slice_order(series: SeriesInfo, log_fn: Callable[[str], None]) -> list[str]:
    """
    Let GDCM sort a series whose slice order the scan could not determine.

    Slow, because GDCM reads the whole folder for this — hence only done for
    series that are actually converted.
    """
    log_fn(f"[DICOM]   Slice order of '{series.description}' is ambiguous — sorting with GDCM")
    folder = os.path.dirname(series.files[0])
    files = list(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(folder, series.series_uid))
    if len(files) != len(series.files):
        raise RuntimeError(
            f"GDCM could only read {len(files)} of {len(series.files)} files of "
            f"'{series.description}' — the others may be damaged or incomplete."
        )
    return files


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


def _read_start(path: str) -> Optional[bytes]:
    """Read the first bytes of a file; None if that fails."""
    try:
        with open(path, "rb", buffering=0) as fh:
            return fh.read(_START_BYTES)
    except OSError:
        return None


def _looks_like_dicom(start: bytes) -> bool:
    """
    Same rule as ITK's DICOM reader: 'DICM' after the 128-byte preamble or at
    the very start or — some scanners/PACS export without preamble — a first
    element from group 0002 or 0008. DICOMDIR index files are left out.
    """
    if b"1.2.840.10008.1.3.10" in start[:512]:
        return False
    return b"DICM" in (start[128:132], start[:4]) or start[:2] in (b"\x02\x00", b"\x08\x00")


def _read_header(path: str, start: Optional[bytes]) -> Optional[_FileHeader]:
    """
    Get the header values of one file from its first bytes.

    Returns None for anything that is not a DICOM image. Raises if the file
    cannot be read, or is DICOM but neither pydicom nor GDCM can parse it.
    """
    if start is None:
        raise OSError(f"Cannot read {path}")
    if not _looks_like_dicom(start):
        return None

    try:
        ds = _parse_tags(io.BytesIO(start))
    except Exception:  # header longer than _START_BYTES, or damaged
        try:
            with open(path, "rb") as fh:
                ds = _parse_tags(fh)
        except Exception:
            return _read_header_gdcm(path)

    def raw(tag: int) -> str:
        # Text exactly as stored: pydicom's own number types reject slightly
        # malformed values, which must not make a whole file unreadable.
        value = getattr(ds.get_item(tag), "value", None)
        return value.decode("latin-1").strip(" \0") if isinstance(value, bytes) else ""

    sop_class = raw(_TAG_SOP_CLASS)
    if _TAG_ROWS not in ds or sop_class == _MR_SPECTROSCOPY_STORAGE:
        return None

    description = ds.get("SeriesDescription") or ""
    if not isinstance(description, str):  # a backslash makes it multi-valued
        description = "\\".join(description)
    return _make_header(
        path, sop_class, raw(_TAG_SERIES_UID), description,
        raw(_TAG_SERIES_NUMBER), raw(_TAG_INSTANCE_NUMBER), raw(_TAG_ECHO_TIME),
        raw(_TAG_POSITION), raw(_TAG_ORIENTATION),
    )


def _parse_tags(fh: BinaryIO) -> Dataset:
    """
    Parse _HEADER_TAGS and stop right after the last one.

    Raises EOFError if the data ends before that point.
    """
    past_last_tag = False

    def stop_when(tag: int, _vr: Optional[str], _length: int) -> bool:
        nonlocal past_last_tag
        past_last_tag = int(tag) > _TAG_ROWS
        return past_last_tag

    ds = read_partial(fh, stop_when=stop_when, force=True, specific_tags=_HEADER_TAGS)
    if not past_last_tag:
        raise EOFError("DICOM header is cut off")
    return ds


def _read_header_gdcm(path: str) -> _FileHeader:
    """Read the same tags via SimpleITK/GDCM; raises if that fails as well."""
    reader = sitk.ImageFileReader()
    reader.SetImageIO("GDCMImageIO")
    reader.SetFileName(path)
    reader.ReadImageInformation()

    def raw(tag: str) -> str:
        return reader.GetMetaData(tag).strip() if reader.HasMetaDataKey(tag) else ""

    return _make_header(
        path, raw("0008|0016"), raw("0020|000e"), raw("0008|103e"),
        raw("0020|0011"), raw("0020|0013"), raw("0018|0081"),
        raw("0020|0032"), raw("0020|0037"),
    )


def _make_header(
    path: str, sop_class: str, uid: str, description: str, series_number: str,
    instance_number: str, echo_time: str, position: str, orientation: str,
) -> _FileHeader:
    uid = re.sub(r"[^0-9A-Za-z.]", "", uid)  # GDCM's spelling of the UID
    if not uid:
        raise ValueError(f"No SeriesInstanceUID in {path}")
    return _FileHeader(
        path=path,
        sop_class=sop_class,
        series_uid=uid,
        description=description.strip(),
        series_number=_parse_int(series_number),
        instance_number=_parse_int(instance_number),
        echo_time=_parse_float(echo_time),
        position=_parse_vector(position, 3),
        orientation=_parse_vector(orientation, 6),
    )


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


def _parse_vector(raw: str, length: int) -> Optional[np.ndarray]:
    """Parse a multi-valued decimal string such as '-120.5\\-98\\34.2'."""
    try:
        values = np.array([float(v) for v in raw.split("\\")])
    except ValueError:
        return None
    return values if len(values) == length and np.isfinite(values).all() else None
