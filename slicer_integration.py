"""
3D Slicer integration for EasyEAT.

Public API
----------
find_slicer_executable()   → str | None   (returns .app bundle path on macOS)
load_config() / save_config(data)
create_slicer_script(nrrd_dir, seg_dir, case_name) → script_path: str
open_in_slicer(nrrd_dir, seg_dir, case_name, ...)  → None  (non-blocking)

macOS notes
-----------
On macOS, Slicer is a .app bundle (directory).  The file dialog returns the bundle
path (/Applications/Slicer.app), not the binary inside it.  We store the bundle
path in config.json and at launch time call:

    open /Applications/Slicer.app --args --python-script /path/to/script.py

This is the correct macOS way to launch a bundled app with command-line arguments.
Calling the internal binary directly (…/Contents/MacOS/Slicer) bypasses code-signing
entitlements and often silently fails on recent macOS versions.
"""

from __future__ import annotations

import glob
import json
import os
import platform
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Optional


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

_CONFIG_PATH = Path(__file__).resolve().parent / "config.json"


def load_config() -> dict:
    try:
        if _CONFIG_PATH.exists():
            return json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


def save_config(data: dict) -> None:
    cfg = load_config()
    cfg.update(data)
    _CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# .app bundle helpers (macOS only)
# ---------------------------------------------------------------------------

def _is_app_bundle(path: str) -> bool:
    """Return True if *path* is a macOS .app bundle directory."""
    return (
        platform.system() == "Darwin"
        and path.rstrip("/").endswith(".app")
        and os.path.isdir(path)
    )


def _bundle_to_executable(bundle: str) -> Optional[str]:
    """
    Given a .app bundle path, return the path of the executable inside it.

    Tries the conventional location first (Contents/MacOS/<AppName>), then
    falls back to scanning the MacOS/ directory for the first executable file.
    Returns None if nothing executable is found.
    """
    macos_dir = os.path.join(bundle.rstrip("/"), "Contents", "MacOS")
    if not os.path.isdir(macos_dir):
        return None

    # Conventional name matches bundle stem (Slicer.app → Slicer)
    stem = Path(bundle).stem   # e.g. "Slicer"
    candidate = os.path.join(macos_dir, stem)
    if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
        return candidate

    # Fallback: first executable in MacOS/
    for name in os.listdir(macos_dir):
        full = os.path.join(macos_dir, name)
        if os.path.isfile(full) and os.access(full, os.X_OK):
            return full

    return None


def _executable_to_bundle(exe: str) -> Optional[str]:
    """
    Walk upward from *exe* to find the enclosing .app bundle directory.
    Returns None if the binary is not inside a .app bundle.
    """
    for parent in Path(exe).parents:
        if parent.name.endswith(".app"):
            return str(parent)
    return None


# ---------------------------------------------------------------------------
# Slicer detection
# ---------------------------------------------------------------------------

def _bundle_version(bundle: str) -> list[int]:
    """Sort key: '3D Slicer 5.13.0 2026-12-13.app' → [5, 13, 0, 2026, 12, 13]."""
    name = Path(bundle).stem.removeprefix("3D ")
    return [int(n) for n in re.findall(r"\d+", name)]


def find_slicer_executable() -> Optional[str]:
    """
    Search common install locations for 3D Slicer.

    On macOS returns the .app bundle path (used with 'open').
    On Windows/Linux returns the direct executable path.
    Returns None if Slicer is not found.
    """
    system = platform.system()

    if system == "Darwin":
        # Newer releases install as "3D Slicer <version> <date>.app" instead of
        # "Slicer.app", so match both names. Of several versions, take the newest.
        bundles: list[str] = ["/Applications/Slicer.app"]
        versioned = (
            glob.glob("/Applications/Slicer*.app")
            + glob.glob("/Applications/3D Slicer*.app")
        )
        bundles.extend(sorted(versioned, key=_bundle_version, reverse=True))
        for b in bundles:
            if os.path.isdir(b) and _bundle_to_executable(b):
                return b          # return the .app bundle path
        return None

    if system == "Windows":
        candidates: list[str] = []
        for base in (r"C:\Program Files", r"C:\Program Files (x86)"):
            candidates.extend(glob.glob(os.path.join(base, "Slicer*", "Slicer.exe")))
        for c in candidates:
            if os.path.isfile(c) and os.access(c, os.X_OK):
                return c
        return None

    # Linux
    import shutil
    candidates = []
    which = shutil.which("Slicer")
    if which:
        candidates.append(which)
    candidates += ["/usr/bin/Slicer"]
    candidates += glob.glob(os.path.expanduser("~/Slicer*/Slicer"))
    candidates += glob.glob("/opt/Slicer*/Slicer")
    for c in candidates:
        if os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def _resolve_slicer_path(override: Optional[str] = None) -> Optional[str]:
    """
    Return a usable Slicer path (bundle on macOS, exe elsewhere).
    Priority: override → config.json → filesystem search.
    Validates that whatever is returned actually exists.
    """
    for candidate in (override, load_config().get("slicer_path"), find_slicer_executable()):
        if not candidate:
            continue
        # Accept .app bundle (macOS) or a plain executable file
        if _is_app_bundle(candidate) and _bundle_to_executable(candidate):
            return candidate
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


# ---------------------------------------------------------------------------
# Validation helper exposed to the GUI (used for the status label)
# ---------------------------------------------------------------------------

def slicer_display_name(path: str) -> str:
    """Return a short human-readable name for the found Slicer path."""
    return Path(path.rstrip("/")).name   # e.g. "Slicer.app" or "Slicer.exe"


# ---------------------------------------------------------------------------
# Startup script generation
# ---------------------------------------------------------------------------

def create_slicer_script(nrrd_dir: str, seg_dir: str, case_name: str) -> str:
    """
    Write a temporary Python script that Slicer executes on launch.

    The script loads all 4 Dixon phase volumes, the EAT segmentation,
    switches to 4-Up layout, sets Water as the background, and enables
    the segmentation overlay at 50 % opacity.

    Returns the absolute path of the generated .py file.
    """
    script = f"""\
# Auto-generated by EasyEAT — do not edit manually.
import glob, os, slicer

nrrd_dir  = {repr(nrrd_dir)}
seg_dir   = {repr(seg_dir)}
case_name = {repr(case_name)}

PHASES = [
    ("_0000", "Opposed-phase"),
    ("_0001", "In-phase"),
    ("_0002", "Fat"),
    ("_0003", "Water"),
]

# ── Load phase volumes ────────────────────────────────────────────────────────
volume_nodes = {{}}
for suffix, label in PHASES:
    hits = glob.glob(os.path.join(nrrd_dir, f"*{{suffix}}.nrrd"))
    if hits:
        node = slicer.util.loadVolume(hits[0])
        node.SetName(f"{{case_name}}_{{label}}")
        volume_nodes[suffix] = node
        print(f"[EasyEAT] Loaded {{label}}: {{hits[0]}}")
    else:
        print(f"[EasyEAT] WARNING: {{label}} ({{suffix}}) not found in {{nrrd_dir}}")

# ── Load EAT segmentation ─────────────────────────────────────────────────────
seg_hits = (
    glob.glob(os.path.join(seg_dir, "*.nrrd")) or
    glob.glob(os.path.join(seg_dir, "*.nii.gz"))
)
seg_node = None
if seg_hits:
    seg_node = slicer.util.loadSegmentation(seg_hits[0])
    # Deliberately NOT renamed: loadSegmentation() associates the node with a
    # storage node pointing at seg_hits[0]. Renaming the node here made
    # Slicer's Save dialog suggest a filename derived from the new name
    # instead of the original path — so a user clicking "Save" wrote a
    # SECOND file instead of overwriting the original in place, which
    # EasyEAT's auto-refresh (watching the original path) never saw.
    print(f"[EasyEAT] Loaded segmentation: {{seg_hits[0]}}")
else:
    print(f"[EasyEAT] WARNING: no segmentation file found in {{seg_dir}}")

# ── 4-Up layout (3 slice views + 3-D) ────────────────────────────────────────
slicer.app.layoutManager().setLayout(3)   # 3 = SlicerLayoutFourUpView

# ── Background: Water (_0003) or first available phase ───────────────────────
bg_node = volume_nodes.get("_0003") or next(iter(volume_nodes.values()), None)
if bg_node:
    for color in ("Red", "Green", "Yellow"):
        try:
            logic     = slicer.app.layoutManager().sliceWidget(color).sliceLogic()
            composite = logic.GetSliceCompositeNode()
            composite.SetBackgroundVolumeID(bg_node.GetID())
        except Exception as exc:
            print(f"[EasyEAT] Could not set background in {{color}} view: {{exc}}")

# ── Segmentation overlay ──────────────────────────────────────────────────────
if seg_node:
    disp = seg_node.GetDisplayNode()
    if disp:
        disp.SetVisibility(True)
        disp.SetOpacity(0.5)
    try:
        seg_node.CreateClosedSurfaceRepresentation()
    except Exception:
        pass

slicer.util.resetSliceViews()
print("[EasyEAT] Slicer setup complete.")
"""

    fd, script_path = tempfile.mkstemp(prefix="easyeat_slicer_", suffix=".py")
    os.close(fd)
    with open(script_path, "w", encoding="utf-8") as fh:
        fh.write(script)
    return script_path


# ---------------------------------------------------------------------------
# Launch
# ---------------------------------------------------------------------------

def _launch(slicer_ref: str, script_path: str) -> None:
    """
    Start Slicer non-blocking with the given startup script.

    macOS  — uses 'open <App.app> --args --python-script <script>'
             This is the only reliable way to launch a signed .app bundle
             with arguments; calling the internal binary directly is blocked
             by Gatekeeper on recent macOS versions.

    Windows/Linux — calls the executable directly.
    """
    if platform.system() == "Darwin":
        # slicer_ref may be the .app bundle OR the binary inside it.
        # Normalise to the .app bundle for 'open'.
        bundle = (
            slicer_ref
            if _is_app_bundle(slicer_ref)
            else (_executable_to_bundle(slicer_ref) or slicer_ref)
        )
        cmd = ["open", bundle, "--args", "--python-script", script_path]
    else:
        cmd = [slicer_ref, "--python-script", script_path]

    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

class SlicerNotFoundError(RuntimeError):
    """Raised when no Slicer executable / bundle can be located."""


def open_in_slicer(
    nrrd_dir: str,
    seg_dir: str,
    case_name: str,
    slicer_path: Optional[str] = None,
    log_fn: Optional[Callable[[str], None]] = None,
) -> None:
    """
    Launch 3D Slicer and auto-load all EasyEAT volumes + segmentation.

    Parameters
    ----------
    nrrd_dir    : folder with the 4 Dixon phase NRRDs
    seg_dir     : folder with the nnUNet segmentation output
    case_name   : patient identifier (used as node-name prefix in Slicer)
    slicer_path : explicit Slicer path to use (overrides config + auto-detect)
    log_fn      : optional callable for status messages

    Raises
    ------
    FileNotFoundError   — input files not found (pipeline not run yet)
    SlicerNotFoundError — Slicer not installed / not located
    RuntimeError        — OS-level launch failure
    """
    def _log(msg: str) -> None:
        (log_fn or print)(msg)

    # Validate phase files
    if not glob.glob(os.path.join(nrrd_dir, "*.nrrd")):
        raise FileNotFoundError(
            f"No NRRD phase files found in:\n{nrrd_dir}\n\n"
            "Run the AI pipeline first."
        )

    # Validate segmentation
    if not (
        glob.glob(os.path.join(seg_dir, "*.nrrd")) or
        glob.glob(os.path.join(seg_dir, "*.nii.gz"))
    ):
        raise FileNotFoundError(
            f"No segmentation file found in:\n{seg_dir}\n\n"
            "Run the AI pipeline first."
        )

    # Resolve Slicer
    slicer_ref = _resolve_slicer_path(slicer_path)
    if not slicer_ref:
        raise SlicerNotFoundError(
            "3D Slicer not found.\n\n"
            "Install it from  www.slicer.org  or use\n"
            "'Set Slicer Path' to locate it manually."
        )

    _log(f"[Slicer] Found: {slicer_ref}")

    script_path = create_slicer_script(nrrd_dir, seg_dir, case_name)
    _log(f"[Slicer] Script: {script_path}")
    _log("[Slicer] Launching — Slicer may take 15–30 s to open…")

    try:
        _launch(slicer_ref, script_path)
    except OSError as exc:
        raise RuntimeError(f"Failed to launch Slicer:\n{exc}") from exc
