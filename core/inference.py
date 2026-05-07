"""
nnUNet v2 inference integration.

Calls nnUNetv2_predict as a subprocess, sets the required environment variables,
and streams stdout/stderr live to the GUI log.
"""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Callable, Dict, Optional


def run_nnunet_inference(
    input_dir: str,
    output_dir: str,
    model_config: Dict[str, str],
    log_fn: Optional[Callable[[str], None]] = None,
    progress_fn: Optional[Callable[[float], None]] = None,
) -> None:
    """
    Execute nnUNetv2_predict with the supplied configuration.

    Args:
        input_dir:    Folder containing *_0000.nrrd … *_0003.nrrd files.
        output_dir:   Destination folder for the predicted segmentation.
        model_config: Dict with keys:
                        dataset_id          – e.g. "001"
                        configuration       – e.g. "3d_fullres"
                        fold                – e.g. "0" or "all"
                        nnunet_results      – path to nnUNet_results folder
                        nnunet_raw          – (optional) path, defaults to <results>/raw
                        nnunet_preprocessed – (optional) path, defaults to <results>/preprocessed
        log_fn:       Callable that receives log strings (called per output line).
        progress_fn:  Callable(float 0–1) called when a progress percentage is parsed.

    Raises:
        RuntimeError: If nnUNetv2_predict exits with a non-zero return code.
    """

    def _log(msg: str) -> None:
        if log_fn:
            log_fn(msg)
        else:
            print(msg)

    os.makedirs(output_dir, exist_ok=True)

    # -- Resolve config values -------------------------------------------------
    dataset_id    = model_config.get("dataset_id", "001")
    configuration = model_config.get("configuration", "3d_fullres")
    fold          = model_config.get("fold", "0")
    results_root  = model_config.get("nnunet_results", "")

    if not results_root:
        raise ValueError(
            "model_config['nnunet_results'] must be set to the nnUNet_results directory."
        )

    nnunet_raw          = model_config.get("nnunet_raw",
                                           os.path.join(results_root, "raw"))
    nnunet_preprocessed = model_config.get("nnunet_preprocessed",
                                           os.path.join(results_root, "preprocessed"))

    # nnUNet v2 imports paths.py at startup which reads these env vars. The
    # variables must point to existing directories even though nnUNetv2_predict
    # never reads files from them — only nnUNet_results is actually used.
    os.makedirs(nnunet_raw, exist_ok=True)
    os.makedirs(nnunet_preprocessed, exist_ok=True)

    # -- Auto-detect best compute device --------------------------------------
    device = model_config.get("device") or _detect_device()

    # -- Build command ---------------------------------------------------------
    cmd = _build_command(
        input_dir, output_dir, dataset_id, configuration, fold, device
    )

    # -- Environment -----------------------------------------------------------
    env = os.environ.copy()
    env["nnUNet_results"]      = results_root
    env["nnUNet_raw"]          = nnunet_raw
    env["nnUNet_preprocessed"] = nnunet_preprocessed

    _log(f"[Inference] Device:  {device.upper()}")
    _log(f"[Inference] Command: {' '.join(cmd)}")
    _log(f"[Inference] nnUNet_results: {results_root}")
    _log(f"[Inference] Input:  {input_dir}")
    _log(f"[Inference] Output: {output_dir}")

    # -- Launch process --------------------------------------------------------
    # CREATE_NO_WINDOW suppresses the console window that would otherwise flash
    # open on Windows when a subprocess is spawned from a GUI application.
    extra = {}
    if sys.platform == "win32":
        extra["creationflags"] = subprocess.CREATE_NO_WINDOW

    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,      # merge stderr into stdout
            text=True,
            encoding="utf-8",
            errors="replace",              # never crash on non-UTF-8 console output
            env=env,
            bufsize=1,
            **extra,
        )
    except FileNotFoundError:
        raise RuntimeError(
            "nnUNetv2_predict could not be launched.\n\n"
            f"Interpreter: {sys.executable}\n"
            "Run the launcher script (launch.command / launch.bat) to install dependencies."
        )

    # -- Stream output ---------------------------------------------------------
    for line in process.stdout:
        line = line.rstrip("\n\r")
        if not line:
            continue
        _log(line)

        # Parse progress percentage if present (nnUNet prints "XX%")
        if progress_fn:
            pct = _parse_progress(line)
            if pct is not None:
                progress_fn(pct / 100.0)

    process.wait()

    if process.returncode != 0:
        raise RuntimeError(
            f"nnUNetv2_predict exited with code {process.returncode}.\n"
            "Check the log above for details."
        )

    _log("[Inference] Inference completed successfully.")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_nnunet_executable() -> str:
    """
    Locate nnUNetv2_predict relative to the running Python interpreter.

    When the app is launched via a GUI (double-click) or from an IDE, the
    virtual-environment bin/ directory is not on PATH, so a bare
    'nnUNetv2_predict' call fails with FileNotFoundError even though the
    package is installed. Resolving via sys.executable always finds the right
    script regardless of how the app was started.
    """
    import shutil

    exe_name = "nnUNetv2_predict.exe" if sys.platform == "win32" else "nnUNetv2_predict"

    # 1. Same directory as the current Python interpreter (venv/bin or venv/Scripts)
    candidate = os.path.join(os.path.dirname(sys.executable), exe_name)
    if os.path.isfile(candidate):
        return candidate

    # 2. Anywhere on PATH (works when running from a terminal with the venv active)
    found = shutil.which(exe_name)
    if found:
        return found

    raise RuntimeError(
        "nnUNetv2_predict not found.\n\n"
        "Make sure nnUNet v2 is installed in the same environment as the app:\n"
        f"  {sys.executable} -m pip install nnunetv2"
    )


def _build_command(
    input_dir: str,
    output_dir: str,
    dataset_id: str,
    configuration: str,
    fold: str,
    device: str = "cpu",
) -> list[str]:
    """
    Build the nnUNetv2_predict command list.

    fold:   omitted entirely → nnUNet defaults to folds (0,1,2,3,4) and ensembles
            "all"           → -f all  (only when a fold_all/ checkpoint exists)
            "0"             → -f 0   (single specific fold)
    device: "cuda" → flag omitted  (nnUNet default; works on all platforms)
            "mps"  → -device mps   (Apple Silicon only)
            "cpu"  → -device cpu
    """
    executable = _resolve_nnunet_executable()

    cmd = [
        executable,
        "-i", input_dir,
        "-o", output_dir,
        "-d", dataset_id,
        "-c", configuration,
    ]

    # Only pass -f when a specific fold or fold_all is requested.
    # Omitting -f lets nnUNet use its built-in default (all folds 0-4).
    fold_str = (fold.strip() if fold else "")
    if fold_str and fold_str != "0 1 2 3 4":
        cmd += ["-f", *fold_str.split()]

    # Only pass -device for non-default devices.
    # cuda is nnUNet's default — passing it explicitly is fine but redundant.
    # mps must be explicit (Mac only). cpu must be explicit (no GPU).
    # Omitting on cuda avoids passing an Apple-only flag on Windows.
    if device in ("mps", "cpu"):
        cmd += ["-device", device]

    return cmd


def _detect_device() -> str:
    """Auto-detect the best available compute device."""
    try:
        from core.device_utils import get_best_device
        return get_best_device()
    except Exception:
        return "cpu"


def _parse_progress(line: str) -> Optional[float]:
    """
    Try to extract a numeric progress percentage from a log line.
    nnUNet typically prints lines like: 'predict_from_folder... 45%'
    """
    import re
    match = re.search(r"(\d+(?:\.\d+)?)\s*%", line)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            pass
    return None
