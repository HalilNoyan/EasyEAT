"""
nnUNet v2 inference integration.

Calls nnUNetPredictor directly (in-process, via the same Python API that
nnUNetv2_predict itself wraps) instead of spawning nnUNetv2_predict as a
subprocess. This removes the PATH/executable-resolution problem entirely
("nnUNetv2_predict could not be launched") since no external executable is
looked up.

All parameters mirror nnUNetv2_predict's own CLI defaults exactly so the
produced segmentation is unaffected by this change:
  tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
  perform_everything_on_device=True (nnUNetPredictor itself downgrades this
  to False for non-CUDA devices), checkpoint_name='checkpoint_final.pth',
  num_processes_preprocessing/export=3 (overridable via the nnUNet_npp /
  nnUNet_nps env vars, same as the CLI).
"""

from __future__ import annotations

import contextlib
import multiprocessing
import os
from typing import Callable, Dict, Optional


def run_nnunet_inference(
    input_dir: str,
    output_dir: str,
    model_config: Dict[str, str],
    log_fn: Optional[Callable[[str], None]] = None,
    progress_fn: Optional[Callable[[float], None]] = None,
) -> None:
    """
    Run nnUNet v2 inference via the Python API.

    Args:
        input_dir:    Folder containing *_0000.nrrd … *_0003.nrrd files.
        output_dir:   Destination folder for the predicted segmentation.
        model_config: Dict with keys:
                        dataset_id          – e.g. "001"
                        _dataset_name       – e.g. "Dataset001_EAT"
                        _trainer_dir        – e.g. "nnUNetTrainer__nnUNetPlans__3d_fullres"
                        configuration       – e.g. "3d_fullres"
                        fold                – e.g. "0" or "0 1 2 3 4" or "all"
                        nnunet_results      – path to nnUNet_results folder
                        nnunet_raw          – (optional) path, defaults to <results>/raw
                        nnunet_preprocessed – (optional) path, defaults to <results>/preprocessed
        log_fn:       Callable that receives log strings (called per output line).
        progress_fn:  Callable(float 0–1) called once at start and once on completion.

    Raises:
        RuntimeError: If inference fails.
    """

    def _log(msg: str) -> None:
        if log_fn:
            log_fn(msg)
        else:
            print(msg)

    os.makedirs(output_dir, exist_ok=True)

    # -- Resolve config values -------------------------------------------------
    results_root  = model_config.get("nnunet_results", "")
    dataset_name  = model_config.get("_dataset_name", "")
    trainer_dir   = model_config.get("_trainer_dir", "")

    if not results_root:
        raise ValueError(
            "model_config['nnunet_results'] must be set to the nnUNet_results directory."
        )
    if not dataset_name or not trainer_dir:
        raise ValueError(
            "model_config must include '_dataset_name' and '_trainer_dir' "
            "(as produced by core.model_detection.find_model / list_models)."
        )

    nnunet_raw          = model_config.get("nnunet_raw",
                                           os.path.join(results_root, "raw"))
    nnunet_preprocessed = model_config.get("nnunet_preprocessed",
                                           os.path.join(results_root, "preprocessed"))

    # nnUNet v2 imports paths.py at startup which reads these env vars. The
    # variables must point to existing directories even though inference
    # never reads files from them — only nnUNet_results is actually used.
    os.makedirs(nnunet_raw, exist_ok=True)
    os.makedirs(nnunet_preprocessed, exist_ok=True)

    os.environ["nnUNet_results"]      = results_root
    os.environ["nnUNet_raw"]          = nnunet_raw
    os.environ["nnUNet_preprocessed"] = nnunet_preprocessed

    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    # -- Auto-detect best compute device --------------------------------------
    device_str = model_config.get("device") or _detect_device()
    device = torch.device(device_str)

    # Mirrors nnUNetv2_predict's own per-device thread tuning. Guarded with
    # try/except because set_num_interop_threads may only be called once per
    # process — a second pipeline run in the same GUI session must not crash.
    try:
        if device_str == "cpu":
            torch.set_num_threads(multiprocessing.cpu_count())
        elif device_str == "cuda":
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    model_training_output_dir = os.path.join(results_root, dataset_name, trainer_dir)
    use_folds = _parse_folds(model_config.get("fold", ""))

    # nnUNetv2_predict defaults (see predict_entry_point in
    # nnunetv2.inference.predict_from_raw_data)
    num_processes_preprocessing = _env_int("nnUNet_npp", 3)
    num_processes_segmentation_export = _env_int("nnUNet_nps", 3)

    _log(f"[Inference] Device: {device_str.upper()}")
    _log(f"[Inference] Model: {dataset_name} / {trainer_dir}")
    _log(f"[Inference] Folds: {use_folds}")
    _log(f"[Inference] Input:  {input_dir}")
    _log(f"[Inference] Output: {output_dir}")

    if progress_fn:
        progress_fn(0.0)

    forwarder = _LineForwarder(_log)
    try:
        predictor = nnUNetPredictor(
            tile_step_size=0.5,
            use_gaussian=True,
            use_mirroring=True,
            perform_everything_on_device=True,
            device=device,
            verbose=False,
            verbose_preprocessing=False,
            allow_tqdm=False,
        )
        with contextlib.redirect_stdout(forwarder), contextlib.redirect_stderr(forwarder):
            predictor.initialize_from_trained_model_folder(
                model_training_output_dir,
                use_folds,
                checkpoint_name="checkpoint_final.pth",
            )
            predictor.predict_from_files(
                input_dir,
                output_dir,
                save_probabilities=False,
                overwrite=True,
                num_processes_preprocessing=num_processes_preprocessing,
                num_processes_segmentation_export=num_processes_segmentation_export,
                folder_with_segs_from_prev_stage=None,
                num_parts=1,
                part_id=0,
            )
    except Exception as exc:
        raise RuntimeError(f"nnUNet inference failed: {exc}") from exc
    finally:
        forwarder.flush()

    if progress_fn:
        progress_fn(1.0)

    _log("[Inference] Inference completed successfully.")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _LineForwarder:
    """
    File-like object that forwards completed lines to a log callback.

    While stdout/stderr are redirected here, invoking log_fn with sys.stdout
    still pointing at this same forwarder would recurse infinitely if log_fn
    (or anything it calls) writes to stdout/stderr itself. So the real
    streams are restored for the duration of each callback.
    """

    def __init__(self, log_fn: Callable[[str], None]) -> None:
        self._log_fn = log_fn
        self._buf = ""

    def _emit(self, line: str) -> None:
        import sys
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
        try:
            self._log_fn(line)
        finally:
            sys.stdout, sys.stderr = old_out, old_err

    def write(self, s: str) -> int:
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            line = line.rstrip("\r")
            if line:
                self._emit(line)
        return len(s)

    def flush(self) -> None:
        remainder = self._buf.strip("\r\n")
        if remainder:
            self._emit(remainder)
        self._buf = ""


def _parse_folds(fold: str) -> tuple:
    """
    Parse the app's fold string into the tuple format nnUNetPredictor expects.

    ""              → (0, 1, 2, 3, 4)   (nnUNetv2_predict CLI default)
    "all"           → ("all",)
    "0 1 2 3 4"     → (0, 1, 2, 3, 4)
    "2"             → (2,)
    """
    fold_str = fold.strip() if fold else ""
    if not fold_str:
        return (0, 1, 2, 3, 4)
    return tuple(f if f == "all" else int(f) for f in fold_str.split())


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ[name])
    except (KeyError, ValueError):
        return default


def _detect_device() -> str:
    """Auto-detect the best available compute device."""
    try:
        from core.device_utils import get_best_device
        return get_best_device()
    except Exception:
        return "cpu"
