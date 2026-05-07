"""
Auto-detection of nnUNet model weights from the bundled models/ folder.

Expected layout (user drops this into EasyEAT/models/):

    models/
    └── Dataset001_EAT/
        └── nnUNetTrainer__nnUNetPlans__3d_fullres/
            ├── fold_0/
            │   ├── checkpoint_best.pth   ← required
            │   └── checkpoint_final.pth
            ├── dataset.json
            └── plans.json

The function scans models/, finds the first complete model, and returns a
ready-to-use model_config dict — no user input required.
"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Optional


def find_model(models_dir: str) -> dict:
    """
    Scan *models_dir* and return a fully-populated model_config dict.

    Raises:
        FileNotFoundError: If no valid model is found.
    """
    models_dir = Path(models_dir).resolve()

    if not models_dir.exists():
        raise FileNotFoundError(
            f"Models folder not found:\n{models_dir}\n\n"
            "Make sure EasyEAT is installed correctly."
        )

    # Walk looking for checkpoint_best.pth or checkpoint_final.pth
    for dataset_dir in sorted(models_dir.iterdir()):
        if not dataset_dir.is_dir():
            continue

        dataset_id = _parse_dataset_id(dataset_dir.name)
        if dataset_id is None:
            continue  # not a DatasetXXX_ folder

        for trainer_dir in sorted(dataset_dir.iterdir()):
            if not trainer_dir.is_dir():
                continue

            configuration = _parse_configuration(trainer_dir.name)
            if configuration is None:
                continue

            fold, fold_dir = _find_best_fold(trainer_dir)
            if fold is None:
                continue

            # Verify plans.json exists (nnUNet requirement)
            if not (trainer_dir / "plans.json").exists():
                continue

            # All three env-var paths resolve to models_dir; nnUNet only
            # reads nnUNet_results at inference — raw/preprocessed just need
            # to exist.
            dummy_dir = _ensure_dummy_dirs(models_dir)

            return {
                "nnunet_results":      str(models_dir),
                "nnunet_raw":          str(dummy_dir),
                "nnunet_preprocessed": str(dummy_dir),
                "dataset_id":          dataset_id,
                "configuration":       configuration,
                "fold":                fold,
                # Human-readable info for the UI
                "_dataset_name":       dataset_dir.name,
                "_trainer_dir":        trainer_dir.name,
                "_fold_dir":           str(fold_dir),
            }

    raise FileNotFoundError(
        "No valid nnUNet model found in:\n"
        f"{models_dir}\n\n"
        "Expected structure:\n"
        "  models/\n"
        "  └── Dataset001_<name>/\n"
        "      └── nnUNetTrainer__nnUNetPlans__<config>/\n"
        "          └── fold_0/\n"
        "              └── checkpoint_best.pth"
    )


def list_models(models_dir: str) -> list[dict]:
    """
    Return all valid models found in *models_dir*.
    Returns an empty list if none are found (does not raise).
    """
    models_dir = Path(models_dir).resolve()
    found = []

    if not models_dir.exists():
        return found

    for dataset_dir in sorted(models_dir.iterdir()):
        if not dataset_dir.is_dir():
            continue
        dataset_id = _parse_dataset_id(dataset_dir.name)
        if dataset_id is None:
            continue

        for trainer_dir in sorted(dataset_dir.iterdir()):
            if not trainer_dir.is_dir():
                continue
            configuration = _parse_configuration(trainer_dir.name)
            if configuration is None:
                continue

            fold, fold_dir = _find_best_fold(trainer_dir)
            if fold is None:
                continue

            dummy_dir = _ensure_dummy_dirs(models_dir)
            found.append({
                "nnunet_results":      str(models_dir),
                "nnunet_raw":          str(dummy_dir),
                "nnunet_preprocessed": str(dummy_dir),
                "dataset_id":          dataset_id,
                "configuration":       configuration,
                "fold":                fold,
                "_dataset_name":       dataset_dir.name,
                "_trainer_dir":        trainer_dir.name,
                "_fold_dir":           str(fold_dir),
            })

    return found


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_dataset_id(name: str) -> Optional[str]:
    """Extract zero-padded dataset ID from 'DatasetXXX_Name' folder names."""
    m = re.match(r"[Dd]ataset(\d+)", name)
    return m.group(1).zfill(3) if m else None


def _parse_configuration(trainer_dir_name: str) -> Optional[str]:
    """
    Extract the configuration (e.g. '3d_fullres') from a trainer directory name.
    Trainer dirs follow the pattern: TrainerName__PlansName__Configuration
    """
    parts = trainer_dir_name.split("__")
    return parts[-1] if len(parts) >= 3 else None


def _find_best_fold(trainer_dir: Path) -> tuple[Optional[str], Optional[Path]]:
    """
    Return (fold_str, fold_path) for the detected fold configuration.

    fold_str is always a space-separated list of fold numbers, e.g. "0 1 2 3 4".
    This is passed directly to nnUNetv2_predict as: -f 0 1 2 3 4

    nnUNet's -f all means "look for a fold_all/ checkpoint directory", which is
    only created by nnUNetv2_train -f all. For individually trained folds 0-4,
    each number must be listed explicitly so nnUNet ensembles them.
    """
    checkpoint_names = {"checkpoint_best.pth", "checkpoint_final.pth"}

    fold_dirs = sorted(
        [d for d in trainer_dir.iterdir() if d.is_dir() and d.name.startswith("fold_")]
    )

    # Explicit fold_all directory → nnUNet trained a combined fold, use -f all
    fold_all = trainer_dir / "fold_all"
    if fold_all.exists() and any((fold_all / ck).exists() for ck in checkpoint_names):
        return "all", fold_all

    # Collect all numbered fold_N directories that have a checkpoint
    ready_folds = [
        d for d in fold_dirs
        if d.name != "fold_all" and any((d / ck).exists() for ck in checkpoint_names)
    ]

    if not ready_folds:
        return None, None

    # Return space-separated fold numbers so the command builder can expand them
    # e.g. "0 1 2 3 4"  →  -f 0 1 2 3 4
    fold_ids = " ".join(d.name.replace("fold_", "") for d in ready_folds)
    return fold_ids, ready_folds[0]


def _ensure_dummy_dirs(base: Path) -> Path:
    """
    Return a path to a dummy directory used for nnUNet_raw / nnUNet_preprocessed.
    These env vars must point to existing dirs even though they are unused at
    inference time.
    """
    dummy = base / "_dummy_inference_dirs"
    dummy.mkdir(exist_ok=True)
    return dummy
