"""
Hardware detection for optimal inference performance.

Checks in priority order:
  1. CUDA   (NVIDIA GPU)
  2. MPS    (Apple Silicon — M1/M2/M3/M4)
  3. CPU    (fallback)

Returns the device string expected by nnUNetv2_predict: "cuda" / "mps" / "cpu".
"""

from __future__ import annotations


def get_best_device() -> str:
    """
    Return the best available compute device for nnUNet inference.

    Tries to import torch at runtime so the function works even before
    PyTorch is installed (returns "cpu" in that case).
    """
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"

        # MPS is Apple Silicon GPU (macOS 12.3+, PyTorch ≥ 1.13)
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"

    except ImportError:
        pass  # PyTorch not yet installed — CPU fallback is safe

    return "cpu"


def device_display_name(device: str) -> str:
    """Human-readable label shown in the UI title bar."""
    try:
        import torch

        if device == "cuda" and torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            mem  = torch.cuda.get_device_properties(0).total_memory // (1024 ** 3)
            return f"CUDA · {name} ({mem} GB)"

        if device == "mps":
            return "Apple GPU (MPS)"

    except Exception:
        pass

    return "CPU"
