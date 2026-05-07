#!/bin/bash
# EasyEAT launcher for macOS
# Double-click this file to set up (first run only) and start the app.
#
# PyTorch selection:
#   Apple Silicon (M1/M2/M3/M4) → standard wheel, uses MPS (Apple GPU)
#   Intel Mac                   → standard wheel, uses CPU

set -e
cd "$(dirname "$0")"

VENV_DIR=".venv"
PYTHON="$VENV_DIR/bin/python"
PIP="$VENV_DIR/bin/pip"

# ── First-run setup ──────────────────────────────────────────────────────────
if [ ! -f "$PYTHON" ]; then
    echo "=============================================="
    echo "  EasyEAT — First-run setup"
    echo "=============================================="

    # Require Python 3.10+
    if ! python3 -c "import sys; assert sys.version_info >= (3,10)" 2>/dev/null; then
        echo ""
        echo "  ERROR: Python 3.10 or newer is required."
        echo "  Download from https://www.python.org/downloads/"
        read -p "  Press Enter to exit..."
        exit 1
    fi

    echo "  Creating virtual environment..."
    python3 -m venv "$VENV_DIR"

    echo "  Upgrading pip..."
    "$PIP" install --upgrade pip --quiet

    # ── PyTorch ──────────────────────────────────────────────────────────────
    ARCH=$(uname -m)
    if [ "$ARCH" = "arm64" ]; then
        echo "  Detected: Apple Silicon (MPS acceleration will be used)"
    else
        echo "  Detected: Intel Mac (CPU inference)"
    fi
    # Same wheel for both — MPS support is included automatically on arm64
    echo "  Installing PyTorch..."
    "$PIP" install torch torchvision --quiet

    # ── Other dependencies ────────────────────────────────────────────────────
    echo "  Installing dependencies..."
    "$PIP" install PyQt6 SimpleITK pydicom numpy scipy vtk --quiet

    echo "  Installing nnUNet v2 (this takes a few minutes)..."
    "$PIP" install nnunetv2 --quiet

    echo ""
    echo "  Setup complete."
    echo "=============================================="
fi

# ── Launch ───────────────────────────────────────────────────────────────────
echo "Starting EasyEAT..."
"$PYTHON" main.py
