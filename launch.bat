@echo off
REM EasyEAT launcher for Windows
REM Double-click this file to set up (first run only) and start the app.
REM
REM PyTorch selection:
REM   NVIDIA GPU detected  → CUDA 12.1 wheel (GPU accelerated)
REM   No NVIDIA GPU        → CPU-only wheel

cd /d "%~dp0"

set VENV_DIR=.venv
set PYTHON=%VENV_DIR%\Scripts\python.exe
set PIP=%VENV_DIR%\Scripts\pip.exe

REM ── First-run setup ─────────────────────────────────────────────────────────
if not exist "%PYTHON%" (
    echo ==============================================
    echo   EasyEAT -- First-run setup
    echo ==============================================

    python --version >nul 2>&1
    if errorlevel 1 (
        echo.
        echo   ERROR: Python 3.10+ is required but was not found.
        echo   Download from https://www.python.org/downloads/
        pause
        exit /b 1
    )

    echo   Creating virtual environment...
    python -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo   ERROR: Failed to create virtual environment.
        pause
        exit /b 1
    )

    echo   Upgrading pip...
    "%PIP%" install --upgrade pip --quiet

    REM ── Detect NVIDIA GPU ────────────────────────────────────────────────────
    nvidia-smi >nul 2>&1
    if errorlevel 1 (
        echo   No NVIDIA GPU detected -- installing CPU PyTorch
        set TORCH_INDEX=https://download.pytorch.org/whl/cpu
    ) else (
        echo   NVIDIA GPU detected -- installing CUDA 12.1 PyTorch
        set TORCH_INDEX=https://download.pytorch.org/whl/cu121
    )

    echo   Installing PyTorch...
    "%PIP%" install torch torchvision --index-url "%TORCH_INDEX%" --quiet

    REM ── Other dependencies ────────────────────────────────────────────────────
    echo   Installing dependencies...
    "%PIP%" install PyQt6 SimpleITK pydicom numpy scipy vtk --quiet

    echo   Installing nnUNet v2 ^(this takes a few minutes^)...
    "%PIP%" install nnunetv2 --quiet

    echo.
    echo   Setup complete.
    echo ==============================================
)

REM ── Launch ───────────────────────────────────────────────────────────────────
echo Starting EasyEAT...
"%PYTHON%" main.py
if errorlevel 1 (
    echo.
    echo Application exited with an error.
    pause
)
