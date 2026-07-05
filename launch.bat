@echo off
setlocal enabledelayedexpansion
REM EasyEAT launcher for Windows
REM Double-click to start the app.
REM
REM This script does NOT install anything. It only looks for a Python
REM interpreter that already has 'torch' and 'nnunetv2' available, in this
REM order:
REM   1. .venv (created by `uv sync` -- see README)
REM   2. whatever 'python' / 'python3' is active on PATH (conda env
REM      activated in this same terminal session, or a global install)
REM
REM If neither works, it prints the documented installation paths and exits.
REM See README.md, section "Installation", for full setup instructions.

cd /d "%~dp0"

set PYTHON=

REM ── 1. Project-local venv created by `uv sync` ──────────────────────────
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import torch, nnunetv2" >nul 2>&1
    if not errorlevel 1 set PYTHON=.venv\Scripts\python.exe
)

REM ── 2. Whatever interpreter is active on PATH (conda env or global) ─────
if "!PYTHON!"=="" (
    for %%P in (python python3) do (
        if "!PYTHON!"=="" (
            where %%P >nul 2>&1
            if not errorlevel 1 (
                %%P -c "import torch, nnunetv2" >nul 2>&1
                if not errorlevel 1 set PYTHON=%%P
            )
        )
    )
)

if "!PYTHON!"=="" (
    echo.
    echo ==============================================
    echo   EasyEAT -- no working Python environment found
    echo ==============================================
    echo.
    echo EasyEAT needs an environment where both 'torch' and 'nnunetv2' are
    echo installed. Set one up using ONE of the paths documented in README.md:
    echo.
    echo   (a) conda:
    echo         conda create -n easyeat python=3.11
    echo         conda activate easyeat
    echo         REM install torch for your hardware -- see README step 1
    echo         pip install -e .
    echo.
    echo   (b) global Python:
    echo         REM install torch for your hardware -- see README step 1
    echo         pip install -e .
    echo.
    echo   (c) uv ^(recommended, reproducible^):
    echo         REM install torch for your hardware into the venv -- see README step 1
    echo         uv sync
    echo.
    echo Then run this launcher again from a terminal in which that environment
    echo is active ^(conda/global^), or simply re-run it ^(uv creates .venv^).
    echo.
    echo Full instructions: README.md
    echo ==============================================
    pause
    exit /b 1
)

echo Starting EasyEAT using: !PYTHON!
"!PYTHON!" main.py
if errorlevel 1 (
    echo.
    echo   Application exited with an error.
    pause
)
