#!/bin/bash
# EasyEAT launcher for macOS
# Double-click to start the app.
#
# This script does NOT install anything. It only looks for a Python
# interpreter that already has 'torch' and 'nnunetv2' available, in this
# order:
#   1. ./.venv (created by `uv sync` — see README)
#   2. whatever 'python3' / 'python' is active on PATH (conda env activated
#      in this same terminal session, or a global install)
#
# If neither works, it prints the documented installation paths and exits.
# See README.md, section "Installation", for full setup instructions.

cd "$(dirname "$0")"

check_env() {
    "$1" -c "import torch, nnunetv2" >/dev/null 2>&1
}

print_setup_help() {
    cat <<'EOF'

==============================================
  EasyEAT — no working Python environment found
==============================================

EasyEAT needs an environment where both 'torch' and 'nnunetv2' are
installed. Set one up using ONE of the paths documented in README.md:

  (a) conda:
        conda create -n easyeat python=3.11
        conda activate easyeat
        # install torch for your hardware — see README step 1
        pip install -e .

  (b) global Python:
        # install torch for your hardware — see README step 1
        pip install -e .

  (c) uv (recommended, reproducible):
        # install torch for your hardware into the venv — see README step 1
        uv sync

Then run this launcher again from a terminal in which that environment
is active (conda/global), or simply re-run it (uv creates ./.venv).

Full instructions: README.md
==============================================
EOF
}

PYTHON=""

# 1. Project-local venv created by `uv sync`
if [ -x ".venv/bin/python" ] && check_env ".venv/bin/python"; then
    PYTHON=".venv/bin/python"
fi

# 2. Whatever interpreter is active on PATH (conda env or global install)
if [ -z "$PYTHON" ]; then
    for candidate in python3 python; do
        if command -v "$candidate" &>/dev/null && check_env "$candidate"; then
            PYTHON="$(command -v "$candidate")"
            break
        fi
    done
fi

if [ -z "$PYTHON" ]; then
    print_setup_help
    read -p "Press Enter to exit..."
    exit 1
fi

echo "Starting EasyEAT using: $PYTHON"
"$PYTHON" main.py
STATUS=$?

if [ $STATUS -ne 0 ]; then
    echo ""
    echo "  Application exited with an error (code $STATUS)."
    read -p "  Press Enter to exit..."
fi

exit $STATUS
