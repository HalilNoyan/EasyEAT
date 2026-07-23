# EasyEAT

**Epicardial Adipose Tissue Analyser**
Automated segmentation and volumetry of ventricular EAT from 3D Dixon CMR using nnUNet v2.

---

## Supported Platforms

| Platform                        | Status                                                                                                                                                                                        |
| ------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **macOS (Apple Silicon)** | Officially supported (MPS acceleration)                                                                                                                                                       |
| **Windows + NVIDIA/CUDA** | Officially supported (CUDA acceleration)                                                                                                                                                      |
| **Windows (CPU only)**    | Supported, slower                                                                                                                                                                             |
| **Linux**                 | Not officially supported / not tested. The code itself is platform-neutral, so it will likely work if you install torch analogous to the Windows instructions below, but you are on your own. |

You need **Python 3.10, 3.11, 3.12, or 3.13**. Python 3.14+ is not yet supported by PyTorch and nnUNet.

---

## Installation

Installation is two separate steps **in this order**:

1. Install PyTorch — the one dependency that depends on your hardware.
2. Install EasyEAT itself (pulls in nnUNet, the GUI, etc.) using **one of three** ways: conda, a global Python install, or `uv`. All three work; `uv` is the recommended, reproducible default.

You are free to pick whichever of the three fits how you already work — you don't need conda or uv installed if you don't already use them.

### Step 1 — Install PyTorch for your hardware

PyTorch is deliberately **not** auto-installed by EasyEAT: the correct build depends on your GPU, and only you know which one you have. Pick the matching command:

| Your hardware                                   | Command                                                                  |
| ----------------------------------------------- | ------------------------------------------------------------------------ |
| **macOS (Apple Silicon or Intel)**        | `pip install torch`                                                    |
| **Windows with NVIDIA GPU (CUDA)**        | `pip install torch --index-url https://download.pytorch.org/whl/cu124` |
| **Windows without NVIDIA GPU (CPU only)** | `pip install torch --index-url https://download.pytorch.org/whl/cpu`   |

Run this **inside the environment you intend to use** (see Step 2):

- conda: after `conda activate <env>`, before `pip install -e .`
- global: just run it, before `pip install -e .`
- uv: after `uv venv` + activating it, before `uv sync` (see the uv instructions below — order matters here)

### Step 2 — Install EasyEAT

Pick ONE of the following.

#### (a) conda

```bash
conda create -n easyeat python=3.11
conda activate easyeat
# Step 1: install torch for your hardware (see table above), e.g.:
pip install torch
# Step 2: install everything else
pip install -e .
```

#### (b) Global Python install

```bash
# Step 1: install torch for your hardware (see table above), e.g.:
pip install torch
# Step 2: install everything else
pip install -e .
```

#### (c) uv — recommended, reproducible

`uv` resolves and installs the exact tested dependency versions from `uv.lock`. Torch is deliberately excluded from that lock resolution (it must stay whatever you installed for your hardware in Step 1), so the sync command explicitly excludes it:

```bash
uv venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Step 1: install torch for your hardware (see table above), e.g.:
uv pip install torch

# Step 2: install everything else, without touching the torch you just installed
uv sync --no-install-package torch --inexact
```

> **Important:** always use `uv sync --no-install-package torch --inexact`, never a bare `uv sync`. A bare `uv sync` will reconcile the environment exactly against `uv.lock` and **uninstall** the torch build you manually installed in Step 1, replacing it with a generic CPU/default wheel. This is a deliberate uv behaviour, not a bug — the flags above tell it to leave torch alone.

**If you run into dependency issues with conda or a global install**, switch to the uv path — it is the one guaranteed to match the tested versions in `uv.lock`.

---

## Model Weights

Model weights are **not** included in this repository (too large for Git). They are hosted on Hugging Face and should be downloaded and placed under:

```
EasyEAT/models/
└── Dataset003_EAT/                              (or Dataset00X_<name>)
    └── nnUNetTrainer__nnUNetPlans__3d_fullres/
        ├── dataset.json
        ├── plans.json
        ├── fold_0/
        │   └── checkpoint_final.pth
        ├── fold_1/
        │   └── checkpoint_final.pth
        └── ... (fold_2 – fold_4)
```

EasyEAT attempts to automatically download the model weights for 3D Dixon EAT Quantification from Hugging Face on startup. Alternatively, it auto-detects any valid model manually placed into `models/` — no configuration needed. You can inspect what was detected via the **⚙ Model** button in the app.

---

## Running EasyEAT

| Platform          | What to do                     |
| ----------------- | ------------------------------ |
| **macOS**   | Double-click`launch.command` |
| **Windows** | Double-click`launch.bat`     |

The launcher does **not** install anything — it only checks whether a working Python environment (torch + nnunetv2 importable) is available and starts the app with it. It looks in this order:

1. `.venv` in the project folder (created by `uv sync`)
2. Whatever `python3`/`python` is active on your PATH (a conda environment activated in the same terminal, or a global install)

If neither works, it prints the three installation paths above and exits — it will never silently create a broken or empty environment.

> **conda users:** double-clicking `launch.command`/`launch.bat` from Finder/Explorer does **not** have your conda environment active. Open a terminal, `conda activate easyeat`, and run `./launch.command` (macOS) or `launch.bat` (Windows) from there instead — or simply run `python main.py` / `easyeat`.

Alternatively, from any activated environment in a terminal you can just run:

```bash
python main.py
# or, since EasyEAT installs a console entry point:
easyeat
```

The app prints/logs which compute device it is using (CUDA / MPS / CPU) once at startup — check the log panel or console if you're unsure whether GPU acceleration is active.

---

## What the App Does

1. Select a patient DICOM folder containing a Dixon LGE sequence
2. The Assign Phases window allows to identify the four Dixon phases (opposed / in / fat / water) in your dataset and convert them to NRRD. The app tries to do this automatically, searching sub-folders recursively.
3. The trained nnUNet v2 model runs inference in the background (GPU accelerated on Apple Silicon and NVIDIA equipped machines, or on CPU if no GPU is available).
4. The EAT volume is reported in ml
5. Results can be inspected in 3D Slicer (integrated into the app's workflow)

---

## DICOM Requirements

The app identifies Dixon series by looking for **"dixon"** (case-insensitive) in the DICOM
`SeriesDescription` tag. Each phase must be recognisable from its description:

| Phase         | SeriesDescription must contain                    |
| ------------- | ------------------------------------------------- |
| Opposed-phase | `dixon` + `opp` or `opposed`                |
| In-phase      | `dixon` + `in`                                |
| Fat           | `dixon` + `fat` or a standalone `f` token   |
| Water         | `dixon` + `water` or a standalone `w` token |

Matching is done per underscore/hyphen/space-separated word, so `Dixon_LGE_fat`, `Dixon-LGE-water`, etc. all work correctly.

**Example valid descriptions:**

```
Dixon_LGE_opp
Dixon_LGE_in
Dixon_LGE_fat
Dixon_LGE_water
```

If the selected folder (or any of its sub-folders) contains no readable DICOM files at all, EasyEAT reports this clearly instead of crashing.

---

## MPR Viewer Controls

| Control              | Action                                     |
| -------------------- | ------------------------------------------ |
| Left-drag on a plane | Pan the view                               |
| Right-drag           | Zoom                                       |
| Click on crosshair   | Move reslice position                      |
| Phase radio buttons  | Switch base image (opp / in / fat / water) |
| Opacity slider       | Adjust segmentation overlay transparency   |
| Reset Views          | Restore default camera orientation         |

---

## 3D Slicer Integration

Click **Open in 3D Slicer** to load all four Dixon phases and the EAT segmentation
directly into [Slicer](https://www.slicer.org/). Any version of Slicer later than 4.11 should work.

If Slicer is not detected automatically, click **⚙ Set Slicer Path** to locate it manually.

---

## macOS — First-Time Security Warning

When the project is copied from a USB drive or another Mac, macOS flags `launch.command` as coming from
an "unidentified developer" and blocks it from running.

**Fix — do this once:**

1. Open Terminal
2. Run:

```bash
xattr -cr /path/to/EasyEAT_V1
```

Replace `/path/to/EasyEAT_V1` with the actual folder path (drag the folder into Terminal
to auto-fill the path).

After that, double-clicking `launch.command` will work normally.

---

## Troubleshooting

**macOS: "launch.command cannot be opened"**
→ Run `xattr -cr /path/to/EasyEAT_V1` in Terminal (see section above).

**Launcher prints "no working Python environment found"**
→ Neither `.venv` nor your active `python3`/`python` has both `torch` and `nnunetv2` importable. Follow the Installation section above for conda, global, or uv.

**uv: my manually-installed CUDA/MPS torch got replaced with a generic build**
→ You (or a script) ran a bare `uv sync`. Reinstall torch for your hardware (Step 1), then always sync with:

```bash
uv sync --no-install-package torch --inexact
```

**"No Dixon series found" / "No DICOM series could be found"**
→ Check that your DICOM `SeriesDescription` contains the word "dixon", and that the four phases are distinguishable per the DICOM Requirements table above. The error message lists the series descriptions that were actually found, which helps identify naming mismatches.

**"No valid nnUNet model found"**
→ The `models/` folder must contain the nnUNet weights. See the Model Weights section above for the expected structure.

**MPR viewer shows blank or crashes**
→ VTK failed to initialise. This is non-fatal — all other features still work. Try restarting the app.

**Windows: pip fails with path errors during install**
→ Move the EasyEAT folder to a shorter path such as `C:\EasyEAT\` and retry. Windows has a 260-character path limit that can cause failures in deeply nested folders.

---

## License & Citation

EasyEAT is released under the **Apache 2.0 License**.

If you use this software or the associated model weights in your research or commercial product, please cite our preprint:

```bibtex
@article{noyan2026easyeat,
  title={Deep-Learning-based Quantification of Epicardial Adipose Tissue by 3D Dixon Cardiovascular Magnetic Resonance},
  author={Noyan, H. and Hickstein, R. and Ammann, C. and Kuhnt, J. and Fenski, M. and Prieto, C. and Botnar, R. M. and Hadler, T. and Hickstein, C. and Daud, E. and Blaszczyk, E. and Groeschel, J. and Lim, C. and Schulz-Menger, J.},
  journal={medRxiv},
  year={2026},
  doi={10.64898/2026.06.30.26356920},
  url={https://doi.org/10.64898/2026.06.30.26356920}
}
```

Please see the [LICENSE](LICENSE) and [NOTICE](NOTICE) files for full details.

---

## Disclaimer

This software and its associated model weights are provided "as is", without warranty of any kind, express or implied. It is strictly intended for research purposes and is **not intended for clinical use or diagnostic purposes**. The authors provide no guarantees regarding its accuracy, reliability, or suitability for any specific task.

---

## Contact

For questions, please contact Halil Noyan at [halil.noyan@charite.de](mailto:halil.noyan@charite.de).
