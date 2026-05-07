# EasyEAT

**Epicardial Adipose Tissue Analyser**  
Automated segmentation and volumetry of EAT from Dixon LGE MRI using nnUNet v2.

---

## Overview

EasyEAT is a cross-platform (macOS + Windows) desktop application that:

1. Accepts a patient DICOM folder containing a Dixon LGE sequence
2. Automatically detects and converts the four Dixon phases (opp / in / fat / water) to NRRD
3. Runs nnUNet v2 inference in the background
4. Reports the EAT volume in ml
5. Provides an interactive MPR viewer for visual inspection

---

## Requirements

| Component | Version |
|-----------|---------|
| Python    | 3.10+   |
| PyQt6     | ≥ 6.4   |
| SimpleITK | ≥ 2.2   |
| numpy     | ≥ 1.24  |
| vtk       | ≥ 9.2   |
| nnUNet v2 | latest  |

---

## Installation

### 1. Create a virtual environment

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Install nnUNet v2

Follow the [official nnUNet v2 installation guide](https://github.com/MIC-DKFZ/nnUNet):

```bash
pip install nnunetv2
```

### 4. Set up your model

Place your trained nnUNet model in a folder (e.g. `~/nnunet_models/`) with the
standard nnUNet directory structure:

```
nnunet_models/
└── Dataset001_EAT/
    └── nnUNetTrainer__nnUNetPlans__3d_fullres/
        └── fold_0/
            ├── checkpoint_best.pth
            └── ...
```

---

## Running the app

```bash
python main.py
```

---

## Configuration

Click **⚙ Configure Model** in the top-right corner to set:

| Field | Description | Example |
|-------|-------------|---------|
| nnUNet_results path | Root of your model folder | `/Users/you/nnunet_models` |
| Dataset ID | nnUNet dataset number | `001` |
| Configuration | nnUNet config name | `3d_fullres` |
| Fold | Which fold to use | `0` or `all` |

The `nnUNet_raw` and `nnUNet_preprocessed` paths are optional; they default to
subfolders of the results directory if left blank.

---

## DICOM requirements

The app identifies Dixon series by looking for **"dixon"** in the DICOM
`SeriesDescription` tag (0008|103e). Ensure your sequences are labelled:

| Phase | SeriesDescription must contain |
|-------|-------------------------------|
| Opposed-phase | `dixon` + one of: `opp`, `opposed` |
| In-phase      | `dixon` + `in` |
| Fat           | `dixon` + `fat` or `_f` |
| Water         | `dixon` + `water` or `_w` |

**Example valid descriptions:**
```
Dixon_LGE_opp
Dixon_LGE_in
Dixon_LGE_fat
Dixon_LGE_water
```

---

## MPR Viewer controls

| Control | Action |
|---------|--------|
| Left-drag on a plane | Pan the view |
| Right-drag | Zoom |
| Middle-drag | Window/level |
| Click on crosshair | Move reslice position |
| Phase radio buttons | Switch base image |
| Opacity slider | Adjust segmentation transparency |
| 2CH / 4CH / SAX | Apply cardiac orientation presets |
| Reset Views | Restore default orientation |

---

## Project structure

```
EasyEAT/
├── main.py                   # Application entry point
├── requirements.txt
├── README.md
├── gui/
│   ├── main_window.py        # Main application window
│   └── mpr_viewer.py         # VTK-based MPR viewer
├── core/
│   ├── dicom_processing.py   # DICOM scan + Dixon phase extraction
│   ├── inference.py          # nnUNet v2 subprocess wrapper
│   └── volume_calc.py        # EAT volume computation
└── utils/
    ├── logger.py             # Central Qt-signal logger
    └── threading.py          # QThread pipeline worker
```

---

## Example nnUNet command (for reference)

The app internally runs a command equivalent to:

```bash
nnUNetv2_predict \
  -i /path/to/case/easyeat_output/input \
  -o /path/to/case/easyeat_output/segmentation \
  -d 003 \
  -c 3d_fullres \
  -f all
```

`-f all` ensembles all available fold checkpoints found in the model folder.
If only one fold is present, use `-f 0` (or whichever fold number it is).

With environment variables:
```bash
export nnUNet_results=/path/to/nnunet_models
export nnUNet_raw=/path/to/nnunet_models/raw
export nnUNet_preprocessed=/path/to/nnunet_models/preprocessed
```

---

## Notes for model-specific configuration

- **Dataset ID**: Must match the folder name `DatasetXXX_*` in your
  `nnUNet_results` directory (zero-padded to 3 digits).
- **Configuration**: Typically `3d_fullres` for cardiac MRI. Use `3d_lowres`
  or `2d` if your model was trained with a different config.
- **Fold**: Use `0` for a single fold, or `all` to ensemble all available folds.
- **Label value**: By default EasyEAT assumes label `1` = EAT. Edit
  `core/volume_calc.py` → `compute_eat_volume(label_value=...)` to change this.

---

## Troubleshooting

**"No Dixon series found"**  
→ Verify `SeriesDescription` contains "dixon" (case-insensitive) in your DICOM.

**"nnUNetv2_predict not found"**  
→ Make sure nnUNet v2 is installed in the active virtual environment.

**MPR viewer shows blank / crashes**  
→ Install VTK: `pip install vtk`. Minimum version 9.2.

**macOS: app doesn't launch**  
→ Ensure you're using a framework build of Python:
  `brew install python-tk` or use the official python.org installer.

**Where to copy from your training machine**

Your nnUNet_results/
└── Dataset003_EAT/
    └── nnUNetTrainer__nnUNetPlans__3d_fullres/
        ├── plans.json          ← copy
        ├── dataset.json        ← copy
        ├── fold_0/
        │   └── checkpoint_best.pth   ← copy (skip checkpoint_final.pth, progress.png, etc.)
        ├── fold_1/ …
        └── fold_4/ …
Drop that Dataset003_EAT/ folder directly into EasyEAT/models/. The app will auto-detect it — no configuration needed.
