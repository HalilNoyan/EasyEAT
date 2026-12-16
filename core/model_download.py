"""
Background model download worker.
Downloads model weights from the Hugging Face Hub (fast, natively cached).
"""

import os
from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal

# The Hugging Face repo ID
HF_REPO_ID = "wg-cmr/EAT3D"


class ModelDownloadWorker(QThread):
    progress = pyqtSignal(str)   # emitted to report status string to GUI
    finished = pyqtSignal(bool)  # True if successful, False if all failed

    def __init__(self, models_dir: Path, parent=None):
        super().__init__(parent)
        self._models_dir = Path(models_dir)

    def run(self):
        self._models_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            self.progress.emit("Fetching model weights from Hugging Face...")
            from huggingface_hub import snapshot_download, HfApi
            
            # Explicitly check if the repo is accessible to prevent silent fallbacks
            # where snapshot_download returns the existing local_dir without throwing an error
            HfApi().repo_info(repo_id=HF_REPO_ID)
            
            # This downloads the repo (or uses cached version) into the HF cache
            # and returns the local directory path. We then copy it to the 
            # expected models/ structure if it's not already there.
            
            snapshot_download(
                repo_id=HF_REPO_ID,
                local_dir=str(self._models_dir),
                local_dir_use_symlinks=False,
                ignore_patterns=["*.md", ".gitattributes"]
            )
            
            self.progress.emit("Hugging Face download complete.")
            self.finished.emit(True)
            return

        except Exception as e:
            self.progress.emit(f"Hugging Face download failed: {e}.")
        
        self.progress.emit("Failed to download model weights. See log for details.")
        self.finished.emit(False)
