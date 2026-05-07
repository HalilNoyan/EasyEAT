"""
EasyEAT — Entry point.

Launches the PyQt6 application and shows the main window.

Usage
-----
    python main.py
"""

import sys
import os
import locale

# Force C numeric locale before anything else loads.
# SimpleITK writes NRRD headers using the system locale for decimal formatting.
# On systems where the locale uses ',' as the decimal separator (e.g. German,
# French, Dutch), NRRD space-direction vectors are written as e.g. "1,3" instead
# of "1.3", which makes the files unreadable by nnUNet's NRRD parser.
os.environ["LC_NUMERIC"] = "C"
try:
    locale.setlocale(locale.LC_NUMERIC, "C")
except locale.Error:
    pass

# Ensure the project root is on sys.path so sub-packages resolve correctly
# when running via `python main.py` from any working directory.
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont

from gui.splash_screen import SplashScreen
from gui.main_window import MainWindow


def main() -> None:
    # High-DPI support (Qt6 enables this by default, but be explicit)
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setApplicationName("EasyEAT")
    app.setApplicationVersion("1.0.0")
    app.setOrganizationName("Clinical Research")

    # Default application font
    font = QFont("Helvetica Neue", 12)
    app.setFont(font)

    # Show splash immediately so it is visible while MainWindow initialises.
    # The main window is shown only after the user clicks "Agree".
    splash = SplashScreen()
    splash.show()
    app.processEvents()   # paint the splash before heavy imports start

    window = MainWindow()
    splash.set_main_window(window)

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
