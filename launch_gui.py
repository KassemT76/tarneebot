# =============================================================================
#  launch_gui.py  |  Entry point for the Windows executable
# -----------------------------------------------------------------------------
#  What lives here: opens the desktop game.
#  Who uses it:     build_exe.ps1, which packages this file with PyInstaller
#                   into dist/Tarneebot.exe.
#  Why separate:    PyInstaller needs a plain script, not `python -m`.
# =============================================================================

from tarneebot.ui.gui import main

if __name__ == "__main__":
    raise SystemExit(main())
