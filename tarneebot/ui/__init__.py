# =============================================================================
#  ui/__init__.py  |  Ways to run the game
# -----------------------------------------------------------------------------
#  What lives here: nothing but this description; import from the files below.
#  Who uses it:     tarneebot/__main__.py, launch_gui.py, pyproject.toml scripts.
#  Why separate:    everything a person touches is here, so the game and the
#                   agents never depend on a terminal or a window.
#
#  Files:  cli.py           `python -m tarneebot ...` commands
#          gui.py           the Tkinter desktop table
#          gui_session.py   the GUI's game controller, with no Tkinter, so it
#                           can be tested without a screen
# =============================================================================
