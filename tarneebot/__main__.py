# =============================================================================
#  __main__.py  |  Entry point for `python -m tarneebot`
# -----------------------------------------------------------------------------
#  What lives here: one line that runs the command-line interface.
#  Who uses it:     Python, when the package is run with -m.
#  Why separate:    Python looks for this file by name.
# =============================================================================

from .ui.cli import main

raise SystemExit(main())
