# =============================================================================
#  experiments/__init__.py  |  Headless runs and data
# -----------------------------------------------------------------------------
#  What lives here: nothing but this description; import from the files below.
#  Who uses it:     ui/cli.py, ui/gui_session.py and the tests.
#  Why separate:    everything for running games without a person watching:
#                   simulations, logs, the bidding dataset and model training.
#
#  Files:  simulate.py        play deals and matches between agents; force a
#                             contract for experiments
#          logs.py            JSON game records, saving them, verified replay
#          dataset.py         generate the labeled bidding CSV and its metadata
#          train_bidding.py   compare ridge regression with RuleAgent's
#                             estimate (needs numpy)
# =============================================================================
