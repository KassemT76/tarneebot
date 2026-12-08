# =============================================================================
#  tarneebot/__init__.py  |  The Tarneebot package
# -----------------------------------------------------------------------------
#  What lives here: shortcuts to the most used names, so callers can write
#                   `from tarneebot import Game`.
#  Who uses it:     anything importing the package, including the tests.
#  Why separate:    the package is split by role; lower layers never import
#                   higher ones (game <- agents <- experiments <- ui).
#
#  Packages:  game/         cards, actions and observations, rules, the Game engine
#             agents/       random, rule-based, human, and sampled-search players
#             experiments/  simulations, replay logs, the bidding dataset, training
#             ui/           the command line and the desktop window
# =============================================================================

from .game import Card, Game, IllegalAction, Suit

__all__ = ["Card", "Suit", "Game", "IllegalAction"]
