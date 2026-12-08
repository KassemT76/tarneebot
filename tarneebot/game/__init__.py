# =============================================================================
#  game/__init__.py  |  The rules of Tarneeb
# -----------------------------------------------------------------------------
#  What lives here: shortcuts to the most used names (Card, Suit, Game,
#                   IllegalAction) so callers can write `from tarneebot.game
#                   import Game`.
#  Who uses it:     agents/, experiments/, ui/ and the tests.
#  Why separate:    the game package has no AI, no UI and no file I/O, so the
#                   rules can be tested and reused on their own.
#
#  Files:  cards.py   Card, Suit, the deck and dealing
#          state.py   phases, actions, observations, result records
#          rules.py   legal moves, trick winner, scoring
#          engine.py  Game, the state machine for one set
# =============================================================================

from .cards import Card, Suit
from .engine import Game, IllegalAction

__all__ = ["Card", "Suit", "Game", "IllegalAction"]
