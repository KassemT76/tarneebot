"""The rules of Tarneeb: cards, game state, rules, and the engine. No AI and no UI."""

from .cards import Card, Suit
from .engine import Game, IllegalAction

__all__ = ["Card", "Suit", "Game", "IllegalAction"]
