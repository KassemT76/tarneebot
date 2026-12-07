"""Tarneeb rules, agents, and experiments.

Packages:
  game/         cards, actions and observations, rules, the Game engine
  agents/       random, rule-based, human, and sampled-search players
  experiments/  simulations, replay logs, the bidding dataset, model training
  ui/           the command line and the desktop window
"""

from .game import Card, Game, IllegalAction, Suit

__all__ = ["Card", "Suit", "Game", "IllegalAction"]
