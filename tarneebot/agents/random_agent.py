"""A baseline that picks uniformly among the legal actions."""

import random

from ..game.state import Action, Observation


class RandomAgent:
    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def choose_action(self, observation: Observation) -> Action:
        if not observation.legal_actions:
            raise ValueError("agent was called without a legal action")
        return self.rng.choice(observation.legal_actions)
