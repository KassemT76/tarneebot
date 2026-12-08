# =============================================================================
#  random_agent.py  |  The random baseline player
# -----------------------------------------------------------------------------
#  What lives here: RandomAgent, which picks any legal action at random.
#  Who uses it:     make_agents() ("random"), simulations and tests.
#  Why separate:    the weakest possible baseline; any real agent should beat it.
# =============================================================================

import random

from ..game.state import Action, Observation


class RandomAgent:
    """
    Picks uniformly at random among the legal actions, in every phase.

    Attributes
    ----------
    rng : random.Random
        The agent's own seeded generator, so its choices can be replayed.
    """

    def __init__(self, seed: int = 0):
        """Creates the agent's own seeded generator, so its choices can be replayed."""
        self.rng = random.Random(seed)

    def choose_action(self, observation: Observation) -> Action:
        """Returns one of the legal actions, chosen at random."""

        if not observation.legal_actions:
            raise ValueError("agent was called without a legal action")

        return self.rng.choice(observation.legal_actions)
