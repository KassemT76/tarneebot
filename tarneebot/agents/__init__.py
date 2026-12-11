# =============================================================================
#  agents/__init__.py  |  The players
# -----------------------------------------------------------------------------
#  What lives here: the Agent interface every player follows, and
#                   make_agents(), which builds the four players for a game.
#  Who uses it:     experiments/ (simulations, dataset) and ui/ (CLI, GUI).
#  Why separate:    one place that knows every agent by name.
#
#  Files:  random_agent.py   RandomAgent: any legal action, at random
#          rule_agent.py     RuleAgent: trick-estimate bidding, cheap card play
#          human_agent.py    HumanAgent: a person in the terminal
#          ridge_agent.py    RidgeAgent: learned bidding, RuleAgent card play
#          sampled_agent.py  SampledSearchAgent: guesses hidden hands and
#                            searches ahead to choose cards ("sampled"), or
#                            weights the guesses by the auction ("weighted")
#          full_agent.py     FullAgent: RidgeAgent's bidding plus "weighted"
#                            card play; the complete agent ("full")
#          bidding_features.py, ridge_model.json: inputs and weights for
#                            RidgeAgent
#
#  Every agent's only game input is an immutable Observation, never the Game,
#  so no agent can see other players' cards.
# =============================================================================

import random
from typing import Protocol

from ..game.state import Action, Observation
from .full_agent import FullAgent
from .human_agent import HumanAgent
from .random_agent import RandomAgent
from .ridge_agent import RidgeAgent
from .rule_agent import HeuristicWeights, RuleAgent
from .sampled_agent import SampledSearchAgent, SearchLimits

AGENT_NAMES = ("random", "rule", "human", "sampled", "ridge", "weighted", "full")
"""The agent names accepted by make_agents() and the CLI's --agents."""

AI_NAMES = tuple(name for name in AGENT_NAMES if name != "human")
"""Computer-controlled players: every agent name except "human". Used by the GUI's --ai."""


class Agent(Protocol):
    """
    The interface every player follows.

    Any object with a choose_action(observation) method that returns one of
    observation.legal_actions can sit at the table.
    """

    def choose_action(self, observation: Observation) -> Action:
        """Returns one of observation.legal_actions."""
        ...


def make_agents(names: tuple[str, ...], agent_seed: int,
                samples: int = 10, limits: SearchLimits = SearchLimits(depth=3, max_nodes=1000),
                decision_seconds: float | None = None) -> tuple[Agent, ...]:
    """
    Builds one player per seat from their names.

    Parameters
    ----------
    names : tuple of str
        Four names from AGENT_NAMES, one per seat (seat 0 first).
    agent_seed : int
        Master seed. Each agent gets its own seed drawn from it, so the same
        agent_seed always gives players that make the same choices.
    samples : int
        Deals each search agent (SampledSearchAgent, FullAgent) guesses per
        card decision.
    limits : SearchLimits
        Depth and node budget for each search agent's search.
    decision_seconds : float or None
        Optional time limit per search agent decision. Makes runs
        non-reproducible, so leave it as None for experiments.

    Returns
    -------
    tuple of Agent
        Four agents, indexed by seat.

    Raises
    ------
    ValueError
        If there are not four names, or a name is unknown.
    """

    if len(names) != 4:
        raise ValueError("provide one controller per seat")

    rng = random.Random(agent_seed)
    agents = []

    for name in names:
        # Draw a seed for every seat, even agents that do not use one, so a
        # seat's seed does not depend on which agents sit in the other seats.
        seed = rng.randrange(2**63)

        if name == "random":
            agent = RandomAgent(seed)
        elif name == "rule":
            agent = RuleAgent()
        elif name == "human":
            agent = HumanAgent()
        elif name == "ridge":
            agent = RidgeAgent()
        elif name in ("sampled", "weighted"):
            agent = SampledSearchAgent(
                seed,
                samples,
                limits,
                decision_seconds,
                use_auction_weights=name == "weighted",
            )
        elif name == "full":
            agent = FullAgent(seed, samples, limits, decision_seconds)
        else:
            raise ValueError(f"unknown agent: {name}")

        agents.append(agent)

    return tuple(agents)


__all__ = ["Agent", "AGENT_NAMES", "FullAgent", "HeuristicWeights", "HumanAgent",
           "RandomAgent", "RidgeAgent", "RuleAgent", "SampledSearchAgent", "make_agents"]
