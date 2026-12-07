"""Players. Each agent's only game input is an immutable Observation, never the Game.

  random_agent.py   RandomAgent: uniform over legal actions
  rule_agent.py     RuleAgent: hand-written trick estimate and cheap card play
  human_agent.py    HumanAgent: a person in the terminal
  sampled_agent.py  SampledSearchAgent: sampled deals + alpha-beta search for card play
"""

import random
from typing import Protocol

from ..game.state import Action, Observation
from .human_agent import HumanAgent
from .random_agent import RandomAgent
from .rule_agent import HeuristicWeights, RuleAgent
from .sampled_agent import SampledSearchAgent, SearchLimits

AGENT_NAMES = ("random", "rule", "human", "sampled")


class Agent(Protocol):
    def choose_action(self, observation: Observation) -> Action: ...


def make_agents(names: tuple[str, ...], agent_seed: int,
                samples: int = 10, limits: SearchLimits = SearchLimits(depth=3, max_nodes=1000),
                decision_seconds: float | None = None) -> tuple[Agent, ...]:
    """Build one controller per seat. Each gets its own seed drawn from agent_seed,
    so the same agent_seed always gives the same players."""
    if len(names) != 4:
        raise ValueError("provide one controller per seat")
    rng = random.Random(agent_seed)
    agents = []
    for name in names:
        seed = rng.randrange(2**63)
        if name == "random":
            agent = RandomAgent(seed)
        elif name == "rule":
            agent = RuleAgent()
        elif name == "human":
            agent = HumanAgent()
        elif name == "sampled":
            agent = SampledSearchAgent(seed, samples, limits, decision_seconds)
        else:
            raise ValueError(f"unknown agent: {name}")
        agents.append(agent)
    return tuple(agents)


__all__ = ["Agent", "AGENT_NAMES", "HeuristicWeights", "HumanAgent", "RandomAgent",
           "RuleAgent", "SampledSearchAgent", "make_agents"]
