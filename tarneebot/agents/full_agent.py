# =============================================================================
#  full_agent.py  |  The complete agent: learned bidding plus weighted search
# -----------------------------------------------------------------------------
#  What lives here: FullAgent, which bids and picks trump like RidgeAgent and
#                   plays cards like the "weighted" SampledSearchAgent.
#  Who uses it:     make_agents() ("full"), experiments/compare_sampling.py and
#                   report/experiments/tournament.py ("rweighted").
#  Why separate:    it joins the two best pieces without changing either one,
#                   so both RidgeAgent and SampledSearchAgent stay comparable.
# =============================================================================

from ..game.cards import Card, Suit
from .ridge_agent import RidgeAgent
from .sampled_agent import SampledSearchAgent, SearchLimits


class FullAgent(SampledSearchAgent):
    """
    A SampledSearchAgent with auction weighting on by default and RidgeAgent's
    trick estimate, so it bids like "ridge" and plays cards like "weighted".

    The auction weights still use RuleAgent's estimate for the other players'
    calls (see action_probabilities), so card play with the same seed is
    exactly that of the "weighted" agent.

    Attributes
    ----------
    rng, samples, limits, decision_seconds, use_auction_weights, last_stats
        Inherited from SampledSearchAgent; use_auction_weights defaults to True.
    """

    def __init__(self, seed: int = 0, samples: int = 10,
                 limits: SearchLimits = SearchLimits(depth=3, max_nodes=1000),
                 decision_seconds: float | None = None,
                 *, use_auction_weights: bool = True):
        """Stores the search settings, with auction weighting on unless turned off."""
        super().__init__(seed, samples, limits, decision_seconds,
                         use_auction_weights=use_auction_weights)

    def estimate_tricks(self, hand: tuple[Card, ...], trump: Suit) -> float:
        """Predicts the tricks a hand should take with the ridge model (see RidgeAgent)."""
        return RidgeAgent.estimate_tricks(self, hand, trump)
