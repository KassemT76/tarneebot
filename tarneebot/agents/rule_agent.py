# =============================================================================
#  rule_agent.py  |  The hand-written baseline player
# -----------------------------------------------------------------------------
#  What lives here: RuleAgent, which bids from a simple trick-estimate formula
#                   and plays cards cheaply, and HeuristicWeights, the
#                   formula's adjustable numbers.
#  Who uses it:     make_agents() ("rule"), SampledSearchAgent (which reuses
#                   its bidding), the dataset generator, and train_bidding.py
#                   (which compares a learned model against the formula).
#  Why separate:    it is the baseline every other agent is measured against.
# =============================================================================

from dataclasses import dataclass
import math

from ..game.cards import Card, Suit
from ..game.rules import cheap_card_key, eligible_suits, team_of, trick_winner
from ..game.state import (AcceptDeal, Action, Bid, Observation, Pass, Phase,
                          PlayedCard, RequestRedeal)


@dataclass(frozen=True)
class HeuristicWeights:
    """
    The numbers in RuleAgent's trick-estimate formula, kept separate so they
    can be tuned without touching the agent.

    tricks = base + ace*A + king*K + queen*Q + jack*J
             + long_suit * (trump cards beyond 3) + extra_length * (trump cards beyond 5)

    Attributes
    ----------
    base : float
        Starting estimate before counting any cards (3.0).
    ace, king, queen, jack : float
        Tricks credited for each honour card, in any suit (1.0, 0.65, 0.35, 0.15).
    long_suit : float
        Extra tricks per trump card beyond the third (0.75).
    extra_length : float
        A further bonus per trump card beyond the fifth (0.4).
    """

    base: float = 3.0
    ace: float = 1.0
    king: float = 0.65
    queen: float = 0.35
    jack: float = 0.15
    long_suit: float = 0.75
    extra_length: float = 0.4


class RuleAgent:
    """
    A simple, deterministic baseline player. It never uses randomness.

    Bidding: estimates its tricks for each possible trump with HeuristicWeights,
    then raises one step at a time up to that estimate. Trump: picks the suit
    with the best estimate. Card play: wins as cheaply as it can, or throws its
    cheapest card when it cannot win or its partner is already winning.

    Attributes
    ----------
    weights : HeuristicWeights
        The numbers used by estimate_tricks().
    """

    def __init__(self, weights: HeuristicWeights = HeuristicWeights()):
        """Stores the formula weights (the defaults unless others are given)."""
        self.weights = weights

    def estimate_tricks(self, hand: tuple[Card, ...], trump: Suit) -> float:
        """
        Computes how many tricks this hand should take with `trump` as trump,
        using the HeuristicWeights formula. Capped at 13.
        """

        w = self.weights

        # Points for every honour card in the hand, whatever its suit.
        honors = {14: w.ace, 13: w.king, 12: w.queen, 11: w.jack}

        # Bonus for a long trump suit: past 3 cards, and more again past 5.
        length = sum(card.suit == trump for card in hand)

        value = (w.base + sum(honors.get(card.rank, 0) for card in hand)
                 + max(0, length - 3) * w.long_suit
                 + max(0, length - 5) * w.extra_length)

        return min(13.0, value)

    def choose_action(self, observation: Observation) -> Action:
        """
        Picks an action for the current phase using the baseline rules.

        Parameters
        ----------
        observation : Observation
            What this player can see, including its legal actions.

        Returns
        -------
        Action
            One of observation.legal_actions.

        Raises
        ------
        ValueError
            If there is no legal action, or the deal is already over.

        Notes
        -----
        Redeal: always asks for a redeal when allowed (a hand with no honours).
        Auction: the lowest legal bid that some eligible trump suit can support,
        that is bid <= floor(estimate_tricks). If none, pass; if passing is not
        allowed (the other three passed), make the lowest bid.
        Trump: the suit with the highest estimate, then the longest suit.
        Play: if partner is winning the trick, throw the cheapest card;
        otherwise play the cheapest card that wins, or the cheapest card if none
        can win. "Cheapest" follows rules.cheap_card_key: non-trump first, then
        low rank.
        """

        actions = observation.legal_actions
        if not actions:
            raise ValueError("agent was called without a legal action")

        # Step 1: redeal window. Take a redeal whenever it is offered.
        if observation.phase == Phase.REDEAL:
            return RequestRedeal() if RequestRedeal() in actions else AcceptDeal()

        # Step 2: auction. Keep the bids the hand can support with some trump suit.
        if observation.phase == Phase.AUCTION:
            bids = [a for a in actions if isinstance(a, Bid) and any(
                a.amount <= math.floor(self.estimate_tricks(observation.hand, suit))
                for suit in eligible_suits(observation.hand, a.amount))]

            # Raise one step at a time, like a person would, up to the hand's estimate.
            if bids:
                return min(bids, key=lambda a: a.amount)

            # Forced to bid (the other three passed): take the lowest bid, normally 7.
            return Pass() if Pass() in actions else min(actions, key=lambda a: a.amount)

        # Step 3: trump choice. Best estimate first, then the longest suit.
        if observation.phase == Phase.TRUMP:
            return max(actions, key=lambda a: (
                self.estimate_tricks(observation.hand, a.suit),
                sum(c.suit == a.suit for c in observation.hand)))

        # Step 4: card play.
        if observation.phase == Phase.PLAY:
            cheap = lambda a: cheap_card_key(a.card, observation.trump)

            if observation.current_trick:
                # Partner already winning: save good cards.
                winner = trick_winner(observation.current_trick, observation.trump)
                if team_of(winner) == team_of(observation.player):
                    return min(actions, key=cheap)

                # Otherwise try to win with the cheapest card that does it.
                winning = [a for a in actions if trick_winner(
                    observation.current_trick + (PlayedCard(observation.player, a.card),),
                    observation.trump) == observation.player]
                if winning:
                    return min(winning, key=cheap)

            # Leading, or unable to win: play the cheapest card.
            return min(actions, key=cheap)

        raise ValueError("cannot act after the deal")
