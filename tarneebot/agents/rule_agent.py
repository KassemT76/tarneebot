"""The hand-written baseline: a trick-estimate formula for bidding and cheap card play."""

from dataclasses import dataclass
import math

from ..game.cards import Card, Suit
from ..game.rules import cheap_card_key, eligible_suits, team_of, trick_winner
from ..game.state import (AcceptDeal, Action, Bid, Observation, Pass, Phase,
                          PlayedCard, RequestRedeal)


@dataclass(frozen=True)
class HeuristicWeights:
    base: float = 3.0
    ace: float = 1.0
    king: float = 0.65
    queen: float = 0.35
    jack: float = 0.15
    long_suit: float = 0.75
    extra_length: float = 0.4


class RuleAgent:
    def __init__(self, weights: HeuristicWeights = HeuristicWeights()):
        self.weights = weights

    def estimate_tricks(self, hand: tuple[Card, ...], trump: Suit) -> float:
        w = self.weights
        honors = {14: w.ace, 13: w.king, 12: w.queen, 11: w.jack}
        length = sum(card.suit == trump for card in hand)
        value = (w.base + sum(honors.get(card.rank, 0) for card in hand)
                 + max(0, length - 3) * w.long_suit
                 + max(0, length - 5) * w.extra_length)
        return min(13.0, value)

    def choose_action(self, observation: Observation) -> Action:
        actions = observation.legal_actions
        if not actions:
            raise ValueError("agent was called without a legal action")
        if observation.phase == Phase.REDEAL:
            return RequestRedeal() if RequestRedeal() in actions else AcceptDeal()
        if observation.phase == Phase.AUCTION:
            bids = [a for a in actions if isinstance(a, Bid) and any(
                a.amount <= math.floor(self.estimate_tricks(observation.hand, suit))
                for suit in eligible_suits(observation.hand, a.amount))]
            # Raise one step at a time, like a person would, up to the hand's estimate.
            if bids:
                return min(bids, key=lambda a: a.amount)
            # Forced to bid (the other three passed): take the lowest bid, normally 7.
            return Pass() if Pass() in actions else min(actions, key=lambda a: a.amount)
        if observation.phase == Phase.TRUMP:
            return max(actions, key=lambda a: (
                self.estimate_tricks(observation.hand, a.suit),
                sum(c.suit == a.suit for c in observation.hand)))
        if observation.phase == Phase.PLAY:
            cheap = lambda a: cheap_card_key(a.card, observation.trump)
            if observation.current_trick:
                winner = trick_winner(observation.current_trick, observation.trump)
                if team_of(winner) == team_of(observation.player):
                    return min(actions, key=cheap)
                winning = [a for a in actions if trick_winner(
                    observation.current_trick + (PlayedCard(observation.player, a.card),),
                    observation.trump) == observation.player]
                if winning:
                    return min(winning, key=cheap)
            return min(actions, key=cheap)
        raise ValueError("cannot act after the deal")
