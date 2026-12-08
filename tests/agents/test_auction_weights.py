# =============================================================================
#  test_auction_weights.py  |  Tests for auction-weighted sampling
# -----------------------------------------------------------------------------
#  What lives here: checks action_probabilities (a valid distribution over legal
#                   calls), auction_weight (the product of the other players'
#                   call probabilities), and the "weighted" search agent.
#  Who uses it:     python -m unittest.
#  Why separate:    weighting changes how sampled deals are averaged, so it is
#                   tested apart from the uniform sampler.
# =============================================================================

from dataclasses import replace
import math
import unittest

from tarneebot import Card
from tarneebot.agents import make_agents
from tarneebot.agents.sampled_agent import (SampledSearchAgent, SearchLimits, action_probabilities,
                                            auction_weight, position_from_game)
from tarneebot.experiments.simulate import run_simulation
from tests.helpers import late_game


def parse_hand(text):
    """Turns a space-separated list like "AS KS 2H" into a tuple of Cards."""
    return tuple(Card.parse(card) for card in text.split())


STRONG_HAND = parse_hand("AS KS QS JS 10S 9S 8S AH KH AD KD AC KC")
"""Seven top spades and three side ace-king pairs: worth a very high bid."""

WEAK_HAND = parse_hand("2S 3S 4S 2H 3H 4H 5H 2D 3D 4D 2C 3C 4C")
"""No card above 5: should almost always pass."""


class ActionProbabilityTests(unittest.TestCase):
    """Tests for action_probabilities."""

    def test_probabilities_sum_to_one_over_legal_calls(self):
        """Checks the result covers only legal calls and adds up to 1."""

        for high_bid in (None, 7, 10, 12):
            for can_pass in (True, False):
                probabilities = action_probabilities(STRONG_HAND, high_bid, can_pass=can_pass)
                lowest = 7 if high_bid is None else high_bid + 1
                bids = {action for action in probabilities if action is not None}
                self.assertTrue(bids <= set(range(lowest, 14)))
                self.assertEqual(None in probabilities, can_pass)
                self.assertAlmostEqual(sum(probabilities.values()), 1.0)
                self.assertTrue(all(p > 0 for p in probabilities.values()))

    def test_no_legal_call_raises(self):
        """Checks a player who may neither bid higher nor pass gets a ValueError."""
        with self.assertRaises(ValueError):
            action_probabilities(STRONG_HAND, 13, can_pass=False)

    def test_strong_hands_bid_high_and_weak_hands_pass(self):
        """Checks a strong hand favours a high bid and a weak hand favours passing."""

        strong = action_probabilities(STRONG_HAND, None, can_pass=True)
        weak = action_probabilities(WEAK_HAND, None, can_pass=True)
        self.assertGreater(max(strong, key=strong.get) or 0, 9)
        self.assertIsNone(max(weak, key=weak.get))
        self.assertLess(strong[None], weak[None])

    def test_pass_weight_is_fixed_relative_to_bids(self):
        """Checks the documented weights: a bid gets exp(-|bid - estimate|), a pass exp(-0.5)."""

        from tarneebot.agents.rule_agent import RuleAgent
        from tarneebot.game.rules import eligible_suits

        probabilities = action_probabilities(STRONG_HAND, None, can_pass=True)
        for bid in (7, 10, 13):
            estimate = max(RuleAgent().estimate_tricks(STRONG_HAND, suit)
                           for suit in eligible_suits(STRONG_HAND, bid))
            ratio = probabilities[bid] / probabilities[None]
            self.assertAlmostEqual(ratio, math.exp(-abs(bid - estimate)) / math.exp(-0.5))


class AuctionWeightTests(unittest.TestCase):
    """Tests for auction_weight and the weighted SampledSearchAgent."""

    def test_weight_is_product_of_other_players_calls(self):
        """Checks auction_weight multiplies the probabilities of every call except the observer's."""

        for seed in (3, 8, 21):
            game = late_game(seed, tricks=6, partial=1)
            observation = game.observation_for(game.current_player)
            position = position_from_game(game)

            # Rebuild the starting hands from the real game to compute the expected product.
            starting = [list(hand) for hand in game.hands]
            for trick in game.completed_tricks:
                for play in trick.plays:
                    starting[play.player].append(play.card)
            for play in game.current_trick:
                starting[play.player].append(play.card)

            expected, high_bid, passes = 1.0, None, 0
            for entry in observation.auction:
                if entry.player != observation.player:
                    expected *= action_probabilities(
                        tuple(starting[entry.player]), high_bid,
                        can_pass=high_bid is not None or passes < 3)[entry.bid]
                if entry.bid is None:
                    passes += 1
                else:
                    high_bid = entry.bid

            weight = auction_weight(observation, position)
            self.assertAlmostEqual(weight, expected)
            self.assertTrue(0 < weight <= 1)

    def test_weight_ignores_the_observers_own_calls(self):
        """Checks only the observer's own calls are skipped: with no other calls the weight is 1."""

        game = late_game(8)
        observation = game.observation_for(game.current_player)
        own = tuple(e for e in observation.auction if e.player == observation.player)
        self.assertEqual(auction_weight(replace(observation, auction=own), position_from_game(game)), 1.0)

    def test_mismatched_position_raises(self):
        """Checks a position that does not fit the observed card history is rejected."""

        # The position is from trick 6, but the observation has seen 11 tricks.
        position = position_from_game(late_game(8, tricks=6))
        game = late_game(8, tricks=11)
        observation = game.observation_for(game.current_player)
        with self.assertRaises(ValueError):
            auction_weight(observation, position)

    def test_weighted_agent_is_reproducible_and_uses_the_same_samples(self):
        """Checks the weighted agent repeats with a seed and searches the same samples as the uniform one."""

        game = late_game(8)
        observation = game.observation_for(game.current_player)
        limits = SearchLimits(None, 10000)
        a = SampledSearchAgent(11, 5, limits, use_auction_weights=True)
        b = SampledSearchAgent(11, 5, limits, use_auction_weights=True)
        uniform = SampledSearchAgent(11, 5, limits)

        action = a.choose_action(observation)
        self.assertEqual(action, b.choose_action(observation))
        self.assertEqual(a.last_stats, b.last_stats)
        self.assertIn(action, observation.legal_actions)

        # Weighting only changes the averaging, not which deals are searched.
        uniform.choose_action(observation)
        for key in ("samples", "nodes", "exact_samples", "depths"):
            self.assertEqual(a.last_stats[key], uniform.last_stats[key])

    def test_make_agents_builds_weighted_search(self):
        """Checks "weighted" builds a SampledSearchAgent with auction weights on, and "sampled" without."""

        weighted, sampled, _, _ = make_agents(("weighted", "sampled", "rule", "rule"), 5)
        self.assertIsInstance(weighted, SampledSearchAgent)
        self.assertTrue(weighted.use_auction_weights)
        self.assertFalse(sampled.use_auction_weights)

    def test_weighted_agents_complete_a_deal(self):
        """Checks weighted search agents can play a whole deal."""

        record = run_simulation(("weighted",) * 4, seed=9, samples=2, limits=SearchLimits(2, 300))
        self.assertEqual(record["status"], "complete")
        self.assertEqual(sum(record["games"][0]["results"][0]["team_tricks"]), 13)


if __name__ == "__main__":
    unittest.main()
