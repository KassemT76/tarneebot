# =============================================================================
#  test_full_agent.py  |  Tests for the complete agent
# -----------------------------------------------------------------------------
#  What lives here: checks FullAgent bids like RidgeAgent, plays cards like the
#                   "weighted" SampledSearchAgent, and is built by make_agents.
#  Who uses it:     python -m unittest.
#  Why separate:    FullAgent only joins two existing agents, so the tests
#                   check that each half matches the agent it comes from.
# =============================================================================

import unittest

from tarneebot import Game
from tarneebot.agents import AGENT_NAMES, AI_NAMES, FullAgent, RidgeAgent, make_agents
from tarneebot.agents.sampled_agent import SampledSearchAgent, SearchLimits
from tarneebot.experiments.compare_sampling import run_leg
from tarneebot.experiments.simulate import run_simulation
from tarneebot.game.cards import SUITS
from tarneebot.game.state import Phase
from tarneebot.ui.watch_session import estimator_for
from tests.helpers import late_game


LIMITS = SearchLimits(depth=2, max_nodes=300)
"""A small search budget so the tests stay fast."""


class FullAgentTests(unittest.TestCase):
    """Tests for FullAgent."""

    def test_weighting_is_on_by_default(self):
        """Checks FullAgent turns auction weighting on unless asked not to."""

        self.assertTrue(FullAgent().use_auction_weights)
        self.assertFalse(FullAgent(use_auction_weights=False).use_auction_weights)

    def test_bids_like_ridge_agent(self):
        """Checks FullAgent's estimates and every redeal, auction and trump choice match RidgeAgent's."""

        ridge = RidgeAgent()
        for seed in range(15):
            game = Game(seed=seed)
            full = FullAgent(seed, 2, LIMITS)
            for trump in SUITS:
                self.assertEqual(full.estimate_tricks(game.hands[0], trump),
                                 ridge.estimate_tricks(game.hands[0], trump))

            while game.phase not in (Phase.PLAY, Phase.DEAL_OVER):
                p = game.current_player
                observation = game.observation_for(p)
                action = ridge.choose_action(observation)
                self.assertEqual(full.choose_action(observation), action)
                game.apply_action(p, action)

    def test_plays_cards_like_weighted(self):
        """Checks FullAgent picks the same card, with the same statistics, as "weighted" with the same seed."""

        limits = SearchLimits(None, 10000)
        for seed in (8, 12, 21):
            game = late_game(seed)
            observation = game.observation_for(game.current_player)
            full = FullAgent(11, 5, limits)
            weighted = SampledSearchAgent(11, 5, limits, use_auction_weights=True)
            self.assertGreater(len(observation.legal_actions), 1)
            self.assertEqual(full.choose_action(observation), weighted.choose_action(observation))
            self.assertEqual(full.last_stats, weighted.last_stats)
            self.assertTrue(full.last_stats)

    def test_plays_a_whole_deal_like_weighted(self):
        """Checks a full deal with the same contract gets the same cards from FullAgent and "weighted" seats."""

        def play(build):
            """Bids with RidgeAgent, then plays every card with build(seat) agents; returns the cards."""

            game = Game(seed=17)
            ridge = RidgeAgent()
            while game.phase != Phase.PLAY:
                p = game.current_player
                game.apply_action(p, ridge.choose_action(game.observation_for(p)))

            agents = [build(seat) for seat in range(4)]
            cards = []
            while game.phase == Phase.PLAY:
                p = game.current_player
                action = agents[p].choose_action(game.observation_for(p))
                cards.append(action)
                game.apply_action(p, action)

            return cards

        full = play(lambda seat: FullAgent(seat, 2, LIMITS))
        weighted = play(lambda seat: SampledSearchAgent(seat, 2, LIMITS, use_auction_weights=True))
        self.assertEqual(len(full), 52)
        self.assertEqual(full, weighted)

    def test_make_agents_builds_full(self):
        """Checks "full" is registered, is a computer player, and make_agents builds a weighted FullAgent."""

        self.assertIn("full", AGENT_NAMES)
        self.assertIn("full", AI_NAMES)
        agent = make_agents(("full", "rule", "rule", "rule"), 5, samples=3, limits=LIMITS)[0]
        self.assertIsInstance(agent, FullAgent)
        self.assertTrue(agent.use_auction_weights)
        self.assertEqual((agent.samples, agent.limits), (3, LIMITS))

    def test_full_agents_complete_a_deal(self):
        """Checks FullAgents built by make_agents can play a whole deal."""

        record = run_simulation(("full", "rule", "full", "rule"), seed=9, samples=2, limits=LIMITS)
        self.assertEqual(record["status"], "complete")
        self.assertEqual(sum(record["games"][0]["results"][0]["team_tricks"]), 13)

    def test_watch_mode_shows_the_ridge_estimate(self):
        """Checks watch mode estimates a "full" player's bids with RidgeAgent."""
        self.assertIsInstance(estimator_for("full"), RidgeAgent)

    def test_compare_sampling_runs_full(self):
        """Checks compare_sampling can seat "full" against "weighted"."""

        timings = {True: [], False: []}
        result = run_leg(3106, 0, ("full", "weighted"), 2, LIMITS, timings)
        self.assertEqual(sum(result.team_tricks), 13)
        self.assertTrue(timings[True] and timings[False])


if __name__ == "__main__":
    unittest.main()
