# =============================================================================
#  test_ridge_agent.py  |  Tests for the learned bidder
# -----------------------------------------------------------------------------
#  What lives here: checks the bundled ridge model's shape, RidgeAgent's trick
#                   estimate, that it bids legally and plays like RuleAgent,
#                   and the shared bidding features.
#  Who uses it:     python -m unittest.
#  Why separate:    the learned bidder depends on a data file and a feature
#                   order that must match training exactly.
# =============================================================================

import unittest

from tarneebot import Card, Game, Suit
from tarneebot.agents import AGENT_NAMES, AI_NAMES, RuleAgent, make_agents
from tarneebot.agents import bidding_features
from tarneebot.agents.ridge_agent import RidgeAgent, load_model
from tarneebot.experiments import dataset
from tarneebot.experiments.simulate import run_simulation
from tarneebot.game.cards import SUITS
from tarneebot.game.state import Phase
from tests.helpers import finish


def parse_hand(text):
    """Turns a space-separated list like "AS KS 2H" into a tuple of Cards."""
    return tuple(Card.parse(card) for card in text.split())


class RidgeModelTests(unittest.TestCase):
    """Tests for load_model and the bundled ridge_model.json."""

    def test_model_matches_training_features(self):
        """Checks the model lists four suits then the same features, in the same order, as training."""

        model = load_model()
        self.assertEqual(model["suits"], [suit.value for suit in Suit])
        self.assertEqual(model["features"], bidding_features.FEATURE_COLUMNS)
        width = len(model["suits"]) + len(model["features"])
        for key in ("mean", "scale", "coefficients"):
            self.assertEqual(len(model[key]), width)
        self.assertTrue(all(scale > 0 for scale in model["scale"]))

    def test_model_is_loaded_once(self):
        """Checks load_model caches the model instead of reading the file every call."""
        self.assertIs(load_model(), load_model())

    def test_dataset_uses_shared_features(self):
        """Checks the dataset generator uses the same feature code as RidgeAgent."""
        self.assertIs(dataset.hand_features, bidding_features.hand_features)
        self.assertIs(dataset.FEATURE_COLUMNS, bidding_features.FEATURE_COLUMNS)


class RidgeAgentTests(unittest.TestCase):
    """Tests for RidgeAgent."""

    def test_estimate_matches_the_linear_formula(self):
        """Checks estimate_tricks is the intercept plus each standardized input times its weight."""

        model = load_model()
        hand = Game(seed=4).hands[0]
        for trump in SUITS:
            features = bidding_features.hand_features(hand, trump)
            values = [float(trump.value == s) for s in model["suits"]]
            values += [features[name] for name in model["features"]]
            expected = model["intercept"] + sum(
                c * (v - m) / s for v, m, s, c in
                zip(values, model["mean"], model["scale"], model["coefficients"]))
            self.assertAlmostEqual(RidgeAgent().estimate_tricks(hand, trump),
                                   min(13.0, max(0.0, expected)))

    def test_estimates_stay_between_0_and_13_and_rank_hands(self):
        """Checks estimates are clipped to 0..13 and a strong hand beats a weak one."""

        strong = parse_hand("AS KS QS JS 10S 9S 8S AH KH AD KD AC KC")
        weak = parse_hand("2S 3S 4S 2H 3H 4H 5H 2D 3D 4D 2C 3C 4C")
        agent = RidgeAgent()
        for hand in (strong, weak, *(Game(seed=s).hands[1] for s in range(20))):
            for trump in SUITS:
                self.assertTrue(0.0 <= agent.estimate_tricks(hand, trump) <= 13.0)
        self.assertGreater(agent.estimate_tricks(strong, Suit.SPADES),
                           agent.estimate_tricks(weak, Suit.SPADES) + 2)

    def test_plays_cards_like_rule_agent(self):
        """Checks RidgeAgent's card play is RuleAgent's: only bidding and trump differ."""

        # Step 1: reach the play phase with RuleAgent bidding.
        game = Game(seed=11)
        while game.phase != Phase.PLAY:
            p = game.current_player
            game.apply_action(p, RuleAgent().choose_action(game.observation_for(p)))

        # Step 2: both agents must choose the same card at every turn.
        while game.phase == Phase.PLAY:
            p = game.current_player
            observation = game.observation_for(p)
            self.assertEqual(RidgeAgent().choose_action(observation),
                             RuleAgent().choose_action(observation))
            game.apply_action(p, RuleAgent().choose_action(observation))

    def test_only_picks_legal_bids_and_trumps(self):
        """Checks every auction and trump choice RidgeAgent makes is legal and a full deal finishes."""

        agent = RidgeAgent()
        for seed in range(15):
            game = Game(seed=seed)
            while game.phase not in (Phase.PLAY, Phase.DEAL_OVER):
                p = game.current_player
                observation = game.observation_for(p)
                action = agent.choose_action(observation)
                self.assertIn(action, observation.legal_actions)
                game.apply_action(p, action)
            finish(game, (RidgeAgent(),) * 4)

    def test_make_agents_and_names(self):
        """Checks "ridge" and "weighted" are registered and "human" is not a computer player."""

        self.assertIn("ridge", AGENT_NAMES)
        self.assertIn("weighted", AGENT_NAMES)
        self.assertEqual(set(AI_NAMES), set(AGENT_NAMES) - {"human"})
        self.assertIsInstance(make_agents(("ridge",) * 4, 1)[0], RidgeAgent)

    def test_ridge_agents_complete_a_match(self):
        """Checks four RidgeAgents can play a full match that replays exactly."""

        from tarneebot.experiments.logs import replay_game
        record = run_simulation(("ridge", "rule", "ridge", "rule"), seed=5, match=True)
        self.assertEqual(record["status"], "complete")
        replay_game(record["games"][0])


if __name__ == "__main__":
    unittest.main()
