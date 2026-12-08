# =============================================================================
#  test_simulate.py  |  Tests for simulations, logs and replay
# -----------------------------------------------------------------------------
#  What lives here: checks seeded runs, full matches, safety limits, replay and tamper
#                   detection, forced contracts, and the simulate/replay/solve commands.
#  Who uses it:     python -m unittest.
#  Why separate:    experiments are only trustworthy if runs replay exactly.
# =============================================================================

from copy import deepcopy
import io
import json
import pickle
from pathlib import Path
from contextlib import redirect_stdout
import tempfile
import unittest

from tarneebot import Game, Suit
from tarneebot.ui.cli import main
from tarneebot.experiments.simulate import RunLimitExceeded, play_deal, run_simulation, start_contract
from tarneebot.experiments.logs import replay_game
from tarneebot.game.cards import Card
from tarneebot.game.state import AcceptDeal, Pass, Phase, RequestRedeal
from tests.helpers import hands_with


class AlwaysRedeal:
    """A test agent that asks for a redeal whenever allowed; otherwise takes the first legal action."""

    def choose_action(self, observation):
        """Returns RequestRedeal if offered, else the first legal action."""
        if RequestRedeal() in observation.legal_actions:
            return RequestRedeal()
        return observation.legal_actions[0]


class RunnerTests(unittest.TestCase):
    """Tests for play_deal, run_simulation, start_contract, replay_game and the CLI."""

    def test_seeded_configuration_reproduces_every_event(self):
        """Checks the same seeds and agents produce exactly the same events."""

        for names in (("random",) * 4, ("rule",) * 4, ("random", "rule", "random", "rule")):
            record = run_simulation(names, seed=42, agent_seed=7, deals=3)
            self.assertEqual(record, run_simulation(names, seed=42, agent_seed=7, deals=3))
            self.assertEqual(record["status"], "complete")

    def test_complete_matches_to_forty_one(self):
        """Checks matches run until a team reaches 41."""

        configurations = [(("random",) * 4, 7), (("rule",) * 4, 42),
                          (("random", "rule", "random", "rule"), 42)]
        for names, seed in configurations:
            record = run_simulation(names, seed=seed, agent_seed=7, match=True)
            self.assertEqual(record["status"], "complete")
            game = record["games"][0]
            self.assertIn(game["winner"], (0, 1))
            self.assertGreaterEqual(game["scores"][game["winner"]], 41)
            self.assertGreater(len(game["results"]), 1)

    def test_random_bidding_can_leave_a_match_unfinished(self):
        """Checks a match that hits the deal limit is reported as stopped, not finished."""

        record = run_simulation(("random",) * 4, seed=42, agent_seed=7, match=True, max_deals=20)
        self.assertEqual(record["status"], "stopped")
        self.assertIsNone(record["games"][0]["winner"])
        self.assertEqual(len(record["games"][0]["results"]), 20)

    def test_replay_independent_deals_and_matches(self):
        """Checks both independent deals and full matches replay exactly."""

        for match in (False, True):
            record = run_simulation(("random",) * 4, seed=23, agent_seed=8, deals=3, match=match)
            for saved in record["games"]:
                game = replay_game(json.loads(json.dumps(saved)))
                self.assertEqual(list(game.scores), saved["scores"])

    def test_replay_detects_tampering(self):
        """Checks replay fails if a logged score has been edited."""

        record = run_simulation(seed=42)["games"][0]
        record = deepcopy(record)
        record["scores"][0] += 1
        with self.assertRaises(ValueError):
            replay_game(record)

    def test_controlled_contract_rejects_invalid_arguments_atomically(self):
        """Checks start_contract rejects illegal contracts without changing the game."""

        game = Game(42)
        before = pickle.dumps(game)
        for bidder, bid, trump in ((1, 7, "S"), (4, 7, Suit.SPADES),
                                   (1, 6, Suit.SPADES), (True, 7, Suit.SPADES)):
            with self.assertRaises(ValueError):
                start_contract(game, bidder, bid, trump)
            self.assertEqual(before, pickle.dumps(game))

    def test_replay_rejects_missing_deal(self):
        """Checks a log with no deal is rejected."""
        with self.assertRaises(ValueError):
            replay_game({"events": []})

    def test_redeal_limit_stops_instead_of_changing_rules(self):
        """Checks endless redeals stop the run instead of bending the rules."""

        # Only a no-J/Q/K/A redeal request can restart a deal now.
        no_honours = tuple(Card.parse(c) for c in "2C 3C 4C 5C 6C 7C 8C 9C 10C 2D 3D 4D 5D".split())
        game = Game(hands=hands_with(no_honours))
        with self.assertRaises(RunLimitExceeded):
            play_deal(game, (AlwaysRedeal(),) * 4, max_redeals=0)
        self.assertFalse(game.results)
        self.assertEqual(game.dealer, 0)
        self.assertEqual(game.events[-1]["reason"], "requested_redeal")

    def test_match_limit_reports_partial_results(self):
        """Checks a match stopped by the deal limit keeps the deals already played."""

        record = run_simulation(seed=42, match=True, max_deals=1)
        self.assertEqual(record["status"], "stopped")
        self.assertIn("1 scored deals", record["reason"])
        self.assertEqual(len(record["games"][0]["results"]), 1)
        self.assertIsNone(record["games"][0]["winner"])

    def test_environment_and_agent_randomness_are_separate(self):
        """Checks changing the agent seed does not change the cards dealt."""

        a = run_simulation(("random",) * 4, seed=12, agent_seed=1)
        b = run_simulation(("random",) * 4, seed=12, agent_seed=2)
        self.assertEqual(a["games"][0]["events"][0], b["games"][0]["events"][0])
        self.assertNotEqual(a["games"][0]["events"], b["games"][0]["events"])

    def test_cli_simulate_log_and_replay(self):
        """Checks the simulate command writes a log that the replay command accepts."""

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "game.json"
            with redirect_stdout(io.StringIO()):
                code = main(["simulate", "--seed", "42", "--deals", "2", "--log", str(path)])
                self.assertEqual(code, 0)
                self.assertEqual(main(["replay", str(path)]), 0)
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(len(saved["games"]), 2)
            self.assertIn("hands", saved["games"][0]["events"][0])

    def test_cli_rejects_invalid_time_budget(self):
        """Checks the CLI rejects a time budget that is not a real number (nan)."""
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(["simulate", "--seconds", "nan"]), 2)

    def test_cli_solve_reports_exact_endgame(self):
        """Checks the solve command reports an exact result for a small endgame."""

        output = io.StringIO()
        with redirect_stdout(output):
            code = main(["solve", "--seed", "42", "--bid", "8", "--remaining-tricks", "2"])
        self.assertEqual(code, 0)
        result = json.loads(output.getvalue())
        self.assertTrue(result["exact"])
        self.assertEqual(result["completed_depth"], 8)
