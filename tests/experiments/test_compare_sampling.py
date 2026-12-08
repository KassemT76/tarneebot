# =============================================================================
#  test_compare_sampling.py  |  Tests for the paired policy comparison
# -----------------------------------------------------------------------------
#  What lives here: checks that run_leg seats the policies and records timings,
#                   that a pair replays the same deal, and that the script
#                   prints a summary and rejects bad options.
#  Who uses it:     python -m unittest.
#  Why separate:    benchmark numbers are only meaningful if the pairing is fair.
# =============================================================================

from contextlib import redirect_stderr, redirect_stdout
import io
import unittest

from tarneebot.agents.sampled_agent import SearchLimits
from tarneebot.experiments.compare_sampling import POLICIES, TimedAgent, main, run_leg
from tarneebot.game.engine import Game
from tarneebot.agents import RuleAgent
from tarneebot.game.state import Phase


LIMITS = SearchLimits(depth=1, max_nodes=50)
"""A tiny search budget so the tests run quickly."""


class CompareSamplingTests(unittest.TestCase):
    """Tests for TimedAgent, run_leg and main."""

    def test_timed_agent_only_times_card_play(self):
        """Checks TimedAgent passes actions through and times only play-phase decisions."""

        game = Game(seed=2)
        agent = TimedAgent(RuleAgent())
        observation = game.observation_for(game.current_player)
        self.assertEqual(agent.choose_action(observation), RuleAgent().choose_action(observation))
        self.assertNotEqual(observation.phase, Phase.PLAY)
        self.assertEqual(agent.seconds, [])

    def test_legs_share_the_deal_and_repeat(self):
        """Checks both legs of a pair play the same cards and a leg repeats exactly."""

        timings = {True: [], False: []}
        first = run_leg(3106, 0, ("weighted", "sampled"), 2, LIMITS, timings)
        second = run_leg(3106, 1, ("weighted", "sampled"), 2, LIMITS, timings)
        again = run_leg(3106, 0, ("weighted", "sampled"), 2, LIMITS, {True: [], False: []})

        self.assertEqual(first.deal_id, second.deal_id)
        self.assertEqual(first, again)
        self.assertEqual(sum(first.team_tricks), 13)

        # Each leg records two seats' worth of card plays per policy: 26 per leg.
        self.assertEqual(len(timings[True]), 52)
        self.assertEqual(len(timings[False]), 52)

    def test_same_policy_scores_mirror_across_legs(self):
        """Checks rule against rule gives mirrored results, so the paired margin is zero."""

        first = run_leg(7, 0, ("rule", "rule"), 1, LIMITS, {True: [], False: []})
        second = run_leg(7, 1, ("rule", "rule"), 1, LIMITS, {True: [], False: []})
        self.assertEqual(first.score_changes, second.score_changes)

    def test_main_prints_summary(self):
        """Checks main runs every pairing of policies and prints the summary lines."""

        for first, second in (("weighted", "sampled"), ("ridge", "rule")):
            output = io.StringIO()
            with redirect_stdout(output):
                main(["--first", first, "--second", second, "--pairs", "2",
                      "--samples", "1", "--depth", "1", "--nodes", "50"])
            text = output.getvalue()
            self.assertIn(f"{first} minus {second}", text)
            self.assertIn("95% paired bootstrap CI", text)
            self.assertIn(f"Contracts made, {second}", text)

    def test_main_rejects_bad_options(self):
        """Checks too few pairs, non-positive search settings and unknown policies are refused."""

        for argv in (["--pairs", "1"], ["--samples", "0"], ["--depth", "0"],
                     ["--nodes", "0"], ["--first", "human"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                main(argv)
        self.assertNotIn("human", POLICIES)


if __name__ == "__main__":
    unittest.main()
