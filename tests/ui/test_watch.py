# =============================================================================
#  test_watch.py  |  Tests for the watch mode (AI matches and saved logs)
# -----------------------------------------------------------------------------
#  What lives here: WatchSession tests (no screen needed) and WatchApp widget
#                   tests (skipped without Tkinter or a display).
#  Who uses it:     python -m unittest; in a headless container run under xvfb-run.
#  Why separate:    the watch window's stepping logic is tested through
#                   watch_session.py, the window itself only lightly.
# =============================================================================

import json
from pathlib import Path
import pickle
import tempfile
import unittest

from tarneebot.experiments.logs import game_record, replay_game
from tarneebot.experiments.simulate import decision_notes, run_simulation
from tarneebot.game.engine import IllegalAction
from tarneebot.game.state import AcceptDeal, Phase, PlayCard
from tarneebot.ui.watch_session import WatchSession, WatchSettings


def game_state(game):
    """Returns a comparable summary of a game: its record, hands, phase and current player."""
    return (json.dumps(game_record(game)), [list(map(str, hand)) for hand in game.hands],
            game.phase, game.current_player)


def play_live(session, limit=None):
    """Plays a live session to its end (or `limit` agent moves), asking the agents directly."""

    moves = 0
    while limit is None or moves < limit:
        if session.step_forward() or session.extend():
            continue

        turn = session.turn()
        if turn is None:
            break

        player, agent, observation = turn
        session.record(player, agent.choose_action(observation), decision_notes(agent))
        moves += 1

    return session


class WatchSessionTests(unittest.TestCase):
    """Tests for WatchSession and WatchSettings (no Tkinter needed)."""

    def test_live_match_equals_simulate_match(self):
        """Checks a watched match plays exactly like `simulate --match` with the same seeds."""

        names = ("weighted", "rule", "sampled", "random")
        session = play_live(WatchSession.live(WatchSettings(names, seed=5, agent_seed=9, samples=3)))
        reference = run_simulation(names, seed=5, agent_seed=9, match=True, samples=3, notes=True)

        record = json.loads(json.dumps(session.log_record()))
        expected = json.loads(json.dumps(reference))
        self.assertEqual(session.game.phase, Phase.MATCH_OVER)
        self.assertEqual(record["games"], expected["games"])
        self.assertEqual(record["status"], "complete")

    def test_back_then_forward_visits_the_same_states(self):
        """Checks stepping back through a log revisits every state seen going forward."""

        record = run_simulation(("rule", "random", "rule", "random"), seed=3, agent_seed=2, match=True)
        session = WatchSession.from_log(record)
        states = [pickle.dumps(session.game)]

        while session.step_forward():
            session.game.assert_invariants()
            states.append(pickle.dumps(session.game))

        self.assertTrue(session.at_end)
        self.assertEqual(session.game.match_winner, record["games"][0]["winner"])

        while session.step_back():
            states.pop()
            self.assertEqual(pickle.dumps(session.game), states[-1])

        self.assertEqual(len(states), 1)
        self.assertFalse(session.can_step_back())

    def test_replaying_after_rewind_does_not_ask_the_agents(self):
        """Checks going forward after a rewind replays the timeline instead of asking agents."""

        session = play_live(WatchSession.live(WatchSettings(("rule",) * 4, seed=1, agent_seed=1)), 30)
        end_state, length = game_state(session.game), len(session.steps)

        for _ in range(10):
            session.step_back()

        session.agents = tuple(object() for _ in range(4))  # any call would fail
        while not session.at_end:
            self.assertTrue(session.step_forward())

        self.assertEqual(len(session.steps), length)
        self.assertEqual(game_state(session.game), end_state)

    def test_moves_can_only_be_added_at_the_live_end(self):
        """Checks record() refuses moves for a log, mid-timeline, or illegal moves."""

        session = play_live(WatchSession.live(WatchSettings(("rule",) * 4, seed=2, agent_seed=2)), 8)
        player, agent, observation = session.turn()
        illegal = next(a for a in (AcceptDeal(), PlayCard(observation.hand[0]))
                       if a not in observation.legal_actions)
        before = pickle.dumps(session.game)

        with self.assertRaises(IllegalAction):
            session.record(player, illegal)
        self.assertEqual(before, pickle.dumps(session.game))

        session.step_back()
        self.assertIsNone(session.turn())
        with self.assertRaises(IllegalAction):
            session.record(player, agent.choose_action(observation))

        log = WatchSession.from_log(run_simulation(seed=2))
        self.assertIsNone(log.turn())
        self.assertFalse(log.extend())

    def test_forced_keeps_are_skipped(self):
        """Checks the viewer never stops before a forced "keep hand" step."""

        session = WatchSession.from_log(run_simulation(seed=4, deals=3), 1)
        positions = [session.cursor]
        while session.step_forward():
            positions.append(session.cursor)

        for position in positions[:-1]:
            self.assertFalse(session.steps[position].forced)
        self.assertTrue(any(step.forced for step in session.steps))

    def test_log_notes_reach_the_steps(self):
        """Checks search notes in a log are attached to the right card plays."""

        record = run_simulation(("weighted", "rule", "rule", "rule"), seed=6, agent_seed=3,
                                samples=2, notes=True)
        session = WatchSession.from_log(record)
        noted = [step for step in session.steps if step.notes]

        self.assertEqual(len(noted), len(record["games"][0]["notes"]))
        for step in noted:
            self.assertEqual(step.player, 0)
            self.assertIsInstance(step.action, PlayCard)
            self.assertIn(str(step.action.card), step.notes["card_values"])
            best = max(step.notes["card_values"].values())
            self.assertEqual(step.notes["card_values"][str(step.action.card)], best)

    def test_notes_do_not_change_play(self):
        """Checks logging notes leaves every event and score unchanged."""

        names = ("weighted", "sampled", "rule", "ridge")
        plain = run_simulation(names, seed=8, agent_seed=8, deals=2, samples=2)
        noted = run_simulation(names, seed=8, agent_seed=8, deals=2, samples=2, notes=True)

        for game, game_with_notes in zip(plain["games"], noted["games"]):
            self.assertEqual(game, {k: v for k, v in game_with_notes.items() if k != "notes"})
            replay_game(game_with_notes)

    def test_display_helpers(self):
        """Checks estimates, the card tracker, voids and history for a played-out deal."""

        record = run_simulation(("ridge", "random", "rule", "random"), seed=12, agent_seed=5)
        session = WatchSession.from_log(record)

        self.assertIsNotNone(session.estimates(0))
        self.assertIsNone(session.estimates(1))
        self.assertEqual(sum(len(c) for c in session.played_cards().values()), 0)

        session.go_to_end()
        self.assertIsNone(session.estimates(0))
        self.assertEqual(sum(len(c) for c in session.played_cards().values()), 52)
        for seat, suits in enumerate(session.voids()):
            for trick in session.game.completed_tricks:
                led = trick.plays[0].card.suit
                for play in trick.plays[1:]:
                    if play.player == seat and play.card.suit != led:
                        self.assertIn(led, suits)
        self.assertTrue(any("won the trick" in line for line in session.history_lines()))

    def test_bad_logs_and_settings_are_refused(self):
        """Checks broken logs and invalid watch settings raise ValueError."""

        record = run_simulation(seed=1)
        with self.assertRaises(ValueError):
            WatchSession.from_log({"schema_version": 2, "games": record["games"]})
        with self.assertRaises(ValueError):
            WatchSession.from_log(record, 5)

        tampered = json.loads(json.dumps(record))
        tampered["games"][0]["scores"][0] += 1
        with self.assertRaises(ValueError):
            WatchSession.from_log(tampered)

        for bad in ({"agents": ("rule",) * 3}, {"agents": ("human",) * 4},
                    {"seed": "1"}, {"samples": 0}):
            with self.assertRaises(ValueError):
                WatchSettings(**bad)

    def test_partial_live_log_replays(self):
        """Checks a log saved mid-match (and mid-timeline) is complete and replayable."""

        session = play_live(WatchSession.live(WatchSettings(("rule",) * 4, seed=3, agent_seed=3)), 70)
        for _ in range(5):
            session.step_back()
        cursor = session.cursor

        view = game_state(session.game)
        record = session.log_record()
        self.assertEqual(session.cursor, cursor)
        self.assertEqual(game_state(session.game), view)
        self.assertEqual(record["status"], "stopped")
        replay_game(json.loads(json.dumps(record["games"][0])))

        # Saving again gives the same log, and the view can still move on.
        self.assertEqual(session.log_record(), record)
        while session.step_forward():
            session.game.assert_invariants()
        self.assertEqual(game_state(session.game), game_state(replay_game(record["games"][0])))


class WatchWidgetTests(unittest.TestCase):
    """Tests for the real WatchApp window (skipped without Tkinter or a display)."""

    def setUp(self):
        """Opens a hidden watch window with the timer off, or skips if that is impossible."""

        try:
            import tkinter as tk
        except ImportError:
            self.skipTest("Tkinter is not installed")
        try:
            self.root = tk.Tk()
        except tk.TclError:
            self.skipTest("A display is not available")
        from tarneebot.ui.watch_gui import WatchApp
        self.root.withdraw()
        self.app = WatchApp(self.root, WatchSettings(("weighted", "rule", "sampled", "ridge"),
                                                     seed=11, agent_seed=4, samples=2),
                            auto_start=False)

    def tearDown(self):
        """Closes the window after each test."""
        if hasattr(self, "app") and not self.app.closed:
            self.app.close()

    def run_until_idle(self):
        """Lets the worker thread finish and applies its answer through _tick."""

        import time
        deadline = time.monotonic() + 20
        while self.app.inflight and time.monotonic() < deadline:
            self.app._tick()
            time.sleep(0.005)
        self.assertFalse(self.app.inflight, "AI worker did not answer")

    def test_step_and_back_through_a_live_deal(self):
        """Checks Step asks the AIs through the worker thread and Back rewinds."""

        self.app.playing = False
        for _ in range(25):
            self.app.step()
            self.run_until_idle()
            self.root.update_idletasks()

        self.assertIsNone(self.app.failure)
        done, _ = self.app.session.moves()
        self.assertGreaterEqual(done, 20)

        self.app.step_back()
        self.assertEqual(self.app.session.moves()[0], done - 1)
        self.app.step()
        self.assertEqual(self.app.session.moves()[0], done)

    def test_stale_worker_answer_is_ignored(self):
        """Checks an AI answer from a replaced match is dropped."""

        old = self.app.generation
        self.app.start_live(WatchSettings(("rule",) * 4, seed=2, agent_seed=2))
        before = pickle.dumps(self.app.session.game)
        self.app.queue.put((old, 0, AcceptDeal(), None, None))
        self.app._tick()
        self.assertEqual(before, pickle.dumps(self.app.session.game))

    def test_open_log_and_switch_games(self):
        """Checks a log with several games opens paused and each game can be shown."""

        record = run_simulation(("rule",) * 4, seed=7, deals=3, notes=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "log.json"
            path.write_text(json.dumps(record), encoding="utf-8")
            self.app.load_log(path)

        self.assertFalse(self.app.playing)
        self.assertEqual(len(self.app.game_box["values"]), 3)
        self.app.game_box.current(2)
        self.app._choose_game()
        self.assertEqual(self.app.session.game.seed, record["games"][2]["seed"])

        while self.app._advance():
            pass
        self.assertTrue(self.app.finished())
