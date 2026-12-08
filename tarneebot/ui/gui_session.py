# =============================================================================
#  gui_session.py  |  The desktop game's controller (no Tkinter)
# -----------------------------------------------------------------------------
#  What lives here: Settings (the match setup) and GuiSession, which owns the
#                   Game and the AI players, applies moves, tracks sets won,
#                   and builds the history text and the replay log.
#  Who uses it:     gui.py, and the GUI tests.
#  Why separate:    it holds no widgets, so all of the GUI's game logic can be
#                   tested without a screen.
# =============================================================================

from dataclasses import dataclass
import random

from ..agents import make_agents
from ..agents.sampled_agent import SearchLimits
from ..experiments.logs import game_record
from ..game.engine import Game, IllegalAction
from ..game.state import AcceptDeal, Action, Observation, Phase, action_from_dict, action_label


@dataclass(frozen=True)
class Settings:
    """
    The setup for a desktop match.

    A seed of None means "pick a fresh one", so every New match deals new cards.
    Pass an explicit seed to replay a match exactly (for experiments and bug reports).

    Attributes
    ----------
    seed : int or None
        Seed for the cards.
    agent_seed : int or None
        Seed for the AI players.
    human_seat : int
        The seat (0 to 3) the person plays.
    ai : str
        AI type for the other three seats: "rule", "random" or "sampled".
    """

    seed: int | None = None
    agent_seed: int | None = None
    human_seat: int = 0
    ai: str = "rule"

    def __post_init__(self):
        """Checks the settings, with messages meant for the person filling in the form."""

        if any(s is not None and type(s) is not int for s in (self.seed, self.agent_seed)):
            raise ValueError("Seeds must be whole numbers.")

        if type(self.human_seat) is not int or self.human_seat not in range(4):
            raise ValueError("Your seat must be 0, 1, 2, or 3.")

        if self.ai not in ("rule", "random", "sampled"):
            raise ValueError("Choose rule, random, or sampled AI.")


class GuiSession:
    """
    One desktop session: a run of sets between the human and three AI players.

    A set is one Game played to 41. When it ends, next_set() starts another at
    0-0; the team that wins the most sets wins the session.

    Attributes
    ----------
    settings : Settings
        The match setup.
    seed, agent_seed : int
        The seeds actually used (picked at random if the settings left them None).
    game : Game
        The set being played.
    finished_sets : list of Game
        Earlier sets, kept for the tally and the replay log.
    names : tuple of str
        Agent name per seat ("human" for the human's seat).
    agents : tuple of Agent
        The players; the human's seat holds a HumanAgent that the GUI never calls.
    """

    def __init__(self, settings: Settings = Settings()):
        """
        Picks the seeds, deals the first set, and creates the AI players.

        Parameters
        ----------
        settings : Settings
            Seat, AI type and optional seeds.
        """

        # Step 1: use the given seeds, or pick fresh ones.
        self.settings = settings
        fresh = random.SystemRandom()
        self.seed = settings.seed if settings.seed is not None else fresh.randrange(1, 1_000_000)
        self.agent_seed = (settings.agent_seed if settings.agent_seed is not None
                           else fresh.randrange(1, 1_000_000))

        # Step 2: start the first set.
        # A session is a run of sets. A set is one game to 41; play as many as you like.
        self._set_seeds = random.Random(self.seed)
        self.finished_sets: list[Game] = []
        self.game = Game(self.seed, dealer=None)  # first dealer is picked at random

        # Step 3: create the players. The sampled AI gets a short time limit so the
        # window stays responsive.
        self.names = tuple("human" if p == settings.human_seat else settings.ai for p in range(4))
        self.agents = make_agents(self.names, self.agent_seed, samples=10,
                                  limits=SearchLimits(3, 1000), decision_seconds=0.35)

        self._deal_start = self.game.deal_number
        self._skip_forced_keeps()

    def seat_name(self, seat: int) -> str:
        """
        Returns a seat's name relative to the human: You, Right, Partner or Left.
        Play is counter-clockwise, so the next seat in turn order (seat + 1) is on your right.
        """
        return ("You", "Right", "Partner", "Left")[(seat - self.settings.human_seat) % 4]

    @property
    def set_number(self) -> int:
        """The number of the set being played, starting at 1."""
        return len(self.finished_sets) + 1

    def sets_won(self) -> tuple[int, int]:
        """Counts sets won by team 0 and team 1, including the current set if it just ended."""
        games = self.finished_sets + ([self.game] if self.game.match_winner is not None else [])
        return tuple(sum(g.match_winner == team for g in games) for team in range(2))

    def next_set(self):
        """Starts a new set at 0-0. The deal keeps passing counter-clockwise."""

        if self.game.match_winner is None:
            raise IllegalAction("the current set is not finished")

        self.finished_sets.append(self.game)
        self.game = Game(self._set_seeds.randrange(1, 1_000_000_000),
                         dealer=(self.game.dealer + 1) % 4)
        self._deal_start = self.game.deal_number
        self._skip_forced_keeps()

    def _skip_forced_keeps(self):
        """
        "Keep hand" is only a real choice for a hand with no J/Q/K/A. When it is the
        sole legal action, apply it automatically instead of making anyone click it.
        """

        game = self.game
        while (game.phase == Phase.REDEAL
               and game.legal_actions(game.current_player) == (AcceptDeal(),)):
            game.apply_action(game.current_player, AcceptDeal())

    def observation(self) -> Observation:
        """Returns what the human is allowed to see; the window draws only this."""
        return self.game.observation_for(self.settings.human_seat)

    def ai_turn(self):
        """
        Returns (seat, agent, observation) when it is an AI's turn, else None.
        Captured on the GUI thread so the worker only gets detached data.
        """

        player = self.game.current_player
        if player is None or player == self.settings.human_seat:
            return None

        return player, self.agents[player], self.game.observation_for(player)

    def apply_human(self, action: Action):
        """Applies the human's action, then skips any forced "keep hand" turns."""
        self.game.apply_action(self.settings.human_seat, action)
        self._skip_forced_keeps()

    def apply_ai(self, player: int, action: Action):
        """Applies an AI's action, refusing any attempt to act for the human's seat."""

        if player == self.settings.human_seat:
            raise IllegalAction("The AI cannot control the human seat.")

        self.game.apply_action(player, action)
        self._skip_forced_keeps()

    def next_deal(self):
        """Starts the next deal of the current set."""
        self.game.start_next_deal()
        self._deal_start = self.game.deal_number
        self._skip_forced_keeps()

    def limit_message(self) -> str | None:
        """Returns a message if a safety limit was hit (endless redeals or deals), else None."""

        if self.game.deal_number - self._deal_start > 100:
            return "Too many redeals. Start a new match or change the AI."

        if len(self.game.results) >= 500 and self.game.match_winner is None:
            return "Set paused after 500 scored deals. Start a new match."

        return None

    def replay_record(self) -> dict:
        """Builds a replay log of the whole session, in the same format as the CLI's --log."""

        complete = self.game.phase == Phase.MATCH_OVER

        return {"schema_version": 1,
                "config": {"seed": self.seed, "agent_seed": self.agent_seed,
                           "agents": list(self.names), "match": True, "samples": 10,
                           "search_limits": {"depth": 3, "max_nodes": 1000, "time_seconds": None},
                           "decision_seconds": 0.35},
                "status": "complete" if complete else "stopped",
                **({} if complete else {"reason": "Saved from the desktop game during a set."}),
                # One game record per set, so every set can be replayed and checked.
                "games": [game_record(g) for g in self.finished_sets + [self.game]]}

    def history_lines(self, limit: int = 12) -> list[str]:
        """
        Turns the current set's event log into short readable lines for the side panel.

        Parameters
        ----------
        limit : int
            How many of the most recent lines to return.

        Returns
        -------
        list of str
            Lines such as "Right: bid 8" or "Partner won the trick.".

        Notes
        -----
        Only public fields are read. A deal_started event also holds every
        player's PRIVATE hand, which must never be shown.
        """

        # Whitelist public fields. A deal_started event also has PRIVATE hands.
        lines = []

        for event in self.game.events:
            kind = event["kind"]

            if kind == "deal_started":
                reason = {"initial": "first deal", "next_deal": "new deal",
                          "requested_redeal": "no-honors redeal"}.get(event["reason"], event["reason"])
                dealer = self.seat_name(event["dealer"])
                lines.append(f"-- Deal {event['deal_number']}: {reason}; dealer: {dealer} --")

            elif kind == "action":
                # "Keep hand" actions are left out; they would only add noise.
                if event["action"]["kind"] != "accept":
                    action = action_from_dict(event["action"])
                    lines.append(f"{self.seat_name(event['player'])}: {action_label(action)}")

            elif kind == "contract":
                lines.append(f"Contract: {self.seat_name(event['bidder'])} {event['bid']}, "
                             f"trump {event['trump']}")

            elif kind == "trick_completed":
                lines.append(f"{self.seat_name(event['winner'])} won the trick.")

            elif kind == "deal_scored":
                team = self.settings.human_seat % 2
                changes = event["score_changes"]
                lines.append(f"Deal scored: us {changes[team]:+d}, them {changes[1 - team]:+d}")

        return lines[-limit:]
