# =============================================================================
#  watch_session.py  |  Watching AI matches and saved logs (no Tkinter)
# -----------------------------------------------------------------------------
#  What lives here: WatchSettings (the setup for a live AI match), Step (one
#                   move on the timeline), and WatchSession, which keeps the
#                   whole match as a timeline you can step through both ways.
#  Who uses it:     ui/watch_gui.py (the watch window) and its tests.
#  Why separate:    the stepping logic can be tested without a screen.
#
#  Watch mode shows every hand, so this file reads the Game directly. That is
#  for display only: agents still get nothing but their own Observation.
# =============================================================================

import copy
from dataclasses import dataclass
import random

from ..agents import AI_NAMES, RidgeAgent, RuleAgent, make_agents
from ..agents.sampled_agent import SearchLimits, known_voids
from ..experiments.logs import game_record, replay_game
from ..game.cards import SUITS, Card, Suit, sorted_hand
from ..game.engine import Game, IllegalAction
from ..game.state import AcceptDeal, Action, Phase, action_from_dict, action_label
from .table_style import TEAM_NAMES

MAX_REDEALS = 100
"""Redeals in a row before a live match stops (the same limit as run_simulation)."""

MAX_DEALS = 500
"""Scored deals before a live match stops (the same limit as run_simulation)."""


@dataclass(frozen=True)
class WatchSettings:
    """
    The setup for a live match between four AI players.

    With the same settings and seeds, a watched match plays exactly like
    `python -m tarneebot simulate --match` with the same options. There is no
    time limit per decision, because one would break that.

    Attributes
    ----------
    agents : tuple of str
        One name from agents.AI_NAMES per seat, seat 0 first.
    seed : int or None
        Seed for the cards; None picks a fresh one.
    agent_seed : int or None
        Seed for the AI players; None picks a fresh one.
    samples : int
        Deals each search agent guesses per card decision.
    depth : int
        Search depth in card plays.
    nodes : int
        Node budget per sampled deal.
    target_score : int
        Score that wins the set.
    """

    agents: tuple[str, ...] = ("rule",) * 4
    seed: int | None = None
    agent_seed: int | None = None
    samples: int = 10
    depth: int = 3
    nodes: int = 1000
    target_score: int = 41

    def __post_init__(self):
        """Checks the settings, with messages meant for the person filling in the form."""

        if len(self.agents) != 4 or any(name not in AI_NAMES for name in self.agents):
            raise ValueError("Choose a computer agent for each of the four seats.")

        if any(s is not None and type(s) is not int for s in (self.seed, self.agent_seed)):
            raise ValueError("Seeds must be whole numbers.")

        if any(type(n) is not int or n < 1
               for n in (self.samples, self.depth, self.nodes, self.target_score)):
            raise ValueError("Samples, depth, nodes and target must be positive whole numbers.")


@dataclass(frozen=True)
class Step:
    """
    One entry on a watch timeline.

    Attributes
    ----------
    kind : str
        "action" (a player's move) or "next_deal" (the next deal starts).
    player : int or None
        The seat acting (None for "next_deal").
    action : Action or None
        The move (None for "next_deal").
    forced : bool
        True for a "keep hand" that was the only legal action. The viewer
        steps over these, as the desktop game does.
    notes : dict or None
        A search agent's card values for this move (see simulate.decision_notes).
    """

    kind: str
    player: int | None = None
    action: Action | None = None
    forced: bool = False
    notes: dict | None = None


def estimator_for(name: str) -> RuleAgent | None:
    """
    Returns an agent whose estimate_tricks() matches how `name` bids, or None
    for agents that do not estimate (random, human). "sampled" and "weighted"
    bid like RuleAgent; "full" bids like RidgeAgent.
    """

    if name in ("ridge", "full"):
        return RidgeAgent()

    if name in ("rule", "sampled", "weighted"):
        return RuleAgent()

    return None


class WatchSession:
    """
    One watched match: either live (AI players asked as the timeline grows) or
    a saved log (the timeline is complete from the start).

    The match is a timeline of Steps and a cursor. Moving forward reapplies a
    recorded step; only at the end of a live timeline is an agent asked for a
    new move. Moving back rebuilds the game from the last saved copy at a deal
    start. After going back, going forward replays what happened, so the agents'
    random generators never need rewinding.

    Attributes
    ----------
    names : tuple of str
        Agent name per seat.
    agents : tuple of Agent or None
        The live players, or None when watching a log.
    config : dict
        Settings for the saved log (seeds, agents, search limits).
    steps : list of Step
        The timeline.
    cursor : int
        How many steps have been applied to `game`.
    game : Game
        The game as it stands at the cursor.
    estimators : tuple
        Per seat, an agent used to show bid estimates (see estimator_for), or None.
    source : str
        Short description for the window, such as "Live match" or a file name.
    """

    def __init__(self, start: Game, names, agents=None, steps=(), config=None, source="Live match"):
        """
        Starts at the beginning of a timeline. Use live() or from_log() rather
        than calling this directly.
        """

        self.names = tuple(names)
        self.agents = agents
        self.config = dict(config or {})
        self.source = source
        self.estimators = tuple(estimator_for(name) for name in self.names)
        self.steps: list[Step] = list(steps)
        self._snapshots = {0: copy.deepcopy(start)}
        self.game = start
        self.cursor = 0

        # Live: play any forced "keep hand" turns of the first deal right away.
        self._play_forced()

        # Start at the first position worth showing (past forced steps).
        while not self._rests(self.cursor):
            self._apply(self.steps[self.cursor])

    @classmethod
    def live(cls, settings: WatchSettings) -> "WatchSession":
        """Starts a live match between the chosen AI players, picking any missing seeds."""

        fresh = random.SystemRandom()
        seed = settings.seed if settings.seed is not None else fresh.randrange(1, 1_000_000)
        agent_seed = (settings.agent_seed if settings.agent_seed is not None
                      else fresh.randrange(1, 1_000_000))
        limits = SearchLimits(settings.depth, settings.nodes)

        # Same game and players as run_simulation(match=True), so seeds give the same match.
        game = Game(seed, target_score=settings.target_score)
        agents = make_agents(settings.agents, agent_seed, settings.samples, limits)
        config = {"agents": list(settings.agents), "seed": seed, "agent_seed": agent_seed,
                  "deals": 1, "match": True, "max_deals": MAX_DEALS, "max_redeals": MAX_REDEALS,
                  "target_score": settings.target_score, "samples": settings.samples,
                  "search_limits": {"depth": settings.depth, "max_nodes": settings.nodes,
                                    "time_seconds": None},
                  "decision_seconds": None, "notes": True}

        return cls(game, settings.agents, agents, config=config,
                   source=f"Live match, seed {seed}, agent seed {agent_seed}")

    @classmethod
    def from_log(cls, record: dict, index: int = 0, source: str = "Saved log") -> "WatchSession":
        """
        Loads one game from a simulator log (the format of `simulate --log`).

        Parameters
        ----------
        record : dict
            The whole log: {"schema_version", "config", "games", ...}.
        index : int
            Which game in the log to show.
        source : str
            Description shown in the window, usually the file name.

        Returns
        -------
        WatchSession
            A session whose timeline holds every move of that game.

        Raises
        ------
        ValueError
            If the log is not a version 1 log, the index is out of range, or
            the game does not replay exactly.
        """

        # Step 1: check the log and replay it; replay_game raises if anything differs.
        games = record.get("games") if isinstance(record, dict) else None
        if record.get("schema_version") != 1 or not games:
            raise ValueError("Expected a version 1 simulator log that contains games.")

        if type(index) is not int or index not in range(len(games)):
            raise ValueError("That game is not in the log.")

        game_log = games[index]
        replay_game(game_log)

        # Step 2: rebuild the timeline, marking forced "keep hand" steps and
        # attaching each search decision's notes to its action.
        first = next(e for e in game_log["events"] if e["kind"] == "deal_started")
        game = Game(game_log["seed"], dealer=first["dealer"], target_score=game_log["target_score"])
        start = copy.deepcopy(game)
        notes = {note["action"]: {k: v for k, v in note.items() if k != "action"}
                 for note in game_log.get("notes", [])}
        steps, action_number = [], 0

        for event in game_log["events"]:
            if event["kind"] == "deal_started" and event["reason"] == "next_deal":
                game.start_next_deal()
                steps.append(Step("next_deal"))

            elif event["kind"] == "action":
                player, action = event["player"], action_from_dict(event["action"])
                forced = game.legal_actions(player) == (AcceptDeal(),)
                game.apply_action(player, action)
                steps.append(Step("action", player, action, forced, notes.get(action_number)))
                action_number += 1

        # Step 3: the names come from the log's config; older logs may not have them.
        names = record.get("config", {}).get("agents") or ["?"] * 4
        if len(games) > 1:
            source = f"{source}, game {index + 1} of {len(games)}"

        return cls(start, names, None, steps, record.get("config"), source)

    # ----- Moving along the timeline ------------------------------------------

    @property
    def live_match(self) -> bool:
        """True when the agents are playing now (not a loaded log)."""
        return self.agents is not None

    @property
    def at_end(self) -> bool:
        """True when every recorded step has been applied."""
        return self.cursor == len(self.steps)

    def _rests(self, position: int) -> bool:
        """Checks whether the viewer may stop at `position` (no forced step comes next)."""
        return position == len(self.steps) or not self.steps[position].forced

    def _apply(self, step: Step):
        """Applies one step to the game, saving a copy of the game at each new deal."""

        if step.kind == "next_deal":
            self.game.start_next_deal()
        else:
            self.game.apply_action(step.player, step.action)

        self.cursor += 1

        if step.kind == "next_deal" and self.cursor not in self._snapshots:
            self._snapshots[self.cursor] = copy.deepcopy(self.game)

    def _seek(self, position: int):
        """
        Moves the cursor to `position`: forward by applying steps, or back by
        copying the last deal-start snapshot and replaying from there.
        """

        if position < self.cursor:
            self.game, self.cursor = self._game_at(position), position

        while self.cursor < position:
            self._apply(self.steps[self.cursor])

    def _game_at(self, position: int) -> Game:
        """Returns a new Game as it stood after `position` steps, leaving self.game alone."""

        base = max(k for k in self._snapshots if k <= position)
        game = copy.deepcopy(self._snapshots[base])

        for step in self.steps[base:position]:
            if step.kind == "next_deal":
                game.start_next_deal()
            else:
                game.apply_action(step.player, step.action)

        return game

    def can_step_back(self) -> bool:
        """Checks whether there is an earlier position to go back to."""
        return any(self._rests(p) for p in range(self.cursor))

    def step_back(self) -> bool:
        """Goes back one move (skipping forced steps). Returns False at the start."""

        earlier = [p for p in range(self.cursor) if self._rests(p)]
        if not earlier:
            return False

        self._seek(earlier[-1])
        return True

    def step_forward(self) -> bool:
        """
        Replays the next recorded move (and any forced steps after it). Returns
        False at the end of the timeline, where a live match needs extend() or turn().
        """

        if self.at_end:
            return False

        position = self.cursor + 1
        while not self._rests(position):
            position += 1

        self._seek(position)
        return True

    def go_to_end(self):
        """Jumps to the end of the timeline."""
        self._seek(len(self.steps))

    # ----- Growing a live timeline ---------------------------------------------

    def limit_message(self) -> str | None:
        """Returns why a live match stopped (a safety limit), else None."""

        if not self.live_match or not self.at_end:
            return None

        # Count redeals since the last ordinary deal start.
        redeals = 0
        for event in reversed(self.game.events):
            if event["kind"] == "deal_started":
                if event["reason"] != "requested_redeal":
                    break
                redeals += 1

        if redeals > MAX_REDEALS:
            return f"Stopped after {MAX_REDEALS} redeals in a row."

        if len(self.game.results) >= MAX_DEALS and self.game.match_winner is None:
            return f"Stopped after {MAX_DEALS} scored deals."

        return None

    def extend(self) -> bool:
        """
        At the end of a live match whose deal is over, adds a "next deal" step
        (plus any forced "keep hand" steps) and applies it. Returns True if it did.
        """

        if (not self.live_match or not self.at_end or self.limit_message()
                or self.game.phase != Phase.DEAL_OVER):
            return False

        self.steps.append(Step("next_deal"))
        self._apply(self.steps[-1])
        self._play_forced()
        return True

    def turn(self):
        """
        Returns (seat, agent, observation) when a live agent must choose the next
        move, else None (a log, not at the end, the deal or match over, or a limit hit).
        """

        game = self.game
        if (not self.live_match or not self.at_end or self.limit_message()
                or game.current_player is None):
            return None

        player = game.current_player
        return player, self.agents[player], game.observation_for(player)

    def record(self, player: int, action: Action, notes: dict | None = None):
        """
        Adds an agent's chosen move to the end of a live timeline and applies it.

        Raises
        ------
        IllegalAction
            If this is not a live match at its end, or the move is illegal.
        """

        if not self.live_match or not self.at_end:
            raise IllegalAction("moves can only be added at the end of a live match")

        # Check first, so a bad move never reaches the timeline.
        if action not in self.game.legal_actions(player):
            raise IllegalAction(f"illegal action for seat {player}: {action}")

        self.steps.append(Step("action", player, action, False, notes))
        self._apply(self.steps[-1])
        self._play_forced()

    def _play_forced(self):
        """
        At the end of a live match, plays forced "keep hand" turns at once. The
        agent is still asked (it can only say keep) so its random generator stays
        in step with run_simulation.
        """

        game = self.game
        while (self.live_match and self.at_end and game.phase == Phase.REDEAL
               and game.legal_actions(game.current_player) == (AcceptDeal(),)):
            player = game.current_player
            action = self.agents[player].choose_action(game.observation_for(player))
            self.steps.append(Step("action", player, action, True))
            self._apply(self.steps[-1])

    # ----- What the window shows ----------------------------------------------

    def seat_name(self, seat: int) -> str:
        """Returns a seat's label, such as "Seat 1 (weighted)"."""
        return f"Seat {seat} ({self.names[seat]})"

    def moves(self) -> tuple[int, int]:
        """Counts (moves shown so far, moves on the timeline), leaving out forced steps."""

        done = sum(not step.forced for step in self.steps[:self.cursor])
        return done, sum(not step.forced for step in self.steps)

    def hand(self, seat: int) -> tuple[Card, ...]:
        """Returns a seat's current cards, sorted by suit then rank."""
        return sorted_hand(self.game.hands[seat])

    def estimates(self, seat: int) -> dict[Suit, float] | None:
        """
        Returns the seat's estimated tricks for each trump suit, the numbers its
        bidding is based on. Only before card play, and None for agents without one.
        """

        estimator = self.estimators[seat]
        if estimator is None or self.game.phase not in (Phase.REDEAL, Phase.AUCTION, Phase.TRUMP):
            return None

        hand = tuple(self.game.hands[seat])
        return {suit: estimator.estimate_tricks(hand, suit) for suit in SUITS}

    def last_move(self) -> Step | None:
        """Returns the latest move that was not forced (the one just shown), or None."""

        for step in reversed(self.steps[:self.cursor]):
            if step.kind == "next_deal":
                return None
            if not step.forced:
                return step

        return None

    def played_cards(self) -> dict[Suit, tuple[Card, ...]]:
        """Returns the cards played so far this deal, grouped by suit, high cards first."""

        plays = [play.card for trick in self.game.completed_tricks for play in trick.plays]
        plays += [play.card for play in self.game.current_trick]

        return {suit: tuple(sorted((c for c in plays if c.suit == suit),
                                   key=lambda c: -c.rank)) for suit in SUITS}

    def voids(self) -> tuple[frozenset, ...]:
        """Returns, per seat, the suits it has shown it is out of (it did not follow suit)."""
        return known_voids(self.game.observation_for(0))

    def history_lines(self, limit: int = 40) -> list[str]:
        """
        Turns the current game's event log into short lines for the side panel.

        Parameters
        ----------
        limit : int
            How many of the most recent lines to return.

        Returns
        -------
        list of str
            Lines such as "Seat 1 (rule): bid 8". Every hand is visible in watch
            mode, but the history lists only the moves.
        """

        lines = []

        for event in self.game.events:
            kind = event["kind"]

            if kind == "deal_started":
                reason = {"initial": "first deal", "next_deal": "new deal",
                          "requested_redeal": "no-honours redeal"}.get(event["reason"], event["reason"])
                lines.append(f"-- Deal {event['deal_number']}: {reason}; dealer seat {event['dealer']} --")

            elif kind == "action":
                if event["action"]["kind"] != "accept":
                    action = action_from_dict(event["action"])
                    lines.append(f"{self.seat_name(event['player'])}: {action_label(action)}")

            elif kind == "contract":
                lines.append(f"Contract: seat {event['bidder']} bids {event['bid']}, trump {event['trump']}")

            elif kind == "trick_completed":
                lines.append(f"Seat {event['winner']} won the trick.")

            elif kind == "deal_scored":
                changes = event["score_changes"]
                lines.append(f"Deal scored: {TEAM_NAMES[0]} {changes[0]:+d}, {TEAM_NAMES[1]} {changes[1]:+d}")

            elif kind == "match_won":
                lines.append(f"{TEAM_NAMES[event['team']]} won the set.")

        return lines[-limit:]

    def log_record(self) -> dict:
        """
        Builds a log of the whole timeline (not just up to the cursor), in the
        format of `simulate --log`, with the search notes. `replay` accepts it.
        """

        # Build the end of the timeline on a copy, so the view stays where it is.
        end = self.game if self.at_end else self._game_at(len(self.steps))

        actions = [step for step in self.steps if step.kind == "action"]
        notes = [{"action": number, **step.notes}
                 for number, step in enumerate(actions) if step.notes]
        complete = end.phase == Phase.MATCH_OVER

        return {"schema_version": 1, "config": self.config,
                "status": "complete" if complete else "stopped",
                **({} if complete else {"reason": "Saved from the watch window before the set ended."}),
                "games": [game_record(end, notes)]}
