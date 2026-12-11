# =============================================================================
#  simulate.py  |  Headless games between agents
# -----------------------------------------------------------------------------
#  What lives here: play_deal (one deal), run_simulation (many deals or a full
#                   match, returned as a replayable record), start_contract
#                   (forces a chosen contract for experiments), and
#                   decision_notes (what a search agent thought of each card).
#  Who uses it:     the CLI's simulate/play/solve commands, dataset.py, tests.
#  Why separate:    the loop that asks agents for moves and feeds them to the
#                   engine, kept apart from any window or terminal display.
# =============================================================================

from dataclasses import asdict
import random

from ..agents import Agent, make_agents
from ..agents.sampled_agent import SearchLimits
from ..game.cards import Suit
from ..game.engine import Game
from ..game.rules import eligible_suits
from ..game.state import AcceptDeal, Bid, ChooseTrump, Pass, Phase
from .logs import game_record


class RunLimitExceeded(RuntimeError):
    """Raised when a run hits one of its safety limits (too many redeals or deals)."""


def decision_notes(agent: Agent) -> dict | None:
    """
    Returns what a search agent thought of each card in its last decision:
    {"card_values": {card: average value}, "samples": n}. Returns None for
    other agents and for decisions that were not a real card choice.
    Call it right after choose_action(); it only reads, so play is unchanged.
    """

    stats = getattr(agent, "last_stats", None)
    if not stats:
        return None

    return {"card_values": dict(stats["mean_values"]), "samples": stats["samples"]}


def play_deal(game: Game, agents: tuple[Agent, ...], max_redeals: int = 100,
              notes: list[dict] | None = None) -> None:
    """
    Plays the game's current deal to the end, asking each agent for its move.

    Parameters
    ----------
    game : Game
        The game whose current deal is played.
    agents : tuple of Agent
        One player per seat.
    max_redeals : int
        Safety limit on redeals in a row.
    notes : list of dict or None
        If given, each search decision's decision_notes() is appended to it,
        tagged with the action's number in the game (0 = the game's first action).

    Raises
    ------
    RunLimitExceeded
        If players keep asking for redeals.
    """

    if len(agents) != 4 or type(max_redeals) is not int or max_redeals < 0:
        raise ValueError("need four agents and a nonnegative redeal limit")

    start = game.deal_number
    action_number = sum(event["kind"] == "action" for event in game.events)

    while not game.is_deal_over():
        if game.deal_number - start > max_redeals:
            raise RunLimitExceeded(f"exceeded {max_redeals} redeals without a scored deal")

        # Each agent sees only its own Observation, never the Game.
        player = game.current_player
        observation = game.observation_for(player)
        action = agents[player].choose_action(observation)

        if notes is not None:
            note = decision_notes(agents[player])
            if note is not None:
                notes.append({"action": action_number, **note})

        game.apply_action(player, action)
        action_number += 1


def start_contract(game: Game, bidder: int, bid: int, trump: Suit) -> None:
    """
    Forces a chosen contract on a fresh deal, using only legal engine actions:
    everyone keeps their hand, the others pass, `bidder` bids, and picks `trump`.
    Used to set up controlled experiments and tests.
    """

    # Step 1: check the deal has not started and the contract is legal for this hand.
    fresh = game.phase == Phase.REDEAL or (game.phase == Phase.AUCTION and not game.auction)
    if (not fresh or type(bidder) is not int or bidder not in range(4)
            or not isinstance(trump, Suit)
            or trump not in eligible_suits(game.hands[bidder], bid)):
        raise ValueError("contract is not legal for this fresh deal")

    # Step 2: everyone keeps their hand.
    while game.phase == Phase.REDEAL:
        game.apply_action(game.current_player, AcceptDeal())

    # Step 3: pass around to the bidder, bid, and let everyone else pass.
    while game.current_player != bidder:
        game.apply_action(game.current_player, Pass())

    game.apply_action(bidder, Bid(bid))

    while game.phase == Phase.AUCTION:
        game.apply_action(game.current_player, Pass())

    # Step 4: the bidder chooses trump.
    game.apply_action(bidder, ChooseTrump(trump))


def run_simulation(names: tuple[str, ...] = ("rule",) * 4, seed: int = 0,
                   agent_seed: int = 1, deals: int = 1, match: bool = False,
                   max_deals: int = 500, max_redeals: int = 100,
                   target_score: int = 41, samples: int = 10,
                   limits: SearchLimits = SearchLimits(depth=3, max_nodes=1000),
                   decision_seconds: float | None = None, notes: bool = False) -> dict:
    """
    Plays independent deals, or one full match, between four agents.

    Parameters
    ----------
    names : tuple of str
        One agent name per seat (see agents.AGENT_NAMES).
    seed : int
        Seed for the cards.
    agent_seed : int
        Seed for the agents' own randomness.
    deals : int
        Number of independent deals to play. Ignored when `match` is True.
    match : bool
        Play one match to `target_score` instead of independent deals.
    max_deals : int
        Safety limit on scored deals.
    max_redeals : int
        Safety limit on redeals in a row within one deal.
    target_score : int
        Score that wins a match.
    samples, limits, decision_seconds
        Settings passed to any SampledSearchAgent (see make_agents).
    notes : bool
        Also save each search decision's card values (decision_notes) in every
        game record under "notes", for the GUI's watch mode.

    Returns
    -------
    dict
        A replayable record: {"schema_version", "config", "status", "games"}.
        "status" is "complete", or "stopped" with a "reason".

    Raises
    ------
    ValueError
        If the deal counts are invalid.

    Notes
    -----
    Independent deals each get a fresh Game, with seeds drawn from `seed` and
    the dealer rotating 0, 1, 2, 3, so every deal is scored on its own. A match
    plays deals in one Game until a team reaches the target score. Hitting a
    safety limit, a human quitting, or Ctrl+C stops the run early; the record
    keeps everything played so far.
    """

    if type(deals) is not int or deals < 1 or type(max_deals) is not int or max_deals < 1:
        raise ValueError("deal counts must be positive")

    # Step 1: build the players and record the settings for the log.
    agents = make_agents(names, agent_seed, samples, limits, decision_seconds)

    config = {"agents": list(names), "seed": seed, "agent_seed": agent_seed,
              "deals": deals, "match": match, "max_deals": max_deals,
              "max_redeals": max_redeals, "target_score": target_score,
              "samples": samples, "search_limits": asdict(limits),
              "decision_seconds": decision_seconds}

    # Only mention notes when they are on, so older logs keep the same config.
    if notes:
        config["notes"] = True

    record = {"schema_version": 1, "config": config, "status": "complete", "games": []}
    game, game_notes = None, None

    try:
        if match:
            # Step 2a: one match, deal after deal in the same Game.
            game = Game(seed, target_score=target_score)
            game_notes = [] if notes else None

            for _ in range(max_deals):
                play_deal(game, agents, max_redeals, game_notes)

                if game.match_winner is not None:
                    break

                if len(game.results) == max_deals:
                    raise RunLimitExceeded(f"match did not finish within {max_deals} scored deals")

                game.start_next_deal()

            record["games"].append(game_record(game, game_notes))

        else:
            # Step 2b: independent deals, each in its own Game.
            if deals > max_deals:
                raise ValueError("requested deals exceed max_deals")

            seeds = random.Random(seed)

            for board in range(deals):
                game = Game(seeds.randrange(2**63), dealer=board % 4, target_score=target_score)
                game_notes = [] if notes else None
                play_deal(game, agents, max_redeals, game_notes)
                record["games"].append(game_record(game, game_notes))
                game = None

    except (RunLimitExceeded, EOFError, KeyboardInterrupt) as error:
        # Step 3: stopped early; keep the unfinished game in the record too.
        record["status"] = "stopped"
        record["reason"] = str(error) or "interrupted"

        if game is not None:
            record["games"].append(game_record(game, game_notes))

    return record
