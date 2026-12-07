"""Seeded headless play: single deals, whole matches, and fixed-contract setups."""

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
    pass


def play_deal(game: Game, agents: tuple[Agent, ...], max_redeals: int = 100) -> None:
    if len(agents) != 4 or type(max_redeals) is not int or max_redeals < 0:
        raise ValueError("need four agents and a nonnegative redeal limit")
    start = game.deal_number
    while not game.is_deal_over():
        if game.deal_number - start > max_redeals:
            raise RunLimitExceeded(f"exceeded {max_redeals} redeals without a scored deal")
        player = game.current_player
        observation = game.observation_for(player)
        game.apply_action(player, agents[player].choose_action(observation))


def start_contract(game: Game, bidder: int, bid: int, trump: Suit) -> None:
    """Use legal engine actions to fix a contract for a controlled experiment."""
    fresh = game.phase == Phase.REDEAL or (game.phase == Phase.AUCTION and not game.auction)
    if (not fresh or type(bidder) is not int or bidder not in range(4)
            or not isinstance(trump, Suit)
            or trump not in eligible_suits(game.hands[bidder], bid)):
        raise ValueError("contract is not legal for this fresh deal")
    while game.phase == Phase.REDEAL:
        game.apply_action(game.current_player, AcceptDeal())
    while game.current_player != bidder:
        game.apply_action(game.current_player, Pass())
    game.apply_action(bidder, Bid(bid))
    while game.phase == Phase.AUCTION:
        game.apply_action(game.current_player, Pass())
    game.apply_action(bidder, ChooseTrump(trump))


def run_simulation(names: tuple[str, ...] = ("rule",) * 4, seed: int = 0,
                   agent_seed: int = 1, deals: int = 1, match: bool = False,
                   max_deals: int = 500, max_redeals: int = 100,
                   target_score: int = 41, samples: int = 10,
                   limits: SearchLimits = SearchLimits(depth=3, max_nodes=1000),
                   decision_seconds: float | None = None) -> dict:
    if type(deals) is not int or deals < 1 or type(max_deals) is not int or max_deals < 1:
        raise ValueError("deal counts must be positive")
    agents = make_agents(names, agent_seed, samples, limits, decision_seconds)
    config = {"agents": list(names), "seed": seed, "agent_seed": agent_seed,
              "deals": deals, "match": match, "max_deals": max_deals,
              "max_redeals": max_redeals, "target_score": target_score,
              "samples": samples, "search_limits": asdict(limits),
              "decision_seconds": decision_seconds}
    record = {"schema_version": 1, "config": config, "status": "complete", "games": []}
    game = None
    try:
        if match:
            game = Game(seed, target_score=target_score)
            for _ in range(max_deals):
                play_deal(game, agents, max_redeals)
                if game.match_winner is not None:
                    break
                if len(game.results) == max_deals:
                    raise RunLimitExceeded(f"match did not finish within {max_deals} scored deals")
                game.start_next_deal()
            record["games"].append(game_record(game))
        else:
            if deals > max_deals:
                raise ValueError("requested deals exceed max_deals")
            seeds = random.Random(seed)
            for board in range(deals):
                game = Game(seeds.randrange(2**63), dealer=board % 4, target_score=target_score)
                play_deal(game, agents, max_redeals)
                record["games"].append(game_record(game))
                game = None
    except (RunLimitExceeded, EOFError, KeyboardInterrupt) as error:
        record["status"] = "stopped"
        record["reason"] = str(error) or "interrupted"
        if game is not None:
            record["games"].append(game_record(game))
    return record
