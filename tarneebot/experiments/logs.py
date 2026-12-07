"""Replayable JSON game records.

A record holds every event of a Game, including the PRIVATE dealt hands, so it is
for experiments and debugging, never an agent input. replay_game() reapplies the
logged actions and checks the result is identical.
"""

import json
from pathlib import Path
from dataclasses import asdict

from ..game.engine import Game
from ..game.state import action_from_dict


def game_record(game: Game) -> dict:
    return {"seed": game.seed, "target_score": game.target_score,
            "events": game.events, "results": [asdict(result) for result in game.results],
            "scores": list(game.scores), "winner": game.match_winner}


def write_json(path: str | Path, data: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def replay_game(record: dict) -> Game:
    """Reapply the logged actions, checking every automatic event and final score."""
    starts = [event for event in record["events"] if event["kind"] == "deal_started"]
    if not starts:
        raise ValueError("log has no initial deal")
    first = starts[0]
    # Standard simulator records start from their recorded environment seed.
    game = Game(record["seed"], dealer=first["dealer"], target_score=record["target_score"])
    for event in record["events"]:
        if event["kind"] == "deal_started" and event["reason"] == "next_deal":
            game.start_next_deal()
        elif event["kind"] == "action":
            game.apply_action(event["player"], action_from_dict(event["action"]))
    # JSON conversion normalizes dataclass tuples to lists.
    if json.loads(json.dumps(game_record(game))) != json.loads(json.dumps(record)):
        raise ValueError("replayed game differs from the log")
    game.assert_invariants()
    return game
