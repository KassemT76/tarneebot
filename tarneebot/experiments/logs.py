# =============================================================================
#  logs.py  |  Replayable JSON game records
# -----------------------------------------------------------------------------
#  What lives here: game_record (turns a Game into a JSON-ready dict),
#                   write_json (saves it), and replay_game (replays a record
#                   and checks the result is identical).
#  Who uses it:     simulate.py, dataset.py, the CLI's --log and replay, the GUI.
#  Why separate:    records hold every event, including the PRIVATE dealt hands,
#                   so they are for experiments and debugging, never agent input.
# =============================================================================

import json
from pathlib import Path
from dataclasses import asdict

from ..game.engine import Game
from ..game.state import action_from_dict


def game_record(game: Game, notes: list[dict] | None = None) -> dict:
    """
    Packs a Game's seed, full event log, deal results and final scores into a dict.
    `notes` (search statistics per decision, from simulate.decision_notes) is
    added under "notes" when given; replay_game ignores it.
    """

    record = {"seed": game.seed, "target_score": game.target_score,
              "events": game.events, "results": [asdict(result) for result in game.results],
              "scores": list(game.scores), "winner": game.match_winner}

    if notes is not None:
        record["notes"] = notes

    return record


def write_json(path: str | Path, data: dict):
    """Saves `data` as indented JSON, creating the folder if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def replay_game(record: dict) -> Game:
    """
    Rebuilds a game by reapplying every logged action from the same seed, then
    checks the replay matches the record exactly (deals, tricks and scores).
    Raises ValueError if it does not.
    """

    # Step 1: start from the recorded seed and first dealer.
    starts = [event for event in record["events"] if event["kind"] == "deal_started"]
    if not starts:
        raise ValueError("log has no initial deal")

    first = starts[0]

    # Standard simulator records start from their recorded environment seed.
    game = Game(record["seed"], dealer=first["dealer"], target_score=record["target_score"])

    # Step 2: reapply the actions. Deals, tricks and scores happen automatically.
    for event in record["events"]:
        if event["kind"] == "deal_started" and event["reason"] == "next_deal":
            game.start_next_deal()
        elif event["kind"] == "action":
            game.apply_action(event["player"], action_from_dict(event["action"]))

    # Step 3: compare. JSON conversion normalizes dataclass tuples to lists.
    # Notes are commentary from the agents, not game events, so they are not compared.
    expected = {key: value for key, value in record.items() if key != "notes"}
    if json.loads(json.dumps(game_record(game))) != json.loads(json.dumps(expected)):
        raise ValueError("replayed game differs from the log")

    game.assert_invariants()
    return game
