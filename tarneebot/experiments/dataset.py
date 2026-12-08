# =============================================================================
#  dataset.py  |  The bidding dataset
# -----------------------------------------------------------------------------
#  What lives here: hand_features (turns a hand + trump into numbers) and
#                   generate_dataset (plays out many forced contracts and writes
#                   one CSV row per hand, with the tricks the team really took).
#  Who uses it:     the CLI's `dataset` command; train_bidding.py reads its CSV.
#  Why separate:    data collection for learning to bid, kept apart from play.
#                   See data/README.md for the column meanings.
# =============================================================================

import csv
import hashlib
from pathlib import Path
import random

from ..agents import make_agents
from ..agents.bidding_features import FEATURE_COLUMNS, hand_features
from ..game.cards import SUITS, deal_cards
from ..game.engine import Game, deal_identity
from ..game.rules import minimum_contract, team_of
from .logs import write_json
from .simulate import play_deal, start_contract

AUDIT_COLUMNS = ["base_deal_id", "layout_id", "base_index", "deal_seed", "fold",
                 "rotation", "bidder", "hand", "contract", "policy", "rollout", "continuation_seed"]
"""
Bookkeeping columns: seeds and IDs that let any row be regenerated.
These must NOT be used as model inputs.
"""

FIELDNAMES = AUDIT_COLUMNS + ["proposed_trump"] + FEATURE_COLUMNS + ["team_tricks"]
"""Full CSV column order. The label (what a model predicts) is team_tricks."""


def generate_dataset(output: str | Path, base_deals: int = 25, seed: int = 0,
                     agent_seed: int = 1, policy: str = "rule", rollouts: int = 1,
                     duplicates: bool = False) -> dict:
    """
    Generates the labeled bidding CSV and its metadata JSON file.

    Parameters
    ----------
    output : str or Path
        Where to write the CSV. The metadata goes next to it as .metadata.json.
    base_deals : int
        Number of random deals to start from.
    seed : int
        Seed for the deals.
    agent_seed : int
        Seed for the players who finish each deal.
    policy : str
        Who plays out each contract: "rule" or "random".
    rollouts : int
        Times each contract is played out (useful with a random policy).
    duplicates : bool
        Also rotate every deal one seat, so the same cards are played by the
        other team.

    Returns
    -------
    dict
        The metadata, also saved as JSON (row counts, seeds, columns, checksum).

    Raises
    ------
    ValueError
        If the counts or the policy are invalid.

    Notes
    -----
    For every layout, every seat as bidder and every suit as trump, the contract
    is forced at the minimum legal bid with start_contract(), then the deal is
    played to the end by `policy` agents. The label is how many tricks the
    bidder's team took. That is 25 deals x 2 layouts x 4 bidders x 4 trumps =
    800 rows for the included dataset.
    Each row gets a fold (0 to 4) from a hash of its base deal, so all rows from
    one deal share a fold. Cross-validation can then hold out whole deals and
    never test on a deal it trained on.
    """

    # Step 1: check settings and open the CSV.
    if type(base_deals) is not int or base_deals < 1 or type(rollouts) is not int or rollouts < 1:
        raise ValueError("base deals and rollouts must be positive")

    if policy not in ("random", "rule"):
        raise ValueError("dataset continuation policy must be random or rule")

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    # Separate seeded generators for the cards and for the players.
    environment_rng, policy_rng = random.Random(seed), random.Random(agent_seed)
    row_count = 0
    groups = set()

    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES, lineterminator="\n")
        writer.writeheader()

        for base_index in range(base_deals):
            # Step 2: deal a base deal and give it an ID and a fold.
            deal_seed = environment_rng.randrange(2**63)
            original = deal_cards(random.Random(deal_seed))
            base_id = deal_identity(original)
            groups.add(base_id)

            # Keep all trump options, seats, rollouts, and seat swaps together.
            fold = int(hashlib.sha256(base_id.encode("ascii")).hexdigest(), 16) % 5

            # Step 3: for each layout, bidder and trump, force the contract and play it out.
            for rotation in (0, 1) if duplicates else (0,):
                hands = tuple(original[(seat - rotation) % 4] for seat in range(4))

                for bidder in range(4):
                    for trump in SUITS:
                        features = hand_features(hands[bidder], trump)
                        bid = minimum_contract(features["trump_count"])

                        for rollout in range(rollouts):
                            continuation_seed = policy_rng.randrange(2**63)

                            game = Game(deal_seed, hands=hands)
                            start_contract(game, bidder, bid, trump)
                            agents = make_agents((policy,) * 4, continuation_seed)
                            play_deal(game, agents)
                            game.assert_invariants()

                            # Step 4: write one row: audit columns, features, and the label.
                            writer.writerow({"base_deal_id": base_id, "layout_id": game.deal_id,
                                             "base_index": base_index, "deal_seed": deal_seed,
                                             "fold": fold, "rotation": rotation, "bidder": bidder,
                                             "hand": " ".join(map(str, hands[bidder])),
                                             "contract": bid, "policy": policy, "rollout": rollout,
                                             "continuation_seed": continuation_seed,
                                             "proposed_trump": trump.value, **features,
                                             "team_tricks": game.team_tricks[team_of(bidder)]})
                            row_count += 1

    # Step 5: write the metadata, including a checksum of the finished CSV.
    metadata = {"schema_version": 1, "base_deals": base_deals, "unique_base_deals": len(groups),
                "layouts": base_deals * (2 if duplicates else 1), "rows": row_count,
                "seed": seed, "agent_seed": agent_seed, "policy": policy,
                "rollouts": rollouts, "duplicates": duplicates,
                "feature_columns": ["proposed_trump"] + FEATURE_COLUMNS,
                "target_column": "team_tricks", "group_column": "base_deal_id",
                "fold_column": "fold", "audit_columns": AUDIT_COLUMNS,
                "label_definition": "Bidder partnership tricks after 13 tricks under the named continuation policy.",
                "contract_definition": "Minimum legal bid for this hand and proposed trump; auction is fixed, not predicted.",
                "fold_definition": "SHA256(base_deal_id) modulo 5; all related rows stay in one fold.",
                "csv_sha256": hashlib.sha256(output.read_bytes()).hexdigest()}

    write_json(output.with_suffix(".metadata.json"), metadata)
    return metadata
