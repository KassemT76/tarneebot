# =============================================================================
#  bidding_features.py  |  Features for estimating tricks
# -----------------------------------------------------------------------------
#  What lives here: hand_features() and FEATURE_COLUMNS, the numbers that
#                   describe a hand for a proposed trump suit.
#  Who uses it:     experiments/dataset.py (training data) and
#                   ridge_agent.py (live bidding).
#  Why separate:    training and live play use the same feature definitions.
# =============================================================================

from ..game.cards import Card, SUITS, Suit


FEATURE_COLUMNS = [
    "aces", "kings", "queens", "jacks", "high_card_points",
    "clubs", "diamonds", "hearts", "spades", "void_suits", "singletons",
    "trump_count", "trump_high_card_points", "trump_top_run",
]
"""Model inputs: facts about the bidder's hand (plus proposed_trump, added separately), in CSV column order."""


def hand_features(hand: tuple[Card, ...], trump: Suit) -> dict[str, int]:
    """
    Computes the model's input numbers for one hand and proposed trump suit:
    honour counts, high-card points (A=4, K=3, Q=2, J=1), suit lengths, voids,
    singletons, and trump length, points and unbroken run down from the ace.
    """

    counts = [sum(card.suit == suit for card in hand) for suit in SUITS]
    trump_ranks = {card.rank for card in hand if card.suit == trump}

    # Length of the unbroken trump sequence from the ace down (A, K, Q, ...).
    top_run = 0
    for rank in range(14, 1, -1):
        if rank not in trump_ranks:
            break
        top_run += 1

    return {
        "aces": sum(card.rank == 14 for card in hand),
        "kings": sum(card.rank == 13 for card in hand),
        "queens": sum(card.rank == 12 for card in hand),
        "jacks": sum(card.rank == 11 for card in hand),
        "high_card_points": sum(max(0, card.rank - 10) for card in hand),
        **dict(zip(("clubs", "diamonds", "hearts", "spades"), counts)),
        "void_suits": counts.count(0),
        "singletons": counts.count(1),
        "trump_count": len(trump_ranks),
        "trump_high_card_points": sum(max(0, rank - 10) for rank in trump_ranks),
        "trump_top_run": top_run,
    }
