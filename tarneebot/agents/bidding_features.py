# =============================================================================
#  bidding_features.py  |  Features for estimating tricks
# -----------------------------------------------------------------------------
#  What lives here: hand and trump feature extraction.
#  Who uses it:     the dataset generator and the learned bidder.
#  Why separate:    training and live play use the same feature definitions.
# =============================================================================

from ..game.cards import Card, SUITS, Suit


FEATURE_COLUMNS = [
    "aces", "kings", "queens", "jacks", "high_card_points",
    "clubs", "diamonds", "hearts", "spades", "void_suits", "singletons",
    "trump_count", "trump_high_card_points", "trump_top_run",
]
"""Numeric inputs to the trick-count model, in CSV column order."""


def hand_features(hand: tuple[Card, ...], trump: Suit) -> dict[str, int]:
    """Computes the bidding features for a hand and proposed trump suit."""

    counts = [sum(card.suit == suit for card in hand) for suit in SUITS]
    trump_ranks = {card.rank for card in hand if card.suit == trump}

    # Count consecutive trump honours and cards starting from the ace.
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