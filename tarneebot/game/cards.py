# =============================================================================
#  cards.py  |  Cards, suits, the deck, and dealing
# -----------------------------------------------------------------------------
#  What lives here: Card and Suit, the 52-card deck, sorting, and the deal.
#  Who uses it:     every other module; cards are the basic unit of the game.
#  Why separate:    cards know nothing about rules, turns, or players.
# =============================================================================

from dataclasses import dataclass
from enum import Enum
import random
from typing import Iterable


class Suit(str, Enum):
    """
    One of the four suits. The value is the letter used in card names (AS, 10H).

    Members
    -------
    CLUBS = "C", DIAMONDS = "D", HEARTS = "H", SPADES = "S"
    """

    CLUBS = "C"
    DIAMONDS = "D"
    HEARTS = "H"
    SPADES = "S"


SUITS = tuple(Suit)
"""All four suits in the order used for sorting and tie-breaking: clubs, diamonds, hearts, spades."""

RANK_NAMES = {11: "J", 12: "Q", 13: "K", 14: "A"}
"""Picture-card ranks and their letters. Ranks 2 to 10 print as numbers."""


@dataclass(frozen=True)
class Card:
    """
    One playing card. Immutable, so cards can go in sets and be used as dict keys.

    Attributes
    ----------
    suit : Suit
        The card's suit.
    rank : int
        2 to 14, where 11 = jack, 12 = queen, 13 = king and 14 = ace.
    """

    suit: Suit
    rank: int

    def __post_init__(self):
        """Checks that the suit and rank are valid as soon as a card is made."""

        if not isinstance(self.suit, Suit):
            raise ValueError("suit must be a Suit")

        if type(self.rank) is not int or not 2 <= self.rank <= 14:
            raise ValueError("rank must be an integer from 2 to 14")

    def __str__(self) -> str:
        """Returns the short card name, such as AS or 10H."""
        return f"{RANK_NAMES.get(self.rank, str(self.rank))}{self.suit.value}"

    @classmethod
    def parse(cls, text: str) -> "Card":
        """Builds a Card from a short name such as AS, 10H, or TH (T also means 10)."""

        text = text.strip().upper()
        if len(text) < 2:
            raise ValueError("use a card name such as AS or 10H")

        # The last character is the suit; everything before it is the rank.
        ranks = {"J": 11, "Q": 12, "K": 13, "A": 14, "T": 10}
        rank_text = text[:-1]
        rank = ranks[rank_text] if rank_text in ranks else int(rank_text)

        return cls(Suit(text[-1]), rank)


def card_key(card: Card) -> tuple[int, int]:
    """Returns a sort key that groups cards by suit, then orders them by rank."""
    return SUITS.index(card.suit), card.rank


def sorted_hand(cards: Iterable[Card]) -> tuple[Card, ...]:
    """Returns the cards sorted by suit, then rank, the way a hand is displayed."""
    return tuple(sorted(cards, key=card_key))


def full_deck() -> tuple[Card, ...]:
    """Returns all 52 cards in a fixed order (unshuffled)."""
    return tuple(Card(suit, rank) for suit in SUITS for rank in range(2, 15))


DEAL_PACKETS = (4, 4, 4, 1)
"""Cards each player receives per pass around the table: 4 + 4 + 4 + 1 = 13."""


def deal_cards(rng: random.Random, dealer: int = 0) -> tuple[tuple[Card, ...], ...]:
    """
    Shuffles the deck and deals four sorted 13-card hands, indexed by seat.
    Like the real table: counter-clockwise, in packets of 4-4-4-1, starting with
    the player on the dealer's right (seat dealer + 1) and ending with the dealer.
    """

    # Step 1: shuffle a fresh deck.
    deck = list(full_deck())
    rng.shuffle(deck)

    # Step 2: seating order for the deal, starting on the dealer's right.
    order = [(dealer + step) % 4 for step in range(1, 5)]
    hands = {seat: [] for seat in range(4)}

    # Step 3: hand out each packet size to every player in turn.
    position = 0
    for packet in DEAL_PACKETS:
        for seat in order:
            hands[seat].extend(deck[position:position + packet])
            position += packet

    return tuple(sorted_hand(hands[seat]) for seat in range(4))
