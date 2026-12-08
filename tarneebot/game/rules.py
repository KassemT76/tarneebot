# =============================================================================
#  rules.py  |  Tarneeb rule functions
# -----------------------------------------------------------------------------
#  What lives here: the rules only (legal cards, trick winner, scoring).
#  Who uses it:     game/engine.py and every agent.
#  Why separate:    one place to change a rule; nothing here stores state.
# =============================================================================

from typing import Sequence

from .cards import Card, Suit, SUITS
from .state import PlayedCard


def team_of(player: int) -> int:
    """Computes the team (0 or 1) that a seat belongs to. Seats 0 and 2 are partners."""
    return player % 2


def minimum_contract(count: int) -> int:
    """
    Computes the lowest bid that allows a suit as trump, given how many cards
    of that suit the bidder holds: 7 for fewer than 7 cards, otherwise count + 1.
    """

    if type(count) is not int or not 0 <= count <= 13:
        raise ValueError("suit count must be in 0..13")

    return 7 if count < 7 else min(13, count + 1)


def eligible_suits(hand: Sequence[Card], bid: int) -> tuple[Suit, ...]:
    """Returns the suits this hand may choose as trump for a given bid."""

    if type(bid) is not int or not 7 <= bid <= 13:
        return ()

    # A suit is allowed when the bid meets that suit's minimum contract.
    return tuple(suit for suit in SUITS
                 if bid >= minimum_contract(sum(c.suit == suit for c in hand)))


def can_request_redeal(hand: Sequence[Card]) -> bool:
    """Checks whether a hand may ask for a redeal: only if it has no J, Q, K or A."""
    return not any(card.rank >= 11 for card in hand)


def legal_cards(hand: Sequence[Card], trick: Sequence[PlayedCard]) -> tuple[Card, ...]:
    """Returns the cards a player may play: they must follow the led suit if they can."""

    if trick:
        following = tuple(card for card in hand if card.suit == trick[0].card.suit)
        if following:
            return following

    # Leading, or void in the led suit: any card is legal (no need to trump).
    return tuple(hand)


def trick_winner(plays: Sequence[PlayedCard], trump: Suit) -> int:
    """Returns the seat that wins a trick: highest trump, else highest card of the led suit."""

    if not plays:
        raise ValueError("an empty trick has no winner")

    led = plays[0].card.suit

    def strength(play: PlayedCard) -> tuple[int, int]:
        """
        Ranks each play: trump beats the led suit, which beats any other suit.
        Within the same group, the higher rank wins.
        """
        suit = play.card.suit
        return (2 if suit == trump else 1 if suit == led else 0, play.card.rank)

    return max(plays, key=strength).player


def score_changes(bidder: int, bid: int, tricks: Sequence[int]) -> tuple[int, int]:
    """
    Computes each team's score change at the end of a deal.

    Parameters
    ----------
    bidder : int
        Seat (0 to 3) of the auction winner.
    bid : int
        Contract size, 7 to 13.
    tricks : sequence of int
        Tricks taken by team 0 and team 1; must sum to 13.

    Returns
    -------
    tuple of int
        (team 0 change, team 1 change).

    Raises
    ------
    ValueError
        If the contract or trick totals are invalid.

    Notes
    -----
    Made contract: bidders score their tricks, defenders score 0.
    Failed contract: bidders lose `bid`, defenders score their tricks.
    See docs/rules.md, "Scoring".
    """

    # Step 1: make sure the contract and trick counts are possible.
    if bidder not in range(4) or type(bid) is not int or not 7 <= bid <= 13:
        raise ValueError("invalid contract")

    if len(tricks) != 2 or any(type(n) is not int or n < 0 for n in tricks) or sum(tricks) != 13:
        raise ValueError("team trick totals must add to 13")

    # Step 2: apply the scoring rule from the bidding team's point of view.
    team = team_of(bidder)
    changes = [0, 0]

    if tricks[team] >= bid:
        changes[team] = tricks[team]
    else:
        changes[team] = -bid
        changes[1 - team] = tricks[1 - team]

    return tuple(changes)


def cheap_card_key(card: Card, trump: Suit) -> tuple[bool, int, int]:
    """
    Returns a sort key where the "cheapest" card to give away comes first:
    non-trump before trump, then low rank before high, then suit order to break ties.
    """
    return card.suit == trump, card.rank, SUITS.index(card.suit)
