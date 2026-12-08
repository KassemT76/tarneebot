# =============================================================================
#  state.py  |  Game phases, actions, observations, and result records
# -----------------------------------------------------------------------------
#  What lives here: small immutable records passed between the engine and
#                   the agents, plus converting actions to and from JSON/text.
#  Who uses it:     game/engine.py, every agent, the logs, the CLI and the GUI.
#  Why separate:    these are plain data with no rules, so everyone can share
#                   them without depending on the engine.
# =============================================================================

from dataclasses import dataclass
from enum import Enum
from typing import TypeAlias

from .cards import Card, Suit


class Phase(str, Enum):
    """
    The stage a deal is in.

    A deal moves REDEAL -> AUCTION -> TRUMP -> PLAY, then DEAL_OVER, or
    MATCH_OVER if a team just reached the target score.

    Members
    -------
    REDEAL
        Each player keeps their hand or (with no J/Q/K/A) asks for a redeal.
    AUCTION
        Players bid 7 to 13 or pass.
    TRUMP
        The auction winner chooses the trump suit.
    PLAY
        The 13 tricks are played.
    DEAL_OVER
        The deal is scored; the set continues with the next deal.
    MATCH_OVER
        A team reached the target score; the set is finished.
    """

    REDEAL = "redeal"
    AUCTION = "auction"
    TRUMP = "trump"
    PLAY = "play"
    DEAL_OVER = "deal_over"
    MATCH_OVER = "match_over"


# -----------------------------------------------------------------------------
#  Actions: everything a player can do on their turn.
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class AcceptDeal:
    """Action: keep the dealt hand (redeal phase). Has no fields."""


@dataclass(frozen=True)
class RequestRedeal:
    """
    Action: ask for a new deal (redeal phase). Only allowed for a hand with
    no J, Q, K or A. Has no fields.
    """


@dataclass(frozen=True)
class Pass:
    """Action: drop out of the auction for the rest of this deal. Has no fields."""


@dataclass(frozen=True)
class Bid:
    """
    Action: bid a contract (auction phase).

    Attributes
    ----------
    amount : int
        Tricks the bidder's team promises to take, 7 to 13.
    """

    amount: int

    def __post_init__(self):
        """Checks that the bid is a whole number."""
        if type(self.amount) is not int:
            raise ValueError("bid must be an integer")


@dataclass(frozen=True)
class ChooseTrump:
    """
    Action: the auction winner picks the trump suit (trump phase).

    Attributes
    ----------
    suit : Suit
        The chosen trump suit.
    """

    suit: Suit

    def __post_init__(self):
        """Checks that the trump is a real Suit."""
        if not isinstance(self.suit, Suit):
            raise ValueError("trump must be a Suit")


@dataclass(frozen=True)
class PlayCard:
    """
    Action: play one card to the current trick (play phase).

    Attributes
    ----------
    card : Card
        The card to play.
    """

    card: Card

    def __post_init__(self):
        """Checks that the action holds a real Card."""
        if not isinstance(self.card, Card):
            raise ValueError("play must contain a Card")


Action: TypeAlias = AcceptDeal | RequestRedeal | Pass | Bid | ChooseTrump | PlayCard
"""Any one of the six actions: AcceptDeal, RequestRedeal, Pass, Bid, ChooseTrump, PlayCard."""


# -----------------------------------------------------------------------------
#  Records of what happened.
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class AuctionEntry:
    """
    One turn of the auction.

    Attributes
    ----------
    player : int
        The seat that spoke.
    bid : int or None
        The amount bid, or None for a pass.
    """

    player: int
    bid: int | None


@dataclass(frozen=True)
class PlayedCard:
    """
    One card played to a trick, and who played it.

    Attributes
    ----------
    player : int
        The seat that played the card.
    card : Card
        The card played.
    """

    player: int
    card: Card


@dataclass(frozen=True)
class Trick:
    """
    A finished trick.

    Attributes
    ----------
    plays : tuple of PlayedCard
        The four cards in the order they were played.
    winner : int
        The seat that won the trick.
    """

    plays: tuple[PlayedCard, ...]
    winner: int


@dataclass(frozen=True)
class DealResult:
    """
    The outcome of one scored deal. Pairs are indexed by team (0, 1).

    Attributes
    ----------
    deal_id : str
        Short hash identifying the dealt hands.
    deal_number : int
        Which deal of the set this was (counting redeals).
    dealer : int
        The dealer's seat.
    bidder : int
        The seat that won the auction.
    bid : int
        The contract, 7 to 13.
    trump : Suit
        The trump suit.
    team_tricks : tuple of int
        Tricks won by team 0 and team 1.
    score_changes : tuple of int
        Points gained or lost by each team this deal.
    scores : tuple of int
        Running set scores after this deal.
    contract_made : bool
        True if the bidder's team took at least `bid` tricks.
    """

    deal_id: str
    deal_number: int
    dealer: int
    bidder: int
    bid: int
    trump: Suit
    team_tricks: tuple[int, int]
    score_changes: tuple[int, int]
    scores: tuple[int, int]
    contract_made: bool


@dataclass(frozen=True)
class Observation:
    """
    Everything one player is allowed to know: its own hand plus public information.

    This is an agent's ONLY input. It never contains other players' hands or the
    deck order, so no agent can cheat.

    Attributes
    ----------
    player : int
        The seat this view belongs to.
    hand : tuple of Card
        That player's own cards.
    phase : Phase
        The stage of the deal.
    current_player : int or None
        Whose turn it is (None once the deal is over).
    legal_actions : tuple of Action
        What this player may do now; empty unless it is their turn.
    dealer : int
        The dealer's seat.
    deal_id : str
        Short hash identifying the deal.
    deal_number : int
        Which deal of the set this is.
    scores : tuple of int
        Running set scores of team 0 and team 1.
    target_score : int
        Score that wins the set (41).
    bidder : int or None
        The current high bidder, if anyone has bid.
    bid : int or None
        The current high bid, if any.
    trump : Suit or None
        The trump suit, once chosen.
    auction : tuple of AuctionEntry
        Every bid and pass so far, in order.
    passed : tuple of bool
        Which seats have passed and are out of the auction.
    current_trick : tuple of PlayedCard
        Cards played to the unfinished trick.
    completed_tricks : tuple of Trick
        Finished tricks of this deal.
    team_tricks : tuple of int
        Tricks won so far this deal by team 0 and team 1.
    remaining_counts : tuple of int
        Cards left in each seat's hand.
    """

    player: int
    hand: tuple[Card, ...]
    phase: Phase
    current_player: int | None
    legal_actions: tuple[Action, ...]
    dealer: int
    deal_id: str
    deal_number: int
    scores: tuple[int, int]
    target_score: int
    bidder: int | None
    bid: int | None
    trump: Suit | None
    auction: tuple[AuctionEntry, ...]
    passed: tuple[bool, ...]
    current_trick: tuple[PlayedCard, ...]
    completed_tricks: tuple[Trick, ...]
    team_tricks: tuple[int, int]
    remaining_counts: tuple[int, ...]


# -----------------------------------------------------------------------------
#  Converting actions for logs and display.
# -----------------------------------------------------------------------------

def action_to_dict(action: Action) -> dict:
    """Converts an action to a small JSON-friendly dict, such as {"kind": "bid", "amount": 8}."""

    if isinstance(action, Bid):
        return {"kind": "bid", "amount": action.amount}

    if isinstance(action, ChooseTrump):
        return {"kind": "trump", "suit": action.suit.value}

    if isinstance(action, PlayCard):
        return {"kind": "play", "card": str(action.card)}

    kinds = {AcceptDeal: "accept", RequestRedeal: "redeal", Pass: "pass"}
    return {"kind": kinds[type(action)]}


def action_from_dict(data: dict) -> Action:
    """Rebuilds an action from the dict made by action_to_dict (used to replay logs)."""

    kind = data["kind"]

    if kind == "bid":
        return Bid(data["amount"])

    if kind == "trump":
        return ChooseTrump(Suit(data["suit"]))

    if kind == "play":
        return PlayCard(Card.parse(data["card"]))

    actions = {"accept": AcceptDeal, "redeal": RequestRedeal, "pass": Pass}
    return actions[kind]()


def action_label(action: Action) -> str:
    """Returns short readable text for an action, used by the terminal and the GUI."""

    if isinstance(action, Bid):
        return f"bid {action.amount}"

    if isinstance(action, ChooseTrump):
        return f"choose trump {action.suit.value}"

    if isinstance(action, PlayCard):
        return f"play {action.card}"

    if isinstance(action, RequestRedeal):
        return "request a redeal (no honors)"

    if isinstance(action, AcceptDeal):
        return "keep this hand"

    return "pass"
