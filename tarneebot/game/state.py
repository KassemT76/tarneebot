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


# The stage a deal is in. A deal moves REDEAL -> AUCTION -> TRUMP -> PLAY,
# then DEAL_OVER, or MATCH_OVER if a team just reached the target score.
class Phase(str, Enum):
    REDEAL = "redeal"
    AUCTION = "auction"
    TRUMP = "trump"
    PLAY = "play"
    DEAL_OVER = "deal_over"
    MATCH_OVER = "match_over"


# -----------------------------------------------------------------------------
#  Actions: everything a player can do on their turn.
# -----------------------------------------------------------------------------

# Keep the dealt hand (redeal phase).
@dataclass(frozen=True)
class AcceptDeal:
    pass


# Ask for a new deal; only allowed for a hand with no J, Q, K or A (redeal phase).
@dataclass(frozen=True)
class RequestRedeal:
    pass


# Drop out of the auction for the rest of this deal.
@dataclass(frozen=True)
class Pass:
    pass


# Bid a contract of `amount` tricks (7 to 13).
@dataclass(frozen=True)
class Bid:
    amount: int

    def __post_init__(self):
        # Checks that the bid is a whole number.
        if type(self.amount) is not int:
            raise ValueError("bid must be an integer")


# The auction winner picks the trump suit.
@dataclass(frozen=True)
class ChooseTrump:
    suit: Suit

    def __post_init__(self):
        # Checks that the trump is a real Suit.
        if not isinstance(self.suit, Suit):
            raise ValueError("trump must be a Suit")


# Play one card to the current trick.
@dataclass(frozen=True)
class PlayCard:
    card: Card

    def __post_init__(self):
        # Checks that the action holds a real Card.
        if not isinstance(self.card, Card):
            raise ValueError("play must contain a Card")


# Any one of the actions above.
Action: TypeAlias = AcceptDeal | RequestRedeal | Pass | Bid | ChooseTrump | PlayCard


# -----------------------------------------------------------------------------
#  Records of what happened.
# -----------------------------------------------------------------------------

# One auction turn: the seat and its bid, or None for a pass.
@dataclass(frozen=True)
class AuctionEntry:
    player: int
    bid: int | None


# One card played to a trick, and who played it.
@dataclass(frozen=True)
class PlayedCard:
    player: int
    card: Card


# A finished trick: the four plays in order and the winning seat.
@dataclass(frozen=True)
class Trick:
    plays: tuple[PlayedCard, ...]
    winner: int


# The outcome of one scored deal. Tuples of two are indexed by team (0, 1).
@dataclass(frozen=True)
class DealResult:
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


# Everything one player is allowed to know. This is an agent's only input:
# its own hand plus public information, never other hands or the deck order.
@dataclass(frozen=True)
class Observation:
    player: int                              # the seat this view belongs to
    hand: tuple[Card, ...]                   # that player's own cards
    phase: Phase
    current_player: int | None               # whose turn it is (None once the deal ends)
    legal_actions: tuple[Action, ...]        # empty unless it is this player's turn
    dealer: int
    deal_id: str
    deal_number: int
    scores: tuple[int, int]                  # running set scores by team
    target_score: int                        # score that wins the set (41)
    bidder: int | None                       # current high bidder, if any
    bid: int | None                          # current high bid, if any
    trump: Suit | None                       # set once the bidder chooses
    auction: tuple[AuctionEntry, ...]        # every bid and pass so far, in order
    passed: tuple[bool, ...]                 # which seats have passed
    current_trick: tuple[PlayedCard, ...]    # cards played to the unfinished trick
    completed_tricks: tuple[Trick, ...]
    team_tricks: tuple[int, int]             # tricks won so far this deal, by team
    remaining_counts: tuple[int, ...]        # cards left in each seat's hand


# -----------------------------------------------------------------------------
#  Converting actions for logs and display.
# -----------------------------------------------------------------------------

def action_to_dict(action: Action) -> dict:
    # Converts an action to a small JSON-friendly dict, such as {"kind": "bid", "amount": 8}.

    if isinstance(action, Bid):
        return {"kind": "bid", "amount": action.amount}

    if isinstance(action, ChooseTrump):
        return {"kind": "trump", "suit": action.suit.value}

    if isinstance(action, PlayCard):
        return {"kind": "play", "card": str(action.card)}

    kinds = {AcceptDeal: "accept", RequestRedeal: "redeal", Pass: "pass"}
    return {"kind": kinds[type(action)]}


def action_from_dict(data: dict) -> Action:
    # Rebuilds an action from the dict made by action_to_dict (used to replay logs).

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
    # Returns short readable text for an action, used by the terminal and the GUI.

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
