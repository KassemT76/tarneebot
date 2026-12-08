# =============================================================================
#  engine.py  |  The Game state machine
# -----------------------------------------------------------------------------
#  What lives here: Game, which deals, runs the redeal window, the auction,
#                   trump choice, card play and scoring for one set (to 41).
#  Who uses it:     experiments/ and ui/. Agents never see a Game; they only
#                   get the Observation that Game.observation_for() builds.
#  Why separate:    turn order and phase changes live here, while the rules
#                   themselves stay in rules.py.
# =============================================================================

from dataclasses import asdict
import hashlib
import random
from typing import Sequence

from .cards import Card, Suit, deal_cards, full_deck, sorted_hand
from .rules import can_request_redeal, eligible_suits, legal_cards, score_changes, team_of, trick_winner
from .state import (AcceptDeal, Action, AuctionEntry, Bid, ChooseTrump, DealResult,
                    Observation, Pass, Phase, PlayCard, PlayedCard, RequestRedeal,
                    Trick, action_to_dict)


class IllegalAction(ValueError):
    """
    Raised when a player tries an action that is not legal right now.
    Nothing in the game changes when this is raised.
    """


def deal_identity(hands: Sequence[Sequence[Card]]) -> str:
    """
    Computes a short ID for a deal by hashing all four hands. The same cards in
    the same seats always give the same ID.
    """
    text = "|".join(" ".join(map(str, sorted_hand(hand))) for hand in hands)
    return hashlib.sha256(text.encode("ascii")).hexdigest()[:20]


class Game:
    """
    One set of Tarneeb: deals are played until a team reaches the target score.

    The only ways to change a Game are apply_action() and start_next_deal().
    Everything a player does is checked by legal_actions() first.

    Attributes
    ----------
    seed : int
        Seed for the shuffle. The same seed and actions always replay the same set.
    dealer : int
        Seat of the current dealer. Passes to the right (seat + 1) after each scored deal.
    target_score : int
        Score that wins the set (41 by default).
    scores : list of int
        Running score of team 0 and team 1.
    phase : Phase
        The stage the current deal is in.
    current_player : int or None
        Seat whose turn it is, or None when the deal is over.
    hands : list of list of Card
        Cards each seat still holds. PRIVATE: never give these to an agent.
    initial_hands : tuple of tuple of Card
        The hands as dealt, kept for logs and checks.
    bidder, bid, trump
        The current high bidder, their bid, and (once chosen) the trump suit.
    auction : list of AuctionEntry
        Every bid and pass of this deal, in order.
    passed : list of bool
        Which seats have passed and are out of the auction.
    current_trick : list of PlayedCard
        Cards played to the unfinished trick.
    completed_tricks : list of Trick
        Finished tricks of this deal.
    team_tricks : list of int
        Tricks won this deal by team 0 and team 1.
    results : list of DealResult
        One entry per scored deal in this set.
    events : list of dict
        Full event log used for replays. Contains PRIVATE hands.
    match_winner : int or None
        Winning team once the set is over.
    """

    def __init__(self, seed: int = 0, dealer: int | None = 0, target_score: int = 41,
                 initial_scores: tuple[int, int] = (0, 0),
                 hands: Sequence[Sequence[Card]] | None = None):
        """
        Starts a new set and deals the first hand.

        Parameters
        ----------
        seed : int
            Seed for shuffling. Also picks the first dealer when `dealer` is None.
        dealer : int or None
            First dealer's seat, or None to pick one at random from the seed.
        target_score : int
            Score that wins the set.
        initial_scores : tuple of int
            Starting scores for team 0 and team 1; both must be below the target.
        hands : sequence of sequence of Card, optional
            Fixed hands for the first deal (used by tests and the dataset).
            If omitted, the cards are shuffled and dealt from `seed`.

        Raises
        ------
        ValueError
            If the dealer, target, scores or hands are invalid.
        """

        # Step 1: choose the first dealer if none was given.
        if dealer is None:
            # A separate generator keeps the card shuffle identical to a game
            # started with that dealer explicitly.
            dealer = random.Random(f"dealer:{seed}").randrange(4)

        # Step 2: check the settings.
        if type(dealer) is not int or dealer not in range(4):
            raise ValueError("dealer must be a seat in 0..3")

        if type(target_score) is not int or target_score < 1:
            raise ValueError("target score must be positive")

        if (len(initial_scores) != 2 or any(type(n) is not int for n in initial_scores)
                or max(initial_scores) >= target_score):
            raise ValueError("initial scores must be two integers below the target")

        # Step 3: set up the set-wide state, then deal the first hand.
        self.seed = seed
        self._rng = random.Random(seed)
        self.dealer = dealer
        self.target_score = target_score
        self.scores = list(initial_scores)
        self.deal_number = 0
        self.results: list[DealResult] = []
        self.events: list[dict] = []
        self.match_winner: int | None = None

        self._start_deal("initial", hands)

    def _start_deal(self, reason: str, hands=None):
        """
        Deals new hands and resets everything that belongs to a single deal.

        Parameters
        ----------
        reason : str
            Why the deal started: "initial", "next_deal" or "requested_redeal".
            Recorded in the event log.
        hands : sequence of sequence of Card, optional
            Fixed hands to use instead of shuffling.

        Raises
        ------
        ValueError
            If the hands are not 4 x 13 cards covering the whole deck.
        """

        # Step 1: deal (or take the given hands) and check it is a complete deck.
        if hands is None:
            hands = deal_cards(self._rng, self.dealer)

        hands = tuple(sorted_hand(hand) for hand in hands)
        cards = [card for hand in hands for card in hand]

        if len(hands) != 4 or any(len(hand) != 13 for hand in hands) or set(cards) != set(full_deck()):
            raise ValueError("a deal must contain 13 cards per seat and all 52 unique cards")

        self.initial_hands = hands
        self.hands = [list(hand) for hand in hands]
        self.deal_number += 1
        self.deal_id = deal_identity(hands)

        # Step 2: reset the per-deal state. The player on the dealer's right acts first.
        self.phase = Phase.REDEAL
        self.current_player = (self.dealer + 1) % 4
        self._accepted = 0
        self.passed = [False] * 4
        self.auction: list[AuctionEntry] = []
        self.bidder: int | None = None
        self.bid: int | None = None
        self.trump: Suit | None = None
        self.current_trick: list[PlayedCard] = []
        self.completed_tricks: list[Trick] = []
        self.team_tricks = [0, 0]

        # Step 3: log the deal, including the PRIVATE hands, so it can be replayed.
        self.events.append({"kind": "deal_started", "deal_number": self.deal_number,
                            "deal_id": self.deal_id, "dealer": self.dealer, "reason": reason,
                            "hands": [[str(c) for c in hand] for hand in hands]})

    def legal_actions(self, player: int) -> tuple[Action, ...]:
        """
        Lists every action `player` may take right now.

        Parameters
        ----------
        player : int
            The seat asking.

        Returns
        -------
        tuple of Action
            The legal actions, or an empty tuple if it is not this player's turn.
        """

        if type(player) is not int or player not in range(4) or player != self.current_player:
            return ()

        # Redeal window: always "keep"; "redeal" only for a hand with no honours.
        if self.phase == Phase.REDEAL:
            actions = (AcceptDeal(),)
            return actions + (RequestRedeal(),) if can_request_redeal(self.hands[player]) else actions

        # Auction: any bid above the current high bid that leaves at least one trump suit.
        if self.phase == Phase.AUCTION:
            minimum = 7 if self.bid is None else self.bid + 1
            bids = tuple(Bid(n) for n in range(minimum, 14) if eligible_suits(self.hands[player], n))

            # Nobody may leave the table without a contract: if the other three passed
            # without bidding, the last player to speak must bid (normally 7).
            forced = self.bid is None and sum(self.passed) == 3
            return bids if forced else (Pass(),) + bids

        # Trump choice: any suit the winning bid allows for this hand.
        if self.phase == Phase.TRUMP:
            return tuple(ChooseTrump(s) for s in eligible_suits(self.hands[player], self.bid))

        # Card play: follow suit if possible.
        if self.phase == Phase.PLAY:
            return tuple(PlayCard(c) for c in legal_cards(self.hands[player], self.current_trick))

        return ()

    def observation_for(self, player: int) -> Observation:
        """
        Builds what `player` is allowed to see: their own hand plus public information.
        This is the ONLY game information an agent ever receives.
        """

        if type(player) is not int or player not in range(4):
            raise ValueError("player must be in 0..3")

        return Observation(
            player=player, hand=tuple(self.hands[player]), phase=self.phase,
            current_player=self.current_player, legal_actions=self.legal_actions(player),
            dealer=self.dealer, deal_id=self.deal_id, deal_number=self.deal_number,
            scores=tuple(self.scores), target_score=self.target_score,
            bidder=self.bidder, bid=self.bid, trump=self.trump,
            auction=tuple(self.auction), passed=tuple(self.passed),
            current_trick=tuple(self.current_trick), completed_tricks=tuple(self.completed_tricks),
            team_tricks=tuple(self.team_tricks), remaining_counts=tuple(map(len, self.hands)))

    def apply_action(self, player: int, action: Action):
        """
        Checks and applies one player's action, moving the game forward.

        Parameters
        ----------
        player : int
            The seat acting. Must be the current player.
        action : Action
            One of the actions returned by legal_actions(player).

        Raises
        ------
        IllegalAction
            If the action is not legal. Nothing is changed in that case, not even
            the random generator, so a rejected action never affects the game.
        """

        # Step 1: validate before logging or changing anything, including the RNG state.
        if action not in self.legal_actions(player):
            raise IllegalAction(f"illegal action for seat {player} during {self.phase.value}: {action}")

        self.events.append({"kind": "action", "deal_number": self.deal_number,
                            "player": player, "action": action_to_dict(action)})

        # Step 2: hand the action to the code for its phase.
        if isinstance(action, RequestRedeal):
            # Throw the hand in and deal again. The dealer stays the same.
            self._start_deal("requested_redeal")

        elif isinstance(action, AcceptDeal):
            # Once all four players keep their hands, bidding begins.
            self._accepted += 1
            self.current_player = (player + 1) % 4
            if self._accepted == 4:
                self.phase = Phase.AUCTION

        elif isinstance(action, (Pass, Bid)):
            self._auction_action(player, action)

        elif isinstance(action, ChooseTrump):
            # The contract is fixed; the bidder leads the first trick.
            self.trump = action.suit
            self.phase = Phase.PLAY
            self.events.append({"kind": "contract", "bidder": self.bidder,
                                "bid": self.bid, "trump": self.trump.value})

        elif isinstance(action, PlayCard):
            self._play_card(player, action.card)

    def _auction_action(self, player: int, action: Pass | Bid):
        """
        Records a bid or pass and decides who speaks next, or ends the auction.

        Parameters
        ----------
        player : int
            The seat bidding or passing.
        action : Pass or Bid
            The auction action, already checked as legal.

        Notes
        -----
        A pass removes the player for the rest of this auction. The auction ends
        when only the high bidder is left, or immediately on a bid of 13; the
        bidder then chooses trump. Otherwise the turn moves counter-clockwise to
        the next player still in, skipping the current high bidder (nobody bids
        against their own contract). See docs/rules.md, "Redeal window and auction".
        """

        # Step 1: record the pass or the new high bid.
        if isinstance(action, Pass):
            self.passed[player] = True
            self.auction.append(AuctionEntry(player, None))
        else:
            self.bidder, self.bid = player, action.amount
            self.auction.append(AuctionEntry(player, action.amount))

        # Step 2: end the auction if the bid is 13 or only the bidder is left.
        active = [p for p in range(4) if not self.passed[p]]

        if self.bid == 13 or (self.bidder is not None and len(active) == 1):
            self.phase = Phase.TRUMP
            self.current_player = self.bidder
        else:
            # Step 3: otherwise pass the turn to the next active player who is not
            # the current high bidder.
            self.current_player = next((player + step) % 4 for step in range(1, 5)
                                       if (player + step) % 4 in active
                                       and (player + step) % 4 != self.bidder)

    def _play_card(self, player: int, card: Card):
        """
        Plays a card to the current trick, finishing the trick and the deal when complete.

        Parameters
        ----------
        player : int
            The seat playing.
        card : Card
            The card, already checked as legal.

        Notes
        -----
        After the fourth card the trick winner is found, their team's trick count
        goes up, and they lead next. After the 13th trick the deal is scored with
        score_changes(). If a team reaches the target score the set ends
        (MATCH_OVER); otherwise the phase becomes DEAL_OVER and start_next_deal()
        continues the set.
        """

        # Step 1: move the card from the hand to the trick.
        self.hands[player].remove(card)
        self.current_trick.append(PlayedCard(player, card))

        # Trick not finished yet: the next player to the right plays.
        if len(self.current_trick) < 4:
            self.current_player = (player + 1) % 4
            return

        # Step 2: the trick is complete, so find the winner and record it.
        winner = trick_winner(self.current_trick, self.trump)
        self.completed_tricks.append(Trick(tuple(self.current_trick), winner))
        self.team_tricks[team_of(winner)] += 1

        self.events.append({"kind": "trick_completed", "winner": winner,
                            "plays": [{"player": p.player, "card": str(p.card)}
                                      for p in self.current_trick]})

        # The winner leads the next trick.
        self.current_trick = []
        self.current_player = winner

        # Step 3: after the 13th trick, score the deal.
        if len(self.completed_tricks) == 13:
            changes = score_changes(self.bidder, self.bid, self.team_tricks)
            self.scores = [self.scores[t] + changes[t] for t in range(2)]

            result = DealResult(self.deal_id, self.deal_number, self.dealer,
                                self.bidder, self.bid, self.trump, tuple(self.team_tricks),
                                changes, tuple(self.scores), self.team_tricks[team_of(self.bidder)] >= self.bid)
            self.results.append(result)
            self.events.append({"kind": "deal_scored", **asdict(result)})

            self.phase = Phase.DEAL_OVER
            self.current_player = None

            # Step 4: end the set if a team has reached the target score.
            for team, score in enumerate(self.scores):
                if score >= self.target_score:
                    self.match_winner = team
                    self.phase = Phase.MATCH_OVER
                    self.events.append({"kind": "match_won", "team": team, "scores": list(self.scores)})

    def is_deal_over(self) -> bool:
        """Checks whether the current deal has been scored (whether or not the set ended)."""
        return self.phase in (Phase.DEAL_OVER, Phase.MATCH_OVER)

    def start_next_deal(self):
        """Passes the deal to the right and deals the next hand of an unfinished set."""

        if self.phase != Phase.DEAL_OVER:
            raise IllegalAction("only a scored, nonterminal match can advance to the next deal")

        self.dealer = (self.dealer + 1) % 4
        self._start_deal("next_deal")

    def assert_invariants(self):
        """
        Checks that the game state is consistent: every card accounted for exactly
        once, hand sizes match, and every recorded trick winner is correct.
        Used heavily by the tests.
        """

        # Every one of the 52 cards is either in a hand or on the table, exactly once.
        cards = [c for hand in self.hands for c in hand]
        plays = [p for trick in self.completed_tricks for p in trick.plays] + self.current_trick
        cards.extend(p.card for p in plays)

        assert len(cards) == len(set(cards)) == 52
        assert set(cards) == set(full_deck())
        assert sum(self.team_tricks) == len(self.completed_tricks)

        # Each seat started with 13 cards: what is left plus what was played.
        for player in range(4):
            assert len(self.hands[player]) + sum(p.player == player for p in plays) == 13

        for trick in self.completed_tricks:
            assert len(trick.plays) == 4
            assert trick.winner == trick_winner(trick.plays, self.trump)

        # A finished deal has empty hands; an unfinished one always has a legal move.
        if self.is_deal_over():
            assert len(self.completed_tricks) == 13
            assert all(not hand for hand in self.hands)
            assert not self.current_trick
        else:
            assert self.legal_actions(self.current_player)
