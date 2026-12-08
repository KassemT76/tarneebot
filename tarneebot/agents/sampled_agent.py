# =============================================================================
#  sampled_agent.py  |  The search-based player
# -----------------------------------------------------------------------------
#  What lives here: SampledSearchAgent and everything it needs to think:
#                   a full-information alpha-beta solver, a sampler that
#                   guesses the hidden hands, and optional auction weighting.
#  Who uses it:     make_agents() ("sampled" and "weighted"); the CLI's `solve` command and
#                   the tests also use the solver directly.
#  Why separate:    the whole "smart" player is in one file, read top to bottom.
#
#  How it decides a card:
#    1. Guess the other three hands many times, each guess consistent with
#       everything seen so far (Section 2, UniformSampler).
#    2. For each guess, pretend all cards are visible and search ahead to score
#       every legal card (Section 1, AlphaBetaSolver).
#    3. Play the card with the best average score (Section 4). The "weighted"
#       agent first weights each guess by how well it explains the auction
#       (Section 3).
#  Bidding, redeal and trump choice are inherited from RuleAgent unchanged.
#
#  Sections:
#    1. Full-information solver:  SearchState, SearchLimits, SearchResult,
#                                 position_from_game, AlphaBetaSolver
#    2. Hidden-hand sampling:     known_voids, UniformSampler
#    3. Auction weighting:        action_probabilities, auction_weight
#    4. The agent:                SampledSearchAgent
# =============================================================================

from dataclasses import dataclass, replace
from functools import lru_cache
import math
from math import comb
import random
import time

from ..game.cards import Card, SUITS, Suit, card_key, full_deck, sorted_hand
from ..game.rules import eligible_suits, legal_cards, score_changes, team_of, trick_winner
from ..game.state import Action, Observation, Phase, PlayCard, PlayedCard
from .rule_agent import RuleAgent


# -----------------------------------------------------------------------------
#  Section 1: Full-information solver (team minimax with alpha-beta pruning)
#
#  A SearchState holds EVERY hand. A live agent may only build one from a
#  sampled guess, never from the real game. Depth counts single card plays.
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class SearchState:
    """
    A card-play position where all four hands are known. Immutable: play()
    returns a new state, so positions can be cached in the solver's table.

    Attributes
    ----------
    hands : tuple of tuple of Card
        Cards left in each seat's hand.
    current_player : int
        Seat to play next.
    trump : Suit
        The trump suit.
    bidder, bid : int
        The contract, used to score the end of the deal.
    team_tricks : tuple of int
        Tricks already won by team 0 and team 1.
    current_trick : tuple of PlayedCard
        Cards played to the unfinished trick (at most 3).
    """

    hands: tuple[tuple[Card, ...], ...]
    current_player: int
    trump: Suit
    bidder: int
    bid: int
    team_tricks: tuple[int, int] = (0, 0)
    current_trick: tuple[PlayedCard, ...] = ()

    def __post_init__(self):
        """
        Checks that the position could really happen in a game.

        Raises
        ------
        ValueError
            If seats, the contract, trick counts, card totals, hand sizes or the
            play order of the current trick are inconsistent.
        """

        # Step 1: seats and contract.
        if len(self.hands) != 4 or self.current_player not in range(4) or self.bidder not in range(4):
            raise ValueError("a search position needs four hands and valid seats")

        if not isinstance(self.trump, Suit) or type(self.bid) is not int or not 7 <= self.bid <= 13:
            raise ValueError("invalid search contract")

        if (len(self.team_tricks) != 2 or any(n < 0 for n in self.team_tricks)
                or len(self.current_trick) > 3):
            raise ValueError("invalid trick counts")

        # Step 2: no duplicate cards, and cards left + 4 per finished trick = 52.
        cards = [c for hand in self.hands for c in hand] + [p.card for p in self.current_trick]
        if len(cards) != len(set(cards)) or len(cards) + 4 * sum(self.team_tricks) != 52:
            raise ValueError("search position must conserve the remaining cards")

        # Step 3: each seat holds one card per remaining trick, minus one if it
        # already played to the current trick.
        remaining_tricks = 13 - sum(self.team_tricks)
        played_seats = [p.player for p in self.current_trick]

        if len(played_seats) != len(set(played_seats)) or any(p not in range(4) for p in played_seats):
            raise ValueError("invalid current trick")

        for seat, hand in enumerate(self.hands):
            if len(hand) != remaining_tricks - (seat in played_seats):
                raise ValueError("hand sizes do not match the trick")

        # Step 4: the current trick was played in turn order, and the next seat is to play.
        if played_seats:
            expected = [(played_seats[0] + i) % 4 for i in range(len(played_seats))]
            if played_seats != expected or self.current_player != (played_seats[-1] + 1) % 4:
                raise ValueError("invalid play order")

    @property
    def terminal(self) -> bool:
        """Checks whether all 13 tricks have been played."""
        return sum(self.team_tricks) == 13

    def legal_cards(self) -> tuple[Card, ...]:
        """Returns the cards the current player may play (following suit if possible)."""
        return legal_cards(self.hands[self.current_player], self.current_trick)

    def play(self, card: Card) -> "SearchState":
        """
        Returns the position after the current player plays `card`. Same rules as
        the real engine (the tests check this), but without logging or scoring.
        """

        if card not in self.legal_cards():
            raise ValueError("illegal search move")

        # Remove the card from the hand and add it to the trick.
        hands = list(self.hands)
        hands[self.current_player] = tuple(c for c in hands[self.current_player] if c != card)
        trick = self.current_trick + (PlayedCard(self.current_player, card),)
        next_player = (self.current_player + 1) % 4
        tricks = self.team_tricks

        # A full trick goes to its winner's team, and the winner leads next.
        if len(trick) == 4:
            next_player = trick_winner(trick, self.trump)
            totals = list(tricks)
            totals[team_of(next_player)] += 1
            tricks = tuple(totals)
            trick = ()

        return SearchState(tuple(hands), next_player, self.trump, self.bidder,
                           self.bid, tricks, trick)


@dataclass(frozen=True)
class SearchLimits:
    """
    How hard the solver may search.

    Attributes
    ----------
    depth : int or None
        Card plays to look ahead; None searches to the end of the deal.
    max_nodes : int
        Most positions to visit before stopping.
    time_seconds : float or None
        Optional wall-clock limit (makes results non-reproducible).
    """

    depth: int | None = 4
    max_nodes: int = 5000
    time_seconds: float | None = None

    def __post_init__(self):
        """Checks that every limit is positive."""

        if self.depth is not None and (type(self.depth) is not int or self.depth < 1):
            raise ValueError("search depth must be positive, or None for the full endgame")

        if type(self.max_nodes) is not int or self.max_nodes < 1:
            raise ValueError("node budget must be positive")

        if self.time_seconds is not None and (not math.isfinite(self.time_seconds) or self.time_seconds <= 0):
            raise ValueError("time budget must be positive and finite")


@dataclass(frozen=True)
class SearchResult:
    """
    What one AlphaBetaSolver.solve() call found.

    Attributes
    ----------
    best_card : Card or None
        The best card for the player to move (None if the deal is over).
    value : float
        The best card's value: root team's score change minus the other team's.
    card_values : tuple of (Card, float)
        The value of every legal card.
    completed_depth : int
        Deepest search (in card plays) that finished within the budget.
    nodes : int
        Positions visited.
    cutoffs : int
        Times alpha-beta skipped the rest of a position's moves.
    exact : bool
        True only if the search reached the end of the deal.
    stopped_reason : str
        Why it stopped: "solved", "depth", "nodes", "time" or "terminal".
    """

    best_card: Card | None
    value: float
    card_values: tuple[tuple[Card, float], ...]
    completed_depth: int
    nodes: int
    cutoffs: int
    exact: bool
    stopped_reason: str


def position_from_game(game) -> SearchState:
    """
    Builds a SearchState from the REAL game, including hidden hands. For solver
    experiments and tests only; a live agent must never call this (it would cheat).
    """

    if game.phase != Phase.PLAY:
        raise ValueError("the full-information solver needs an active card-play position")

    return SearchState(tuple(tuple(hand) for hand in game.hands), game.current_player,
                       game.trump, game.bidder, game.bid, tuple(game.team_tricks),
                       tuple(game.current_trick))


def terminal_value(state: SearchState, root_team: int) -> float:
    """
    Computes the score of a finished deal for `root_team`: its score change
    minus the other team's.
    """
    changes = score_changes(state.bidder, state.bid, state.team_tricks)
    return float(changes[root_team] - changes[1 - root_team])


def cutoff_value(state: SearchState, root_team: int) -> float:
    """
    Estimates the value of an unfinished position when the search stops early.

    Parameters
    ----------
    state : SearchState
        The position at the search's depth limit.
    root_team : int
        The team the value is measured for.

    Returns
    -------
    float
        Estimated (root team's score change) - (other team's score change).

    Notes
    -----
    Each team's "strength" is the sum of (rank - 1) over its remaining cards,
    with trump cards counting 1.6 times as much. Whoever is winning the current
    trick gets 13 extra strength. The remaining tricks are split between the
    teams in proportion to strength, and those estimated totals are scored like
    a finished deal. This is a rough guess and a clear place to improve later.
    """

    if state.terminal:
        return terminal_value(state, root_team)

    # Step 1: add up each team's card strength.
    strength = [0.0, 0.0]
    for seat, hand in enumerate(state.hands):
        strength[team_of(seat)] += sum((c.rank - 1) * (1.6 if c.suit == state.trump else 1)
                                       for c in hand)

    if state.current_trick:
        strength[team_of(trick_winner(state.current_trick, state.trump))] += 13

    # Step 2: share the remaining tricks in proportion to strength.
    remaining = 13 - sum(state.team_tricks)
    total = sum(strength)
    estimate = [state.team_tricks[t] + remaining * (strength[t] / total if total else 0.5)
                for t in range(2)]

    # Step 3: score the estimate the same way score_changes() scores a real deal.
    team = team_of(state.bidder)
    changes = [0.0, 0.0]

    if estimate[team] >= state.bid:
        changes[team] = estimate[team]
    else:
        changes[team], changes[1 - team] = -state.bid, estimate[1 - team]

    return changes[root_team] - changes[1 - root_team]


class _BudgetReached(Exception):
    """Raised inside the search when the node or time budget runs out."""


class AlphaBetaSolver:
    """
    Searches a full-information position to score every legal card.

    Partners act as one side: the root player's team maximizes the value and
    the other team minimizes it.

    Attributes
    ----------
    nodes : int
        Positions visited during the last solve().
    cutoffs : int
        Times alpha-beta skipped the rest of a position's moves.
    """

    def solve(self, state: SearchState, limits: SearchLimits = SearchLimits(),
              root_team: int | None = None) -> SearchResult:
        """
        Scores every legal card for the player to move.

        Parameters
        ----------
        state : SearchState
            The position to search.
        limits : SearchLimits
            Depth, node and time budget.
        root_team : int or None
            Team whose point of view the values use. Defaults to the team of
            the player to move.

        Returns
        -------
        SearchResult
            The best card, each card's value, and search statistics.

        Raises
        ------
        ValueError
            If root_team is not 0 or 1.

        Notes
        -----
        Iterative deepening: search 1 card play ahead, then 2, and so on up to
        the depth limit, keeping the values from the last depth that finished
        before the budget ran out. Before any search, every card gets a quick
        cutoff_value() guess so there is always an answer, even with a tiny
        budget. Each card is searched with a full (-inf, inf) window because the
        sampled agent averages the values; a mere bound for a bad card would
        distort the average.
        """

        # Step 1: set up for this search.
        root_team = team_of(state.current_player) if root_team is None else root_team
        if root_team not in (0, 1):
            raise ValueError("root team must be 0 or 1")

        if state.terminal:
            return SearchResult(None, terminal_value(state, root_team), (), 0, 0, 0, True, "terminal")

        self.nodes = 0
        self.cutoffs = 0
        self._limits = limits
        self._deadline = None if limits.time_seconds is None else time.monotonic() + limits.time_seconds
        self._root_team = root_team
        self._table = {}

        # Step 2: always keep a value for every root move, even with a tiny budget.
        cards = tuple(sorted(state.legal_cards(), key=card_key))
        values = tuple((card, cutoff_value(state.play(card), root_team)) for card in cards)

        # Step 3: iterative deepening, one more card play each round.
        completed_depth = 0
        remaining_plays = sum(map(len, state.hands))
        depth_limit = min(limits.depth or remaining_plays, remaining_plays)
        reason = "depth"

        for depth in range(1, depth_limit + 1):
            try:
                # A full window for EACH candidate is necessary: sampled search
                # averages these values, so a bound for a losing move is not enough.
                iteration = tuple((card, self._value(state.play(card), depth - 1,
                                                     -math.inf, math.inf)) for card in cards)
            except _BudgetReached as error:
                reason = str(error)
                break

            values = iteration
            completed_depth = depth

        # Step 4: exact only if the search reached the end of the deal.
        exact = completed_depth == remaining_plays
        if exact:
            reason = "solved"

        # Step 5: pick the best card for the player to move.
        choose = max if team_of(state.current_player) == root_team else min
        best_card, value = choose(values, key=lambda entry: entry[1])

        return SearchResult(best_card, value, values, completed_depth, self.nodes,
                            self.cutoffs, exact, reason)

    def _value(self, state: SearchState, depth: int, alpha: float, beta: float) -> float:
        """
        Computes the minimax value of a position with alpha-beta pruning.

        Parameters
        ----------
        state : SearchState
            The position to evaluate.
        depth : int
            Card plays left to search before falling back to cutoff_value().
        alpha, beta : float
            The value window: the best scores already guaranteed for the
            maximizing and minimizing sides.

        Returns
        -------
        float
            The position's value for the root team.

        Raises
        ------
        _BudgetReached
            If the node or time budget runs out.

        Notes
        -----
        The side to move is decided by each seat, not by alternating turns,
        because the winner of a trick leads next and the same team can act
        twice in a row. A transposition table stores each value with whether it
        is exact or only an upper/lower bound, so repeated positions are cheap.
        Moves are tried strongest first (trumps, then high ranks) so pruning
        happens sooner.
        """

        # Step 1: stop if the budget is used up.
        if self.nodes >= self._limits.max_nodes:
            raise _BudgetReached("nodes")

        if self._deadline is not None and time.monotonic() >= self._deadline:
            raise _BudgetReached("time")

        self.nodes += 1

        # Step 2: end of the deal, or end of the search depth.
        if state.terminal:
            return terminal_value(state, self._root_team)

        if depth == 0:
            return cutoff_value(state, self._root_team)

        # Step 3: reuse a stored result for this position if there is one.
        key = (state, depth)
        original_alpha, original_beta = alpha, beta

        if key in self._table:
            value, bound = self._table[key]
            if bound == "exact":
                return value

            if bound == "lower":
                alpha = max(alpha, value)
            else:
                beta = min(beta, value)

            if alpha >= beta:
                return value

        # Step 4: try every legal card. Partners of the root player maximize.
        maximizing = team_of(state.current_player) == self._root_team
        value = -math.inf if maximizing else math.inf

        # Search high cards/trumps first to get useful bounds earlier.
        cards = sorted(state.legal_cards(), key=lambda c: (c.suit == state.trump, c.rank), reverse=True)

        for card in cards:
            child = self._value(state.play(card), depth - 1, alpha, beta)

            if maximizing:
                value = max(value, child)
                alpha = max(alpha, value)
            else:
                value = min(value, child)
                beta = min(beta, value)

            # The other side would never allow this line, so skip the remaining cards.
            if alpha >= beta:
                self.cutoffs += 1
                break

        # Step 5: store the result, noting whether it is exact or only a bound.
        bound = "upper" if value <= original_alpha else "lower" if value >= original_beta else "exact"
        self._table[key] = (value, bound)

        return value


# -----------------------------------------------------------------------------
#  Section 2: Hidden-hand sampling
#
#  Guesses the other three hands so that every deal consistent with what the
#  player has seen is equally likely.
# -----------------------------------------------------------------------------

def known_voids(observation: Observation) -> tuple[frozenset, ...]:
    """
    Finds the suits each seat is known to be out of: anyone who did not follow
    the led suit cannot hold that suit.
    """

    voids = [set() for _ in range(4)]
    tricks = [trick.plays for trick in observation.completed_tricks]
    tricks.append(observation.current_trick)

    for plays in tricks:
        if plays:
            led = plays[0].card.suit
            for play in plays[1:]:
                if play.card.suit != led:
                    voids[play.player].add(led)

    return tuple(frozenset(suits) for suits in voids)


class UniformSampler:
    """
    Draws random full deals that match one player's observation, all equally likely.

    Attributes
    ----------
    observation : Observation
        The view the deals must agree with.
    hidden_seats : tuple of int
        The three other seats, whose cards are unknown.
    suit_cards : tuple of tuple of Card
        The unseen cards of each suit.
    capacities : tuple of int
        How many cards each hidden seat still holds.
    maxima : tuple of tuple of int
        For each suit, the most cards of that suit each hidden seat may hold.
    possible_deals : int
        How many different deals fit the observation.
    """

    def __init__(self, observation: Observation):
        """
        Works out which cards are unseen and how many of each suit each seat may hold.

        Parameters
        ----------
        observation : Observation
            A card-play observation.

        Raises
        ------
        ValueError
            If it is not card play, the observation is inconsistent, or no deal fits.

        Notes
        -----
        The facts used are: hand sizes, the suits each seat has shown it is out
        of (known_voids), and the contract. A bid below 13 means the bidder held
        at most (bid - 1) trumps at the start (otherwise the minimum contract
        would have been higher), counting the trumps it has already played.
        Bids and passes are not used as evidence beyond that.
        """

        if observation.phase != Phase.PLAY:
            raise ValueError("sample during card play, after trump is known")

        self.observation = observation
        self.hidden_seats = tuple(p for p in range(4) if p != observation.player)

        # Step 1: the unseen cards are the deck minus our hand and every played card.
        plays = [p for trick in observation.completed_tricks for p in trick.plays]
        plays += list(observation.current_trick)
        seen = [p.card for p in plays] + list(observation.hand)

        if len(seen) != len(set(seen)):
            raise ValueError("observation repeats a known card")

        unseen = set(full_deck()) - set(seen)
        self.suit_cards = tuple(sorted_hand(c for c in unseen if c.suit == suit) for suit in SUITS)
        self.capacities = tuple(observation.remaining_counts[p] for p in self.hidden_seats)

        if sum(self.capacities) != len(unseen) or len(observation.hand) != observation.remaining_counts[observation.player]:
            raise ValueError("observed hand sizes do not match unseen cards")

        voids = known_voids(observation)
        if any(card.suit in voids[observation.player] for card in observation.hand):
            raise ValueError("own hand contradicts a public void")

        # Step 2: for each suit, the most cards of it each hidden seat may hold.
        maxima = []
        for suit in SUITS:
            limits = []
            for seat, capacity in zip(self.hidden_seats, self.capacities):
                limit = 0 if suit in voids[seat] else capacity

                # With bid b < 13, the bidder originally held at most b-1 trump.
                # Played trump cards count towards that original-hand restriction.
                if seat == observation.bidder and suit == observation.trump and observation.bid < 13:
                    used = sum(p.player == seat and p.card.suit == suit for p in plays)
                    limit = min(limit, observation.bid - 1 - used)

                limits.append(limit)
            maxima.append(tuple(limits))

        self.maxima = tuple(maxima)

        # Step 3: count the possible deals. These caches belong to one observation,
        # so later calls cannot accidentally reuse counts from a different hand or
        # different public history.
        self._count = lru_cache(maxsize=None)(self._count_completions)
        self.possible_deals = self._count(0, self.capacities)

        if self.possible_deals == 0:
            raise ValueError("no hidden deal is consistent with the observation")

    def _allocations(self, suit_index: int, capacities: tuple[int, ...]):
        """
        Lists every way to split one suit's unseen cards among the three hidden
        seats, as (allocation, multiplicity). An allocation (a, b, c) of n cards
        can happen in choose(n, a) * choose(n - a, b) different ways.
        """

        n = len(self.suit_cards[suit_index])
        limits = tuple(min(a, b) for a, b in zip(capacities, self.maxima[suit_index]))

        for first in range(max(0, n - limits[1] - limits[2]), min(n, limits[0]) + 1):
            for second in range(max(0, n - first - limits[2]), min(n - first, limits[1]) + 1):
                third = n - first - second
                if 0 <= third <= limits[2]:
                    allocation = (first, second, third)
                    multiplicity = comb(n, first) * comb(n - first, second)
                    yield allocation, multiplicity

    def _count_completions(self, suit_index: int, capacities: tuple[int, ...]) -> int:
        """
        Counts the deals that can still be completed, given the suits from
        `suit_index` onward and the free space left in each hidden hand.
        """

        # All suits placed: valid only if every hand is exactly full.
        if suit_index == len(SUITS):
            return int(not any(capacities))

        # The remaining cards must exactly fill the remaining space.
        if sum(capacities) != sum(len(cards) for cards in self.suit_cards[suit_index:]):
            return 0

        total = 0
        for allocation, multiplicity in self._allocations(suit_index, capacities):
            left = tuple(c - n for c, n in zip(capacities, allocation))
            total += multiplicity * self._count(suit_index + 1, left)

        return total

    def sample(self, rng: random.Random) -> SearchState:
        """
        Draws one random deal that fits the observation.

        Parameters
        ----------
        rng : random.Random
            The agent's seeded generator.

        Returns
        -------
        SearchState
            A full-information position with guessed hidden hands.

        Notes
        -----
        Suit by suit, an allocation (how many cards of the suit each hidden seat
        gets) is chosen with probability proportional to how many full deals it
        leads to. The suit's actual cards are then shuffled into those slots.
        This makes every consistent deal equally likely, with no
        "try again until it fits" loop.
        """

        observation = self.observation
        hands = [[] for _ in range(4)]
        hands[observation.player] = list(observation.hand)
        capacities = self.capacities

        for suit_index in range(len(SUITS)):
            # Step 1: pick an allocation, weighted by how many deals it leads to.
            draw = rng.randrange(self._count(suit_index, capacities))

            for allocation, multiplicity in self._allocations(suit_index, capacities):
                left = tuple(c - n for c, n in zip(capacities, allocation))
                weight = multiplicity * self._count(suit_index + 1, left)
                if draw < weight:
                    break
                draw -= weight

            # Step 2: shuffle the suit's cards and hand them out per the allocation.
            cards = list(self.suit_cards[suit_index])
            rng.shuffle(cards)

            offset = 0
            for seat, count in zip(self.hidden_seats, allocation):
                hands[seat].extend(cards[offset:offset + count])
                offset += count

            capacities = left

        return SearchState(tuple(sorted_hand(hand) for hand in hands), observation.current_player,
                           observation.trump, observation.bidder, observation.bid,
                           observation.team_tricks, observation.current_trick)


# -----------------------------------------------------------------------------
#  Section 3: Auction weighting
#
#  Estimate how likely the observed bids and passes are for each sampled deal.
#  Deals that better explain the auction count more when averaging card values.
#  Enable this with use_auction_weights=True. The default is uniform weighting.
# -----------------------------------------------------------------------------

def action_probabilities(hand: tuple[Card, ...], high_bid: int | None, *,
                         can_pass: bool) -> dict[int | None, float]:
    """
    Estimates how likely a player holding `hand` is to make each legal call.

    Parameters
    ----------
    hand : tuple of Card
        The player's 13 starting cards.
    high_bid : int or None
        The highest bid so far, or None if nobody has bid yet.
    can_pass : bool
        Whether passing is legal (it is not for the fourth player when the
        other three passed).

    Returns
    -------
    dict
        Maps each legal bid amount, and None for a pass, to its probability.
        The probabilities add up to 1.

    Raises
    ------
    ValueError
        If the player has no legal call.

    Notes
    -----
    A bid is likelier the closer it is to RuleAgent's trick estimate for the
    best trump suit the bid allows: its weight is exp(-|bid - estimate|).
    A pass gets the fixed weight exp(-0.5), whatever the hand. The weights are
    then divided by their total.
    """

    # Step 1: weight each legal bid by how close it is to the hand's estimate.
    minimum_bid = 7 if high_bid is None else high_bid + 1
    estimator = RuleAgent()
    weights: dict[int | None, float] = {}

    for bid in range(minimum_bid, 14):
        suits = eligible_suits(hand, bid)
        if suits:
            estimate = max(estimator.estimate_tricks(hand, suit) for suit in suits)
            weights[bid] = math.exp(-abs(bid - estimate))

    # Step 2: add a pass if it is allowed.
    if can_pass:
        weights[None] = math.exp(-0.5)

    if not weights:
        raise ValueError("No legal auction actions")

    # Step 3: scale the weights so they add up to 1.
    total_weight = sum(weights.values())

    return {action: weight / total_weight for action, weight in weights.items()}


def auction_weight(observation: Observation, position: SearchState) -> float:
    """
    Scores how likely the public auction is, if the sampled deal were the real one.

    Parameters
    ----------
    observation : Observation
        The player's view, including the auction.
    position : SearchState
        A sampled deal.

    Returns
    -------
    float
        The product of the probabilities of every other player's bid or pass.

    Raises
    ------
    ValueError
        If the starting hands cannot be rebuilt.
    """

    # Step 1: rebuild each seat's starting hand: cards left plus cards played.
    hands = [list(hand) for hand in position.hands]
    plays = [play for trick in observation.completed_tricks for play in trick.plays]
    plays.extend(observation.current_trick)

    for play in plays:
        hands[play.player].append(play.card)

    starting_hands = tuple(tuple(hand) for hand in hands)
    if any(len(hand) != 13 for hand in starting_hands):
        raise ValueError("Expected four reconstructed starting hands")

    # Step 2: replay the auction, multiplying the chance of each other player's call.
    high_bid = None
    pass_count = 0
    weight = 1.0

    for entry in observation.auction:
        if entry.player != observation.player:
            probabilities = action_probabilities(
                starting_hands[entry.player],
                high_bid,
                can_pass=high_bid is not None or pass_count < 3,
            )
            weight *= probabilities.get(entry.bid, 0.0)

        if entry.bid is None:
            pass_count += 1
        else:
            high_bid = entry.bid

    return weight


# -----------------------------------------------------------------------------
#  Section 4: The agent
# -----------------------------------------------------------------------------

class SampledSearchAgent(RuleAgent):
    """
    Plays cards by searching sampled guesses of the hidden hands. Every other
    decision (redeal, bidding, trump) is RuleAgent's.

    Attributes
    ----------
    rng : random.Random
        Seeded generator for sampling, so games can be replayed.
    samples : int
        Guessed deals per card decision.
    limits : SearchLimits
        Search budget per guessed deal.
    decision_seconds : float or None
        Optional time limit for a whole decision (breaks reproducibility).
    use_auction_weights : bool
        Whether to weight sampled deals by how well they explain the auction.
        Defaults to False, which gives each sampled deal equal weight.
    last_stats : dict
        Statistics from the last card decision, for experiments.
    """

    def __init__(self, seed: int = 0, samples: int = 10,
                 limits: SearchLimits = SearchLimits(depth=3, max_nodes=1000),
                 decision_seconds: float | None = None,
                 *, use_auction_weights: bool = False):
        """Stores the search settings after checking them."""

        super().__init__()

        if type(samples) is not int or samples < 1:
            raise ValueError("sample count must be positive")

        if decision_seconds is not None:
            # Reuse the limits validation for optional wall-clock budgets.
            SearchLimits(time_seconds=decision_seconds)

        self.rng = random.Random(seed)
        self.samples = samples
        self.limits = limits
        self.decision_seconds = decision_seconds
        self.use_auction_weights = use_auction_weights
        self.last_stats: dict = {}

    def choose_action(self, observation: Observation) -> Action:
        """
        Chooses an action; during card play, the card with the best average value.

        Parameters
        ----------
        observation : Observation
            This player's view of the game.

        Returns
        -------
        Action
            One of observation.legal_actions.

        Raises
        ------
        ValueError
            If a sample disagrees with the player's own legal moves (a bug).

        Notes
        -----
        Outside card play, or with only one legal card, RuleAgent decides.
        Otherwise the same guessed deals are used to score every candidate card,
        so cards are compared fairly. Each deal is solved with AlphaBetaSolver
        and the card values are averaged (weighted by auction_weight() if
        enabled). With decision_seconds set, sampling stops early when time runs
        out, after at least one sample. Results go in self.last_stats.
        """

        # Step 1: let RuleAgent handle everything except a real card choice.
        if observation.phase != Phase.PLAY or len(observation.legal_actions) == 1:
            self.last_stats = {}
            return super().choose_action(observation)

        # Step 2: set up the sampler and a running total for every legal card.
        start = time.monotonic()
        sampler = UniformSampler(observation)
        cards = sorted((action.card for action in observation.legal_actions), key=card_key)

        totals = {card: 0.0 for card in cards}
        weighted_totals = dict.fromkeys(cards, 0.0)
        weight_sum = 0.0
        used, nodes, exact = 0, 0, 0
        depths = []

        # Step 3: guess a deal, solve it, and add each card's value to its total.
        for _ in range(self.samples):
            limits = self.limits

            # Share out what is left of the decision's time budget.
            if self.decision_seconds is not None:
                remaining = self.decision_seconds - (time.monotonic() - start)
                if used and remaining <= 0:
                    break

                if limits.time_seconds is not None:
                    remaining = min(remaining, limits.time_seconds)

                limits = replace(limits, time_seconds=max(0.000001, remaining))

            position = sampler.sample(self.rng)
            weight = auction_weight(observation, position) if self.use_auction_weights else 1.0
            result = AlphaBetaSolver().solve(position, limits)

            if set(card for card, _ in result.card_values) != set(cards):
                raise ValueError("sample changed the root player's legal moves")

            for card, value in result.card_values:
                totals[card] += value
                weighted_totals[card] += weight * value

            weight_sum += weight
            used += 1
            nodes += result.nodes
            exact += int(result.exact)
            depths.append(result.completed_depth)

        # Step 4: average the values (falls back to a plain average if all weights are 0).
        mean_values = (
            {card: weighted_totals[card] / weight_sum for card in cards}
            if weight_sum else {card: totals[card] / used for card in cards})

        # Step 5: record statistics and play the best card.
        self.last_stats = {
            "samples": used,
            "requested_samples": self.samples,
            "nodes": nodes,
            "exact_samples": exact,
            "depths": depths,
            "mean_values": {str(card): value for card, value in mean_values.items()},
        }

        return PlayCard(max(cards, key=mean_values.__getitem__))
