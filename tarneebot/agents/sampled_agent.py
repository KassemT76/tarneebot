"""The search-based player: guess the hidden hands, solve each guess, average.

For every card decision, SampledSearchAgent:
  1. samples hidden-hand deals consistent with what it has seen (UniformSampler),
  2. scores each legal card on each sample with team alpha-beta (AlphaBetaSolver),
  3. plays the card with the best average score.
Bidding, redeal and trump choice fall back to RuleAgent.

Sections, in dependency order:
  1. Full-information solver: SearchState, SearchLimits, AlphaBetaSolver
  2. Hidden-hand sampling: known_voids, UniformSampler
  3. Auction weighting (unfinished): auction_weight
  4. The agent: SampledSearchAgent

A SearchState holds every hand, so only sampled (hypothetical) deals may be given
to the solver by a live agent. position_from_game() reads the real engine and is for
experiments and tests only. Depth counts individual card plays.
"""

from dataclasses import dataclass, replace
from functools import lru_cache
import math
from math import comb
import random
import time

from ..game.cards import Card, SUITS, Suit, card_key, full_deck, sorted_hand
from ..game.rules import legal_cards, score_changes, team_of, trick_winner
from ..game.state import Action, Observation, Phase, PlayCard, PlayedCard
from .rule_agent import RuleAgent


# ============================================================================
# 1. Full-information solver (team minimax with alpha-beta pruning)
# ============================================================================

@dataclass(frozen=True)
class SearchState:
    hands: tuple[tuple[Card, ...], ...]
    current_player: int
    trump: Suit
    bidder: int
    bid: int
    team_tricks: tuple[int, int] = (0, 0)
    current_trick: tuple[PlayedCard, ...] = ()

    def __post_init__(self):
        if len(self.hands) != 4 or self.current_player not in range(4) or self.bidder not in range(4):
            raise ValueError("a search position needs four hands and valid seats")
        if not isinstance(self.trump, Suit) or type(self.bid) is not int or not 7 <= self.bid <= 13:
            raise ValueError("invalid search contract")
        if (len(self.team_tricks) != 2 or any(n < 0 for n in self.team_tricks)
                or len(self.current_trick) > 3):
            raise ValueError("invalid trick counts")
        cards = [c for hand in self.hands for c in hand] + [p.card for p in self.current_trick]
        if len(cards) != len(set(cards)) or len(cards) + 4 * sum(self.team_tricks) != 52:
            raise ValueError("search position must conserve the remaining cards")
        remaining_tricks = 13 - sum(self.team_tricks)
        played_seats = [p.player for p in self.current_trick]
        if len(played_seats) != len(set(played_seats)) or any(p not in range(4) for p in played_seats):
            raise ValueError("invalid current trick")
        for seat, hand in enumerate(self.hands):
            if len(hand) != remaining_tricks - (seat in played_seats):
                raise ValueError("hand sizes do not match the trick")
        if played_seats:
            expected = [(played_seats[0] + i) % 4 for i in range(len(played_seats))]
            if played_seats != expected or self.current_player != (played_seats[-1] + 1) % 4:
                raise ValueError("invalid play order")

    @property
    def terminal(self) -> bool:
        return sum(self.team_tricks) == 13

    def legal_cards(self) -> tuple[Card, ...]:
        return legal_cards(self.hands[self.current_player], self.current_trick)

    def play(self, card: Card) -> "SearchState":
        if card not in self.legal_cards():
            raise ValueError("illegal search move")
        hands = list(self.hands)
        hands[self.current_player] = tuple(c for c in hands[self.current_player] if c != card)
        trick = self.current_trick + (PlayedCard(self.current_player, card),)
        next_player = (self.current_player + 1) % 4
        tricks = self.team_tricks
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
    depth: int | None = 4
    max_nodes: int = 5000
    time_seconds: float | None = None

    def __post_init__(self):
        if self.depth is not None and (type(self.depth) is not int or self.depth < 1):
            raise ValueError("search depth must be positive, or None for the full endgame")
        if type(self.max_nodes) is not int or self.max_nodes < 1:
            raise ValueError("node budget must be positive")
        if self.time_seconds is not None and (not math.isfinite(self.time_seconds) or self.time_seconds <= 0):
            raise ValueError("time budget must be positive and finite")


@dataclass(frozen=True)
class SearchResult:
    best_card: Card | None
    value: float
    card_values: tuple[tuple[Card, float], ...]
    completed_depth: int
    nodes: int
    cutoffs: int
    exact: bool
    stopped_reason: str


def position_from_game(game) -> SearchState:
    """Explicit debug/solver entry point; never used by a live controller."""
    if game.phase != Phase.PLAY:
        raise ValueError("the full-information solver needs an active card-play position")
    return SearchState(tuple(tuple(hand) for hand in game.hands), game.current_player,
                       game.trump, game.bidder, game.bid, tuple(game.team_tricks),
                       tuple(game.current_trick))


def terminal_value(state: SearchState, root_team: int) -> float:
    changes = score_changes(state.bidder, state.bid, state.team_tricks)
    return float(changes[root_team] - changes[1 - root_team])


def cutoff_value(state: SearchState, root_team: int) -> float:
    """Estimate remaining tricks from rank/trump strength, then apply the contract."""
    if state.terminal:
        return terminal_value(state, root_team)
    strength = [0.0, 0.0]
    for seat, hand in enumerate(state.hands):
        strength[team_of(seat)] += sum((c.rank - 1) * (1.6 if c.suit == state.trump else 1)
                                       for c in hand)
    if state.current_trick:
        strength[team_of(trick_winner(state.current_trick, state.trump))] += 13
    remaining = 13 - sum(state.team_tricks)
    total = sum(strength)
    estimate = [state.team_tricks[t] + remaining * (strength[t] / total if total else 0.5)
                for t in range(2)]
    team = team_of(state.bidder)
    changes = [0.0, 0.0]
    if estimate[team] >= state.bid:
        changes[team] = estimate[team]
    else:
        changes[team], changes[1 - team] = -state.bid, estimate[1 - team]
    return changes[root_team] - changes[1 - root_team]


class _BudgetReached(Exception):
    pass


class AlphaBetaSolver:
    def solve(self, state: SearchState, limits: SearchLimits = SearchLimits(),
              root_team: int | None = None) -> SearchResult:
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
        cards = tuple(sorted(state.legal_cards(), key=card_key))
        # Always keep a value for every root move, even with a tiny budget.
        values = tuple((card, cutoff_value(state.play(card), root_team)) for card in cards)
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
        exact = completed_depth == remaining_plays
        if exact:
            reason = "solved"
        choose = max if team_of(state.current_player) == root_team else min
        best_card, value = choose(values, key=lambda entry: entry[1])
        return SearchResult(best_card, value, values, completed_depth, self.nodes,
                            self.cutoffs, exact, reason)

    def _value(self, state: SearchState, depth: int, alpha: float, beta: float) -> float:
        if self.nodes >= self._limits.max_nodes:
            raise _BudgetReached("nodes")
        if self._deadline is not None and time.monotonic() >= self._deadline:
            raise _BudgetReached("time")
        self.nodes += 1
        if state.terminal:
            return terminal_value(state, self._root_team)
        if depth == 0:
            return cutoff_value(state, self._root_team)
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
            if alpha >= beta:
                self.cutoffs += 1
                break
        bound = "upper" if value <= original_alpha else "lower" if value >= original_beta else "exact"
        self._table[key] = (value, bound)
        return value


# ============================================================================
# 2. Hidden-hand sampling: uniform over deals consistent with public facts
# ============================================================================

def known_voids(observation: Observation) -> tuple[frozenset, ...]:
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
    def __init__(self, observation: Observation):
        if observation.phase != Phase.PLAY:
            raise ValueError("sample during card play, after trump is known")
        self.observation = observation
        self.hidden_seats = tuple(p for p in range(4) if p != observation.player)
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

        # These caches belong to one observation, so later calls cannot accidentally
        # reuse counts from a different hand or different public history.
        self._count = lru_cache(maxsize=None)(self._count_completions)
        self.possible_deals = self._count(0, self.capacities)
        if self.possible_deals == 0:
            raise ValueError("no hidden deal is consistent with the observation")

    def _allocations(self, suit_index: int, capacities: tuple[int, ...]):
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
        if suit_index == len(SUITS):
            return int(not any(capacities))
        if sum(capacities) != sum(len(cards) for cards in self.suit_cards[suit_index:]):
            return 0
        total = 0
        for allocation, multiplicity in self._allocations(suit_index, capacities):
            left = tuple(c - n for c, n in zip(capacities, allocation))
            total += multiplicity * self._count(suit_index + 1, left)
        return total

    def sample(self, rng: random.Random) -> SearchState:
        observation = self.observation
        hands = [[] for _ in range(4)]
        hands[observation.player] = list(observation.hand)
        capacities = self.capacities
        for suit_index in range(len(SUITS)):
            draw = rng.randrange(self._count(suit_index, capacities))
            for allocation, multiplicity in self._allocations(suit_index, capacities):
                left = tuple(c - n for c, n in zip(capacities, allocation))
                weight = multiplicity * self._count(suit_index + 1, left)
                if draw < weight:
                    break
                draw -= weight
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


# ============================================================================
# 3. Auction weighting (unfinished)
# ============================================================================

# WORK IN PROGRESS: action_probabilities() (a bid-likelihood model) is not written
# yet, so this raises NameError if called. It only runs with use_auction_weights=True,
# which nothing sets.
def auction_weight(observation: Observation, position: SearchState) -> float:
    """Score the public auction under one sampled distribution of cards."""
    hands = [list(hand) for hand in position.hands]
    plays = [play for trick in observation.completed_tricks for play in trick.plays]
    plays.extend(observation.current_trick)
    for play in plays:
        hands[play.player].append(play.card)

    starting_hands = tuple(tuple(hand) for hand in hands)
    if any(len(hand) != 13 for hand in starting_hands):
        raise ValueError("Expected four reconstructed starting hands")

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


# ============================================================================
# 4. The agent
# ============================================================================

class SampledSearchAgent(RuleAgent):
    def __init__(self, seed: int = 0, samples: int = 10,
                 limits: SearchLimits = SearchLimits(depth=3, max_nodes=1000),
                 decision_seconds: float | None = None,
                 *, use_auction_weights: bool = False):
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
        if observation.phase != Phase.PLAY or len(observation.legal_actions) == 1:
            self.last_stats = {}
            return super().choose_action(observation)
        start = time.monotonic()
        sampler = UniformSampler(observation)
        cards = sorted((action.card for action in observation.legal_actions), key=card_key)
        totals = {card: 0.0 for card in cards}
        weighted_totals = dict.fromkeys(cards, 0.0)
        weight_sum = 0.0
        used, nodes, exact = 0, 0, 0
        depths = []
        for _ in range(self.samples):
            limits = self.limits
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
        mean_values = (
            {card: weighted_totals[card] / weight_sum for card in cards}
            if weight_sum else {card: totals[card] / used for card in cards})
        self.last_stats = {
            "samples": used,
            "requested_samples": self.samples,
            "nodes": nodes,
            "exact_samples": exact,
            "depths": depths,
            "mean_values": {str(card): value for card, value in mean_values.items()},
        }
        return PlayCard(max(cards, key=mean_values.__getitem__))
