from .search import SearchState
from .state import Observation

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