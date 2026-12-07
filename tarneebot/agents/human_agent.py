"""A person playing in the terminal: prints the table and reads an action number."""

from ..game.state import Action, Observation, action_label


class HumanAgent:
    def __init__(self, input_fn=input, output_fn=print):
        self.input_fn = input_fn
        self.output_fn = output_fn

    def choose_action(self, observation: Observation) -> Action:
        self.output_fn(f"\nSeat {observation.player} | {observation.phase.value} | scores {observation.scores}")
        self.output_fn("Your hand: " + " ".join(map(str, observation.hand)))
        if observation.bid is not None:
            self.output_fn(f"High bid: seat {observation.bidder}, {observation.bid}; trump: {observation.trump}")
        if observation.auction:
            self.output_fn("Auction: " + ", ".join(
                f"{entry.player}: {entry.bid if entry.bid is not None else 'pass'}"
                for entry in observation.auction))
        if observation.completed_tricks:
            previous = observation.completed_tricks[-1]
            self.output_fn("Previous trick: " + ", ".join(
                f"{p.player}: {p.card}" for p in previous.plays) + f"; winner {previous.winner}")
        if observation.current_trick:
            self.output_fn("Current trick: " + ", ".join(
                f"{p.player}: {p.card}" for p in observation.current_trick))
        for index, action in enumerate(observation.legal_actions, 1):
            self.output_fn(f"  {index}. {action_label(action)}")
        while True:
            text = self.input_fn("Choose an action number (q to quit): ").strip()
            if text.lower() == "q":
                raise EOFError("human ended the game")
            try:
                index = int(text) - 1
                if 0 <= index < len(observation.legal_actions):
                    return observation.legal_actions[index]
            except ValueError:
                pass
            self.output_fn("Choose one of the listed numbers.")
