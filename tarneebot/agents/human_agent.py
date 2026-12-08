# =============================================================================
#  human_agent.py  |  A person playing in the terminal
# -----------------------------------------------------------------------------
#  What lives here: HumanAgent, which prints the table state and reads the
#                   number of the chosen action from the keyboard.
#  Who uses it:     make_agents() ("human"), mainly for `python -m tarneebot play`.
#                   The desktop GUI does not use it; it has its own controls.
#  Why separate:    it acts like any other agent, so a person can sit in any
#                   seat of a simulation.
# =============================================================================

from ..game.state import Action, Observation, action_label


class HumanAgent:
    """
    Lets a person choose actions in the terminal.

    Attributes
    ----------
    input_fn : callable
        Reads a line of input (the built-in input() by default; tests pass a fake).
    output_fn : callable
        Prints a line (the built-in print() by default).
    """

    def __init__(self, input_fn=input, output_fn=print):
        """Stores the input and output functions so tests can replace them."""
        self.input_fn = input_fn
        self.output_fn = output_fn

    def choose_action(self, observation: Observation) -> Action:
        """
        Shows the player what they can see and asks them to pick an action.

        Parameters
        ----------
        observation : Observation
            This player's view of the game, including the legal actions.

        Returns
        -------
        Action
            The legal action the person chose.

        Raises
        ------
        EOFError
            If the person types q to quit.
        """

        # Step 1: print the player's view: seat, phase, scores and hand.
        self.output_fn(f"\nSeat {observation.player} | {observation.phase.value} | scores {observation.scores}")
        self.output_fn("Your hand: " + " ".join(map(str, observation.hand)))

        # Step 2: print the auction so far and the contract, if any.
        if observation.bid is not None:
            self.output_fn(f"High bid: seat {observation.bidder}, {observation.bid}; trump: {observation.trump}")

        if observation.auction:
            self.output_fn("Auction: " + ", ".join(
                f"{entry.player}: {entry.bid if entry.bid is not None else 'pass'}"
                for entry in observation.auction))

        # Step 3: print the last finished trick and the trick in progress.
        if observation.completed_tricks:
            previous = observation.completed_tricks[-1]
            self.output_fn("Previous trick: " + ", ".join(
                f"{p.player}: {p.card}" for p in previous.plays) + f"; winner {previous.winner}")

        if observation.current_trick:
            self.output_fn("Current trick: " + ", ".join(
                f"{p.player}: {p.card}" for p in observation.current_trick))

        # Step 4: list the legal actions as a numbered menu.
        for index, action in enumerate(observation.legal_actions, 1):
            self.output_fn(f"  {index}. {action_label(action)}")

        # Step 5: keep asking until the person types a valid number (or q).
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
