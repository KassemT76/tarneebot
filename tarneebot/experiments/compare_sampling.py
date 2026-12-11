# =============================================================================
#  compare_sampling.py  |  Paired comparison of two agent policies
# -----------------------------------------------------------------------------
#  What lives here: a seeded tournament where each deal is played twice with
#                   the two policies swapping partnerships, and a summary with
#                   a paired bootstrap confidence interval.
#  Who uses it:     run by hand, from the repository root:
#                       python -m tarneebot.experiments.compare_sampling
#                       python -m tarneebot.experiments.compare_sampling --first ridge --second rule
#  Why separate:    compares bidding and card-play policies without touching
#                   the simulator or the live controllers.
# =============================================================================
"""Compare two agent policies on paired Tarneeb deals."""

import argparse
import random
from statistics import mean, quantiles
from time import perf_counter

from ..agents.full_agent import FullAgent
from ..agents.ridge_agent import RidgeAgent
from ..agents.rule_agent import RuleAgent
from ..agents.sampled_agent import SampledSearchAgent, SearchLimits
from ..game.engine import Game
from ..game.state import DealResult, Phase
from .simulate import play_deal


POLICIES = ("weighted", "sampled", "ridge", "rule", "full")
"""The agent names this script can compare."""


class TimedAgent:
    """
    Wraps an agent and records how long each card-play decision takes.

    Attributes
    ----------
    agent : Agent
        The wrapped player.
    seconds : list of float
        Duration of every card-play decision, forced plays included.
    """

    def __init__(self, agent):
        """Stores the agent and starts an empty timing list."""
        self.agent = agent
        self.seconds = []

    def choose_action(self, observation):
        """Asks the wrapped agent for an action, timing it in the play phase."""

        started = perf_counter()
        action = self.agent.choose_action(observation)
        if observation.phase == Phase.PLAY:
            self.seconds.append(perf_counter() - started)

        return action


def run_leg(seed: int, first_team: int, matchup: tuple[str, str], samples: int,
            limits: SearchLimits, timings: dict[bool, list[float]]) -> DealResult:
    """
    Plays one deal with the first policy on one partnership and the second on the other.

    Parameters
    ----------
    seed : int
        Game seed; also fixes the dealer and each search agent's seed, so the
        two legs of a pair see the same cards and the same RNG per seat.
    first_team : int
        The partnership (0 or 1) that plays matchup[0].
    matchup : tuple of str
        (first policy, second policy), each a name from POLICIES.
    samples : int
        Deals each search agent guesses per card decision.
    limits : SearchLimits
        Depth and node budget for each search.
    timings : dict
        Card-play decision times; True collects the first policy's, False the
        second's. Extended in place.

    Returns
    -------
    DealResult
        The scored result of the deal.
    """

    # Step 1: seat the two policies, alternating around the table.
    game = Game(seed=seed, dealer=seed % 4)
    agents = []

    for seat in range(4):
        name = matchup[seat % 2 != first_team]
        if name == "ridge":
            agent = RidgeAgent()
        elif name == "rule":
            agent = RuleAgent()
        elif name == "full":
            agent = FullAgent(seed=4 * seed + seat, samples=samples, limits=limits)
        else:
            agent = SampledSearchAgent(
                seed=4 * seed + seat,
                samples=samples,
                limits=limits,
                use_auction_weights=name == "weighted",
            )
        agents.append(TimedAgent(agent))

    # Step 2: play the deal and file each seat's timings under its policy.
    play_deal(game, tuple(agents))
    for seat, agent in enumerate(agents):
        timings[seat % 2 == first_team].extend(agent.seconds)

    return game.results[-1]


def main(argv=None):
    """
    Runs both seat assignments per seed and prints a paired summary.

    Parameters
    ----------
    argv : list of str or None
        Command-line arguments; None reads sys.argv.

    Command-line options
    --------------------
    --first, --second NAME
        The two policies (default weighted against sampled).
    --pairs N
        Number of seeds; each is played twice (default 40, at least 2).
    --seed N
        First seed (default 3106).
    --samples, --depth, --nodes N
        Search settings for sampled and weighted agents.

    Notes
    -----
    Both legs of a pair share the deal, so their margins are averaged into one
    pair margin, and the bootstrap resamples whole pairs. The margin is the
    first policy's score change minus the second's. Unless ridge or full
    plays (both bid with the ridge model), both policies bid the same way, so the contract must match within a pair.
    """

    # Step 1: read the options.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", choices=POLICIES, default="weighted")
    parser.add_argument("--second", choices=POLICIES, default="sampled")
    parser.add_argument("--pairs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=3106)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--nodes", type=int, default=1000)
    args = parser.parse_args(argv)

    if args.pairs < 2 or min(args.samples, args.depth, args.nodes) < 1:
        parser.error("need at least two pairs and positive samples, depth, and nodes")

    # Step 2: swap policies on identical deals with identical per-seat RNG seeds.
    limits = SearchLimits(depth=args.depth, max_nodes=args.nodes)
    timings = {True: [], False: []}
    contracts = {True: [], False: []}
    pair_margins = []
    leg_margins = []
    matchup = (args.first, args.second)

    for seed in range(args.seed, args.seed + args.pairs):
        first = run_leg(seed, 0, matchup, args.samples, limits, timings)
        second = run_leg(seed, 1, matchup, args.samples, limits, timings)

        if first.deal_id != second.deal_id:
            raise RuntimeError(f"Deal diverged within pair for seed {seed}")

        # ridge and full bid differently from the others, so contracts can differ.
        if not {"ridge", "full"} & set(matchup) and (first.bidder, first.bid, first.trump) != (
            second.bidder, second.bid, second.trump
        ):
            raise RuntimeError(f"Contract diverged within pair for seed {seed}")

        for result, first_team in ((first, 0), (second, 1)):
            first_policy_bid = result.bidder % 2 == first_team
            contracts[first_policy_bid].append(result.contract_made)

        first_margin = first.score_changes[0] - first.score_changes[1]
        second_margin = second.score_changes[1] - second.score_changes[0]
        leg_margins.extend((first_margin, second_margin))
        pair_margins.append((first_margin + second_margin) / 2)

    # Step 3: resample pairs together because the two legs share a deal.
    rng = random.Random(args.seed)
    bootstrap = [
        mean(rng.choices(pair_margins, k=args.pairs)) for _ in range(5000)
    ]
    percentiles = quantiles(bootstrap, n=1000, method="inclusive")
    lower, upper = percentiles[24], percentiles[974]

    # Step 4: report scores per deal and timing per card-play decision.
    print(f"Seed {args.seed} | {args.pairs} pairs ({2 * args.pairs} deals)")
    print(f"{args.samples} samples, depth {args.depth}, {args.nodes} nodes per sample")
    print(f"{args.first} minus {args.second}: {mean(pair_margins):+.3f} points/deal")
    print(f"95% paired bootstrap CI: [{lower:+.3f}, {upper:+.3f}]")
    print(
        f"{args.first} deal wins/ties/losses: "
        f"{sum(m > 0 for m in leg_margins)}/"
        f"{sum(m == 0 for m in leg_margins)}/"
        f"{sum(m < 0 for m in leg_margins)}"
    )
    print(f"Mean decision time, {args.first}: {1000 * mean(timings[True]):.2f} ms")
    print(f"Mean decision time, {args.second}: {1000 * mean(timings[False]):.2f} ms")

    for name, outcomes in (
        (args.first, contracts[True]),
        (args.second, contracts[False]),
    ):
        if outcomes:
            print(f"Contracts made, {name}: {sum(outcomes)}/{len(outcomes)}")
        else:
            print(f"Contracts made, {name}: no contracts won in the auction")


if __name__ == "__main__":
    main()
