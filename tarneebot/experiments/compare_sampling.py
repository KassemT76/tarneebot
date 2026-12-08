# =============================================================================
#  compare_sampling.py  |  Paired comparison of sampled-search policies
# -----------------------------------------------------------------------------
#  What lives here: a seeded tournament and paired score summary.
#  Who uses it:     experimenters running this module from the command line.
#  Why separate:    compares card play without changing live controllers.
# =============================================================================
"""Compare auction-weighted and uniform search on paired Tarneeb deals."""

import argparse
import random
from statistics import mean, quantiles
from time import perf_counter

from ..agents.sampled_agent import SampledSearchAgent, SearchLimits
from ..agents.ridge_agent import RidgeAgent
from ..agents.rule_agent import RuleAgent
from ..game.engine import Game
from ..game.state import Phase
from .simulate import play_deal


class TimedAgent:
    """Records card-play decision durations in the seconds list."""

    def __init__(self, agent):
        """Stores the agent and initializes its timing list."""
        self.agent = agent
        self.seconds = []

    def choose_action(self, observation):
        """Times each card-play decision, including forced plays."""
        started = perf_counter()
        action = self.agent.choose_action(observation)
        if observation.phase == Phase.PLAY:
            self.seconds.append(perf_counter() - started)

        return action


def run_leg(seed, first_team, matchup, samples, limits, timings):
    """Plays one deal with the first policy on the specified partnership."""

    game = Game(seed=seed, dealer=seed % 4)
    agents = []
    for seat in range(4):
        name = matchup[seat % 2 != first_team]
        if name == "ridge":
            agent = RidgeAgent()
        elif name == "rule":
            agent = RuleAgent()
        else:
            agent = SampledSearchAgent(
                seed=4 * seed + seat,
                samples=samples,
                limits=limits,
                use_auction_weights=name == "weighted",
            )
        agents.append(TimedAgent(agent))

    play_deal(game, tuple(agents))
    for seat, agent in enumerate(agents):
        timings[seat % 2 == first_team].extend(agent.seconds)

    return game.results[-1]


def main():
    """Runs both seat assignments per seed and reports a paired bootstrap interval."""

    parser = argparse.ArgumentParser(description=__doc__)
    policies = ("weighted", "sampled", "ridge", "rule")
    parser.add_argument("--first", choices=policies, default="weighted")
    parser.add_argument("--second", choices=policies, default="sampled")
    parser.add_argument("--pairs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=3106)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--nodes", type=int, default=1000)
    args = parser.parse_args()
    if args.pairs < 2 or min(args.samples, args.depth, args.nodes) < 1:
        parser.error("need at least two pairs and positive samples, depth, and nodes")

    # Step 1: swap policies on identical deals with identical per-seat RNG seeds.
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

        if "ridge" not in matchup and (first.bidder, first.bid, first.trump) != (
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

    # Step 2: resample pairs together because the two legs share a deal.
    rng = random.Random(args.seed)
    bootstrap = [
        mean(rng.choices(pair_margins, k=args.pairs)) for _ in range(5000)
    ]
    percentiles = quantiles(bootstrap, n=1000, method="inclusive")
    lower, upper = percentiles[24], percentiles[974]

    # Step 3: report scores per deal and timing per card-play decision.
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
