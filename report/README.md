# Report material

This folder has everything behind the numbers and figures in our final report:
the scripts we ran, their raw results, and the figures.

```
report/
  figures/       figure1.png (game screenshot), figure2.jpg (how the search agent picks a card),
                 figure3.png and figure4.png plus the scripts that draw them
  experiments/   the analysis scripts
    results/     raw output of every run (JSON)
```

## How we tested

Card games have a lot of luck, so every comparison is a duplicate match: each
deal is played twice with the teams swapping seats, so both sides get the same
cards. Deals use seeds 500000 and up and full matches to 41 use 900000 and up,
none of which we used while building the agents (the re-check in `verify_with_repo.py` uses 2000000 and up). Confidence intervals are 95%
bootstrap intervals over the paired deals.

## Which script made which number

| Report | Script | Result file and key |
|---|---|---|
| Table 1 (main results) | `tournament.py` | `results.json`: `deal\|rule\|random`, `deal\|rweighted\|random`, `deal\|sampled\|rule`, `deal\|weighted\|rule`, `deal\|rweighted\|rule` and the matching `match\|...` keys |
| Table 1, ridge row (80,000 deals) | `tournament.py`, `verify_with_repo.py` | `big.json` (40,000 deals) plus the fresh 40,000 in `verify.json` |
| Table 2 (ablations) | `tournament.py` | `results.json`: `rsampled\|sampled`, `weighted\|sampled`, `novoid\|sampled`, `sampled:n=50\|sampled`, `oracle\|sampled`; `depth.json`: `sampled:d=4\|sampled` (8,000 deals) |
| Figure 3 | `tournament.py`, then `figures/figure3.py` | `results.json` and `final.json`: `sampled:n=..\|rule`, `sampled:d=..\|rule`, `oracle\|rule` |
| Figure 4 and the bidding numbers | `bidding_eval.py`, then `figures/figure4.py` | `bid.json` |
| Qualitative results, house-rule numbers | `play_style.py`, `find_examples.py`, `show_examples.py`, `style_check.py` | `qual.json` |
| Why Bayesian weighting did not help | `bayes_info.py`, `bayes_spread.py` | `info.json`, `spread.json` |
| Time per card | `timing.py` | `time.json` |
| Re-check with the repo's own code | `verify_with_repo.py` | `verify.json` |

In the agent names, `rweighted` is the full agent (ridge bidding plus the
Bayesian search), `rsampled` is ridge bidding plus plain search, `novoid` ignores
who is out of a suit, and `oracle` is the "cheating" agent that sees every card.
`:n=` is the number of sampled deals and `:d=` is how many cards it looks ahead.

## Running them

Run the scripts from inside `report/experiments` (they find the `tarneebot`
package two folders up). For example:

```bash
cd report/experiments
python summarize.py                                   # prints every result with its confidence interval
python tournament.py results/my_run.json "deal|sampled|rule|100"   # 100 seeds = 200 deals
python check_fast_solver.py                           # must say 0 mismatches
```

A job is `kind|first agent|second agent|seeds`, where kind is `deal` or
`match`. `tournament.py` uses `fast_solver.py`, a faster copy of our alpha-beta
solver, because the full runs took many hours. `check_fast_solver.py` compares
the two on hundreds of random positions and found no differences (570 positions,
0 mismatches). `bidding_eval.py` needs NumPy, and the figure scripts need
matplotlib.

These scripts were written quickly for the report, so they are shorter and less
commented than the code in `tarneebot/`.
