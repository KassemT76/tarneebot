# Tarneebot

Tarneebot is our COMP 3106 (Fall 2026) project. It is a Tarneeb simulator with
a desktop game and a few AI players. Tarneeb is a four-player trick-taking card
game that is really common in Lebanon and the rest of the Levant: two teams bid
on how many of the 13 tricks they can win, the highest bidder picks trump, and
the first team to 41 points wins.

We wanted to know how much each AI idea actually helps, so we built the game,
a rule-based baseline, a search agent, a Bayesian version of it and a learned
bidding model, then tested each part on its own. The short answer: the search
agent wins about 72% of matches against the rule-based agent, while the
Bayesian weighting and the bidding model barely changed anything. All the
numbers are in [`report/`](report/).

Group 40: Kassem Taha, Raaed Mirza, Yousuf Elshahry.

## What you need

- Python 3.11 or newer
- Tkinter for the desktop game (it comes with Python on Windows)
- NumPy and matplotlib only if you want to retrain the bidding model or redraw
  the report figures. The game and the agents use only the standard library.

## Setup

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install -e .
```

Linux or macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

If Tkinter is missing on Linux, install it with your package manager
(`sudo apt install python3-tk` on Ubuntu, `sudo dnf install python3-tkinter` on
Fedora, `sudo pacman -S tk` on Arch).

Run the tests to make sure everything works:

```bash
python -m unittest -v
```

## Playing

```bash
python -m tarneebot gui                 # desktop game, you sit with one AI partner
python -m tarneebot gui --seed 42       # same cards every time
python -m tarneebot gui --ai weighted   # choose which AI you play with and against
python -m tarneebot play --seed 42      # the same game in the terminal
```

You can also watch four AIs play each other with every hand face up. The watch
window lets you pause, step forward and back, and see each agent's bid estimate
and the value the search agent gave every card:

```bash
python -m tarneebot gui --watch --agents weighted rule sampled ridge --seed 42 --agent-seed 7
```

On Windows, `.\build_exe.ps1` builds `dist\Tarneebot.exe` so you can play
without installing Python.

## The agents

| Name | What it does |
|---|---|
| `random` | Picks any legal move. Only used as a sanity check. |
| `rule` | Our baseline. Estimates its tricks with a simple formula (aces, kings, queens, jacks, long trump suit), bids up to that, and plays the cheapest card that wins. |
| `sampled` | Bids like `rule`, but picks cards with search: it deals out the hidden cards 10 times, solves each deal with alpha-beta (3 cards ahead), and plays the card that does best on average. |
| `weighted` | `sampled` plus Bayesian weighting: deals that explain the bids better count more. |
| `ridge` | Bids with a ridge regression model trained on our own dataset, plays like `rule`. |
| `full` | Our complete agent: bids like `ridge` and plays cards like `weighted`. This is the agent behind the report's numbers. |

Each agent only ever sees its own hand and what has been played. They never get
the real game state or the other hands.

## Running experiments

Headless games and replays:

```bash
python -m tarneebot simulate --deals 10 --agents random rule random rule --seed 42 --log runs/baseline.json
python -m tarneebot simulate --match --seed 42 --log runs/match.json
python -m tarneebot replay runs/match.json    # plays the log again and checks it matches exactly
```

Everything is seeded, so the same seeds always give the same game.

Paired comparisons (every deal is played twice with the teams swapped, so luck
cancels out):

```bash
python -m tarneebot.experiments.compare_sampling --first sampled --second rule
python -m tarneebot.experiments.compare_sampling --first ridge --second rule
```

Bidding dataset and model (needs NumPy):

```bash
python -m tarneebot dataset --output data/week2_bidding.csv --base-deals 25 --duplicates --seed 3106 --agent-seed 40 --policy rule
python -m tarneebot.experiments.train_bidding
```

On our dataset the ridge model is off by 1.18 tricks on average, against 1.36
for the rule formula.

The bigger runs behind the report (tournaments over 2,000 to 80,000 deals,
ablations, timing, example plays) are in [`report/experiments/`](report/experiments/),
with their raw results and a README that says which script made which number.

## Project layout

```
tarneebot/
  game/          the rules of Tarneeb (cards, engine, scoring); no AI and no UI
  agents/        the players above, plus the bundled ridge model
  experiments/   simulations, logs and replay, dataset, model training, paired comparisons
  ui/            command line, desktop game and watch window
tests/           unit tests, same folders as tarneebot/
data/            the bidding dataset (see data/README.md)
docs/            house rules (rules.md), design notes and screenshots
report/          figures and experiment scripts and results for the final report
```

`docs/rules.md` has the exact house rules we play with, including our two extra
rules (a long trump suit forces a higher bid, and a hand with no ace, king, queen or jack
can ask for a redeal).

## Use of AI tools

We used OpenAI Codex and Anthropic Claude Code to help write and test the code,
run the experiments and make the figures. `AGENTS.md` is the guide we gave
those tools so the code stays in one consistent style.
