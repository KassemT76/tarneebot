# Tarneebot

A local Python Tarneeb simulator and AI agent project for COMP 3106.

## Requirements

- Python 3.11 or newer
- Tkinter for the desktop GUI

The engine and agents use only the Python standard library. No runtime
third-party Python packages are required.

## Linux setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

On Debian or Ubuntu, install Python Tk support if it is missing:

```bash
sudo apt update
sudo apt install python3-tk
```

For Fedora:

```bash
sudo dnf install python3-tkinter
```

For Arch Linux:

```bash
sudo pacman -S tk
```

## Run the tests

```bash
python -m unittest -v
```

## Run from Linux

Desktop GUI:

```bash
python -m tarneebot gui
python -m tarneebot gui --seed 42
```

Terminal play:

```bash
python -m tarneebot play --seed 42
python -m tarneebot play --agents rule human sampled rule --samples 10 --seed 42
```

Run headless simulations:

```bash
python -m tarneebot simulate --deals 10 \
  --agents random rule random rule \
  --seed 42 --agent-seed 7 \
  --log runs/baseline.json

python -m tarneebot simulate --match \
  --seed 42 --agent-seed 7 --max-deals 500 \
  --log runs/match.json
```

Replay a simulation:

```bash
python -m tarneebot replay runs/match.json
```

Watch AI players in the GUI, with every hand face up (also the "Watch AIs"
button in the game window). Pause, step, step back and change the speed; the
window shows each agent's bid estimates, a search agent's value for every card
it could play, and the cards played and voids shown so far:

```bash
python -m tarneebot gui --watch --agents weighted rule sampled ridge --seed 42 --agent-seed 7
python -m tarneebot simulate --match --agents weighted rule sampled ridge --seed 42 --notes --log runs/watch.json
python -m tarneebot gui --log runs/watch.json
```

A watched live match has no time limit per move, so it plays exactly like
`simulate --match` with the same seeds and agents. `--notes` saves the search
values in the log; without it, `gui --log` still shows every move and the bid
estimates. "Save log" in the watch window writes a log that `replay` accepts.

Run the search solver:

```bash
python -m tarneebot solve --seed 42 --bidder 1 --bid 8 \
  --trump S --remaining-tricks 2
```

Generate bidding data:

```bash
python -m tarneebot dataset \
  --output data/week2_bidding.csv \
  --base-deals 25 --duplicates \
  --seed 3106 --agent-seed 40 --policy rule
```
Evaluate the bidding model:

```bash
python -m pip install numpy
python -m tarneebot.experiments.train_bidding
```

The script compares ridge regression with the rule-based estimator using five
folds grouped by base deal. On the included dataset, ridge regression achieved
a mean absolute error of 1.185 tricks, compared with 1.361 for the rule-based
estimator. Predictions were within one trick 52.5% of the time for ridge
regression and 46.5% for the rule-based estimator.

NumPy is needed to evaluate or refit the ridge model. The `ridge` agent uses
the bundled model for bidding and trump selection and shares its card-play
policy with `rule`. The `weighted` agent uses the same search as `sampled`
and weights hidden-hand samples by the observed auction.

Refit the bundled bidding model:

```bash
python -m tarneebot.experiments.train_bidding --export tarneebot/agents/ridge_model.json
```

Try the optional agents in the GUI:

```bash
python -m tarneebot gui --ai ridge
python -m tarneebot gui --ai weighted
```

Run paired comparisons:

```bash
python -m tarneebot.experiments.compare_sampling
python -m tarneebot.experiments.compare_sampling --first sampled --second rule
python -m tarneebot.experiments.compare_sampling --first ridge --second rule
```

Each command plays 40 seeded deals twice, swapping the partnerships between
legs. The script reports score difference per deal, a 95% paired bootstrap
confidence interval, deal wins, contract success, and mean card-play decision
time. Use `--pairs 2 --samples 2` for a quick check.

## Windows

Run the GUI or commands in PowerShell with `python` instead of `python3`:

```powershell
python -m tarneebot gui
python -m tarneebot gui --seed 42
python -m unittest -v
```

Build the Windows executable:

```powershell
.\build_exe.ps1
.\dist\Tarneebot.exe
```

The build script creates `.venv`, installs the pinned PyInstaller build
dependency, and writes the executable to `dist/`. Build output is ignored by
Git.

## Project layout

```
tarneebot/
  game/          the rules of Tarneeb, no AI and no UI
    cards.py       Card, Suit, dealing
    state.py       phases, actions, observations, result records
    rules.py       legal moves, trick winner, scoring
    engine.py      Game: the state machine for one set
  agents/        players; each sees only its own Observation
    random_agent.py, rule_agent.py, human_agent.py
    sampled_agent.py     uniform and auction-weighted search
    bidding_features.py  shared hand and trump features
    ridge_agent.py       learned bidding with rule-based card play
    ridge_model.json     bundled ridge model
  experiments/   headless runs and data
    simulate.py          deals and matches between agents
    logs.py              JSON records and verified replay
    dataset.py           bidding dataset generation
    train_bidding.py     ridge evaluation and model export (needs NumPy)
    compare_sampling.py  paired comparisons of bidding and card-play policies
  ui/            cli.py, gui.py, gui_session.py, watch_gui.py, watch_session.py, table_style.py
tests/           mirrors tarneebot/: game/, agents/, experiments/, ui/
```

`AGENTS.md` describes the code layout and style for AI coding agents (Codex and
Antigravity read it directly; `CLAUDE.md` imports it for Claude Code).

- `data/`: generated bidding dataset
- `docs/`: rules, implementation notes, and screenshots
- `runs/`: generated experiment logs and smoke-test artifacts
- `build/`, `dist/`, `*.egg-info/`: generated packaging/build output
