# AGENTS.md

Guidance for AI coding agents working in this repository. This one file is shared:
Codex and Google Antigravity read `AGENTS.md` directly, and `CLAUDE.md` imports it for
Claude Code. Edit only this file; never copy its contents into the others.

## What this is

Tarneebot is a COMP 3106 course project: a Tarneeb (Lebanese/Levantine trick-taking
card game) simulator plus AI agents. Pure Python 3.11+, standard library only at
runtime. Tkinter for the GUI. NumPy is used only by `train_bidding.py` (training and
exporting the ridge model); playing with the exported model needs only the standard library.

Authoritative docs (read these before changing game behaviour):
- `docs/rules.md`: the house rules the group agreed on. Code must match it.
- `docs/week1-2.md`: design notes for the engine, rule agent, solver, sampler, dataset.
- `data/README.md`: bidding dataset schema and how to regenerate it byte-for-byte.

## Commands

```bash
python -m unittest -v                        # full test suite (~2s); GUI tests skip without Tkinter or a display
python -m tarneebot gui [--seed N]           # desktop game
python -m tarneebot play --seed 42           # terminal game, human in seat 0
python -m tarneebot simulate --deals 10 --agents random rule random rule --seed 42 --log runs/x.json
python -m tarneebot simulate --match --seed 42 --log runs/match.json
python -m tarneebot replay runs/match.json   # re-run a log and verify it matches exactly
python -m tarneebot gui --watch --agents weighted rule sampled ridge --seed 42   # watch AIs, all hands face up
python -m tarneebot simulate --match --seed 42 --notes --log runs/w.json; python -m tarneebot gui --log runs/w.json
python -m tarneebot solve --seed 42 --bidder 1 --bid 8 --trump S --remaining-tricks 2
python -m tarneebot dataset --output data/week2_bidding.csv --base-deals 25 --duplicates --seed 3106 --agent-seed 40 --policy rule
python -m tarneebot.experiments.train_bidding   # needs numpy; ridge regression vs rule estimator
python -m tarneebot.experiments.train_bidding --export tarneebot/agents/ridge_model.json   # refit the bundled model
python -m tarneebot.experiments.compare_sampling --first ridge --second rule --pairs 2 --samples 2   # paired benchmark
```

There is no linter or formatter configured. `runs/`, `build/`, `dist/` are gitignored output.

## Layout

The package is split by role. Lower layers never import higher ones:
`game` <- `agents` <- `experiments` <- `ui`.

```
tarneebot/
  __init__.py         re-exports Card, Suit, Game, IllegalAction
  __main__.py         python -m tarneebot -> ui.cli.main
  game/               the rules of Tarneeb; no AI, no UI, no file I/O
    cards.py          Card, Suit, full_deck, deal_cards (4-4-4-1 packets, counter-clockwise)
    state.py          Immutable records: Phase, Action types, Observation, Trick, DealResult,
                      action_to_dict / action_from_dict (JSON form), action_label (display text)
    rules.py          Pure rule functions: team_of, minimum_contract, eligible_suits,
                      can_request_redeal, legal_cards, trick_winner, score_changes, cheap_card_key
    engine.py         Game: the state machine for one set (game to 41). IllegalAction.
  agents/             players; one file per agent type, named <type>_agent.py
    __init__.py       Agent protocol, AGENT_NAMES, AI_NAMES (all but "human"),
                      make_agents(names, agent_seed, ...)
    random_agent.py   RandomAgent
    rule_agent.py     RuleAgent, HeuristicWeights
    human_agent.py    HumanAgent (terminal input)
    ridge_agent.py    RidgeAgent (learned bidding, RuleAgent play), load_model
    full_agent.py     FullAgent ("full"): RidgeAgent bidding + "weighted" card play
    ridge_model.json  the exported ridge model (package data; see pyproject.toml and build_exe.ps1)
    bidding_features.py  FEATURE_COLUMNS, hand_features (shared by dataset.py and RidgeAgent)
    sampled_agent.py  The whole search player in one file, in four marked sections:
                      1. SearchState, SearchLimits, SearchResult, AlphaBetaSolver, position_from_game
                      2. known_voids, UniformSampler
                      3. action_probabilities, auction_weight
                      4. SampledSearchAgent ("sampled", or "weighted" with use_auction_weights=True)
  experiments/        headless runs and data
    simulate.py       play_deal, start_contract, run_simulation, RunLimitExceeded
    logs.py           game_record, write_json, replay_game
    dataset.py        generate_dataset (bidding CSV + metadata JSON)
    train_bidding.py  grouped 5-fold ridge regression vs RuleAgent; --export writes
                      agents/ridge_model.json (only file that needs numpy)
    compare_sampling.py  paired benchmark of two policies (weighted, sampled, ridge, rule, full)
                      with a bootstrap confidence interval
  ui/                 ways to run it
    cli.py            argparse subcommands: simulate, play, gui, dataset, replay, solve
    gui_session.py    GuiSession / Settings: Tk-free game controller (testable headless)
    gui.py            TarneebApp (Tkinter table), draw_card, smoke_test, main
    watch_session.py  WatchSettings, Step, WatchSession: Tk-free timeline of a live AI match
                      or a loaded log; step forward/back, deal-start snapshots, display helpers
    watch_gui.py      WatchApp: the watch window (every hand face up, pause/step/back/speed,
                      bid estimates, search card values, cards-played tracker)
    table_style.py    team colours (blue = team 0, red = team 1) and canvas helpers:
                      blend, round_rect, crown, kills, rich_text (bold values, soft labels)
tests/                mirrors the package: game/, agents/, experiments/, ui/; helpers.py is shared
launch_gui.py         PyInstaller entry point; build_exe.ps1 builds dist/Tarneebot.exe on Windows
report/               final report material: figures/ (+ scripts that draw them), experiments/ (analysis
                      scripts run from that folder) and experiments/results/ (raw JSON); see report/README.md
```

Where new code goes:
- A rule change: `game/rules.py` (plus `docs/rules.md` and `tests/game/`).
- A new player: `agents/<type>_agent.py`, then register its name in `make_agents` and
  `AGENT_NAMES`. The CLI's `--agents`, the GUI's `--ai` and `Settings` read their choices
  from `AGENT_NAMES` / `AI_NAMES`, so they pick it up automatically.
- A new bidding feature: `agents/bidding_features.py`, then regenerate the dataset and
  re-export `ridge_model.json` (the model's feature list must match).
- A new experiment or data script: `experiments/`, exposed through `ui/cli.py` if users run it.

## Code style (follow this for all new and changed code)

The group chose this style so a TA can follow the code. Keep it consistent.

**File header.** Every `.py` file starts with this banner (all three labels, always):

```python
# =============================================================================
#  rules.py  |  Tarneeb rule functions
# -----------------------------------------------------------------------------
#  What lives here: the rules only (legal cards, trick winner, scoring).
#  Who uses it:     game/engine.py and every agent.
#  Why separate:    one place to change a rule; nothing here stores state.
# =============================================================================
```

**Function headers** depend on size:
- Under 20 lines: a short docstring (not a `#` comment, so it shows when hovering in
  VS Code), starting with a verb ("Computes", "Returns", "Checks"). One sentence goes on
  one line; longer text uses the multi-line layout below. If the code after it is 3 lines
  or fewer, no blank line; otherwise one blank line after the docstring.

  ```python
  def team_of(player: int) -> int:
      """Computes the team (0 or 1) that a seat belongs to."""
      return player % 2
  ```

- 20 lines or more (or short but tricky, like `engine._auction_action`): a NumPy-style
  docstring with a summary line and only the sections that apply: `Parameters`,
  `Returns`, `Raises`. Add `Notes` **only** for large functions whose logic needs
  explaining (the algorithm, a rule, a "why"). Point to `docs/rules.md` when a rule applies.

  ```python
  def score_changes(bidder: int, bid: int, tricks: Sequence[int]) -> tuple[int, int]:
      """
      Computes each team's score change at the end of a deal.

      Parameters
      ----------
      bidder : int
          Seat (0 to 3) of the auction winner.
      ...
      Returns
      -------
      tuple of int
          (team 0 change, team 1 change).

      Notes
      -----
      Made contract: bidders score their tricks, defenders score 0.
      See docs/rules.md, "Scoring".
      """
  ```

**Classes.** Every class, big or small, gets a docstring inside it that says what it is
and what it holds, so hovering over it (e.g. `Card`, `Suit`, `Bid`) explains it: a summary,
then `Attributes` listing every field (or `Members` for an enum like `Suit` or `Phase`).
A class with no fields (e.g. `Pass`) gets a one-line docstring saying so. Use `"""`.

**Module constants** (e.g. `SUITS`, `RANK_NAMES`, `FEATURE_COLUMNS`) get a docstring on the
line right after the assignment, so VS Code shows it on hover:

```python
RANK_NAMES = {11: "J", 12: "Q", 13: "K", 14: "A"}
"""Picture-card ranks and their letters. Ranks 2 to 10 print as numbers."""
```

Keep non-ASCII characters out of source; write them as escapes (`"\u2663"` for a club).

**Inline comments.** In long functions, label each logical block with a numbered step:
`# Step 1: make sure the contract and trick counts are possible.` Elsewhere, comment only
lines that are not obvious, and explain the reason or the game rule, not the syntax.

**Spacing.** Blank line after a function's header comment/docstring (except the 3-line
case above), between logical blocks, around `if/else` blocks, and before `return`.
Blank lines are truly empty (no trailing spaces). Variable names and line lengths are
left as they are; no auto-formatter is used.

**Tests.** Each test file has the banner; each test class and test method gets a docstring
(`"""Checks ..."""` for tests). `python -m unittest -v` prints the first line of each.

**Checking a comments-only change.** Comments and docstrings must not change behaviour.
Compare each file's AST to the previous commit with all standalone strings (docstrings)
removed; it must be identical. Then run the tests and regenerate `data/week2_bidding.csv` (it must match byte
for byte).

## Core conventions and invariants

- **Seats** are 0..3. Teams: `seat % 2` (0&2 vs 1&3). Turn order is `seat + 1` mod 4,
  which is counter-clockwise; in the GUI, seat+1 is drawn on the human's right.
- **Cards** print as `AS`, `10H`, `QD`; ranks are ints 2..14 (J=11, Q=12, K=13, A=14).
  `Card.parse` also accepts `T` for 10.
- **Phases** (`game/state.Phase`): REDEAL -> AUCTION -> TRUMP -> PLAY -> DEAL_OVER or MATCH_OVER.
  `Game.start_next_deal()` moves DEAL_OVER to a new deal and passes the deal right.
- **Engine API**: `game.legal_actions(player)`, `game.apply_action(player, action)`,
  `game.observation_for(player)`. `apply_action` validates *before* mutating anything,
  including the RNG, and raises `IllegalAction`. Never mutate `Game` fields directly
  outside the engine (tests use `start_contract` to set up contracts legally).
- **Information hiding is a core design rule.** Agents receive only a frozen
  `Observation` (own hand + public history). They must never see the `Game`, the seed,
  or other hands. `position_from_game()` is the explicit full-information escape hatch for
  solver experiments and tests only; never call it from an agent. `game.events`
  `deal_started` entries contain PRIVATE hands, so `GuiSession.history_lines` whitelists
  public fields.
- **Determinism**: engine RNG (`Game._rng`, from `seed`) and agent RNGs (from `agent_seed`
  via `make_agents`) are separate. Same seeds replay exactly, and `replay_game` checks
  that. Time limits (`--seconds`, `decision_seconds`) break reproducibility by design.
  Do not add unseeded randomness to the engine or agents.
- **Rule changes** belong in `game/rules.py` (scoring is only in `score_changes`) and must be
  reflected in `docs/rules.md` and tests.
- **Logs**: `run_simulation` returns `{"schema_version": 1, "config", "status", "games": [game_record...]}`.
  If you change event shapes, `replay_game` and existing logs/tests must still agree.
- `assert_invariants()` on `Game` checks card conservation, trick winners, hand sizes. Tests call it often.
- **Watch mode** (`ui/watch_session.py`) reads `Game` directly to show every hand. That is
  display only; its agents still get only their `Observation`. A live watched match uses
  no time limit and the same setup as `run_simulation(match=True)`, so equal seeds give
  equal matches (a test checks this). After stepping back, stepping forward replays the
  timeline; agents are asked only at the end of a live timeline.
- **Notes** in logs: `run_simulation(notes=True)` / `simulate --notes` adds a `"notes"` list
  to each game record (`{"action": n, "card_values", "samples"}`, n = the game's n-th action
  event, from `decision_notes`). `replay_game` ignores it. Notes only read `last_stats`,
  so they never change play.

## The AI pieces

- `RuleAgent`: estimates tricks per trump suit with a linear honour/length formula
  (`HeuristicWeights`), bids up one step at a time to its estimate, picks the best trump,
  and plays cheaply (lowest winning card, or lowest card if partner is winning).
- `AlphaBetaSolver`: team minimax (MAX = root player's partnership) over card plays with
  iterative deepening, node/time budgets, a transposition table, and a heuristic
  `cutoff_value` at the depth limit. Each root card gets a full-window search so values
  are exact enough to average. `exact=True` only when the whole remaining game was searched.
- `UniformSampler`: counts consistent deals suit by suit (voids revealed by not following
  suit, hand sizes, and "bidder holds at most bid-1 trumps" for bids < 13) and samples
  uniformly without rejection.
- `SampledSearchAgent`: subclass of `RuleAgent`; only card play is search-based. Bidding,
  redeal, and trump choice fall back to `RuleAgent`. With `use_auction_weights=True`
  (the `weighted` agent), each sample's card values count in proportion to
  `auction_weight`: the product, over every other player's call, of
  `action_probabilities`. A bid's weight is `exp(-|bid - RuleAgent estimate|)` and a pass
  is a fixed `exp(-0.5)`, normalized over the legal calls. The same samples are searched
  as with uniform weighting; only the averaging changes.
- `RidgeAgent`: overrides only `estimate_tricks` with the ridge model in
  `ridge_model.json` (one-hot trump suit plus `hand_features`, standardized, clipped to
  0..13), so bidding and trump change and card play stays `RuleAgent`'s.
- `FullAgent` (`full`): the complete agent. A `SampledSearchAgent` with auction weighting
  on by default and `RidgeAgent.estimate_tricks`, so it bids exactly like `ridge` and
  plays cards exactly like `weighted` with the same seed (the auction weights still use
  `RuleAgent`'s estimate for other players). It is the report's `rweighted`
  (`report/experiments/tournament.py` uses it), and watch mode shows its ridge estimate.

## Known rough edges (check before relying on them)

- The bid-likelihood model in `action_probabilities` is hand-made, not learned: it uses
  `RuleAgent`'s estimate (not the ridge one), and the pass weight does not depend on the
  hand, so a strong hand that passed is not treated as surprising.
- No full benchmark result is recorded yet. A small run of `compare_sampling` showed no
  difference between `weighted` and `sampled`; run the default 40 pairs before claiming one.
- `ridge_model.json` must be re-exported whenever the dataset or `FEATURE_COLUMNS`
  changes; `tests/experiments/test_train_bidding.py` checks they still agree.
- Roadmap: a learned bid-likelihood model, ablations.

## Testing notes

- Use helpers in `tests/helpers.py` (import as `from tests.helpers import ...`): `hands_with` (force a hand into a seat), `accept_all`,
  `finish` (play out with agents and check invariants), `late_game` (endgame positions).
- Solver tests compare alpha-beta against brute-force minimax on small endgames; sampler
  tests compare frequencies against enumerated deals. Keep these exactness checks passing.
- Tests that need NumPy (`tests/experiments/test_train_bidding.py`) skip without it.
- GUI tests need Tkinter and a display; they skip otherwise. `GuiSession` logic is testable
  without Tk. In a headless Linux container: `xvfb-run -a python3.12 -m unittest tests.ui.test_gui`
  (use whichever Python has `tkinter`).
