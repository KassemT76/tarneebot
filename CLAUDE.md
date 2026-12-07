# CLAUDE.md

Guidance for Claude agents working in this repository.

## What this is

Tarneebot is a COMP 3106 course project: a Tarneeb (Lebanese/Levantine trick-taking
card game) simulator plus AI agents. Pure Python 3.11+, standard library only at
runtime. Tkinter for the GUI. NumPy is used only by `train_bidding.py`.

Authoritative docs (read these before changing game behaviour):
- `docs/rules.md`: the house rules the group agreed on. Code must match it.
- `docs/week1-2.md`: design notes for the engine, rule agent, solver, sampler, dataset.
- `data/README.md`: bidding dataset schema and how to regenerate it byte-for-byte.

## Commands

```bash
python -m unittest discover -s tests -v      # full test suite (~2s); GUI tests skip without a display
python -m tarneebot gui [--seed N]           # desktop game
python -m tarneebot play --seed 42           # terminal game, human in seat 0
python -m tarneebot simulate --deals 10 --agents random rule random rule --seed 42 --log runs/x.json
python -m tarneebot simulate --match --seed 42 --log runs/match.json
python -m tarneebot replay runs/match.json   # re-run a log and verify it matches exactly
python -m tarneebot solve --seed 42 --bidder 1 --bid 8 --trump S --remaining-tricks 2
python -m tarneebot dataset --output data/week2_bidding.csv --base-deals 25 --duplicates --seed 3106 --agent-seed 40 --policy rule
python train_bidding.py                      # needs numpy; ridge regression vs rule estimator
```

There is no linter or formatter configured. `runs/`, `build/`, `dist/` are gitignored output.

## Layout

```
tarneebot/
  cards.py          Card, Suit, full_deck, deal_cards (4-4-4-1 packets, counter-clockwise)
  state.py          Immutable records: Phase, Action types, Observation, Trick, DealResult,
                    action_to_dict / action_from_dict (JSON form of actions)
  rules.py          Pure rule functions: team_of, minimum_contract, eligible_suits,
                    can_request_redeal, legal_cards, trick_winner, score_changes, cheap_card_key
  engine.py         Game: the state machine for one set (game to 41). IllegalAction.
  agents.py         Agent protocol, RandomAgent, RuleAgent (+HeuristicWeights), HumanAgent (CLI)
  search.py         SearchState (full-info position), AlphaBetaSolver, SearchLimits, SearchResult,
                    position_from_game, cutoff_value heuristic
  sampling.py       UniformSampler: exact-uniform sampling of hidden hands consistent with an Observation
  sampled_agent.py  SampledSearchAgent: sample N deals, alpha-beta each, average card values
  bid_likelihood.py auction_weight(): Bayesian weighting of samples by auction (WORK IN PROGRESS, see below)
  runner.py         make_agents, play_deal, start_contract, run_simulation, game_record, replay_game, write_json
  dataset.py        hand_features, generate_dataset (bidding CSV + metadata JSON)
  cli.py            argparse subcommands: simulate, play, gui, dataset, replay, solve
  gui_session.py    GuiSession / Settings: Tk-free game controller for the GUI (testable headless)
  gui.py            TarneebApp (Tkinter table), smoke_test, main
  __main__.py       python -m tarneebot -> cli.main
tests/              unittest suites, one per module area; helpers.py has deal/endgame builders
train_bidding.py    Grouped 5-fold ridge regression on data/week2_bidding.csv
launch_gui.py       PyInstaller entry point; build_exe.ps1 builds dist/Tarneebot.exe on Windows
```

Dependency direction (keep it acyclic): `cards -> state -> rules -> engine -> agents ->
search -> sampling -> sampled_agent -> runner -> dataset/cli -> gui_session -> gui`.
`runner.make_agents` imports `sampled_agent` lazily.

## Core conventions and invariants

- **Seats** are 0..3. Teams: `seat % 2` (0&2 vs 1&3). Turn order is `seat + 1` mod 4,
  which is counter-clockwise; in the GUI, seat+1 is drawn on the human's right.
- **Cards** print as `AS`, `10H`, `QD`; ranks are ints 2..14 (J=11, Q=12, K=13, A=14).
  `Card.parse` also accepts `T` for 10.
- **Phases** (`state.Phase`): REDEAL -> AUCTION -> TRUMP -> PLAY -> DEAL_OVER or MATCH_OVER.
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
- **Rule changes** belong in `rules.py` (scoring is only in `score_changes`) and must be
  reflected in `docs/rules.md` and tests.
- **Logs**: `run_simulation` returns `{"schema_version": 1, "config", "status", "games": [game_record...]}`.
  If you change event shapes, `replay_game` and existing logs/tests must still agree.
- `assert_invariants()` on `Game` checks card conservation, trick winners, hand sizes. Tests call it often.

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
  redeal, and trump choice fall back to `RuleAgent`.

## Known rough edges (check before relying on them)

- `bid_likelihood.auction_weight` calls `action_probabilities(...)`, which is **not defined
  anywhere**. It only runs when `SampledSearchAgent(use_auction_weights=True)`, which no
  caller currently sets. Enabling it will raise `NameError` until a bid model is written.
- In `sampled_agent.py`, the `mean_values = ...` block is indented inside the sampling
  loop (it is recomputed every iteration). Result is the same, but it looks unintended.
- `README.md` links to `readmenest.md`, which is not in the repo.
- Roadmap (from `docs/week1-2.md`): bid-likelihood model and Bayesian sample weighting,
  learned bidding, tournaments with confidence intervals, ablations.

## Testing notes

- Use helpers in `tests/helpers.py`: `hands_with` (force a hand into a seat), `accept_all`,
  `finish` (play out with agents and check invariants), `late_game` (endgame positions).
- Solver tests compare alpha-beta against brute-force minimax on small endgames; sampler
  tests compare frequencies against enumerated deals. Keep these exactness checks passing.
- GUI tests need a display; they skip otherwise. `GuiSession` logic is testable without Tk.
