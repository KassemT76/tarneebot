# =============================================================================
#  watch_gui.py  |  The watch window: AI matches with every hand face up
# -----------------------------------------------------------------------------
#  What lives here: WatchApp, a window that plays four AI players live or steps
#                   through a saved simulator log, with pause, step, rewind and
#                   a speed slider, the AIs' bid estimates and card values, and
#                   a tracker of the cards played and the voids shown. Teams are
#                   colour coded (blue / red, see table_style.py).
#  Who uses it:     the "Watch AIs" button in gui.py, and
#                   `python -m tarneebot gui --watch` / `gui --log FILE`.
#  Why separate:    the play window shows one hand; this one shows all four.
#                   The stepping logic is in watch_session.py (no screen needed).
# =============================================================================

import json
from pathlib import Path
from queue import Empty, Queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from ..agents import AI_NAMES
from ..experiments.logs import write_json
from ..experiments.simulate import decision_notes
from ..game.cards import SUITS
from ..game.engine import IllegalAction
from ..game.state import Phase, PlayCard, action_label
from .gui import CREAM, FELT, GOLD, INK, SYMBOLS, draw_card
from .table_style import (MUTED, SHADE, TEAM_COLORS, TEAM_NAMES, badge, blend, deal_banner,
                          rich_text, round_rect, seat_chips, team_pill)
from .watch_session import WatchSession, WatchSettings

CARD_W, CARD_H = 50, 72
"""Size of the cards in the four hands."""

SIDE_STEP = 24
"""Vertical spacing of the cards in the left and right hands."""

TRICK_W, TRICK_H = 56, 80
"""Size of the cards in the trick in the middle of the table."""


class WatchApp:
    """
    The watch window: four AI players, or a saved log, with every hand face up.

    A timer (_tick, every 40 ms) applies finished AI moves and, while playing,
    takes the next step once the chosen delay has passed. As in the play window,
    an AI thinks on a worker thread that gets only the agent and its Observation;
    the answer comes back through a queue and is applied on the main thread.

    Attributes
    ----------
    window : tk.Tk or tk.Toplevel
        The window being filled.
    session : WatchSession
        The match or log being watched.
    queue : Queue
        Finished AI moves sent back by worker threads.
    generation : int
        Increases with every new match, log or close; stale answers are ignored.
    inflight : bool
        True while an AI worker is thinking.
    playing : bool
        True while the match moves on by itself (False when paused).
    failure : str or None
        Error message that stops play until a new match or log is loaded.
    next_move_at : float
        Earliest time the next automatic step may happen.
    log_record, log_name : dict or None, str
        The loaded log and its file name, for switching between its games.
    """

    def __init__(self, window, settings: WatchSettings = WatchSettings(),
                 log: Path | None = None, auto_start: bool = True):
        """
        Builds the window and starts a live match, or loads `log` if given.

        Parameters
        ----------
        window : tk.Tk or tk.Toplevel
            The window to fill.
        settings : WatchSettings
            Agents and seeds for the first live match.
        log : Path or None
            A simulator log to open instead of a live match.
        auto_start : bool
            Start the timer. Tests pass False and call _advance() themselves.
        """

        # Step 1: set up the window.
        self.window = window
        window.title("Tarneebot - watch AI players")
        # As large as fits on the screen, up to 1320 x 880.
        window.geometry(f"{min(1320, window.winfo_screenwidth() - 40)}"
                        f"x{min(880, window.winfo_screenheight() - 80)}")
        window.minsize(1000, 680)
        window.configure(bg=FELT)
        window.protocol("WM_DELETE_WINDOW", self.close)

        # Step 2: state for the AI worker and playback.
        self.queue = Queue()
        self.generation = 0
        self.inflight = False
        self.playing = False
        self.closed = False
        self.failure = None
        self.next_move_at = 0.0
        self.poll_id = None
        self.log_record, self.log_name = None, ""

        # Step 3: widgets, then the first match or log.
        self.seat_vars = [tk.StringVar(value=name) for name in settings.agents]
        self.seed_var = tk.StringVar(value="" if settings.seed is None else str(settings.seed))
        self.agent_seed_var = tk.StringVar(
            value="" if settings.agent_seed is None else str(settings.agent_seed))
        self.delay_var = tk.DoubleVar(value=0.6)
        self.game_var = tk.StringVar()
        self._make_widgets()

        if log is not None:
            self.load_log(log)
        else:
            self.start_live(settings)

        if auto_start:
            self.poll_id = window.after(100, self._tick)

    def _make_widgets(self):
        """
        Creates the table canvas (which also holds the scoreboard) and the side
        panel: match setup, playback controls, the last move, the card tracker
        and history.
        """

        # Step 1: button styles (the same as the play window).
        style = ttk.Style(self.window)
        style.theme_use("clam")
        style.configure("TButton", font=("Segoe UI", 10), padding=(9, 7))
        style.configure("Accent.TButton", background="#275e48", foreground="white")
        style.map("Accent.TButton", background=[("active", "#357a5d")])

        # Step 2: the table canvas, redrawn when the window is resized.
        body = tk.Frame(self.window, bg=FELT)
        body.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(body, bg=FELT, highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda event: self._draw_table())

        sidebar = tk.Frame(body, bg=CREAM, width=340, padx=14, pady=10)
        sidebar.pack(side="right", fill="y")
        sidebar.pack_propagate(False)

        # Step 3: live match setup: an agent per seat and optional seeds.
        tk.Label(sidebar, text="LIVE MATCH", font=("Segoe UI", 10, "bold"),
                 bg=CREAM, fg=INK).pack(anchor="w")
        form = tk.Frame(sidebar, bg=CREAM)
        form.pack(fill="x", pady=(4, 0))

        for seat in range(4):
            tk.Label(form, text=f"Seat {seat} ({TEAM_NAMES[seat % 2].lower()})", bg=CREAM, fg=INK,
                     font=("Segoe UI", 9)).grid(row=seat, column=0, sticky="w", padx=(0, 8))
            ttk.Combobox(form, textvariable=self.seat_vars[seat], values=AI_NAMES,
                         state="readonly", width=12).grid(row=seat, column=1, columnspan=2,
                                                          sticky="ew", pady=1)

        tk.Label(form, text="Seed / agent seed", bg=CREAM, fg=INK,
                 font=("Segoe UI", 9)).grid(row=4, column=0, sticky="w")
        ttk.Entry(form, textvariable=self.seed_var, width=7).grid(row=4, column=1, sticky="ew", pady=2)
        ttk.Entry(form, textvariable=self.agent_seed_var, width=7).grid(row=4, column=2, sticky="ew",
                                                                         padx=(4, 0))
        form.columnconfigure(1, weight=1)
        form.columnconfigure(2, weight=1)

        buttons = tk.Frame(sidebar, bg=CREAM)
        buttons.pack(fill="x", pady=(6, 0))
        ttk.Button(buttons, text="Start live match", style="Accent.TButton",
                   command=self._start_from_form).pack(side="left", expand=True, fill="x")
        ttk.Button(buttons, text="Open log...", command=self._open_log).pack(side="left", padx=(6, 0))

        # Shown for logs with several games (independent deals).
        self.game_box = ttk.Combobox(sidebar, textvariable=self.game_var, state="disabled")
        self.game_box.pack(fill="x", pady=(6, 0))
        self.game_box.bind("<<ComboboxSelected>>", lambda event: self._choose_game())

        self.source_label = tk.Label(sidebar, bg=CREAM, fg="#7a8a7f", font=("Segoe UI", 8),
                                     anchor="w", justify="left", wraplength=300)
        self.source_label.pack(fill="x", pady=(2, 6))
        ttk.Separator(sidebar).pack(fill="x", pady=(0, 6))

        # Step 4: playback controls and the speed slider.
        playback = tk.Frame(sidebar, bg=CREAM)
        playback.pack(fill="x")
        self.back_button = ttk.Button(playback, text="< Back", command=self.step_back)
        self.play_button = ttk.Button(playback, text="Play", style="Accent.TButton",
                                      command=self.toggle_play)
        self.step_button = ttk.Button(playback, text="Step >", command=self.step)
        for column, button in enumerate((self.back_button, self.play_button, self.step_button)):
            button.grid(row=0, column=column, sticky="ew", padx=2)
            playback.columnconfigure(column, weight=1)

        tk.Scale(sidebar, variable=self.delay_var, from_=0.0, to=2.0, resolution=0.05,
                 orient="horizontal", label="Seconds per move (0 = fastest)", bg=CREAM, fg=INK,
                 highlightthickness=0, font=("Segoe UI", 8)).pack(fill="x", pady=(4, 2))

        self.position_label = tk.Label(sidebar, bg=CREAM, fg=INK, font=("Segoe UI", 11, "bold"),
                                       anchor="w")
        self.position_label.pack(fill="x")
        self.status_label = tk.Label(sidebar, bg=CREAM, fg="#526458", font=("Segoe UI", 9),
                                     anchor="w", justify="left", wraplength=300)
        self.status_label.pack(fill="x", pady=(0, 6))

        # Step 5: bottom button first, so a small window shrinks the history instead.
        ttk.Button(sidebar, text="Save log", command=self.save_log).pack(side="bottom", fill="x", pady=(6, 0))

        # Step 6: three read-only text boxes: last move, cards played, history.
        self.last_box = self._text_box(sidebar, "LAST MOVE", 7)
        self.tracker_box = self._text_box(sidebar, "CARDS PLAYED THIS DEAL", 6)
        self.history = self._text_box(sidebar, "HISTORY", 6, expand=True)

    def _text_box(self, parent, title, height, expand=False):
        """Adds a titled, read-only text box to the side panel and returns it."""

        tk.Label(parent, text=title, bg=CREAM, fg=INK, font=("Segoe UI", 9, "bold")).pack(anchor="w")
        box = tk.Text(parent, height=height, width=30, bg="#e9e9df", fg=INK, relief="flat",
                      font=("Consolas", 9), padx=6, pady=4, wrap="word", state="disabled",
                      takefocus=False)
        box.pack(fill="both", expand=expand, pady=(1, 6))

        return box

    @staticmethod
    def _set_text(box, text):
        """Replaces the text of a read-only text box."""

        box.configure(state="normal")
        box.delete("1.0", "end")
        box.insert("end", text)
        box.configure(state="disabled")

    # ----- Starting matches and loading logs -----------------------------------

    def _use(self, session: WatchSession, playing: bool):
        """Switches to a new session, ignoring any AI still thinking about the old one."""

        self.generation += 1
        self.session = session
        self.inflight = False
        self.failure = None
        self.playing = playing
        self.next_move_at = time.monotonic() + self.delay_var.get()
        self._render()

    def start_live(self, settings: WatchSettings):
        """Starts a live match with these settings and plays it."""

        self.log_record, self.log_name = None, ""
        self.game_box.configure(state="disabled", values=())
        self.game_var.set("")
        self._use(WatchSession.live(settings), playing=True)

    def _start_from_form(self):
        """Starts a live match from the side panel (blank seeds mean fresh ones)."""

        try:
            seeds = [int(var.get()) if var.get().strip() else None
                     for var in (self.seed_var, self.agent_seed_var)]
        except ValueError:
            messagebox.showerror("Check match setup", "Seeds must be whole numbers.", parent=self.window)
            return

        try:
            self.start_live(WatchSettings(tuple(var.get() for var in self.seat_vars), *seeds))
        except ValueError as error:
            messagebox.showerror("Check match setup", str(error), parent=self.window)

    def load_log(self, path: Path, index: int = 0):
        """
        Opens a simulator log at its first game, paused at the start.
        Raises ValueError, OSError or KeyError if it cannot be read or replayed.
        """

        path = Path(path)
        record = json.loads(path.read_text(encoding="utf-8"))
        session = WatchSession.from_log(record, index, source=f"Log: {path.name}")
        self.log_record, self.log_name = record, path.name

        games = [f"Game {n + 1} of {len(record['games'])}" for n in range(len(record["games"]))]
        self.game_box.configure(values=games, state="readonly" if len(games) > 1 else "disabled")
        self.game_var.set(games[index])
        self._use(session, playing=False)

    def _open_log(self):
        """Asks for a log file and opens it."""

        path = filedialog.askopenfilename(parent=self.window, title="Open simulator log",
                                          filetypes=[("Simulator log", "*.json"), ("All files", "*")])
        if not path:
            return

        try:
            self.load_log(Path(path))
        except (OSError, ValueError, KeyError, TypeError, IllegalAction) as error:
            messagebox.showerror("Could not open log", str(error), parent=self.window)

    def _choose_game(self):
        """Shows the game picked in the game list of a log with several games."""

        if self.log_record is not None:
            index = self.game_box.current()
            session = WatchSession.from_log(self.log_record, index, source=f"Log: {self.log_name}")
            self._use(session, playing=False)

    def save_log(self):
        """Asks where to save, then writes the whole timeline as a simulator log."""

        path = filedialog.asksaveasfilename(parent=self.window, title="Save watched match",
                                            defaultextension=".json",
                                            filetypes=[("Simulator log", "*.json")],
                                            initialfile="tarneebot-watch.json")
        if path:
            try:
                write_json(path, self.session.log_record())
            except OSError as error:
                messagebox.showerror("Could not save log", str(error), parent=self.window)

    # ----- Playback ------------------------------------------------------------

    def finished(self) -> bool:
        """Checks whether nothing can come next: the end of a log, or a live match that ended."""

        session = self.session
        return session.at_end and (not session.live_match or session.limit_message() is not None
                                   or session.game.phase == Phase.MATCH_OVER)

    def toggle_play(self):
        """Pauses, or plays on (from the start of a log that is already at its end)."""

        if self.playing:
            self.playing = False
        elif not self.finished() and not self.failure:
            self.playing = True
            self.next_move_at = 0.0

        self._render()

    def step(self):
        """Pauses and takes one step forward."""

        self.playing = False
        if not self._advance():
            self._render()

    def step_back(self):
        """Pauses and goes back one move (not while an AI is thinking)."""

        self.playing = False
        if not self.inflight:
            self.session.step_back()

        self._render()

    def _advance(self) -> bool:
        """
        Takes one step forward: a recorded move, a new deal, or (at the end of a
        live match) asks the next AI on a worker thread. Returns False if nothing
        could happen.
        """

        if self.inflight or self.failure:
            return False

        # Step 1: a recorded move, or the next deal of a live match.
        session = self.session
        if session.step_forward() or session.extend():
            self.next_move_at = time.monotonic() + self.delay_var.get()
            self._render()
            return True

        # Step 2: a live AI must choose; otherwise the match or log is over.
        turn = session.turn()
        if turn is None:
            self.playing = False
            self._render()
            return False

        # Only the agent and its detached Observation go to the worker.
        player, agent, observation = turn
        generation = self.generation
        self.inflight = True

        def think():
            """Runs on the worker thread: asks the agent, then queues its move and notes."""

            try:
                action = agent.choose_action(observation)
                self.queue.put((generation, player, action, decision_notes(agent), None))
            except Exception as error:
                self.queue.put((generation, player, None, None, str(error)))

        threading.Thread(target=think, daemon=True).start()
        self._render()
        return True

    def _tick(self):
        """
        Runs every 40 ms: records finished AI moves, then takes the next step if
        playing and the delay has passed.
        """

        if self.closed:
            return

        # Step 1: record any AI move that has finished (dropping stale ones).
        while True:
            try:
                generation, player, action, notes, error = self.queue.get_nowait()
            except Empty:
                break

            if generation != self.generation:
                continue

            self.inflight = False

            if error is None:
                try:
                    self.session.record(player, action, notes)
                except IllegalAction as illegal:
                    error = str(illegal)

            if error is not None:
                self.failure = f"AI stopped: {error}. Start a new match."
                self.playing = False

            self.next_move_at = time.monotonic() + self.delay_var.get()
            self._render()

        # Step 2: move on by itself while playing.
        if self.playing and not self.inflight and time.monotonic() >= self.next_move_at:
            self._advance()

        self.poll_id = self.window.after(40, self._tick)

    # ----- Drawing -------------------------------------------------------------

    def _render(self):
        """Redraws the scores, the table, the controls and the side panel text."""

        session = self.session
        game = session.game
        self.source_label.configure(text=session.source)

        # Step 1: buttons and the position/status lines.
        self.play_button.configure(text="Pause" if self.playing else "Play")
        self.back_button.state(["!disabled" if session.can_step_back() and not self.inflight
                                else "disabled"])
        self.step_button.state(["disabled" if self.finished() or self.inflight else "!disabled"])

        done, total = session.moves()
        self.position_label.configure(
            text=f"Move {done} of {total}" if not session.live_match or not session.at_end
            else f"Move {done} (live)")

        if self.failure:
            status = self.failure
        elif session.limit_message():
            status = session.limit_message()
        elif self.inflight:
            status = f"{session.seat_name(game.current_player)} is thinking..."
        elif game.phase == Phase.MATCH_OVER and session.at_end:
            status = f"{TEAM_NAMES[game.match_winner]} won the set {max(game.scores)} - {min(game.scores)}."
        elif self.finished():
            status = "End of the log. Use Back to look again."
        else:
            status = "Playing." if self.playing else "Paused. Step or Back one move at a time."
        self.status_label.configure(text=status)

        # Step 2: the table and the three text boxes.
        self._draw_table()
        self._set_text(self.last_box, self._last_move_text())
        self._set_text(self.tracker_box, self._tracker_text())
        self._set_text(self.history, "\n".join(session.history_lines()))
        self.history.see("end")

    def _last_move_text(self) -> str:
        """Describes the move just shown, with a search agent's value for each card."""

        session = self.session
        step = session.last_move()
        if step is None:
            return "No move yet this deal."

        lines = [f"{session.seat_name(step.player)}: {action_label(step.action)}"]

        if step.notes:
            # Highest value first; the card that was played is marked.
            values = sorted(step.notes["card_values"].items(), key=lambda item: -item[1])
            lines.append(f"Average value over {step.notes['samples']} sampled deals:")
            for card, value in values:
                mark = "  <- played" if isinstance(step.action, PlayCard) and card == str(step.action.card) else ""
                lines.append(f"  {card:>4} {value:6.2f}{mark}")
        elif isinstance(step.action, PlayCard):
            lines.append("No search values (not a search agent, or only one legal card).")

        return "\n".join(lines)

    def _tracker_text(self) -> str:
        """Lists the cards played this deal by suit, and the suits each seat is known to lack."""

        played = self.session.played_cards()
        lines = []
        for suit in SUITS:
            cards = " ".join(str(card)[:-1] for card in played[suit]) or "-"
            lines.append(f"{SYMBOLS[suit]} {len(played[suit]):>2}/13  {cards}")

        voids = [f"seat {seat}: {' '.join(SYMBOLS[s] for s in SUITS if s in suits)}"
                 for seat, suits in enumerate(self.session.voids()) if suits]
        lines.append("Voids: " + ("; ".join(voids) if voids else "none shown yet"))

        return "\n".join(lines)

    def _draw_table(self):
        """
        Draws the whole table: the scoreboard, the four hands in their team zones,
        the trick, and a caption or the end-of-deal banner.

        Notes
        -----
        Seat 0 is at the bottom and play goes counter-clockwise, so seat 1 is on
        the right, seat 2 at the top and seat 3 on the left (as in the play
        window with the human in seat 0). Team 0 (seats 0 and 2) is blue and
        team 1 red. Each hand sits in a zone tinted in its team colour, outlined
        in gold on that player's turn. Text that changes (numbers, agent names,
        calls) is bright and bold; fixed words are soft (see table_style.py).
        """

        if not hasattr(self, "session"):
            return

        # Step 1: clear and work out the layout from the canvas size.
        canvas = self.canvas
        canvas.delete("all")
        game = self.session.game
        obs = game.observation_for(0)  # public information only; hands come from the session
        width, height = max(860, canvas.winfo_width()), max(700, canvas.winfo_height())
        cx = width / 2
        cy = (244 + height - 160) / 2
        canvas.create_oval(200, 200, width - 200, height - 130, fill="#1a5241", outline="#2f6a53", width=2)

        # Step 2: values from the last search decision, if one was just shown,
        # and the current player's legal cards during card play.
        step = self.session.last_move()
        values, valued_seat = {}, None
        if step is not None and step.notes and isinstance(step.action, PlayCard):
            values, valued_seat = step.notes["card_values"], step.player

        legal = None
        if game.phase == Phase.PLAY and game.current_player is not None:
            legal = {a.card for a in game.legal_actions(game.current_player) if isinstance(a, PlayCard)}

        # Step 3: scoreboard, hands, trick, then the caption or banner.
        self._draw_scoreboard(cx, obs)

        for seat in range(4):
            self._draw_seat(seat, width, height, cx, cy, obs,
                            values if seat == valued_seat else {}, legal)

        self._draw_trick(cx, cy, obs, values if valued_seat is not None else {}, valued_seat)

        if not self._draw_banner(cx, cy + 132, game):
            self._draw_caption(cx, cy + 132, obs)

    def _draw_scoreboard(self, cx, obs):
        """
        Draws the centred scoreboard: a blue and a red pill, each with the team's
        score, its tricks this deal, and its two agent types; a crown on the team
        ahead on score. Between them: the target, the contract and the deal number.
        """

        canvas = self.canvas
        leader = None if obs.scores[0] == obs.scores[1] else int(obs.scores[1] > obs.scores[0])

        for team in range(2):
            team_pill(canvas, cx - 330 if team == 0 else cx + 90, 14, team, obs.scores[team],
                      obs.team_tricks[team], f"seats {team} & {team + 2}",
                      [self.session.names[seat] for seat in (team, team + 2)], team == leader)

        # Middle: target, contract, deal.
        rich_text(canvas, cx, 30, [("FIRST TO ", "label"), (str(obs.target_score), "value")],
                  anchor="center", size=8)

        if obs.trump is not None:
            canvas.create_text(cx, 56, text=f"{obs.bid} {SYMBOLS[obs.trump]}", fill=GOLD,
                               font=("Segoe UI Symbol", 18, "bold"))
        elif obs.bid is not None:
            rich_text(canvas, cx, 56, [("bid ", "label"), (str(obs.bid), "value")], anchor="center", size=13)
        else:
            canvas.create_text(cx, 56, text="bidding", fill=MUTED, font=("Segoe UI", 13))

        rich_text(canvas, cx, 82, [("deal ", "label"), (str(obs.deal_number), "value")],
                  anchor="center", size=8)

    def _draw_seat(self, seat, width, height, cx, cy, obs, values, legal):
        """
        Draws one seat: its team-tinted zone, a badge (fixed "Seat N" soft, the
        agent name bright), the dealer chip, a contract chip on the caller, the
        latest call while bidding, its kills (always shown), bid estimates before
        card play, and the cards with any search values next to them.
        """

        canvas, session, game = self.canvas, self.session, self.session.game
        team = seat % 2
        color = TEAM_COLORS[team]
        hand = session.hand(seat)
        active = seat == game.current_player and not self.finished()
        horizontal = seat in (0, 2)

        # Step 1: the zone. Rows: wide and short (room for 13 cards and the values
        # under them). Columns: narrow and tall.
        step = min(40, (width - 500) / 12)
        if horizontal:
            row_w = CARD_W + step * 12
            x1, x2 = cx - row_w / 2 - 14, cx + row_w / 2 + 14
            y1 = 110 if seat == 2 else height - 160
            y2 = y1 + 136
        else:
            x1 = 16 if seat == 3 else width - 176
            x2 = x1 + 160
            y1, y2 = cy - 236, cy + 222

        round_rect(canvas, x1, y1, x2, y2, 16, fill=blend(color, SHADE, 0.3),
                   outline=GOLD if active else color, width=3 if active else 2)

        # Step 2: the badge ("Seat N" soft, the agent name bright).
        bx, by = x1 + 10, y1 + 20
        right = badge(canvas, bx, by, [(f"Seat {seat} \u00b7 ", "soft"), (session.names[seat], "value")],
                      team)

        # Step 3: the chips: rows have room beside the badge; the narrow
        # columns use a line under it.
        after = right + 8
        if not horizontal:
            after, by = bx + 2, by + 28

        contract = call = None
        if seat == obs.bidder and obs.trump is not None:
            contract = f"{obs.bid} {SYMBOLS[obs.trump]}"
        elif obs.phase in (Phase.AUCTION, Phase.TRUMP):
            calls = [entry for entry in obs.auction if entry.player == seat]
            if calls:
                call = "pass" if calls[-1].bid is None else str(calls[-1].bid)

        tricks = sum(trick.winner == seat for trick in obs.completed_tricks)
        seat_chips(canvas, after, by, team, seat == obs.dealer, contract, call, tricks)

        # Step 4: the bid estimates, small, with the best suit in gold.
        estimates = session.estimates(seat)
        if estimates:
            best = max(estimates, key=estimates.get)
            ex, ey = (x2 - 172, by) if horizontal else (bx + 4, by + 22)
            for suit in SUITS:
                canvas.create_text(ex, ey, text=f"{SYMBOLS[suit]}{estimates[suit]:.1f}", anchor="w",
                                   font=("Segoe UI Symbol", 8, "bold" if suit == best else "normal"),
                                   fill=GOLD if suit == best else MUTED)
                ex += 40 if horizontal else 35

        # Step 5: the cards (rows centred in their zone), with search values in gold.
        row_left = cx - (CARD_W + step * (len(hand) - 1)) / 2
        playing_now = legal is not None and seat == game.current_player

        for index, card in enumerate(hand):
            if horizontal:
                x, y = row_left + index * step, y1 + 40
                value_xy, value_anchor = (x + 14, y + CARD_H + 10), "center"
            else:
                x = x1 + 12 if seat == 3 else x2 - 12 - CARD_W
                y = y1 + 82 + index * SIDE_STEP
                value_xy = (x + CARD_W + 6, y + 12) if seat == 3 else (x - 6, y + 12)
                value_anchor = "w" if seat == 3 else "e"

            draw_card(canvas, card, x, y, CARD_W, CARD_H, stacked=not horizontal,
                      highlighted=playing_now and card in legal,
                      dimmed=playing_now and card not in legal)

            if str(card) in values:
                canvas.create_text(*value_xy, text=f"{values[str(card)]:.1f}", anchor=value_anchor,
                                   fill=GOLD, font=("Segoe UI", 8, "bold"))

    def _draw_trick(self, cx, cy, obs, values, valued_seat):
        """
        Draws the trick in the middle, each card with a team-coloured bar under it.
        A finished trick stays until the next card is played, its winning card
        outlined in gold. The search value of a just-played card is shown under it.
        """

        canvas = self.canvas
        plays, winner = obs.current_trick, None
        if not plays and obs.completed_tricks:
            plays, winner = obs.completed_tricks[-1].plays, obs.completed_tricks[-1].winner

        positions = {0: (cx - 28, cy + 22), 1: (cx + 48, cy - 40),
                     2: (cx - 28, cy - 102), 3: (cx - 104, cy - 40)}

        for play in plays:
            x, y = positions[play.player]
            draw_card(canvas, play.card, x, y, TRICK_W, TRICK_H, highlighted=play.player == winner)
            canvas.create_rectangle(x + 8, y + TRICK_H + 4, x + TRICK_W - 8, y + TRICK_H + 8,
                                    fill=TEAM_COLORS[play.player % 2], outline="")

            if play.player == valued_seat and str(play.card) in values:
                canvas.create_text(x + TRICK_W / 2, y + TRICK_H + 18, text=f"{values[str(play.card)]:.1f}",
                                   fill=GOLD, font=("Segoe UI", 8, "bold"))

    def _draw_caption(self, cx, y, obs):
        """Writes a short line under the trick: who took the last trick, who leads, or the phase."""

        canvas = self.canvas

        if obs.current_trick:
            return

        if obs.completed_tricks:
            last = obs.completed_tricks[-1]
            parts = [("seat ", "label"), (str(last.winner), "value"), (" takes trick ", "label"),
                     (str(len(obs.completed_tricks)), "value")]
        elif obs.phase == Phase.PLAY:
            parts = [("seat ", "label"), (str(obs.current_player), "value"), (" leads", "label")]
        else:
            phase = {Phase.REDEAL: "LOOKING AT HANDS", Phase.AUCTION: "BIDDING",
                     Phase.TRUMP: "CHOOSING TRUMP"}.get(obs.phase, "")
            parts = [(phase, "label")]

        rich_text(canvas, cx, y, parts, anchor="center", size=10)

    def _draw_banner(self, cx, y, game) -> bool:
        """
        Draws the end-of-deal banner in the calling team's colour, for example
        "Red made it: took 8 tricks, needed 8. Red +8", plus a second line when
        the set is over. Returns False (and draws nothing) before the deal ends.
        """

        if not game.is_deal_over() or not game.results:
            return False

        deal_banner(self.canvas, cx, y, game.results[-1], game.match_winner, game.scores)
        return True

    def close(self):
        """Stops the timer, ignores any AI still thinking, and closes the window."""

        self.closed = True
        self.generation += 1

        if self.poll_id is not None:
            self.window.after_cancel(self.poll_id)

        self.window.destroy()
