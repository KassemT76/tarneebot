# =============================================================================
#  gui.py  |  The desktop card table (Tkinter)
# -----------------------------------------------------------------------------
#  What lives here: TarneebApp, the window: it draws the table, the player's
#                   hand and the side panel, takes clicks, and runs AI moves on
#                   a background thread. Also smoke_test() and main().
#  Who uses it:     `python -m tarneebot gui`, launch_gui.py (the Windows exe).
#  Why separate:    only drawing and input live here; the game logic the
#                   window drives is in gui_session.py, which needs no screen.
# =============================================================================

import argparse
from pathlib import Path
from queue import Empty, Queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from ..agents import AI_NAMES, RuleAgent
from ..experiments.logs import write_json
from ..game.cards import RANK_NAMES, Suit
from ..game.engine import IllegalAction
from .gui_session import GuiSession, Settings
from .table_style import (MUTED, SHADE, TEAM_COLORS, badge, blend, deal_banner, rich_text,
                          round_rect, seat_chips, team_pill)
from ..game.state import AcceptDeal, Bid, ChooseTrump, Phase, PlayCard, RequestRedeal, Pass

FELT = "#164b3c"
"""Green table colour (the window and canvas background)."""

CREAM = "#f5f2e9"
"""Cream colour of the side panel."""

INK = "#18382d"
"""Dark green text colour used on cream."""

GOLD = "#f0ce7a"
"""Highlight colour: whose turn it is, and the borders of playable cards."""

SYMBOLS = {Suit.CLUBS: "\u2663", Suit.DIAMONDS: "\u2666",
           Suit.HEARTS: "\u2665", Suit.SPADES: "\u2660"}
"""Suit symbols drawn on cards and trump buttons (clubs, diamonds, hearts, spades)."""

SUIT_NAMES = {Suit.CLUBS: "Clubs", Suit.DIAMONDS: "Diamonds",
              Suit.HEARTS: "Hearts", Suit.SPADES: "Spades"}
"""Full suit names shown in the side panel and on trump buttons."""


def draw_card(canvas, card, x, y, width, height, tag="", highlighted=False, dimmed=False,
              stacked=False):
    """
    Draws a face-up card at (x, y): red for hearts and diamonds, gold border
    when highlighted, greyed when dimmed. `tag` lets clicks be bound to it.
    Small cards (under 56 pixels wide) get smaller lettering. `stacked` cards
    overlap from above, so only their top strip shows: rank and suit go side by side.
    """

    color = "#b9423b" if card.suit in (Suit.HEARTS, Suit.DIAMONDS) else "#193b32"
    fill = "#d3ddd4" if dimmed else "#fffdf5"
    border = GOLD if highlighted else "#c4cdbd"
    rank = RANK_NAMES.get(card.rank, str(card.rank))
    symbol = SYMBOLS[card.suit]
    small = width < 56

    canvas.create_rectangle(x, y, x + width, y + height, fill=fill,
                            outline=border, width=3 if highlighted else 1, tags=tag)

    if small:
        # Small cards overlap; keep the rank and suit in the strip that stays visible.
        canvas.create_text(x + 4, y + 3, text=rank, fill=color, anchor="nw",
                           font=("Segoe UI", 10, "bold"), tags=tag)
        canvas.create_text(x + width - 4 if stacked else x + 4, y + 2 if stacked else y + 21,
                           text=symbol, fill=color, anchor="ne" if stacked else "nw",
                           font=("Segoe UI Symbol", 11), tags=tag)
        canvas.create_text(x + width - 6, y + height - 6, text=symbol, fill=color,
                           anchor="se", font=("Segoe UI Symbol", 16), tags=tag)
        return

    canvas.create_text(x + 8, y + 5, text=rank, fill=color, anchor="nw",
                       font=("Segoe UI", 14, "bold"), tags=tag)
    canvas.create_text(x + 8, y + 29, text=symbol, fill=color, anchor="nw",
                       font=("Segoe UI Symbol", 15), tags=tag)
    canvas.create_text(x + width - 9, y + height - 9, text=symbol, fill=color,
                       anchor="se", font=("Segoe UI Symbol", 20), tags=tag)


class TarneebApp:
    """
    The Tarneebot window: one human seat against three AI players.

    A timer (_tick, every 80 ms) checks for finished AI moves and starts the
    next one. AI players think on a background thread so the window never
    freezes; their answers come back through a queue and are applied on the
    main thread, because Tkinter may only be used from there.

    Attributes
    ----------
    root : tk.Tk
        The main window.
    session : GuiSession
        The current match (game, agents and set tally).
    queue : Queue
        Finished AI moves sent back by worker threads.
    generation : int
        Increases with every new match or close. A worker's answer carries the
        generation it started in, and stale answers are ignored.
    inflight : bool
        True while an AI worker is thinking.
    failure : str or None
        Error message that pauses the game until a new match starts.
    hold_until : float
        Time until which a finished trick stays on the table.
    next_ai_at : float
        Earliest time the next AI move may start (a short pause between moves).
    display_trick : tuple of PlayedCard or None
        A just-finished trick being shown during the hold.
    """

    def __init__(self, root: tk.Tk, settings: Settings = Settings(), auto_start: bool = True):
        """
        Builds the window, starts the first match, and (optionally) the timer.

        Parameters
        ----------
        root : tk.Tk
            The main window to fill.
        settings : Settings
            Seat, AI type and seeds for the first match.
        auto_start : bool
            Start the AI timer. The smoke test and GUI tests pass False and drive
            the game themselves.
        """

        # Step 1: set up the main window.
        self.root = root
        root.title("Tarneebot")
        root.geometry("1240x840")
        root.minsize(1000, 740)
        root.configure(bg=FELT)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.report_callback_exception = self._callback_error

        # Step 2: state used to coordinate AI turns and trick animations.
        self.queue = Queue()
        self.generation = 0
        self.inflight = False
        self.closed = False
        self.failure = None
        self.hold_until = 0.0
        self.next_ai_at = 0.0
        self.display_trick = None
        self.poll_id = None

        # Step 3: build the widgets and start the first match.
        self.seat_var = tk.StringVar(value=str(settings.human_seat))
        self.ai_var = tk.StringVar(value=settings.ai)
        self._make_widgets()
        self.new_match(settings)

        if auto_start:
            self.poll_id = root.after(100, self._tick)

    def _make_widgets(self):
        """
        Creates every widget: the table canvas (which also holds the scoreboard)
        and the side panel with the match setup, phase text, action buttons and history.
        """

        # Step 1: button and dropdown styles.
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TButton", font=("Segoe UI", 10), padding=(9, 7))
        style.configure("Accent.TButton", background="#275e48", foreground="white")
        style.map("Accent.TButton", background=[("active", "#357a5d")])
        style.configure("TCombobox", padding=4)

        # Step 2: the table canvas, redrawn whenever the window is resized.
        body = tk.Frame(self.root, bg=FELT)
        body.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(body, bg=FELT, highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda event: self._draw_table())

        # Step 3: side panel, starting with the match setup form.
        sidebar = tk.Frame(body, bg=CREAM, width=300, padx=14, pady=12)
        sidebar.pack(side="right", fill="y")
        sidebar.pack_propagate(False)

        tk.Label(sidebar, text="MATCH SETUP", font=("Segoe UI", 10, "bold"),
                 bg=CREAM, fg=INK).pack(anchor="w", pady=(0, 8))

        form = tk.Frame(sidebar, bg=CREAM)
        form.pack(fill="x")

        for row, label in enumerate(("Your seat", "AI players")):
            tk.Label(form, text=label, bg=CREAM, fg=INK, font=("Segoe UI", 10)).grid(
                row=row, column=0, sticky="w", padx=(0, 10), pady=3)

        ttk.Combobox(form, textvariable=self.seat_var, values=("0", "1", "2", "3"),
                     state="readonly", width=11).grid(row=0, column=1, sticky="ew")
        ttk.Combobox(form, textvariable=self.ai_var, values=AI_NAMES,
                     state="readonly", width=11).grid(row=1, column=1, sticky="ew")
        form.columnconfigure(1, weight=1)

        ttk.Button(sidebar, text="New match (fresh cards)", style="Accent.TButton",
                   command=self._new_from_form).pack(fill="x", pady=(10, 2))

        # Shown so a match can be replayed exactly with: python -m tarneebot gui --seed N
        self.seed_label = tk.Label(sidebar, bg=CREAM, fg="#7a8a7f", font=("Segoe UI", 8), anchor="w")
        self.seed_label.pack(fill="x", pady=(0, 10))
        ttk.Separator(sidebar).pack(fill="x", pady=(0, 13))

        # Step 4: phase title, status text, and the area for action buttons.
        self.phase_label = tk.Label(sidebar, bg=CREAM, fg=INK,
                                     font=("Segoe UI", 13, "bold"), anchor="w")
        self.phase_label.pack(fill="x")

        self.status_label = tk.Label(sidebar, bg=CREAM, fg="#526458", font=("Segoe UI", 10),
                                      wraplength=268, justify="left", anchor="nw", height=4)
        self.status_label.pack(fill="x", pady=(6, 4))

        self.controls = tk.Frame(sidebar, bg=CREAM)
        self.controls.pack(fill="x", pady=(0, 12))
        for column in range(3):
            self.controls.columnconfigure(column, weight=1)

        # Step 5: bottom buttons, then the play history filling the space between.
        # Pack the bottom buttons first so a small window shrinks the history, not them.
        buttons = tk.Frame(sidebar, bg=CREAM)
        buttons.pack(side="bottom", fill="x")
        ttk.Button(buttons, text="Save replay", command=self.save_replay).pack(side="left", expand=True, fill="x")
        ttk.Button(buttons, text="Watch AIs", command=self.open_watch).pack(side="left", padx=(6, 0))
        ttk.Button(buttons, text="Rules", command=self.show_rules).pack(side="right", padx=(6, 0))

        tk.Label(sidebar, text="LATEST PLAYS", bg=CREAM, fg=INK,
                 font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(4, 6))

        self.history = tk.Text(sidebar, height=8, width=25, bg="#e9e9df", fg=INK, relief="flat",
                               font=("Segoe UI", 9), padx=8, pady=8, wrap="word", state="disabled",
                               takefocus=False)
        self.history.pack(fill="both", expand=True, pady=(0, 10))

    def new_match(self, settings: Settings):
        """Starts a fresh match with these settings and resets the table."""

        # Old worker results must not be applied to a newly started match.
        self.generation += 1
        self.session = GuiSession(settings)
        self.inflight = False
        self.failure = None
        self.hold_until = 0.0
        self.display_trick = None
        self.next_ai_at = time.monotonic() + 0.35
        self._render()

    def _new_from_form(self):
        """Starts a new match from the seat and AI chosen in the side panel."""

        try:
            # No seed: every New match click shuffles fresh cards.
            self.new_match(Settings(human_seat=int(self.seat_var.get()), ai=self.ai_var.get()))
        except ValueError as error:
            messagebox.showerror("Check match setup", str(error), parent=self.root)

    def _tick(self):
        """
        Runs every 80 ms: applies finished AI moves, ends trick holds, and starts
        the next AI move when it is an AI's turn.

        Notes
        -----
        Only one AI thinks at a time (`inflight`). Each worker thread gets just
        the agent and a detached Observation, never Tkinter or the engine, and
        puts (generation, player, action, error) on the queue. Answers from an
        older generation (a match that has since been replaced) are dropped.
        """

        if self.closed:
            return

        # Step 1: apply any AI moves that have finished.
        while True:
            try:
                generation, player, action, error = self.queue.get_nowait()
            except Empty:
                break

            if generation != self.generation:
                continue

            self.inflight = False

            if error is not None:
                self.failure = f"AI stopped: {error}. Start a new match."
                self._render()
            else:
                self._apply_action(player, action)

        # Step 2: clear a finished trick from the table once its hold time is over.
        now = time.monotonic()

        if self.display_trick and now >= self.hold_until and not self.session.game.is_deal_over():
            self.display_trick = None
            self._render()

        # Step 3: if it is an AI's turn and nothing is in the way, start it thinking.
        if (not self.inflight and not self.failure and not self.session.limit_message()
                and now >= max(self.hold_until, self.next_ai_at)):
            turn = self.session.ai_turn()

            if turn is not None:
                player, agent, observation = turn
                generation = self.generation
                self.inflight = True

                # Only the detached observation goes to the worker, never Tk or the engine.
                def choose():
                    """Runs on the worker thread: asks the agent and queues the answer."""

                    try:
                        action = agent.choose_action(observation)
                        self.queue.put((generation, player, action, None))
                    except Exception as error:
                        self.queue.put((generation, player, None, str(error)))

                threading.Thread(target=choose, daemon=True).start()
                self._render()

        # Step 4: run again in 80 ms.
        self.poll_id = self.root.after(80, self._tick)

    def _apply_action(self, player, action):
        """
        Applies a human or AI action and updates the table.

        Parameters
        ----------
        player : int
            The seat acting.
        action : Action
            The action to apply.

        Notes
        -----
        When the action completes a trick, the trick stays on the table for
        0.95 seconds so the player can see it. A new deal clears the table at once.
        """

        game = self.session.game
        old_deal, old_tricks = game.deal_number, len(game.completed_tricks)

        # Step 1: apply it through the session (which also skips forced "keep hand" turns).
        try:
            if player == self.session.settings.human_seat:
                self.session.apply_human(action)
            else:
                self.session.apply_ai(player, action)
        except IllegalAction as error:
            self.failure = str(error)
            self._render()
            return

        # Step 2: short pause before the next AI move, and show a finished trick.
        self.next_ai_at = time.monotonic() + 0.35

        if game.deal_number != old_deal:
            self.display_trick = None
            self.hold_until = 0
        elif len(game.completed_tricks) > old_tricks:
            self.display_trick = game.completed_tricks[-1].plays
            self.hold_until = time.monotonic() + 0.95

        self._render()

    def _human_action(self, action):
        """Applies a click from the human, unless the game is paused or a trick is on hold."""

        if self.failure or time.monotonic() < self.hold_until:
            return

        if action in self.session.observation().legal_actions:
            self._apply_action(self.session.settings.human_seat, action)

    def _next_deal(self):
        """Starts the next deal of the set (the "Next deal" button)."""

        if self.session.limit_message():
            return

        self.session.next_deal()
        self.display_trick = None
        self.hold_until = 0
        self.next_ai_at = time.monotonic() + 0.35
        self._render()

    def _next_set(self):
        """Starts the next set at 0-0 (the "Next set" button)."""

        self.session.next_set()
        self.display_trick = None
        self.hold_until = 0
        self.next_ai_at = time.monotonic() + 0.35
        self._render()

    def _render(self):
        """Redraws everything: scores, the table, the side panel, and the history."""

        # The scores are drawn on the table, in the scoreboard at the top.
        self.seed_label.configure(text=f"Match seed {self.session.seed}")
        self._draw_table()
        self._draw_controls()

        # The history box is read-only, so unlock it briefly to replace its text.
        self.history.configure(state="normal")
        self.history.delete("1.0", "end")
        self.history.insert("end", "\n".join(self.session.history_lines()))
        self.history.configure(state="disabled")
        self.history.see("end")

    def _draw_controls(self):
        """
        Fills the side panel with the phase title, instructions, and the buttons
        for the human's legal actions (cards are clicked on the table instead).
        """

        for widget in self.controls.winfo_children():
            widget.destroy()

        obs = self.session.observation()

        # Step 1: paused by an error or a safety limit.
        if self.failure or self.session.limit_message():
            self.phase_label.configure(text="Game paused")
            self.status_label.configure(text=self.failure or self.session.limit_message())
            return

        # Step 2: deal or set finished. Show the result and a button to continue.
        if obs.phase in (Phase.DEAL_OVER, Phase.MATCH_OVER):
            result = self.session.game.results[-1]
            team = obs.player % 2

            if obs.phase == Phase.MATCH_OVER:
                won = self.session.game.match_winner == team
                sets = self.session.sets_won()
                self.phase_label.configure(text=f"{'You won' if won else 'Opponents won'} set {self.session.set_number}!")
                self.status_label.configure(text=(
                    f"Final: us {obs.scores[team]}, them {obs.scores[1 - team]}.\n"
                    f"Sets won: us {sets[team]}, them {sets[1 - team]}. Play another set or stop here."))
                ttk.Button(self.controls, text="Next set", style="Accent.TButton",
                           command=self._next_set).grid(row=0, column=0, columnspan=3, sticky="ew")
            else:
                bidder = self.session.seat_name(result.bidder)
                verdict = "made it" if result.contract_made else "fell short"
                taken = result.team_tricks[result.bidder % 2]
                self.phase_label.configure(text="Deal complete")
                self.status_label.configure(text=(
                    f"{bidder} bid {result.bid} and {verdict} ({taken} tricks).\n"
                    f"Score change: us {result.score_changes[team]:+d}, them {result.score_changes[1 - team]:+d}."))
                ttk.Button(self.controls, text="Next deal", style="Accent.TButton",
                           command=self._next_deal).grid(row=0, column=0, columnspan=3, sticky="ew")
            return

        # Step 3: a finished trick is on hold; say who won it.
        if time.monotonic() < self.hold_until:
            self.phase_label.configure(text="Trick complete")
            self.status_label.configure(text=f"{self.session.seat_name(obs.completed_tricks[-1].winner)} won the trick and leads next.")
            return

        # Step 4: phase title, and a waiting message if it is someone else's turn.
        titles = {Phase.REDEAL: "Keep this hand?", Phase.AUCTION: "Bidding",
                  Phase.TRUMP: "Choose trump", Phase.PLAY: "Card play"}
        self.phase_label.configure(text=titles[obs.phase])

        name = self.session.seat_name
        high = "No bids yet." if obs.bid is None else f"High bid: {name(obs.bidder)} {obs.bid}."

        if obs.current_player != obs.player:
            waiting = {Phase.REDEAL: "is deciding whether to redeal",
                       Phase.AUCTION: "is bidding", Phase.TRUMP: "is choosing trump",
                       Phase.PLAY: "is playing"}[obs.phase]
            extra = f"\n{high}" if obs.phase == Phase.AUCTION else ""
            self.status_label.configure(text=f"{name(obs.current_player)} {waiting}...{extra}")
            return

        # Step 5: it is the human's turn. Explain what to do in this phase.
        if obs.phase == Phase.REDEAL:
            self.status_label.configure(text="Your hand has no J, Q, K or A, so you may ask for a redeal. Or keep it and bid.")

        elif obs.phase == Phase.AUCTION:
            if Pass() not in obs.legal_actions:
                text = "The other three passed, so you must take the bid. 7 keeps it even."
            else:
                text = (f"{high}\nYour turn: bid your team's trick target, or pass "
                        "(passing drops you out of this auction).")
            self.status_label.configure(text=text)

        elif obs.phase == Phase.TRUMP:
            note = ""
            if len(obs.legal_actions) < 4:
                note = "\nMissing suit: holding 7+ of it needs a bid above that count."
            self.status_label.configure(text=f"You won the bid at {obs.bid}. Choose trump.{note}")

        else:
            # Card play has no buttons: the player clicks a card on the table.
            led = SUIT_NAMES[obs.current_trick[0].card.suit] if obs.current_trick else None
            instruction = f"Follow {led} if you can." if led else "You lead this trick."
            self.status_label.configure(text=f"{instruction}\nClick a highlighted card in your hand.")
            return

        # Step 6: one button per legal action (keep/redeal, bids, or trump suits).
        for index, action in enumerate(obs.legal_actions):
            if isinstance(action, Bid):
                label = str(action.amount)
            elif isinstance(action, ChooseTrump):
                label = f"{SYMBOLS[action.suit]} {SUIT_NAMES[action.suit]}"
            else:
                label = {AcceptDeal: "Keep hand", RequestRedeal: "Redeal", Pass: "Pass"}[type(action)]

            columns = 2 if obs.phase in (Phase.TRUMP, Phase.REDEAL) else 3
            ttk.Button(self.controls, text=label, command=lambda a=action: self._human_action(a)).grid(
                row=index // columns, column=index % columns, padx=2, pady=3, sticky="ew")

    def _draw_table(self):
        """
        Draws the table canvas: the scoreboard, the four seats in their team
        zones, the trick, and a caption or the end-of-deal banner.

        Notes
        -----
        Seats are drawn relative to the human: you at the bottom, partner at the
        top, the next player in turn order on the right and the previous one on
        the left (play goes counter-clockwise). Team 0 (seats 0 and 2) is blue
        and team 1 red. Only the human's own cards are face up; the others show
        card backs, and nothing private (such as an AI's estimates) is drawn.
        During card play, legal cards are raised, outlined in gold and
        clickable; the rest are greyed out.
        """

        # The canvas can resize before the first match exists.
        if not hasattr(self, "session"):
            return

        # Step 1: clear the canvas and work out the layout from its size.
        canvas = self.canvas
        canvas.delete("all")
        canvas.configure(cursor="")

        obs = self.session.observation()
        width, height = max(760, canvas.winfo_width()), max(640, canvas.winfo_height())
        cx, cy = width / 2, (210 + height - 156) / 2
        canvas.create_oval(190, 196, width - 190, height - 120, fill="#1a5241", outline="#2f6a53", width=2)

        # Step 2: scoreboard, seats and trick.
        self._draw_scoreboard(cx, obs)

        for seat in range(4):
            self._draw_seat(seat, width, height, cx, cy, obs)

        self._draw_trick(cx, cy, obs)

        # Step 3: the banner when a deal is over (results are public), else a caption.
        game = self.session.game
        if game.is_deal_over() and game.results:
            mine = obs.player % 2
            suffix = tuple(" (you)" if team == mine else "" for team in range(2))
            deal_banner(canvas, cx, cy + 132, game.results[-1], game.match_winner, obs.scores, suffix)
        else:
            self._draw_caption(cx, cy + 132, obs)

    def _draw_scoreboard(self, cx, obs):
        """
        Draws the centred scoreboard: a blue and a red pill with each team's score,
        tricks this deal and players, a crown on the team ahead; between them the
        target, the contract, the set number and the sets won.
        """

        canvas = self.canvas
        mine = obs.player % 2
        leader = None if obs.scores[0] == obs.scores[1] else int(obs.scores[1] > obs.scores[0])

        for team in range(2):
            names = ["you" if seat == obs.player else self.session.names[seat] for seat in (team, team + 2)]
            team_pill(canvas, cx - 330 if team == 0 else cx + 90, 14, team, obs.scores[team],
                      obs.team_tricks[team], "your team" if team == mine else "opponents",
                      names, team == leader)

        # Middle: target, contract, then the set and the sets won.
        rich_text(canvas, cx, 30, [("FIRST TO ", "label"), (str(obs.target_score), "value")],
                  anchor="center", size=8)

        if obs.trump is not None:
            canvas.create_text(cx, 56, text=f"{obs.bid} {SYMBOLS[obs.trump]}", fill=GOLD,
                               font=("Segoe UI Symbol", 18, "bold"))
        elif obs.bid is not None:
            rich_text(canvas, cx, 56, [("bid ", "label"), (str(obs.bid), "value")], anchor="center", size=13)
        else:
            canvas.create_text(cx, 56, text="bidding", fill=MUTED, font=("Segoe UI", 13))

        sets = self.session.sets_won()
        rich_text(canvas, cx, 82, [("set ", "label"), (str(self.session.set_number), "value"),
                                   ("   sets ", "label"), (str(sets[0]), "value"), (" : ", "label"),
                                   (str(sets[1]), "value")], anchor="center", size=8)

    def _draw_seat(self, seat, width, height, cx, cy, obs):
        """
        Draws one seat in its team-tinted zone (gold outline on its turn): a badge,
        the dealer / contract / call chips and its tricks won, then its cards:
        face up and clickable for the human, card backs for everyone else.
        """

        canvas = self.canvas
        relative = (seat - obs.player) % 4
        team = seat % 2
        holding = bool(self.display_trick)
        active = seat == obs.current_player and not holding
        count = obs.remaining_counts[seat]

        # Step 1: the zone. You: a wide row at the bottom. Partner: a row at the
        # top. Opponents: narrow columns at the sides.
        if relative == 0:
            step = min(50, (width - 160 - 58) / 12)
            half = (58 + 12 * step) / 2 + 16
            x1, y1, x2, y2 = cx - half, height - 158, cx + half, height - 12
        elif relative == 2:
            x1, y1, x2, y2 = cx - 200, 114, cx + 200, 214
        else:
            x1 = 16 if relative == 3 else width - 176
            x2, y1, y2 = x1 + 160, cy - 150, cy + 150

        round_rect(canvas, x1, y1, x2, y2, 16, fill=blend(TEAM_COLORS[team], SHADE, 0.3),
                   outline=GOLD if active else TEAM_COLORS[team], width=3 if active else 2)

        # Step 2: badge and chips (on a line of their own in the narrow columns).
        bx, by = x1 + 10, y1 + 20
        if relative == 0:
            parts = [("You", "value"), (f" \u00b7 seat {seat}", "soft")]
        else:
            parts = [(("Right", "Partner", "Left")[relative - 1] + " \u00b7 ", "soft"),
                     (self.session.names[seat], "value")]
        after = badge(canvas, bx, by, parts, team) + 8
        if relative in (1, 3):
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

        # Step 3: the cards. Everyone else's are face down.
        if relative == 2:
            left = cx - (34 + 18 * (count - 1)) / 2
            for index in range(count):
                self._draw_back(left + index * 18, y1 + 40, 34, 50)
            return

        if relative in (1, 3):
            x = x1 + 14 if relative == 3 else x2 - 48
            for index in range(count):
                self._draw_back(x, y1 + 70 + index * 14, 34, 50)
            return

        # Your hand: cards are clickable only on your turn in card play, outside a trick hold.
        playing = obs.phase == Phase.PLAY
        enabled = active and playing and time.monotonic() >= self.hold_until and not self.failure
        if enabled:
            canvas.create_text(x2 - 16, y1 + 20, text="click a highlighted card", anchor="e",
                               fill=MUTED, font=("Segoe UI", 9))

        start = cx - (58 + step * (len(obs.hand) - 1)) / 2
        for index, card in enumerate(obs.hand):
            legal = enabled and PlayCard(card) in obs.legal_actions
            tag = f"hand_card_{index}"
            self._draw_card(card, start + index * step, y1 + 44 - (9 if legal else 0), 58, 88,
                            tag=tag, highlighted=legal, dimmed=playing and enabled and not legal)

            if legal:
                canvas.tag_bind(tag, "<Button-1>", lambda event, c=card: self._human_action(PlayCard(c)))
                canvas.tag_bind(tag, "<Enter>", lambda event: canvas.configure(cursor="hand2"))
                canvas.tag_bind(tag, "<Leave>", lambda event: canvas.configure(cursor=""))

    def _draw_trick(self, cx, cy, obs):
        """
        Draws the trick in the middle, each card with a team-coloured bar under it.
        A just-finished trick stays during the hold, its winning card in gold.
        """

        plays, winner = obs.current_trick, None
        if self.display_trick:
            plays, winner = self.display_trick, obs.completed_tricks[-1].winner

        positions = {0: (cx - 28, cy + 22), 1: (cx + 48, cy - 40),
                     2: (cx - 28, cy - 102), 3: (cx - 104, cy - 40)}

        for play in plays:
            x, y = positions[(play.player - obs.player) % 4]
            self._draw_card(play.card, x, y, 56, 80, highlighted=play.player == winner)
            self.canvas.create_rectangle(x + 8, y + 84, x + 48, y + 88,
                                         fill=TEAM_COLORS[play.player % 2], outline="")

    def _draw_caption(self, cx, y, obs):
        """Writes a short line under the trick: the bidding, the trump choice, who leads, or who won the trick."""

        name = self.session.seat_name

        if self.display_trick:
            parts = [(name(obs.completed_tricks[-1].winner), "value"), (" won the trick", "label")]
        elif obs.current_trick:
            return
        elif obs.phase in (Phase.REDEAL, Phase.AUCTION):
            parts = [("BIDDING", "label")]
            if obs.bid is None:
                parts.append(("   minimum 7", "label"))
            else:
                parts += [("   high bid ", "label"), (name(obs.bidder), "value"), (" ", "label"),
                          (str(obs.bid), "value")]
        elif obs.phase == Phase.TRUMP:
            parts = [(name(obs.bidder), "value"), (" won the bid at ", "label"), (str(obs.bid), "value"),
                     ("; pick trump on the right" if obs.bidder == obs.player else "; choosing trump",
                      "label")]
        elif obs.phase == Phase.PLAY:
            parts = [("trick ", "label"), (str(len(obs.completed_tricks) + 1), "value"),
                     (" of 13   ", "label"), (name(obs.current_player), "value"), (" to lead", "label")]
        else:
            return

        rich_text(self.canvas, cx, y, parts, anchor="center", size=10)

    def _draw_back(self, x, y, width, height):
        """Draws a face-down card at (x, y)."""
        self.canvas.create_rectangle(x, y, x + width, y + height, fill="#2d6381", outline="#d3e0d9")
        self.canvas.create_rectangle(x + 4, y + 4, x + width - 4, y + height - 4, outline="#8eb2be")

    def _draw_card(self, card, x, y, width, height, tag="", highlighted=False, dimmed=False):
        """Draws a face-up card on the table canvas (see draw_card)."""
        draw_card(self.canvas, card, x, y, width, height, tag, highlighted, dimmed)

    def save_replay(self):
        """Asks where to save, then writes the match's replay log as JSON."""

        path = filedialog.asksaveasfilename(parent=self.root, title="Save match replay",
                                           defaultextension=".json", filetypes=[("Replay log", "*.json")],
                                           initialfile="tarneebot-replay.json")

        if path:
            try:
                write_json(path, self.session.replay_record())
            except OSError as error:
                messagebox.showerror("Could not save replay", str(error), parent=self.root)

    def open_watch(self):
        """Opens a watch window: four AI players of the chosen type, every hand face up."""

        # Imported here because watch_gui.py imports this module.
        from .watch_gui import WatchApp
        from .watch_session import WatchSettings

        WatchApp(tk.Toplevel(self.root), WatchSettings(agents=(self.ai_var.get(),) * 4))

    def show_rules(self):
        """Shows a summary of the house rules in a pop-up (see docs/rules.md for the full rules)."""

        messagebox.showinfo("Tarneeb rules",
            "You and the opposite seat are partners. Everything goes counter-clockwise.\n\n"
            "Dealing: the first dealer is random. The dealer deals 4-4-4-1, starting with the player "
            "on their right and dealing themselves last. The deal then passes to the right.\n\n"
            "Bidding starts with the player on the dealer's right. Bid 7-13 or pass; each bid must beat "
            "the last. If you are outbid, you get another turn when it comes back around. Passing drops "
            "you out of that auction. When only the high bidder is left (or someone bids 13), they choose "
            "trump and lead. If the first three pass, the last player must bid (normally 7).\n\n"
            "Follow the led suit if possible. Otherwise play any card. Highest trump wins; "
            "without trump, highest card of the led suit wins. The winner leads next.\n\n"
            "Make the contract: score your team's tricks. Miss it: lose the bid; defenders score their tricks. "
            "First team to 41 wins the set. Play as many sets as you like; most sets wins.\n\n"
            "House rules: with 7+ cards in your chosen trump, bid at least that count + 1 (capped at 13). "
            "Before bidding, a hand with no J/Q/K/A can request a redeal.", parent=self.root)

    def _callback_error(self, error_type, error, traceback):
        """Pauses the game and shows a message if any Tkinter callback crashes."""
        self.failure = f"Game paused: {error}. Start a new match."
        messagebox.showerror("Tarneebot", self.failure, parent=self.root)

    def close(self):
        """Stops the timer, ignores any AI still thinking, and closes the window."""

        self.closed = True
        self.generation += 1

        if self.poll_id is not None:
            self.root.after_cancel(self.poll_id)

        self.root.destroy()


def smoke_test(settings: Settings, output: Path) -> int:
    """
    Plays one whole deal inside a real (hidden) window to check the GUI works.

    Parameters
    ----------
    settings : Settings
        Match settings. The human's seat is played by a RuleAgent.
    output : Path
        Where to write a small JSON report ("ok" or the error).

    Returns
    -------
    int
        0 if the deal finished, 1 on any error.

    Notes
    -----
    Used to check the packaged Windows exe: `Tarneebot.exe --smoke-test report.json`.
    The table is redrawn after every action, so drawing bugs show up too.
    """

    root = None

    try:
        # Step 1: open a hidden window without the AI timer.
        root = tk.Tk()
        root.withdraw()
        app = TarneebApp(root, settings, auto_start=False)
        baseline = RuleAgent()
        phases = set()
        steps = 0

        # Step 2: play the deal, redrawing after every action.
        while not app.session.game.is_deal_over():
            game = app.session.game
            phases.add(game.phase.value)
            player = game.current_player

            agent = baseline if player == settings.human_seat else app.session.agents[player]
            action = agent.choose_action(game.observation_for(player))

            if player == settings.human_seat:
                app.session.apply_human(action)
            else:
                app.session.apply_ai(player, action)

            game.assert_invariants()
            app._render()
            root.update_idletasks()

            steps += 1
            if steps > 5000:
                raise RuntimeError("Smoke test exceeded its action limit.")

        # Step 3: report success.
        phases.add(app.session.game.phase.value)
        write_json(output, {"status": "ok", "tricks": len(app.session.game.completed_tricks),
                            "phases": sorted(phases), "steps": steps, "tk_version": tk.TkVersion})
        app.close()
        return 0

    except Exception as error:
        write_json(output, {"status": "error", "error": repr(error)})
        if root is not None:
            root.destroy()
        return 1


def main(argv=None) -> int:
    """Reads the command-line options and opens the window (or runs the smoke test)."""

    parser = argparse.ArgumentParser(description="Tarneebot desktop game")
    parser.add_argument("--seed", type=int, default=None, help="replay a specific match (default: fresh cards)")
    parser.add_argument("--agent-seed", type=int, default=None)
    parser.add_argument("--human-seat", type=int, choices=range(4), default=0)
    parser.add_argument("--ai", choices=AI_NAMES, default="rule")
    parser.add_argument("--watch", action="store_true", help="watch four AI players with every hand face up")
    parser.add_argument("--agents", nargs=4, choices=AI_NAMES, metavar="AGENT",
                        help="watch mode: the four AI players, seat 0 first (default: --ai in every seat)")
    parser.add_argument("--log", type=Path, help="watch mode: step through a saved simulator log")
    parser.add_argument("--smoke-test", type=Path, help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)

    # Watch mode: its own window, with a live AI match or a saved log.
    if arguments.watch or arguments.log or arguments.agents:
        from .watch_gui import WatchApp
        from .watch_session import WatchSettings

        watch = WatchSettings(tuple(arguments.agents or (arguments.ai,) * 4),
                              arguments.seed, arguments.agent_seed)
        root = tk.Tk()
        WatchApp(root, watch, log=arguments.log)
        root.mainloop()
        return 0

    settings = Settings(arguments.seed, arguments.agent_seed, arguments.human_seat, arguments.ai)

    if arguments.smoke_test:
        return smoke_test(settings, arguments.smoke_test)

    root = tk.Tk()
    TarneebApp(root, settings)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
