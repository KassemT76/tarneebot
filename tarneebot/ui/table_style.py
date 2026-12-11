# =============================================================================
#  table_style.py  |  Team colours and drawing helpers for the card table
# -----------------------------------------------------------------------------
#  What lives here: the team colours (blue / red), colour mixing, rounded
#                   rectangles, the crown, the trick ("kill") counter,
#                   rich_text() (one line in several styles), and the shared
#                   pieces: badges, chips, team score pills, the deal banner.
#  Who uses it:     ui/gui.py (the play window) and ui/watch_gui.py (the watch window).
#  Why separate:    plain canvas drawing with no game logic, so both windows
#                   share one look.
# =============================================================================

TEAM_COLORS = ("#3b82f6", "#e5484d")
"""Team colours: team 0 (seats 0 and 2) is blue, team 1 (seats 1 and 3) is red."""

TEAM_NAMES = ("Blue", "Red")
"""Team names used on the scoreboard and the end-of-deal banner."""

SHADE = "#0e241d"
"""Dark base that team tints are mixed over. Mixing red straight into the green
felt turns brown; over this near-black it stays a clear dark red (or blue)."""

MUTED = "#a9c4b2"
"""Soft colour for text that never changes (labels such as "Seat 2" or "deal")."""

BRIGHT = "#ffffff"
"""Colour for text that changes (numbers, agent names, calls), drawn bold."""

TEXT_STYLES = {"label": (MUTED, "normal"), "value": (BRIGHT, "bold"),
               "gold": ("#f0ce7a", "bold"), "soft": ("#e4ecf7", "normal")}
"""rich_text() styles: (colour, weight). "label" for fixed words, "value" for
things that change, "gold" for the most important value, "soft" for fixed
words on a coloured background."""


def blend(color: str, background: str, alpha: float) -> str:
    """
    Returns `color` laid over `background` at opacity `alpha`. Tk has no real
    transparency, so a see-through tint is drawn in the mixed colour.
    """

    a = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(background[i:i + 2], 16) for i in (1, 3, 5)]

    return "#" + "".join(f"{round(x * alpha + y * (1 - alpha)):02x}" for x, y in zip(a, b))


def round_rect(canvas, x1, y1, x2, y2, radius, **options):
    """Draws a rectangle with rounded corners (a smoothed polygon) and returns its id."""

    r = radius
    points = [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2,
              x2 - r, y2, x1 + r, y2, x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]
    return canvas.create_polygon(points, smooth=True, **options)


def crown(canvas, x, y, size=16):
    """Draws a small gold crown with its top-left corner at (x, y)."""

    s = size
    points = [x, y + s, x, y + s * 0.35, x + s * 0.25, y + s * 0.65, x + s * 0.5, y,
              x + s * 0.75, y + s * 0.65, x + s, y + s * 0.35, x + s, y + s]
    canvas.create_polygon(points, fill="#f0ce7a", outline="#9a7a2c")


def kills(canvas, x, y, count, team, anchor="w"):
    """
    Draws tricks won ("kills") as tiny overlapping cards plus the count, always,
    even at 0 (one faded card). Starts at (x, y) and grows right (anchor "w")
    or left (anchor "e"). Returns the x where the drawing ends.
    """

    direction = 1 if anchor == "w" else -1
    color = blend(TEAM_COLORS[team], "#ffffff", 0.55)

    # At 0 a single faded card keeps the counter in place.
    shown = max(1, count)
    fill = color if count else blend(color, SHADE, 0.35)

    for index in range(shown):
        left = x + direction * index * 4
        canvas.create_rectangle(left, y - 6, left + direction * 7, y + 5, fill=fill,
                                outline="#ffffff" if count else MUTED)

    end = x + direction * ((shown - 1) * 4 + 11)
    canvas.create_text(end, y, text=str(count), fill=BRIGHT if count else MUTED, anchor=anchor,
                       font=("Segoe UI", 9, "bold"))

    return end + direction * (8 + 7 * len(str(count)))


def rich_text(canvas, x, y, parts, anchor="w", size=9, family="Segoe UI", tag=None):
    """
    Draws one line made of pieces in different styles, such as fixed words in a
    soft colour and the numbers bold and bright.

    Parameters
    ----------
    canvas : tk.Canvas
        Where to draw.
    x, y : float
        Position of the line; `anchor` says which end (or the centre) it is.
    parts : list of (str, str)
        (text, style) pairs; style is a key of TEXT_STYLES.
    anchor : str
        "w" (x is the left end), "e" (the right end) or "center".
    size : int
        Font size in points.
    family : str
        Font family ("Segoe UI Symbol" for lines with suit symbols).
    tag : str or None
        Extra canvas tag put on every piece, so a background can be placed
        under the whole line with canvas.tag_lower(background, tag).

    Returns
    -------
    tuple of float
        (left, right) x of the drawn line.

    Notes
    -----
    A canvas text item has one font and colour, so each piece is its own item,
    placed after the previous one using the canvas's own measurement (bbox).
    The whole line is then shifted for the "e" and "center" anchors.
    """

    # Step 1: lay the pieces out left to right from x.
    line_tag = f"rich{id(parts)}_{x}_{y}"
    tags = (line_tag, tag) if tag else (line_tag,)
    cursor = x

    for text, style in parts:
        color, weight = TEXT_STYLES[style]
        item = canvas.create_text(cursor, y, text=text, fill=color, anchor="w",
                                  font=(family, size, weight), tags=tags)
        box = canvas.bbox(item)
        cursor = box[2] if box else cursor

    # Step 2: shift the line to honour the anchor.
    width = cursor - x
    shift = {"w": 0, "e": -width, "center": -width / 2}[anchor]
    canvas.move(line_tag, shift, 0)
    canvas.dtag(line_tag, line_tag)

    return x + shift, cursor + shift


def chip(canvas, x, y, text, fill, color):
    """Draws a small rounded chip with bold text, its left end at x and centred on y. Returns its right x."""

    item = canvas.create_text(x + 7, y, text=text, anchor="w", fill=color,
                              font=("Segoe UI Symbol", 9, "bold"))
    right = canvas.bbox(item)[2] + 7
    canvas.tag_lower(round_rect(canvas, x, y - 10, right, y + 10, 10, fill=fill, outline=""), item)

    return right


def badge(canvas, x, y, parts, team):
    """
    Draws a seat's name badge: a pill in the team colour holding `parts`
    (rich_text pieces, e.g. a soft "Seat 2" and a bright agent name), its left
    end at x and centred on y. Returns its right x.
    """

    left, right = rich_text(canvas, x + 11, y, parts, tag="badge")
    pill = round_rect(canvas, x, y - 12, right + 11, y + 12, 12, fill=TEAM_COLORS[team], outline="")
    canvas.tag_lower(pill, "badge")
    canvas.dtag("badge", "badge")

    return right + 11


def seat_chips(canvas, x, y, team, dealer=False, contract=None, call=None, tricks=0):
    """
    Draws the chips after a badge, left to right from x: a white D for the
    dealer, a gold contract chip on the caller (e.g. "8 \u2660"), the latest
    call while bidding ("8" or "pass"), and the seat's tricks won (always).
    Returns the x where they end.
    """

    color = TEAM_COLORS[team]

    if dealer:
        canvas.create_oval(x, y - 9, x + 18, y + 9, fill=BRIGHT, outline="")
        canvas.create_text(x + 9, y, text="D", fill=color, font=("Segoe UI", 8, "bold"))
        x += 24

    if contract is not None:
        x = chip(canvas, x, y, contract, "#f0ce7a", "#3a2c08") + 7
    elif call is not None:
        x = chip(canvas, x, y, call, BRIGHT, color) + 7

    return kills(canvas, x + 2, y, tricks, team)


def team_pill(canvas, left, top, team, score, tricks, subtitle, names, crowned):
    """
    Draws one team's scoreboard pill (240 x 84) with its top-left corner at
    (left, top).

    Parameters
    ----------
    canvas : tk.Canvas
        Where to draw.
    left, top : float
        Top-left corner of the pill.
    team : int
        0 (blue, score on the right, text on the left) or 1 (red, mirrored).
    score : int
        The team's score in the set.
    tricks : int
        The team's tricks this deal.
    subtitle : str
        Soft text after the team name, such as "seats 0 & 2".
    names : sequence of str
        Shown as small rectangles under the name (the team's agent types).
    crowned : bool
        Put a crown on the pill (the team ahead on score).
    """

    # Step 1: the pill, then name, kills and the score on the outer side.
    color = TEAM_COLORS[team]
    right = left + 240
    round_rect(canvas, left, top, right, top + 84, 18, fill=blend(color, SHADE, 0.4),
               outline=color, width=2)

    inner, outer = (left + 16, right - 16) if team == 0 else (right - 16, left + 16)
    inner_anchor, outer_anchor = ("w", "e") if team == 0 else ("e", "w")
    rich_text(canvas, inner, top + 18, [(TEAM_NAMES[team].upper(), "value"), ("  " + subtitle, "soft")],
              anchor=inner_anchor)
    kills(canvas, inner, top + 40, tricks, team, inner_anchor)
    canvas.create_text(outer, top + 32, text=str(score), fill=BRIGHT, anchor=outer_anchor,
                       font=("Segoe UI", 24, "bold"))

    # Step 2: the names, each in a small rectangle, growing away from the inner edge.
    chip_x = inner
    for name in names:
        width = 12 + 6 * len(name)
        x1 = chip_x if team == 0 else chip_x - width
        round_rect(canvas, x1, top + 56, x1 + width, top + 74, 6, fill=blend(color, SHADE, 0.75), outline="")
        canvas.create_text(x1 + width / 2, top + 65, text=name, fill=BRIGHT, font=("Segoe UI", 8, "bold"))
        chip_x += (width + 6) * (1 if team == 0 else -1)

    if crowned:
        crown(canvas, (left + right) / 2 - 10, top - 11, 20)


def deal_banner(canvas, cx, y, result, match_winner=None, scores=None, suffix=("", "")):
    """
    Draws the end-of-deal banner in the calling team's colour, centred at
    (cx, y): "Red made it: took 8 tricks, needed 8.  Red +8", and a second line
    when the set is over. `suffix` adds soft text after each team's name, such
    as " (you)" in the play window.
    """

    # Step 1: the sentence, numbers in gold.
    team = result.bidder % 2
    name = TEAM_NAMES[team] + suffix[team]
    other = TEAM_NAMES[1 - team] + suffix[1 - team]
    changes = result.score_changes

    def signed(n):
        """Formats a score change with a real minus sign."""
        return f"+{n}" if n >= 0 else f"\u2212{-n}"

    line = [(TEAM_NAMES[team], "value"), (suffix[team], "soft"),
            (" made it: " if result.contract_made else " fell short: ", "soft"),
            ("took ", "soft"), (str(result.team_tricks[team]), "gold"), (" tricks, needed ", "soft"),
            (str(result.bid), "gold"), (".   " + name + " ", "soft"), (signed(changes[team]), "gold")]
    if changes[1 - team]:
        line += [(",  " + other + " ", "soft"), (signed(changes[1 - team]), "gold")]

    lines = [line]
    if match_winner is not None:
        lines.append([(TEAM_NAMES[match_winner], "value"), (suffix[match_winner], "soft"),
                      (" wins the set ", "soft"), (str(scores[match_winner]), "gold"), (" to ", "soft"),
                      (str(scores[1 - match_winner]), "gold")])

    # Step 2: the text first, then a strip sized to it, slipped underneath.
    widest = 0
    for index, parts in enumerate(lines):
        left, right = rich_text(canvas, cx, y + 20 * index, parts, anchor="center", size=10, tag="banner")
        widest = max(widest, right - left)

    half = max(200, widest / 2 + 20)
    strip = round_rect(canvas, cx - half, y - 15, cx + half, y + 15 + 20 * (len(lines) - 1), 12,
                       fill=blend(TEAM_COLORS[team], SHADE, 0.6), outline=TEAM_COLORS[team], width=2)
    canvas.tag_lower(strip, "banner")
    canvas.dtag("banner", "banner")
