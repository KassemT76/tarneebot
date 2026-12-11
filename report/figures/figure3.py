# =============================================================================
#  figure3.py  |  Draws Figure 3 of the report
# -----------------------------------------------------------------------------
#  What lives here: points per deal over the rule agent vs. samples and search depth.
#  Who uses it:     run by hand (needs matplotlib); saves figure3.png next to this file.
#  Why separate:    the numbers are typed in so the figure is quick to redraw;
#                   numbers come from report/experiments/results (deal|sampled:n=..|rule and d=..).
# =============================================================================

from pathlib import Path

import matplotlib.pyplot as plt

plt.rcParams["font.size"] = 11

# How many points per deal the search bot beats the rule bot by.
# low and high are the ends of the 95% confidence interval.
samples = [1, 10, 50, 200]
s_mean = [1.08, 2.10, 2.22, 2.43]
s_low  = [0.75, 1.77, 1.91, 2.10]
s_high = [1.42, 2.42, 2.54, 2.74]

depth  = [1, 2, 3, 4, 5]
d_mean = [-0.04, 0.84, 2.10, 2.72, 2.75]
d_low  = [-0.29, 0.53, 1.77, 2.38, 2.41]
d_high = [0.22, 1.14, 2.42, 3.04, 3.06]

def draw(ax, names, mean, low, high):
    x = range(len(names))
    below = [m - l for m, l in zip(mean, low)]
    above = [h - m for m, h in zip(mean, high)]
    ax.errorbar(x, mean, yerr=[below, above], fmt="o-", capsize=4)
    for i, m in zip(x, mean):
        ax.text(i + 0.1, m - 0.3, f"{m:.2f}")
    ax.set_xticks(x, names)
    ax.set_xlim(-0.3, len(names) - 0.3)
    ax.grid(axis="y", alpha=0.3)

fig, (left, right) = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
draw(left, samples, s_mean, s_low, s_high)
draw(right, depth, d_mean, d_low, d_high)

left.axhline(3.02, color="gray")
left.text(-0.2, 3.1, "sees all cards: 3.02", color="gray")
left.set_ylim(-0.6, 3.6)
left.set_ylabel("Points/deal over rule bot")
left.set_xlabel("Number of sampled deals")
right.set_xlabel("Cards the bot looks ahead")

fig.tight_layout()
fig.savefig(Path(__file__).with_name("figure3.png"), dpi=300)
