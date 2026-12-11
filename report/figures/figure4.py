# =============================================================================
#  figure4.py  |  Draws Figure 4 of the report
# -----------------------------------------------------------------------------
#  What lives here: bidding model error (left) and learning curve (right).
#  Who uses it:     run by hand (needs matplotlib); saves figure4.png next to this file.
#  Why separate:    the numbers are typed in so the figure is quick to redraw;
#                   numbers come from report/experiments/results/bid.json.
# =============================================================================

from pathlib import Path

import matplotlib.pyplot as plt

plt.rcParams["font.size"] = 11

# How many tricks each method is off by on average (lower is better).
methods = ["Rule formula", "Always guess average", "Ridge regression", "Rule, corrected"]
errors  = [1.36, 1.30, 1.18, 1.17]

# Ridge error on 500 new deals, as the number of training deals grows.
deals      = [10, 25, 50, 100, 250, 500, 1000, 2000]
test_error = [1.268, 1.227, 1.202, 1.192, 1.187, 1.186, 1.185, 1.184]

fig, (left, right) = plt.subplots(1, 2, figsize=(7, 2.6))

bars = left.barh(methods, errors, color=["gray", "gray", "tab:blue", "gray"])
left.bar_label(bars, fmt="%.2f", padding=3)
left.invert_yaxis()
left.set_xlim(0, 1.8)
left.set_xlabel("Average error (tricks)")

right.plot(deals, test_error, "o-")
right.set_xscale("log")
right.set_xticks([10, 25, 100, 500, 2000], ["10", "25", "100", "500", "2000"])
right.minorticks_off()
right.set_ylim(1.15, 1.30)
right.annotate("our dataset", xy=(25, 1.227), xytext=(45, 1.265), arrowprops={"arrowstyle": "-"})
right.set_xlabel("Deals used for training")
right.set_ylabel("Error (tricks)")
right.grid(axis="y", alpha=0.3)

fig.tight_layout()
fig.savefig(Path(__file__).with_name("figure4.png"), dpi=300)
