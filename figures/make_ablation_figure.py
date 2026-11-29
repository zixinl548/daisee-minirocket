"""Draw the channel-ablation figure in the README (Result 2) from the table values."""
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# (label, mean, SD over five folds, uses action units?)
rows = [
    ("All 29 channels", 0.5735, 0.0229, True),
    ("Head pose + gaze (5)", 0.5712, 0.0253, False),
    ("Head pose (3)", 0.5627, 0.0180, False),
    ("Gaze (2)", 0.5609, 0.0199, False),
    ("Head roll (1)", 0.5528, 0.0250, False),
    ("Head pitch (1)", 0.5436, 0.0161, False),
    ("All 24 AU channels", 0.5374, 0.0133, True),
    ("Head yaw (1)", 0.5371, 0.0246, False),
    ("AU intensities (12)", 0.5231, 0.0114, True),
    ("AU 4 only (2)", 0.5157, 0.0334, True),
]
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"

fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
for i, (lab, m, sd, au) in enumerate(reversed(rows)):
    se = sd / math.sqrt(5)
    c = ORANGE if au else BLUE
    ax.plot([m - se, m + se], [i, i], color=c, lw=2, solid_capstyle="round")
    ax.plot(m, i, "o", ms=7, color=c, mec="white", mew=1.5, zorder=3)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in reversed(rows)], color=INK, fontsize=9)
ax.axvline(0.5, color=MUTED, lw=1, ls="--")
ax.text(0.5015, len(rows) - 0.6, "chance", color=MUTED, fontsize=8, va="center")
ax.set_xlim(0.495, 0.60)
ax.set_xlabel("Binary balanced accuracy (mean ± SE, 5-fold subject CV)", color=INK, fontsize=9)
ax.tick_params(axis="x", colors=MUTED, labelsize=8)
ax.tick_params(axis="y", length=0)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#cccccc")
ax.grid(axis="x", color="#eeeeee", lw=0.8)
ax.set_axisbelow(True)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], color=BLUE, marker="o", lw=2, label="head pose / gaze only"),
                   Line2D([], [], color=ORANGE, marker="o", lw=2, label="includes action units")],
          loc="lower right", frameon=False, fontsize=8)
ax.set_title("Head pose alone matches the full channel set; action units add nothing",
             fontsize=10, color=INK, loc="left")
fig.tight_layout()
fig.savefig("figures/ablation.png", facecolor="white")
