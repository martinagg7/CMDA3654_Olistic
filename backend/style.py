"""Colours and display settings that every notebook shares."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# these colours were checked so colour-blind readers can tell them apart on a light background.
PALETTE = ["#0E8F6F", "#B8562A", "#3B5FA8", "#B03A5B", "#A6902B", "#8A5BA8"]
INK, GRID = "#171B18", "#DCE1DC"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": GRID, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.alpha": 0.6,
    "font.size": 10, "axes.titlesize": 11, "figure.titlesize": 13,
    "axes.prop_cycle": plt.cycler(color=PALETTE),
})

pd.set_option("display.float_format", lambda v: f"{v:,.2f}")
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 40)
