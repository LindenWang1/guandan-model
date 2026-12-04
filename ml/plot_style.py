"""One plot style for every figure in the report."""

import matplotlib.pyplot as plt

BLUE = "#2f6db5"
ORANGE = "#d9822b"
GREEN = "#3a9a5b"
RED = "#c4453c"
PURPLE = "#7d5ba6"
GREY = "#8a8a8a"
AGENT_COLORS = {
    "Beginner": "#b9b9b9",
    "Medium": "#8a8a8a",
    "Hard": "#5a5a5a",
    "Expert": "#2b2b2b",
    "Search": ORANGE,
    "Self-play": BLUE,
}


def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
    })
