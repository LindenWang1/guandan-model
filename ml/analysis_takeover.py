"""When does taking over from a winning partner pay? Summary and figure.

    python ml/analysis_takeover.py --positions results/phase2/takeover_positions.csv --out .

Reads the positions measured by agents/takeover.mjs and writes
results/phase2/takeover_summary.json and figures/p1_takeover.png: the average
gain from taking over instead of passing, by how many more plays the hand
needs to finish after taking over. Positions from one deal are not
independent, so every interval resamples whole deals (a cluster bootstrap).
Positions where the partner has already gone out are left out: there the trick
passes to the player anyway, so passing and taking over differ little.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from plot_style import BLUE, GREY, ORANGE, style  # noqa: E402

BOOT = 2000


def cluster_ci(df: pd.DataFrame, rng: np.random.Generator) -> tuple[float, float, float]:
    """Mean gain per position and a 95% interval that resamples whole deals."""
    g = df.groupby("deal").gain.agg(["sum", "count"])
    s, n = g["sum"].to_numpy(), g["count"].to_numpy()
    idx = rng.integers(0, len(g), size=(BOOT, len(g)))
    boots = s[idx].sum(1) / n[idx].sum(1)
    return s.sum() / n.sum(), *np.percentile(boots, [2.5, 97.5])


def summarize(df: pd.DataFrame, rng: np.random.Generator) -> dict:
    m, lo, hi = cluster_ci(df, rng)
    return {"positions": int(len(df)), "deals": int(df.deal.nunique()),
            "gain": round(m, 3), "lo": round(lo, 3), "hi": round(hi, 3),
            "share_positive": round(float((df.gain > 0).mean()), 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("."))
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    style()

    raw = pd.read_csv(args.positions)
    df = raw[raw.partnerOut == 0].copy()
    df["after"] = df.playsAfter.clip(upper=6)
    df["partner"] = pd.cut(df.partnerCards, [0, 5, 10, 27], labels=["1-5", "6-10", "11+"])

    out = {
        "deals": int(raw.deal.nunique()),
        "positions_measured": int(len(raw)),
        "positions_partner_out_left_out": int((raw.partnerOut == 1).sum()),
        "all": summarize(df, rng),
        "by_plays_after": {}, "by_plays_after_no_bomb": {},
        "near_finish_by_partner_cards": {}, "far_by_partner_cards": {},
    }
    for k, g in df.groupby("after"):
        out["by_plays_after"][f"{k}+" if k == 6 else str(k)] = summarize(g, rng)
    for k, g in df[df.takeBomb == 0].groupby("after"):
        out["by_plays_after_no_bomb"][f"{k}+" if k == 6 else str(k)] = summarize(g, rng)
    near, far = df[df.playsAfter <= 3], df[df.playsAfter > 3]
    out["near_finish"] = summarize(near, rng)
    out["far_from_finish"] = summarize(far, rng)
    for name, part in [("near_finish_by_partner_cards", near), ("far_by_partner_cards", far)]:
        for k, g in part.groupby("partner", observed=True):
            out[name][str(k)] = summarize(g, rng)

    res = args.out / "results" / "phase2"
    res.mkdir(parents=True, exist_ok=True)
    (res / "takeover_summary.json").write_text(json.dumps(out, indent=2) + "\n")

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for key, color, label, dx in [("by_plays_after", ORANGE, "All positions", -0.12),
                                  ("by_plays_after_no_bomb", BLUE, "Take-over play is not a bomb", 0.12)]:
        rows = out[key]
        ks = list(rows)
        x = np.arange(len(ks)) + dx
        y = np.array([rows[k]["gain"] for k in ks])
        err = np.array([[rows[k]["gain"] - rows[k]["lo"] for k in ks],
                        [rows[k]["hi"] - rows[k]["gain"] for k in ks]])
        ax.errorbar(x, y, yerr=err, fmt="o", color=color, capsize=3, lw=1, label=label)
    labels = ["0\n(goes out)" if k == "0" else k for k in out["by_plays_after"]]
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.axhline(0, color=GREY, lw=1, ls="--")
    ax.set_xlabel("Plays the hand still needs to finish after taking over")
    ax.set_ylabel("Gain over passing\n(levels per hand)")
    ax.set_title("Taking over from a winning partner rarely pays")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    figs = args.out / "figures"
    figs.mkdir(exist_ok=True)
    fig.savefig(figs / "p1_takeover.png", dpi=150)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
