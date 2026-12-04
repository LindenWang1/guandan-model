"""Phase 2 choice and confirmation: tables and the retraining figure.

    python ml/analysis_phase2.py --results results --out .

Reads results/phase2/choice/*.csv (every scored checkpoint of the Phase 2
training runs, from ml/eval_checkpoints.py) and results/phase2/confirm/*.json
(from ml/run_phase2_confirm.sh), and writes figures/p2_retraining.png,
results/phase2/confirm_summary.json and results/phase2/confirm_table.md.
The confirmation deals are 30001-30500 (PHASE2.md); every interval is a
Student-t 95% interval with the deal as the unit, as in Phase 1, and the gain
over the Phase 1 network is paired deal by deal.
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

from analysis_eval import OPP_NAMES, interval, load_final  # noqa: E402
from plot_style import BLUE, GREEN, GREY, ORANGE, style  # noqa: E402

RUNS = {  # file stem in results/phase2/choice: (label, color)
    "v2b_always-pass": ("Always lets the partner keep the trick, learning rate 3e-4", BLUE),
    "v2c_finish-3": ("Takes over only near the finish (k = 3), learning rate 3e-4", ORANGE),
    "v2d_finish-3_gentle": ("Takes over only near the finish (k = 3), learning rate 5e-5", GREEN),
}


def retraining_figure(choice: Path, figs: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    for stem, (label, color) in RUNS.items():
        f = choice / f"{stem}.csv"
        if not f.exists():
            continue
        g = pd.read_csv(f).sort_values("hands_trained")
        x = g.hands_trained / 1e3
        ax.plot(x, g.net_levels, "-o", ms=3, color=color, label=label)
        ax.fill_between(x, g.net_lo, g.net_hi, color=color, alpha=0.12)
    best = max(((pd.read_csv(f), f.stem) for f in sorted(choice.glob("*.csv"))),
               key=lambda t: t[0].net_levels.max())[0]
    b = best.loc[best.net_levels.idxmax()]
    ax.plot(b.hands_trained / 1e3, b.net_levels, "*", ms=14, color=GREEN, mec="white")
    ax.annotate(f"chosen: iteration {int(b.iteration)}", (b.hands_trained / 1e3, b.net_levels),
                xytext=(8, -16), textcoords="offset points", fontsize=8)
    ax.axhline(0, color=GREY, lw=1, ls="--")
    ax.set_xlabel("further self-play hands from the Phase 1 network (thousands)")
    ax.set_ylabel("net levels per hand vs Hard")
    ax.set_title("Retraining helped only with a smaller learning rate")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    fig.tight_layout()
    fig.savefig(figs / "p2_retraining.png", dpi=150)
    plt.close(fig)


def paired(a: Path, b: Path) -> dict:
    """Mean and 95% interval of a minus b over the deals both played."""
    ra = {r["deal"]: r["score"] for r in json.loads(a.read_text())["rows"]}
    rb = {r["deal"]: r["score"] for r in json.loads(b.read_text())["rows"]}
    d = np.array([ra[k] - rb[k] for k in ra if k in rb])
    lo, hi = interval(d, 0.95)
    return {"A": a.stem, "B": b.stem, "deals": len(d), "gain": round(d.mean(), 3),
            "lo": round(lo, 3), "hi": round(hi, 3),
            "deals_that_differ": int((d != 0).sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("."))
    args = ap.parse_args()
    figs = args.out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    style()

    choice = args.results / "phase2" / "choice"
    if choice.exists():
        retraining_figure(choice, figs)

    confirm = args.results / "phase2" / "confirm"
    if not confirm.exists():
        return
    df = load_final(confirm)
    lines = ["| Matchup | Hands | Win rate (95% CI) | Net levels/hand (95% CI) |",
             "| --- | --- | --- | --- |"]
    names = {"Self-play-2": "Self-play, Phase 2", "Self-play": "Self-play, Phase 1"}
    order = ["Self-play-2", "Self-play", "Search"]
    df = df.sort_values(["A", "B"], key=lambda c: c.map(order.index) if c.name == "A" else c)
    for _, r in df.iterrows():
        lines.append(f"| {names.get(r.A, r.A)} vs {OPP_NAMES.get(r.B, r.B)} | {r.hands} "
                     f"| {r.win_rate:.1%} ({r.win_lo:.1%} to {r.win_hi:.1%}) "
                     f"| {r.net:+.2f} ({r.net_lo:+.2f} to {r.net_hi:+.2f}) |")
    out = {"matchups": json.loads(df.drop(columns=["p_value", "net_bonf_lo", "net_bonf_hi"]).round(4).to_json(orient="records"))}
    new, old = confirm / "Self-play-2_vs_Hard_level-2.json", confirm / "Self-play_vs_Hard_level-2.json"
    if new.exists() and old.exists():
        out["gain_over_phase1_vs_hard"] = g = paired(new, old)
        lines += ["", f"Paired gain of the Phase 2 self-play version over the Phase 1 "
                  f"network against Hard: {g['gain']:+.2f} ({g['lo']:+.2f} to {g['hi']:+.2f}) "
                  f"over {g['deals']} deals; the two differ in {g['deals_that_differ']} of them."]
    lines += ["", "Deals 30001 to 30500, level 2, each played twice with the seats swapped."]
    (args.results / "phase2" / "confirm_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (args.results / "phase2" / "confirm_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
