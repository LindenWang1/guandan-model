"""Phase 2 choice and confirmation: tables and the retraining figure.

    python ml/analysis_phase2.py --results results --out .

Reads results/phase2/choice/*.csv (every scored checkpoint of the Phase 2
training runs, from ml/eval_checkpoints.py) and results/phase2/confirm/*.json
(from ml/run_phase2_confirm.sh), and writes figures/p2_retraining.png,
results/phase2/choice_summary.json, results/phase2/confirm_summary.json and
results/phase2/confirm_table.md.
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
from plot_style import BLUE, GREY, ORANGE, style  # noqa: E402

RUNS = {  # file stem in results/phase2/choice: (label, color, line style, in the choice)
    "v2b_always-pass": ("Always lets the partner keep the trick, learning rate 3e-4",
                        BLUE, "--", True),
    "v2c_finish-3": ("Takes over only near the finish (k = 3), learning rate 3e-4",
                     ORANGE, "--", True),
    "v2d_finish-3_gentle": ("Takes over only near the finish (k = 3), learning rate 5e-5",
                            ORANGE, "-", True),
    "v2e_always-pass_gentle": ("Always lets the partner keep the trick, learning rate 5e-5 "
                               "(control, not in the choice)", BLUE, "-", False),
}


def load_runs(choice: Path) -> dict[str, pd.DataFrame]:
    return {stem: pd.read_csv(choice / f"{stem}.csv").sort_values("hands_trained")
            for stem in RUNS if (choice / f"{stem}.csv").exists()}


def retraining_figure(runs: dict[str, pd.DataFrame], figs: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    for stem, g in runs.items():
        label, color, ls, _ = RUNS[stem]
        x = g.hands_trained / 1e3
        ax.plot(x, g.net_levels, ls, marker="o", ms=3, color=color, label=label)
        ax.fill_between(x, g.net_lo, g.net_hi, color=color, alpha=0.08)
    chosen = max((g for stem, g in runs.items() if RUNS[stem][3]),
                 key=lambda g: g.net_levels.max())
    b = chosen.loc[chosen.net_levels.idxmax()]
    ax.plot(b.hands_trained / 1e3, b.net_levels, "*", ms=14, color=ORANGE, mec="white")
    ax.annotate(f"chosen: iteration {int(b.iteration)}", (b.hands_trained / 1e3, b.net_levels),
                xytext=(8, 6), textcoords="offset points", fontsize=8)
    ax.axhline(0, color=GREY, lw=1, ls=":")
    ax.set_xlabel("further self-play hands from the Phase 1 network (thousands)")
    ax.set_ylabel("net levels per hand vs Hard")
    ax.set_title("The smaller learning rate helped; the take-over rule did not matter")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    fig.tight_layout()
    fig.savefig(figs / "p2_retraining.png", dpi=150)
    plt.close(fig)


def choice_summary(runs: dict[str, pd.DataFrame]) -> dict:
    """Each run's start and later checkpoints, and the two gentle runs compared
    at the iterations both reached (same deals, so paired by iteration)."""
    out = {}
    for stem, g in runs.items():
        later = g[g.iteration > 0]
        best = later.loc[later.net_levels.idxmax()]
        out[stem] = {"in_choice": RUNS[stem][3], "start": round(g.net_levels.iloc[0], 3),
                     "later_mean": round(later.net_levels.mean(), 3),
                     "later_min": round(later.net_levels.min(), 3),
                     "later_max": round(later.net_levels.max(), 3),
                     "best_iteration": int(best.iteration)}
    a, b = "v2d_finish-3_gentle", "v2e_always-pass_gentle"
    if a in runs and b in runs:
        x = runs[a].set_index("iteration").net_levels
        y = runs[b].set_index("iteration").net_levels
        it = [i for i in x.index if i in y.index and i > 0]
        out["gentle_rule_vs_always_pass"] = {
            "iterations": it, "near_finish_mean": round(x[it].mean(), 3),
            "always_pass_mean": round(y[it].mean(), 3),
            "difference": round((x[it] - y[it]).mean(), 3)}
    return out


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
        runs = load_runs(choice)
        retraining_figure(runs, figs)
        (args.results / "phase2" / "choice_summary.json").write_text(
            json.dumps(choice_summary(runs), indent=2) + "\n")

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
