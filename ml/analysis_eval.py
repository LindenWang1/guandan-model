"""Figures and tables for the agent comparisons.

    python ml/analysis_eval.py --results results --out .

Reads results/final/*.json (from ml/run_final_eval.sh),
results/learning_curve.csv and results/train_log.csv, and writes
figures/e*.png plus results/final_summary.json and final_table.md.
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
from scipy import stats  # noqa: E402

from plot_style import AGENT_COLORS, BLUE, GREY, ORANGE, GREEN, style  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OPP_NAMES = {"normal": "Medium", "hard": "Hard", "expert": "Expert", "easy": "Beginner"}


def interval(x: np.ndarray, level: float) -> tuple[float, float]:
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    t = stats.t.ppf(0.5 + level / 2, len(x) - 1)
    return m - t * se, m + t * se


def load_final(folder: Path) -> pd.DataFrame:
    out = []
    for f in sorted(folder.glob("*.json")):
        a, rest = f.stem.split("_vs_")
        b, lv = rest.split("_level-")
        d = json.loads(f.read_text())
        score = np.array([r["score"] for r in d["rows"]])
        wins = np.array([r["wins"] / 2 for r in d["rows"]])
        lo, hi = interval(score, 0.95)
        blo, bhi = interval(score, 1 - 0.05 / 4)
        wlo, whi = interval(wins, 0.95)
        out.append({
            "A": a, "B": b, "level": lv, "deals": len(score), "hands": 2 * len(score),
            "win_rate": wins.mean(), "win_lo": wlo, "win_hi": whi,
            "net": score.mean(), "net_lo": lo, "net_hi": hi,
            "net_bonf_lo": blo, "net_bonf_hi": bhi,
            "p_value": stats.ttest_1samp(score, 0).pvalue,
            "seconds": d["summary"].get("seconds"),
        })
    return pd.DataFrame(out)


def tuning_table(folder: Path, base: str = "t1") -> list[str]:
    """Every search setting tried on the tuning deals, in the order tried.

    Each setting is also compared with the chosen setting `base` on the same
    deals (paired over deals). Its time relative to `base` comes from
    `folder`/timing (ml/time_search.sh: one worker, idle machine), because the
    tuning games themselves did not all run under the same load. The second
    look (`folder`/more, PHASE2.md) adds a paired comparison over all tuning
    deals for each setting it reran.
    """
    runs = {f.stem: json.loads(f.read_text())
            for f in sorted(folder.glob("t*.json"), key=lambda f: int(f.stem[1:]))}
    timing = {f.stem: json.loads(f.read_text())["summary"]["seconds"]
              for f in (folder / "timing").glob("t*.json")}
    ref = {r["deal"]: r["score"] for r in runs[base]["rows"]}
    lines = [f"| Setting | Search options | Net levels/hand vs Expert (95% CI) "
             f"| Paired difference from {base} (95% CI) | Time relative to {base} |",
             "| --- | --- | --- | --- | --- |"]
    for name, d in runs.items():
        score = np.array([r["score"] for r in d["rows"]])
        lo, hi = interval(score, 0.95)
        opts = d["summary"]["a"].split(":", 1)[1].replace(",", ", ")
        if name == base:
            paired = "(chosen)"
        else:
            diff = np.array([r["score"] - ref[r["deal"]] for r in d["rows"]])
            plo, phi = interval(diff, 0.95)
            paired = f"{diff.mean():+.2f} ({plo:+.2f} to {phi:+.2f})"
        rel = (f"{timing[name] / timing[base]:.1f}x"
               if name in timing and base in timing else "not timed")
        lines.append(f"| {name} | {opts} | {score.mean():+.2f} ({lo:+.2f} to {hi:+.2f}) "
                     f"| {paired} | {rel} |")
    deals = len(runs[base]["rows"])
    first = runs[base]["summary"]["firstDeal"]
    lines.append("")
    lines.append(f"{deals} tuning deals ({first} to {first + deals - 1}), level 2, "
                 "each played twice with the seats swapped. Times are from 10 of these "
                 "deals replayed with one worker on an otherwise idle machine.")

    more = {f.stem: json.loads(f.read_text()) for f in sorted((folder / "more").glob("t*.json"))}
    if base in more and len(more) > 1:
        extra = {r["deal"]: r["score"] for r in more[base]["rows"]}
        both = {**ref, **extra}
        mfirst = more[base]["summary"]["firstDeal"]
        mlast = mfirst + len(more[base]["rows"]) - 1
        lines += ["", f"Second look ({len(both)} tuning deals: the {deals} above and "
                  f"{mfirst} to {mlast}):", "",
                  f"| Setting | Net levels/hand vs Expert (95% CI) "
                  f"| Paired difference from {base} (95% CI) |", "| --- | --- | --- |"]
        for name, d in more.items():
            rows = {**{r["deal"]: r["score"] for r in runs[name]["rows"]},
                    **{r["deal"]: r["score"] for r in d["rows"]}}
            score = np.array(list(rows.values()))
            lo, hi = interval(score, 0.95)
            if name == base:
                paired = "(chosen)"
            else:
                diff = np.array([rows[k] - both[k] for k in rows])
                plo, phi = interval(diff, 0.95)
                paired = f"{diff.mean():+.2f} ({plo:+.2f} to {phi:+.2f})"
            lines.append(f"| {name} | {score.mean():+.2f} ({lo:+.2f} to {hi:+.2f}) | {paired} |")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("."))
    args = ap.parse_args()
    figs = args.out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    style()

    if (args.results / "tuning").exists():
        lines = tuning_table(args.results / "tuning")
        (args.results / "tuning_table.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))

    # E2: learning curve.
    lc_path = args.results / "learning_curve.csv"
    if lc_path.exists():
        lc = pd.read_csv(lc_path)
        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        colors = {"normal": GREEN, "hard": ORANGE, "expert": "black", "easy": GREY}
        for opp, g in lc.groupby("opponent"):
            g = g.sort_values("hands_trained")
            x = g.hands_trained / 1e6
            ax.plot(x, g.net_levels, "-o", ms=3, color=colors.get(opp, BLUE),
                    label=f"vs {OPP_NAMES.get(opp, opp)}")
            ax.fill_between(x, g.net_lo, g.net_hi, color=colors.get(opp, BLUE), alpha=0.15)
        ax.axhline(0, color=GREY, lw=1, ls="--")
        model = ROOT / "models" / "selfplay.json"
        if model.exists():
            chosen = json.loads(model.read_text())["meta"]["hands"] / 1e6
            ax.axvline(chosen, color=GREY, lw=1, ls=":")
            ax.annotate("chosen checkpoint", (chosen, ax.get_ylim()[1]), xytext=(3, -12),
                        textcoords="offset points", fontsize=8, color=GREY)
        ax.set_xlabel("self-play hands trained (millions)")
        ax.set_ylabel("net levels per hand")
        ax.set_title("Self-play learning curve (400 hands per point, 95% CI)")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(figs / "e2_learning_curve.png", dpi=150)
        plt.close(fig)

    # E3: training loss.
    tl_path = args.results / "train_log.csv"
    if tl_path.exists():
        tl = pd.read_csv(tl_path).dropna(subset=["loss"])
        fig, ax = plt.subplots(figsize=(7.5, 3.2))
        ax.plot(tl.hands / 1e6, tl.loss.rolling(20, min_periods=1).mean(), color=BLUE)
        ax.set_xlabel("self-play hands trained (millions)")
        ax.set_ylabel("mean squared error")
        ax.set_title("Training loss (predicting each hand's result, 20-iteration average)")
        fig.tight_layout()
        fig.savefig(figs / "e3_training_loss.png", dpi=150)
        plt.close(fig)

    if not (args.results / "final").exists():
        return
    final = load_final(args.results / "final")
    # Pre-registered tests first (with their 98.75% Bonferroni intervals), then
    # the ladder, then the secondary matchups, as in ml/run_final_eval.sh.
    tests = {("Search", "Expert", "2"): "H1", ("Self-play", "Hard", "2"): "H2a",
             ("Self-play", "Expert", "2"): "H2b", ("Search", "Self-play", "2"): "H3"}
    order = list(tests) + [("Hard", "Expert", "2"), ("Medium", "Expert", "2"),
                           ("Beginner", "Expert", "2"), ("Self-play", "Medium", "2"),
                           ("Self-play", "Beginner", "2"), ("Search", "Hard", "2"),
                           *[(a, b, "random") for a, b, _ in tests]]
    rank = {k: i for i, k in enumerate(order)}
    final["order"] = [rank.get((r.A, r.B, r.level), len(order)) for r in final.itertuples()]
    final = final.sort_values("order").drop(columns="order").reset_index(drop=True)
    lines = ["| Test | Matchup | Level | Hands | First agent wins (95% CI) "
             "| Net levels/hand (95% CI) | 98.75% CI | p |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in final.itertuples():
        test = tests.get((r.A, r.B, r.level), "")
        bonf = f"{r.net_bonf_lo:+.2f} to {r.net_bonf_hi:+.2f}" if test else ""
        lines.append(
            f"| {test} | {r.A} vs {r.B} | {r.level} | {r.hands} | {100*r.win_rate:.1f}% "
            f"({100*r.win_lo:.1f} to {100*r.win_hi:.1f}) | {r.net:+.2f} ({r.net_lo:+.2f} to {r.net_hi:+.2f}) "
            f"| {bonf} | {r.p_value:.2g} |")
    final.to_csv(args.results / "final_summary.csv", index=False)
    (args.results / "final_summary.json").write_text(final.to_json(orient="records", indent=2))
    (args.results / "final_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # E1: everyone against Expert, level 2.
    ladder = final[(final.B == "Expert") & (final.level == "2")].copy()
    if len(ladder):
        ladder = ladder.sort_values("net")
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
        y = np.arange(len(ladder))
        cols = [AGENT_COLORS.get(a, BLUE) for a in ladder.A]
        for k, (col, lo, hi, x, lab) in enumerate([
            ("net", "net_lo", "net_hi", 0, "net levels per hand vs Expert"),
            ("win_rate", "win_lo", "win_hi", 0.5, "share of hands won vs Expert"),
        ]):
            ax[k].barh(y, ladder[col] - x, left=x, color=cols, height=0.6)
            ax[k].errorbar(ladder[col], y, xerr=[ladder[col] - ladder[lo], ladder[hi] - ladder[col]],
                           fmt="none", ecolor="black", capsize=3, lw=1)
            ax[k].axvline(x, color=GREY, lw=1)
            ax[k].set_yticks(y, ladder.A)
            ax[k].set_xlabel(lab)
        ax[0].set_title("Net levels per hand")
        ax[1].set_title("Share of hands won")
        fig.suptitle("Every agent against the hand-tuned Expert "
                     "(500 duplicate deals, 1,000 hands each, 95% CI)", fontweight="bold")
        fig.tight_layout()
        fig.savefig(figs / "e1_vs_expert.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
