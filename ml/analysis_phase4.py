"""Phase 4: weight averaging, step size, a larger confirmation and calibration.

    python ml/analysis_phase4.py choice                  # keep the best of A1, A2, Phase 3
    python ml/analysis_phase4.py collect --runs runs     # per-deal scores of the step-size runs
    python ml/analysis_phase4.py report --out .          # tables, summary and figures

`choice` applies the rule in PHASE4.md to results/phase4/choice/ and writes
results/phase4/choice.json. `collect` gathers the per-deal checkpoint scores
of the four self-play-only runs (from ml/eval_checkpoints.py) into
results/phase4/step_deals.csv. `report` writes results/phase4/summary.json,
results/phase4/tables.md, figures/p4_step_size.png and
figures/p4_calibration.png from files in this repository.

Every interval is a Student-t 95% interval with the deal as the unit, except
the calibration statistics, whose intervals resample whole deals (bootstrap),
because the decisions within a hand are not independent.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis_eval import OPP_NAMES, interval, load_final  # noqa: E402
from analysis_phase3 import paired  # noqa: E402
from plot_style import BLUE, GREEN, GREY, ORANGE, PURPLE, style  # noqa: E402

RES = Path("results") / "phase4"
CHOICE_NAMES = {"A1": "A1: average of v3a, iterations 50 to 572",
                "A2": "A2: average of v3a and v2e, iterations 50 on",
                "Phase3": "Phase 3 version (v3a iteration 300)"}
# The four self-play-only runs, by learning rate.
STEP_RUNS = {"v4a": 1e-5, "v3a": 5e-5, "v4b": 1e-4, "v3b": 3e-4}
STEP_COLORS = {"v4a": PURPLE, "v3a": ORANGE, "v4b": GREEN, "v3b": BLUE}
FIRST_ITER, LAST_ITER, STEP = 50, 400, 50
NAMES = {"Self-play-4": "Self-play, Phase 4", "Self-play-3": "Self-play, Phase 3",
         "Self-play-2": "Self-play, Phase 2", "Search": "Search"}
CARD_BINS = [(21, 27), (14, 20), (7, 13), (1, 6)]


def scores(f: Path) -> pd.Series:
    rows = json.loads(f.read_text())["rows"]
    return pd.Series({r["deal"]: r["score"] for r in rows})


def summ(x) -> dict:
    x = np.asarray(x, float)
    lo, hi = interval(x, 0.95)
    return {"mean": round(float(x.mean()), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}


def fmt(e: dict) -> str:
    return f"{e['mean']:+.2f} ({e['lo']:+.2f} to {e['hi']:+.2f})"


# ---- choice ------------------------------------------------------------------
def choice(root: Path) -> dict:
    s = {k: scores(root / RES / "choice" / f"{k}.json") for k in CHOICE_NAMES}
    out = {"deals": int(len(s["Phase3"])), "first_deal": int(s["Phase3"].index.min()),
           "candidates": {k: {**summ(v), "gain_over_phase3": summ(v - s["Phase3"]) if k != "Phase3" else None}
                          for k, v in s.items()}}
    best = max(s, key=lambda k: s[k].mean())
    if best != "Phase3" and s[best].mean() - s["Phase3"].mean() <= 0.01:
        best = "Phase3"  # a tie within 0.01 levels per hand goes to the Phase 3 version
    out["kept"] = best
    (root / RES / "choice.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


# ---- step size ---------------------------------------------------------------
def collect(runs: Path, root: Path) -> None:
    rows = []
    for run in STEP_RUNS:
        for f in sorted((runs / f"selfplay-{run}" / "eval_tmp_phase2_choice").glob("*_hard.json")):
            it = int(re.match(r"(\d+)_hard", f.stem).group(1))
            rows += [{"run": run, "iteration": it, "deal": r["deal"], "score": r["score"]}
                     for r in json.loads(f.read_text())["rows"]]
    df = pd.DataFrame(rows).sort_values(["run", "iteration", "deal"])
    (root / RES).mkdir(parents=True, exist_ok=True)
    df.to_csv(root / RES / "step_deals.csv", index=False)
    print(df.groupby("run").iteration.agg(["min", "max", "nunique"]))


def step_size(root: Path) -> tuple[dict, pd.DataFrame]:
    df = pd.read_csv(root / RES / "step_deals.csv")
    last = min(LAST_ITER, *(df[df.run == r].iteration.max() for r in STEP_RUNS))
    its = list(range(FIRST_ITER, last - last % STEP + 1, STEP))
    per = {}
    for run in STEP_RUNS:
        g = df[(df.run == run) & df.iteration.isin(its)]
        assert set(g.iteration) == set(its), (run, sorted(set(g.iteration)))
        per[run] = g.groupby("deal").score.mean()
    runs = list(STEP_RUNS)
    out = {"iterations": its, "deals": int(len(per[runs[0]])),
           "runs": {r: {"learning_rate": STEP_RUNS[r], **summ(per[r])} for r in runs},
           "neighbours": {f"{a} - {b}": summ(per[a] - per[b]) for a, b in zip(runs, runs[1:])},
           "start": summ(df[(df.run == "v3a") & (df.iteration == 0)].set_index("deal").score)}
    return out, df


def step_figure(st: dict, df: pd.DataFrame, figs: Path) -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
    for run, lr in STEP_RUNS.items():
        g = df[df.run == run].groupby("iteration").score.mean()
        ax.plot(g.index, g.values, marker="o", ms=3, color=STEP_COLORS[run],
                label=f"learning rate {lr:.0e}".replace("e-0", "e-"))
    its = st["iterations"]
    ax.axvspan(its[0], its[-1], color=GREY, alpha=0.08, label="iterations averaged")
    ax.axhline(0, color=GREY, lw=1, ls=":")
    ax.set_xlabel("iterations of further training from the Phase 1 network (self-play only)")
    ax.set_ylabel("net levels per hand vs Hard")
    ax.set_title("Each run's checkpoints on the 200 choice deals")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    for run, r in st["runs"].items():
        bx.errorbar(r["learning_rate"], r["mean"], yerr=[[r["mean"] - r["lo"]], [r["hi"] - r["mean"]]],
                    fmt="o", color=STEP_COLORS[run], capsize=3)
    s = st["start"]
    bx.axhline(s["mean"], color=GREY, lw=1, ls="--", label="Phase 1 network")
    bx.set_xscale("log")
    bx.set_xticks(list(STEP_RUNS.values()), ["1e-5", "5e-5", "1e-4", "3e-4"])
    bx.minorticks_off()
    bx.set_xlabel("learning rate (log scale)")
    bx.set_ylabel("mean over the averaged iterations (95% CI)")
    bx.set_title(f"Averaged over iterations {its[0]}–{its[-1]}")
    bx.legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("How small a step continued training needs", fontweight="bold")
    fig.tight_layout()
    fig.savefig(figs / "p4_step_size.png", dpi=150)
    plt.close(fig)


# ---- calibration ---------------------------------------------------------------
def calibration(root: Path, reps: int = 300) -> dict | None:
    f = root / RES / "calibration.csv.gz"
    if not f.exists():
        return None
    c = pd.read_csv(f)
    rng = np.random.default_rng(0)
    deals = c.deal.unique()
    groups = {d: g for d, g in c.groupby("deal")}

    def stats_of(x: pd.DataFrame) -> dict:
        slope = np.polyfit(x.predicted, x.actual, 1)[0]
        return {"correlation": float(np.corrcoef(x.predicted, x.actual)[0, 1]),
                "slope": float(slope),
                "mean_predicted": float(x.predicted.mean()), "mean_actual": float(x.actual.mean())}

    def with_ci(x: pd.DataFrame, ds: np.ndarray) -> dict:
        point = stats_of(x)
        sub = {d: groups[d] for d in ds} if len(ds) < len(deals) else groups
        boots = []
        keys = np.array(list(sub))
        for _ in range(reps):
            pick = rng.choice(keys, len(keys))
            boots.append(stats_of(pd.concat([sub[d] for d in pick])))
        out = {}
        for k, v in point.items():
            b = np.array([bb[k] for bb in boots])
            out[k] = {"value": round(v, 4), "lo": round(float(np.percentile(b, 2.5)), 4),
                      "hi": round(float(np.percentile(b, 97.5)), 4)}
        return out

    res = {"decisions": int(len(c)), "deals": int(len(deals)), "all": with_ci(c, deals)}
    c["bin"] = pd.qcut(c.predicted, 10, labels=False, duplicates="drop")
    res["deciles"] = [{"mean_predicted": round(float(g.predicted.mean()), 3),
                       "mean_actual": round(float(g.actual.mean()), 3), "decisions": int(len(g))}
                      for _, g in c.groupby("bin")]
    res["by_cards"] = []
    for lo, hi in CARD_BINS:
        x = c[(c.cards >= lo) & (c.cards <= hi)]
        st = stats_of(x)
        res["by_cards"].append({"cards": f"{lo}-{hi}", "decisions": int(len(x)),
                                **{k: round(v, 4) for k, v in st.items()}})
    return res


def calibration_figure(cal: dict, figs: Path) -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.4))
    p = [d["mean_predicted"] for d in cal["deciles"]]
    a = [d["mean_actual"] for d in cal["deciles"]]
    lim = [min(p + a) - 0.2, max(p + a) + 0.2]
    ax.plot(lim, lim, color=GREY, lw=1, ls="--", label="perfect calibration")
    ax.plot(p, a, "o-", color=BLUE, label="tenths of all predictions")
    ax.set_xlabel("network's predicted result (levels per hand)")
    ax.set_ylabel("actual result of those hands")
    ax.set_title("Predicted against actual")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    labels = [b["cards"] for b in cal["by_cards"]]
    x = np.arange(len(labels))
    bx.bar(x, [b["correlation"] for b in cal["by_cards"]], color=BLUE, width=0.6)
    for xi, b in zip(x, cal["by_cards"]):
        bx.text(xi, b["correlation"] + 0.01, f"{b['correlation']:.2f}", ha="center", fontsize=8)
    bx.set_xticks(x, labels)
    bx.set_xlabel("cards in the network's hand when it chose")
    bx.set_ylabel("correlation of prediction and result")
    bx.set_ylim(0, 1)
    bx.set_title("Its predictions sharpen as the hand goes on")
    fig.suptitle("Does the network know how the hand will end?", fontweight="bold")
    fig.tight_layout()
    fig.savefig(figs / "p4_calibration.png", dpi=150)
    plt.close(fig)


# ---- report --------------------------------------------------------------------
def report(root: Path) -> None:
    style()
    figs = root / "figures"
    figs.mkdir(exist_ok=True)
    summary: dict = {}
    lines: list[str] = []

    ch = json.loads((root / RES / "choice.json").read_text())
    summary["choice"] = ch
    lines += [f"Choice: {ch['deals']:,} deals ({ch['first_deal']} on) against Hard, level 2.", "",
              "| Version | Net levels/hand (95% CI) | Paired gain over the Phase 3 version |",
              "| --- | --- | --- |"]
    for k, r in ch["candidates"].items():
        g = fmt(r["gain_over_phase3"]) if r["gain_over_phase3"] else "–"
        lines.append(f"| {CHOICE_NAMES[k]}{' (kept)' if k == ch['kept'] else ''} | {fmt(r)} | {g} |")

    if (root / RES / "step_deals.csv").exists():
        st, df = step_size(root)
        summary["step_size"] = st
        step_figure(st, df, figs)
        its = st["iterations"]
        lines += ["", f"Step size: self-play-only runs, each deal's score averaged over iterations "
                  f"{its[0]} to {its[-1]} on deals 600201 to 600400 against Hard.", "",
                  "| Learning rate | Run | Net levels/hand vs Hard (95% CI) |", "| --- | --- | --- |"]
        for run, r in st["runs"].items():
            lines.append(f"| {r['learning_rate']:.0e} | {run} | {fmt(r)} |")
        lines.append(f"| – | Phase 1 network, before retraining | {fmt(st['start'])} |")
        lines += ["", "| Paired difference | Levels/hand (95% CI) |", "| --- | --- |"]
        for k, e in st["neighbours"].items():
            a, b = k.split(" - ")
            lines.append(f"| {STEP_RUNS[a]:.0e} minus {STEP_RUNS[b]:.0e} | {fmt(e)} |")

    confirm = root / RES / "confirm"
    if confirm.exists() and any(confirm.glob("*.json")):
        cf = load_final(confirm)
        order = {"A": list(NAMES), "B": ["Hard", "Medium", "Expert", "Self-play-2", "Self-play-4"]}
        cf = cf.sort_values(["A", "B"], key=lambda c: c.map(order[c.name].index))
        n = int(cf.deals.max())
        lines += ["", f"Confirmation: deals 50001 to {50000 + n}, level 2, each played twice with "
                  "the seats swapped (search: the first 500).", "",
                  "| Matchup | Hands | Win rate (95% CI) | Net levels/hand (95% CI) |",
                  "| --- | --- | --- | --- |"]
        for _, r in cf.iterrows():
            b = NAMES.get(r.B, OPP_NAMES.get(r.B, r.B))
            lines.append(f"| {NAMES.get(r.A, r.A)} vs {b} | {r.hands} "
                         f"| {r.win_rate:.1%} ({r.win_lo:.1%} to {r.win_hi:.1%}) "
                         f"| {r.net:+.2f} ({r.net_lo:+.2f} to {r.net_hi:+.2f}) |")
        summary["confirm"] = json.loads(
            cf.drop(columns=["p_value", "net_bonf_lo", "net_bonf_hi"]).round(4).to_json(orient="records"))
        gains = {}
        for x, y in [("4", "2"), ("4", "3"), ("3", "2")]:
            for opp in ["Hard", "Medium", "Expert"]:
                a = confirm / f"Self-play-{x}_vs_{opp}_level-2.json"
                b = confirm / f"Self-play-{y}_vs_{opp}_level-2.json"
                if a.exists() and b.exists():
                    gains[f"phase{x}_over_phase{y}_vs_{opp}"] = paired(a, b)
        summary["paired_gains"] = gains
        if gains:
            lines += ["", "| Paired gain, same deals | Levels/hand (95% CI) |", "| --- | --- |"]
            for k, g in gains.items():
                lab = k.replace("_over_", " over ").replace("_vs_", " vs ").replace("phase", "Phase ")
                lines.append(f"| {lab} | {g['gain']:+.2f} ({g['lo']:+.2f} to {g['hi']:+.2f}) |")

    cal = calibration(root)
    if cal:
        summary["calibration"] = cal
        calibration_figure(cal, figs)
        a = cal["all"]
        lines += ["", f"Calibration: {cal['decisions']:,} choices of the kept version in its "
                  f"{cal['deals']:,} deals against Hard (intervals resample deals).", "",
                  "| Statistic | Value (95% CI) |", "| --- | --- |"]
        for k, lab in [("correlation", "Correlation of prediction and result"),
                       ("slope", "Slope of result on prediction (1 = calibrated)"),
                       ("mean_predicted", "Mean prediction, levels per hand"),
                       ("mean_actual", "Mean result, levels per hand")]:
            e = a[k]
            lines.append(f"| {lab} | {e['value']:+.2f} ({e['lo']:+.2f} to {e['hi']:+.2f}) |")
        lines += ["", "| Cards in hand | Choices | Correlation | Slope | Mean prediction | Mean result |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for b in cal["by_cards"]:
            lines.append(f"| {b['cards']} | {b['decisions']:,} | {b['correlation']:.2f} | {b['slope']:.2f} "
                         f"| {b['mean_predicted']:+.2f} | {b['mean_actual']:+.2f} |")

    (root / RES / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (root / RES / "tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["choice", "collect", "report"])
    ap.add_argument("--runs", default="runs", help="folder holding the training runs")
    ap.add_argument("--out", type=Path, default=Path("."), help="repository root")
    args = ap.parse_args()
    if args.step == "choice":
        print(json.dumps(choice(args.out), indent=2))
    elif args.step == "collect":
        collect(Path(args.runs), args.out)
    else:
        report(args.out)


if __name__ == "__main__":
    main()
