"""Phase 6: smaller learning rates, on fresh deals and other seeds.

    python ml/analysis_phase6.py collect --runs runs     # per-deal scores of the new runs
    python ml/analysis_phase6.py report --out .          # tables, summary and figure

`collect` gathers the per-deal checkpoint scores of the new runs v6a to v6d
(from ml/eval_checkpoints.py) into results/phase6/lr_deals.csv. `report` reads
those, the earlier runs' scores on the same deals (results/phase3/
checkpoint_deals.csv, results/phase4/step_deals.csv, results/phase5/
seed_deals.csv) and the games on fresh deals (results/phase6/confirm/), and
writes results/phase6/summary.json, results/phase6/tables.md and
figures/p6_learning_rate.png. Parts whose files do not exist yet are left out.

Every interval is a Student-t 95% interval with the deal as the unit.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from analysis_eval import OPP_NAMES, interval, load_final  # noqa: E402
from analysis_phase3 import paired  # noqa: E402
from plot_style import BLUE, GREY, ORANGE, PURPLE, style  # noqa: E402

RES = Path("results") / "phase6"
NEW_RUNS = ["v6a", "v6b", "v6c", "v6d"]
# Every self-play-only run continued from the Phase 1 network: (learning rate, seed).
RUNS = {"v6c": (5e-6, 0), "v4a": (1e-5, 0), "v3a": (5e-5, 0), "v4b": (1e-4, 0), "v3b": (3e-4, 0),
        "v6d": (5e-6, 1), "v6a": (1e-5, 1), "v5a": (5e-5, 1), "v5b": (3e-4, 1),
        "v6b": (1e-5, 2), "v5c": (5e-5, 2), "v5d": (3e-4, 2)}
# Where each run's per-deal checkpoint scores are kept.
SOURCES = {"results/phase3/checkpoint_deals.csv": ["v3a", "v3b"],
           "results/phase4/step_deals.csv": ["v4a", "v4b"],
           "results/phase5/seed_deals.csv": ["v5a", "v5b", "v5c", "v5d"],
           "results/phase6/lr_deals.csv": NEW_RUNS}
# Paired contrasts by seed: (run at the smaller rate, run at the larger rate).
CONTRASTS = {
    "1e-5 minus 5e-5": {0: ("v4a", "v3a"), 1: ("v6a", "v5a"), 2: ("v6b", "v5c")},
    "5e-6 minus 1e-5": {0: ("v6c", "v4a"), 1: ("v6d", "v6a")},
}
FIRST_ITER, LAST_ITER, STEP = 50, 400, 50
SEED_COLORS = {0: PURPLE, 1: BLUE, 2: ORANGE}
NAMES = {"Self-play-6": "Self-play, Phase 6 (A3)", "Self-play-4": "Self-play, Phase 4",
         "Search": "Search (t1)"}


def summ(x) -> dict:
    x = np.asarray(x, float)
    lo, hi = interval(x, 0.95)
    return {"mean": round(float(x.mean()), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}


def fmt(e: dict) -> str:
    return f"{e['mean']:+.2f} ({e['lo']:+.2f} to {e['hi']:+.2f})"


def lr_label(lr: float) -> str:
    return f"{lr:.0e}".replace("e-0", "e-")


# ---- the new runs -------------------------------------------------------------
def collect(runs: Path, root: Path) -> None:
    rows = []
    for run in NEW_RUNS:
        for f in sorted((runs / f"selfplay-{run}" / "eval_tmp_phase2_choice").glob("*_hard.json")):
            it = int(re.match(r"(\d+)_hard", f.stem).group(1))
            rows += [{"run": run, "iteration": it, "deal": r["deal"], "score": r["score"]}
                     for r in json.loads(f.read_text())["rows"]]
    if not rows:
        raise SystemExit("no scored checkpoints of v6a to v6d yet")
    df = pd.DataFrame(rows).sort_values(["run", "iteration", "deal"])
    (root / RES).mkdir(parents=True, exist_ok=True)
    df.to_csv(root / RES / "lr_deals.csv", index=False)
    print(df.groupby("run").iteration.agg(["min", "max", "nunique"]))


def lr_data(root: Path) -> pd.DataFrame:
    parts = []
    for f, runs in SOURCES.items():
        if (root / f).exists():
            d = pd.read_csv(root / f)
            parts.append(d[d.run.isin(runs)])
    return pd.concat(parts, ignore_index=True)


def learning_rates(root: Path) -> tuple[dict, pd.DataFrame] | None:
    """Each run's score on a deal, averaged over the same iterations for every run."""
    df = lr_data(root)
    runs = [r for r in RUNS if r in set(df.run)]
    if not any(r in runs for r in NEW_RUNS):
        return None
    last = min(LAST_ITER, *(df[df.run == r].iteration.max() for r in runs))
    its = list(range(FIRST_ITER, last - last % STEP + 1, STEP))
    if not its:
        print(f"a run stops before iteration {FIRST_ITER}; learning rates left out")
        return None
    per = {}
    for run in runs:
        g = df[(df.run == run) & df.iteration.isin(its)]
        assert set(g.iteration) == set(its), (run, sorted(set(g.iteration)))
        per[run] = g.groupby("deal").score.mean()
    deals = {len(s) for s in per.values()}
    assert len(deals) == 1, deals
    out = {"iterations": its, "deals": deals.pop(),
           "runs": {r: {"learning_rate": RUNS[r][0], "seed": RUNS[r][1], **summ(per[r])} for r in runs},
           "contrasts": {}}
    for name, by_seed in CONTRASTS.items():
        seeds = [s for s, (a, b) in by_seed.items() if a in per and b in per]
        if not seeds:
            continue
        diffs = {s: summ(per[by_seed[s][0]] - per[by_seed[s][1]]) for s in seeds}
        small = sum(per[by_seed[s][0]] for s in seeds) / len(seeds)
        large = sum(per[by_seed[s][1]] for s in seeds) / len(seeds)
        means = np.array([e["mean"] for e in diffs.values()])
        out["contrasts"][name] = {
            "by_seed": {s: {"runs": list(by_seed[s]), **diffs[s]} for s in seeds},
            "all_seeds": summ(small - large) if len(seeds) > 1 else None,
            "sd_across_seeds": round(float(means.std(ddof=1)), 4) if len(seeds) > 1 else None,
            "above_zero": {s: bool(diffs[s]["lo"] > 0) for s in seeds},
        }
    return out, df[df.run.isin(runs)]


def lr_figure(st: dict, figs: Path) -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 5.0), gridspec_kw={"width_ratios": [1.3, 1]})
    seeds = sorted({r["seed"] for r in st["runs"].values()})
    dodge = {0: 0.96, 1: 1.0, 2: 1.04}
    for s in seeds:
        rs = sorted((r for r in st["runs"].values() if r["seed"] == s), key=lambda r: r["learning_rate"])
        x = [r["learning_rate"] * dodge[s] for r in rs]
        ax.plot(x, [r["mean"] for r in rs], "-", color=SEED_COLORS[s], lw=1.2, alpha=0.7)
        ax.errorbar(x, [r["mean"] for r in rs],
                    yerr=[[r["mean"] - r["lo"] for r in rs], [r["hi"] - r["mean"] for r in rs]],
                    fmt="o", ms=5, color=SEED_COLORS[s], capsize=3, label=f"seed {s}")
    lrs = sorted({r["learning_rate"] for r in st["runs"].values()})
    ax.axhline(0, color=GREY, lw=1, ls=":")
    ax.set_xscale("log")
    ax.set_xticks(lrs, [lr_label(lr) for lr in lrs])
    ax.minorticks_off()
    ax.set_xlabel("learning rate (log scale)")
    ax.set_ylabel("net levels per hand vs Hard (95% CI)")
    its = st["iterations"]
    ax.set_title(f"Each run, averaged over iterations {its[0]}–{its[-1]}")
    ax.legend(frameon=False, fontsize=8, loc="upper right")

    ticks, labels, x = [], [], 0
    for k, (name, c) in enumerate(st["contrasts"].items()):
        keys = [(e, f"seed {s}", SEED_COLORS[int(s)]) for s, e in c["by_seed"].items()]
        if c["all_seeds"]:
            keys.append((c["all_seeds"], "all", "black"))
        for e, lab, col in keys:
            bx.errorbar(x, e["mean"], yerr=[[e["mean"] - e["lo"]], [e["hi"] - e["mean"]]], fmt="o",
                        color=col, capsize=4)
            ticks.append(x)
            labels.append(lab)
            x += 1
        bx.text((x - 1 + x - len(keys)) / 2, 1.0, name.replace(" minus ", " − "), ha="center", va="bottom",
                transform=bx.get_xaxis_transform(), fontsize=9)
        if k + 1 < len(st["contrasts"]):
            bx.axvline(x - 0.0, color=GREY, lw=0.8, alpha=0.5)
            x += 1
    bx.axhline(0, color=GREY, lw=1, ls=":")
    bx.set_xticks(ticks, labels, fontsize=8.5)
    bx.set_xlim(-0.6, x - 0.4)
    bx.set_ylabel("paired difference, levels per hand (95% CI)")
    bx.set_title("Smaller minus larger rate", pad=18)
    fig.suptitle("How small should the learning rate be?", fontweight="bold")
    fig.tight_layout()
    fig.savefig(figs / "p6_learning_rate.png", dpi=150)
    plt.close(fig)


# ---- report ---------------------------------------------------------------------
def report(root: Path) -> None:
    style()
    figs = root / "figures"
    figs.mkdir(exist_ok=True)
    summary: dict = {}
    lines: list[str] = []

    confirm = root / RES / "confirm"
    if confirm.exists() and any(confirm.glob("*.json")):
        cf = load_final(confirm)
        order = {"A": list(NAMES), "B": ["Hard", "Medium", "Expert", "Self-play-4", "Self-play-6"]}
        cf = cf.sort_values(["A", "B"], key=lambda c: c.map(order[c.name].index))
        firsts = {json.loads(f.read_text())["summary"]["firstDeal"] for f in confirm.glob("*.json")}
        assert len(firsts) == 1, firsts
        first, n = firsts.pop(), int(cf.deals.max())
        lines += [f"Fresh deals: {first} to {first + n - 1}, level 2, each played twice with the seats "
                  "swapped (search: the first 500).", "",
                  "| Matchup | Hands | Win rate (95% CI) | Net levels/hand (95% CI) |",
                  "| --- | --- | --- | --- |"]
        for _, r in cf.iterrows():
            b = NAMES.get(r.B, OPP_NAMES.get(r.B, r.B))
            lines.append(f"| {NAMES.get(r.A, r.A)} vs {b} | {r.hands:,} "
                         f"| {r.win_rate:.1%} ({r.win_lo:.1%} to {r.win_hi:.1%}) "
                         f"| {r.net:+.2f} ({r.net_lo:+.2f} to {r.net_hi:+.2f}) |")
        summary["confirm"] = json.loads(
            cf.drop(columns=["p_value", "net_bonf_lo", "net_bonf_hi"]).round(4).to_json(orient="records"))
        gains = {}
        for opp in ["Hard", "Medium", "Expert"]:
            a = confirm / f"Self-play-6_vs_{opp}_level-2.json"
            b = confirm / f"Self-play-4_vs_{opp}_level-2.json"
            if a.exists() and b.exists():
                gains[opp] = paired(a, b)
        summary["a3_over_phase4"] = gains
        if gains:
            lines += ["", "| A3 minus the Phase 4 version, same deals | Levels/hand (95% CI) |",
                      "| --- | --- |"]
            for opp, g in gains.items():
                lines.append(f"| vs {opp} | {g['gain']:+.2f} ({g['lo']:+.2f} to {g['hi']:+.2f}) |")
        hard = cf[(cf.A == "Self-play-6") & (cf.B == "Hard")]
        summary["verdicts"] = {
            "a3_stronger_than_phase4": bool(gains["Hard"]["lo"] > 0) if "Hard" in gains else None,
            "a3_beats_hard": bool(hard.net_lo.iloc[0] > 0) if len(hard) else None}

    lr = learning_rates(root)
    if lr:
        st, _ = lr
        summary["learning_rates"] = st
        lr_figure(st, figs)
        its = st["iterations"]
        seeds = sorted({r["seed"] for r in st["runs"].values()})
        lines += ["", f"Learning rates and seeds: each deal's score averaged over iterations {its[0]} to "
                  f"{its[-1]} on deals 600201 to 600400 against Hard, always-pass rule.", "",
                  "| Learning rate | " + " | ".join(f"Seed {s}" for s in seeds) + " |",
                  "| --- |" + " --- |" * len(seeds)]
        for lrate in sorted({r["learning_rate"] for r in st["runs"].values()}):
            cells = []
            for s in seeds:
                hit = [(k, r) for k, r in st["runs"].items() if r["learning_rate"] == lrate and r["seed"] == s]
                cells.append(f"{fmt(hit[0][1])}, {hit[0][0]}" if hit else "–")
            lines.append(f"| {lr_label(lrate)} | " + " | ".join(cells) + " |")
        lines += ["", "| Paired difference | Seed | Runs | Levels/hand (95% CI) |",
                  "| --- | --- | --- | --- |"]
        for name, c in st["contrasts"].items():
            for s, e in c["by_seed"].items():
                lines.append(f"| {name} | {s} | {e['runs'][0]} minus {e['runs'][1]} | {fmt(e)} |")
            if c["all_seeds"]:
                lines.append(f"| {name} | all {len(c['by_seed'])} | mean of the runs | {fmt(c['all_seeds'])} |")
        sds = [(name, c["sd_across_seeds"]) for name, c in st["contrasts"].items()
               if c["sd_across_seeds"] is not None]
        if sds:
            lines += [""] + [f"Standard deviation across seeds of {name}: {sd:.2f} levels per hand."
                             for name, sd in sds]

    (root / RES).mkdir(parents=True, exist_ok=True)
    (root / RES / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (root / RES / "tables.md").write_text("\n".join(lines).lstrip("\n") + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["collect", "report"])
    ap.add_argument("--runs", default="runs", help="folder holding the training runs")
    ap.add_argument("--out", type=Path, default=Path("."), help="repository root")
    args = ap.parse_args()
    if args.step == "collect":
        collect(Path(args.runs), args.out)
    else:
        report(args.out)


if __name__ == "__main__":
    main()
