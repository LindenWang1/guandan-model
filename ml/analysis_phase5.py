"""Phase 5: a second training seed, network-guided search and play style.

    python ml/analysis_phase5.py collect --runs runs     # per-deal scores of the seed-1 runs
    python ml/analysis_phase5.py merge --out .           # join the play-style parts
    python ml/analysis_phase5.py report --out .          # tables, summary and figures

`collect` gathers the per-deal checkpoint scores of the new-seed runs v5a to
v5d (from ml/eval_checkpoints.py) into results/phase5/seed_deals.csv. `merge` joins the
play-style counts that agents/behavior.mjs wrote in parts
(results/phase5/behavior_part*.json) into results/phase5/behavior.json. `report` reads
those, the seed-0 runs v3a and v3b (results/phase3/checkpoint_deals.csv), the
search games (results/phase5/search/) and the play-style counts
(results/phase5/behavior.json), and writes results/phase5/summary.json,
results/phase5/tables.md, figures/p5_seed.png and figures/p5_play_style.png.

Every interval is a Student-t 95% interval with the deal as the unit, except
the play-style figures, whose intervals resample whole deals (bootstrap),
because the positions within a deal are not independent.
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
from analysis_eval import interval  # noqa: E402
from plot_style import BLUE, GREY, ORANGE, style  # noqa: E402

RES = Path("results") / "phase5"
# seed: (run at 5e-5, run at 3e-4); seed 0 is Phase 3's pair
SEED_PAIRS = {0: ("v3a", "v3b"), 1: ("v5a", "v5b"), 2: ("v5c", "v5d")}
LR_SMALL, LR_LARGE = 5e-5, 3e-4
FIRST_ITER, LAST_ITER, STEP = 50, 400, 50

T1 = "search:rollout=expert,worlds=16,candidates=4,margin=0.15,z=2,maxCards=12"
SEARCH = {"t1": "Search t1",
          "S1": "S1: the network proposes two candidates",
          "S2": "S2: the network finishes the simulated hands"}

STYLE_AGENTS = {
    "expert": "Expert",
    "hard": "Hard",
    T1: "Search (t1)",
    "neural:models/selfplay.json": "Phase 1 network, as trained",
    "neural-pass:models/selfplay.json": "Phase 1 network, always pass",
    "neural-finish:3:models/selfplay-phase2.json": "Phase 2 version (near-finish rule)",
    "neural-pass:models/selfplay-phase3.json": "Phase 3 version (always pass)",
    "neural-pass:models/selfplay-phase4.json": "Phase 4 version (always pass)",
}
# metric: (numerator count, denominator count, description)
METRICS = {
    "agree": ("agree", "n", "Same choice as Expert"),
    "beatPartner": ("beatPartner", "partnerTrick", "Plays over a partner who is winning the trick"),
    "pass": ("pass", "follow", "Passes when following"),
    "bombFollow": ("bombFollow", "follow", "Bombs when following"),
    "bombLead": ("bombLead", "lead", "Leads a bomb"),
}
P1_PASS, P4 = "neural-pass:models/selfplay.json", "neural-pass:models/selfplay-phase4.json"


def summ(x) -> dict:
    x = np.asarray(x, float)
    lo, hi = interval(x, 0.95)
    return {"mean": round(float(x.mean()), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}


def fmt(e: dict, pct: bool = False) -> str:
    if pct:
        return f"{e['mean']:.1%} ({e['lo']:.1%} to {e['hi']:.1%})"
    return f"{e['mean']:+.2f} ({e['lo']:+.2f} to {e['hi']:+.2f})"


def fmt_pp(e: dict) -> str:
    """A difference of two shares, in percentage points."""
    return f"{100 * e['mean']:+.1f} ({100 * e['lo']:+.1f} to {100 * e['hi']:+.1f}) points"


# ---- more training seeds ----------------------------------------------------
def collect(runs: Path, root: Path) -> None:
    rows = []
    for run in [r for s, pair in SEED_PAIRS.items() if s > 0 for r in pair]:
        for f in sorted((runs / f"selfplay-{run}" / "eval_tmp_phase2_choice").glob("*_hard.json")):
            it = int(re.match(r"(\d+)_hard", f.stem).group(1))
            rows += [{"run": run, "iteration": it, "deal": r["deal"], "score": r["score"]}
                     for r in json.loads(f.read_text())["rows"]]
    df = pd.DataFrame(rows).sort_values(["run", "iteration", "deal"])
    (root / RES).mkdir(parents=True, exist_ok=True)
    df.to_csv(root / RES / "seed_deals.csv", index=False)
    print(df.groupby("run").iteration.agg(["min", "max", "nunique"]))


def seed_data(root: Path) -> pd.DataFrame:
    old = pd.read_csv(root / "results" / "phase3" / "checkpoint_deals.csv")
    new = pd.read_csv(root / RES / "seed_deals.csv")
    return pd.concat([old[old.run.isin(["v3a", "v3b"])], new], ignore_index=True)


def seed(root: Path) -> tuple[dict, pd.DataFrame]:
    df = seed_data(root)
    present = set(df.run)
    seeds = [s for s, pair in SEED_PAIRS.items() if set(pair) <= present]
    runs = [r for s in seeds for r in SEED_PAIRS[s]]
    last = min(LAST_ITER, *(df[df.run == r].iteration.max() for r in runs))
    its = list(range(FIRST_ITER, last - last % STEP + 1, STEP))
    per = {}
    for run in runs:
        g = df[(df.run == run) & df.iteration.isin(its)]
        assert set(g.iteration) == set(its), (run, sorted(set(g.iteration)))
        per[run] = g.groupby("deal").score.mean()
    small = sum(per[SEED_PAIRS[s][0]] for s in seeds) / len(seeds)
    large = sum(per[SEED_PAIRS[s][1]] for s in seeds) / len(seeds)
    by_seed = {s: summ(per[SEED_PAIRS[s][0]] - per[SEED_PAIRS[s][1]]) for s in seeds}
    means = np.array([e["mean"] for e in by_seed.values()])
    out = {"iterations": its, "deals": int(len(small)), "seeds": seeds,
           "runs": {r: {"learning_rate": LR_SMALL if r == SEED_PAIRS[s][0] else LR_LARGE, "seed": s,
                        **summ(per[r])} for s in seeds for r in SEED_PAIRS[s]},
           "learning_rate_effect_by_seed": by_seed,
           "learning_rate_effect_all_seeds": summ(small - large),
           "effect_sd_across_seeds": round(float(means.std(ddof=1)), 4) if len(seeds) > 1 else None,
           "replicates": {s: bool(by_seed[s]["lo"] > 0) for s in seeds if s > 0}}
    return out, df[df.run.isin(runs)]


def seed_figure(st: dict, df: pd.DataFrame, figs: Path) -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 5.4), gridspec_kw={"width_ratios": [1.6, 1]})
    colors = {LR_SMALL: ORANGE, LR_LARGE: BLUE}
    dashes = {0: "-", 1: "--", 2: ":"}
    for run, r in st["runs"].items():
        g = df[df.run == run].groupby("iteration").score.mean()
        lr = f"{r['learning_rate']:.0e}".replace("e-0", "e-")
        ax.plot(g.index, g.values, marker="o", ms=3, color=colors[r["learning_rate"]],
                ls=dashes[r["seed"]], label=f"learning rate {lr}, seed {r['seed']}")
    its = st["iterations"]
    ax.axvspan(its[0], its[-1], color=GREY, alpha=0.08, label="iterations averaged")
    ax.axhline(0, color=GREY, lw=1, ls=":")
    ax.set_xlabel("iterations of further training from the Phase 1 network (self-play only)")
    ax.set_ylabel("net levels per hand vs Hard")
    ax.set_title("Each run's checkpoints on the 200 choice deals")
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    keys = [(st["learning_rate_effect_by_seed"][s], f"seed {s}" + ("\n(Phase 3)" if s == 0 else ""))
            for s in st["seeds"]]
    keys.append((st["learning_rate_effect_all_seeds"], "all\nseeds"))
    for i, (e, _) in enumerate(keys):
        bx.errorbar(i, e["mean"], yerr=[[e["mean"] - e["lo"]], [e["hi"] - e["mean"]]], fmt="o",
                    color="black" if i == len(keys) - 1 else ORANGE, capsize=4)
    bx.axhline(0, color=GREY, lw=1, ls=":")
    bx.set_xticks(range(len(keys)), [k[1] for k in keys])
    bx.set_xlim(-0.6, len(keys) - 0.4)
    bx.set_ylim(bottom=min(0, *(e["lo"] for e, _ in keys)) - 0.1)
    bx.set_ylabel("5e-5 minus 3e-4, levels per hand (95% CI)")
    bx.set_title(f"Learning-rate effect, iterations {its[0]}–{its[-1]}")
    fig.suptitle("Does the learning-rate effect hold for other training seeds?", fontweight="bold")
    fig.tight_layout()
    fig.savefig(figs / "p5_seed.png", dpi=150)
    plt.close(fig)


# ---- network-guided search ----------------------------------------------------
def search(root: Path) -> dict | None:
    folder = root / RES / "search"
    files = {k: folder / f"{k}_vs_Expert.json" for k in SEARCH}
    if not all(f.exists() for f in files.values()):
        return None
    data = {k: json.loads(f.read_text()) for k, f in files.items()}
    sc = {k: pd.Series({r["deal"]: r["score"] for r in d["rows"]}) for k, d in data.items()}
    out = {}
    for k, d in data.items():
        s = d["summary"]
        stats = pd.DataFrame([h["searchStats"] for r in d["rows"] for h in r["hands"]]).sum()
        out[k] = {"agent": s["a"], "deals": s["deals"], "hands": s["hands"],
                  "first_deal": s["firstDeal"],
                  "win_rate": round(s["winRate"], 4),
                  "win_rate_ci": [round(x, 4) for x in s["winRateCI"]],
                  "net_vs_expert": summ(sc[k]),
                  "seconds_per_hand": round(s["seconds"] * s["workers"] / s["hands"], 2),
                  "decisions": int(stats.decisions), "searched": int(stats.searched),
                  "switched": int(stats.switched), "switched_to_network": int(stats.switchedToNet)}
        if k != "t1":
            out[k]["gain_over_t1"] = summ(sc[k] - sc["t1"])
    return out


# ---- play style ---------------------------------------------------------------
def merge(root: Path) -> None:
    """Join the parts in deal order; the totals are recomputed from the counts."""
    parts = sorted((root / RES).glob("behavior_part*.json"))
    deals = sorted((d for f in parts for d in json.loads(f.read_text())["deals"]),
                   key=lambda d: d["deal"])
    assert [d["deal"] for d in deals] == list(range(deals[0]["deal"], deals[0]["deal"] + len(deals)))
    summary = {}
    for a in deals[0]["counts"]:
        c = pd.DataFrame([d["counts"][a] for d in deals]).sum()
        summary[a] = {"positions": int(c.n), **{m: float(c[num] / c[den])
                                                for m, (num, den, _) in METRICS.items()}}
    (root / RES / "behavior.json").write_text(
        json.dumps({"summary": summary, "deals": deals}) + "\n")
    for f in parts:
        f.unlink()
    print(f"{len(deals)} deals from {len(parts)} parts")


def play_style(root: Path, reps: int = 2000) -> dict | None:
    f = root / RES / "behavior.json"
    if not f.exists():
        return None
    data = json.loads(f.read_text())
    deals = data["deals"]
    agents = [a for a in STYLE_AGENTS if a in data["summary"]]
    counts = {a: pd.DataFrame([d["counts"][a] for d in deals]) for a in agents}
    rng = np.random.default_rng(0)
    boot = rng.integers(0, len(deals), (reps, len(deals)))

    def share(c: pd.DataFrame, num: str, den: str) -> tuple[float, np.ndarray]:
        x, n = c[num].to_numpy(float), c[den].to_numpy(float)
        return x.sum() / n.sum(), x[boot].sum(1) / n[boot].sum(1)

    out = {"deals": len(deals), "first_deal": deals[0]["deal"], "agents": {}, "contrast": {}}
    for a in agents:
        row = {"label": STYLE_AGENTS[a], "positions": int(counts[a].n.sum())}
        for m, (num, den, _) in METRICS.items():
            est, b = share(counts[a], num, den)
            lo, hi = np.percentile(b, [2.5, 97.5])
            row[m] = {"mean": round(est, 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}
        out["agents"][a] = row
    if P1_PASS in agents and P4 in agents:
        for m, (num, den, _) in METRICS.items():
            e4, b4 = share(counts[P4], num, den)
            e1, b1 = share(counts[P1_PASS], num, den)
            lo, hi = np.percentile(b4 - b1, [2.5, 97.5])
            out["contrast"][m] = {"mean": round(e4 - e1, 4), "lo": round(float(lo), 4),
                                  "hi": round(float(hi), 4)}
    return out


def style_figure(ps: dict, figs: Path) -> None:
    shown = ["agree", "pass", "bombFollow", "bombLead"]
    agents = list(ps["agents"])
    fig, axes = plt.subplots(1, len(shown), figsize=(12, 4.2), sharey=True)
    for ax, m in zip(axes, shown):
        for i, a in enumerate(agents):
            e = ps["agents"][a][m]
            color = BLUE if a.startswith("neural") else (ORANGE if a.startswith("search") else "black")
            ax.errorbar(100 * e["mean"], i, xerr=[[100 * (e["mean"] - e["lo"])], [100 * (e["hi"] - e["mean"])]],
                        fmt="o", color=color, capsize=3, ms=5)
        ax.set_title(METRICS[m][2], fontsize=10)
        ax.set_xlabel("% of positions (95% CI)")
        ax.set_xlim(left=0)
    axes[0].set_yticks(range(len(agents)), [ps["agents"][a]["label"] for a in agents])
    axes[0].invert_yaxis()
    fig.suptitle(f"How each agent plays at Expert's {ps['agents'][agents[0]]['positions']:,} positions "
                 f"(deals {ps['first_deal']} to {ps['first_deal'] + ps['deals'] - 1})", fontweight="bold")
    fig.tight_layout()
    fig.savefig(figs / "p5_play_style.png", dpi=150)
    plt.close(fig)


# ---- report -------------------------------------------------------------------
def report(root: Path) -> None:
    style()
    figs = root / "figures"
    figs.mkdir(exist_ok=True)
    summary: dict = {}
    lines: list[str] = []

    if (root / RES / "seed_deals.csv").exists():
        st, df = seed(root)
        summary["seed"] = st
        seed_figure(st, df, figs)
        its = st["iterations"]
        lines += [f"Training seeds: each deal's score averaged over iterations {its[0]} to {its[-1]} "
                  "on deals 600201 to 600400 against Hard, always-pass rule.", "",
                  "| Seed | Learning rate 5e-05 | Learning rate 3e-04 | 5e-05 minus 3e-04, paired |",
                  "| --- | --- | --- | --- |"]
        for s in st["seeds"]:
            a, b = SEED_PAIRS[s]
            lines.append(f"| {s}{' (Phase 3)' if s == 0 else ''} | {fmt(st['runs'][a])}, {a} "
                         f"| {fmt(st['runs'][b])}, {b} | {fmt(st['learning_rate_effect_by_seed'][s])} |")
        lines.append(f"| All {len(st['seeds'])} | – | – | {fmt(st['learning_rate_effect_all_seeds'])} |")
        if st["effect_sd_across_seeds"] is not None:
            lines += ["", f"Standard deviation of the effect across seeds: "
                      f"{st['effect_sd_across_seeds']:.2f} levels per hand."]

    se = search(root)
    if se:
        summary["search"] = se
        n = se["t1"]["deals"]
        first = se["t1"]["first_deal"]
        lines += ["", f"Network-guided search against Expert: deals {first} to {first + n - 1}, "
                  "level 2, each played twice with the seats swapped.", "",
                  "| Agent | Win rate (95% CI) | Net levels/hand vs Expert (95% CI) "
                  "| Paired gain over t1 | Seconds per hand, one core |",
                  "| --- | --- | --- | --- | --- |"]
        for k, r in se.items():
            w = r["win_rate_ci"]
            g = fmt(r["gain_over_t1"]) if "gain_over_t1" in r else "–"
            lines.append(f"| {SEARCH[k]} | {r['win_rate']:.1%} ({w[0]:.1%} to {w[1]:.1%}) "
                         f"| {fmt(r['net_vs_expert'])} | {g} | {r['seconds_per_hand']:.2f} |")
        lines += ["", "| Agent | Decisions | Searched | Left Expert's pick | For a move only the network proposed |",
                  "| --- | --- | --- | --- | --- |"]
        for k, r in se.items():
            lines.append(f"| {SEARCH[k]} | {r['decisions']:,} | {r['searched']:,} | {r['switched']:,} "
                         f"| {r['switched_to_network']:,} |")

    ps = play_style(root)
    if ps:
        summary["play_style"] = ps
        style_figure(ps, figs)
        lines += ["", f"Play style: Expert plays all four seats of deals {ps['first_deal']} to "
                  f"{ps['first_deal'] + ps['deals'] - 1}; at each of its real choices every agent "
                  "says what it would play. Intervals resample deals.", "",
                  "| Agent | " + " | ".join(METRICS[m][2] for m in METRICS) + " |",
                  "| --- |" + " --- |" * len(METRICS)]
        for a, r in ps["agents"].items():
            lines.append(f"| {r['label']} | " + " | ".join(fmt(r[m], pct=True) for m in METRICS) + " |")
        if ps["contrast"]:
            lines += ["", "Phase 4 version minus the Phase 1 network, both always passing to a "
                      "winning partner, on the same positions:", "",
                      "| Measure | Difference (95% CI) |", "| --- | --- |"]
            for m, e in ps["contrast"].items():
                lines.append(f"| {METRICS[m][2]} | {fmt_pp(e)} |")

    (root / RES).mkdir(parents=True, exist_ok=True)
    (root / RES / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (root / RES / "tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["collect", "merge", "report"])
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, default=Path("."), help="repository root")
    args = ap.parse_args()
    if args.step == "collect":
        collect(args.runs, args.out)
    elif args.step == "merge":
        merge(args.out)
    else:
        report(args.out)


if __name__ == "__main__":
    main()
