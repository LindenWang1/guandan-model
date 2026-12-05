"""Phase 3: what made retraining work, the two-stage choice and the confirmation.

    python ml/analysis_phase3.py collect --runs runs      # per-deal checkpoint scores
    python ml/analysis_phase3.py shortlist                # the five best, for stage 2
    python ml/analysis_phase3.py report --out .           # tables, summary and figure

`collect` gathers the per-deal results of every scored checkpoint (from
ml/eval_checkpoints.py, in <run>/eval_tmp_phase2_choice/) into
results/phase3/checkpoint_deals.csv, so everything after it runs from files in
this repository. `shortlist` applies the first stage of the choice in PHASE3.md
and writes results/phase3/shortlist.json; ml/run_phase3.sh plays the second
stage into results/phase3/stage2/. `report` writes results/phase3/summary.json,
results/phase3/tables.md and figures/p3_two_by_two.png.

Every interval is a Student-t 95% interval with the deal as the unit; a deal's
score is its two hands' mean net levels, as everywhere in this project.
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
from plot_style import BLUE, GREY, ORANGE, style  # noqa: E402

RES = Path("results") / "phase3"

# Every run whose checkpoints are candidates: (agent kind it is scored with,
# learning rate, share of hands against Hard or Expert).
RUNS = {
    "v2b": ("neural-pass", 3e-4, 0.3),
    "v2c": ("neural-finish:3", 3e-4, 0.3),
    "v2d": ("neural-finish:3", 5e-5, 0.3),
    "v2e": ("neural-pass", 5e-5, 0.3),
    "v3a": ("neural-pass", 5e-5, 0.0),
    "v3b": ("neural-pass", 3e-4, 0.0),
}
# The two-by-two: (learning rate, opponents) -> run.
GRID = {("3e-4", "30% Hard/Expert"): "v2b", ("5e-5", "30% Hard/Expert"): "v2e",
        ("3e-4", "self-play only"): "v3b", ("5e-5", "self-play only"): "v3a"}
RULE_NAMES = {"neural-pass": "always pass", "neural-finish:3": "near-finish, k = 3"}
FIRST_ITER, LAST_ITER, STEP = 50, 400, 50
PHASE2 = ("v2d", 100)  # the Phase 2 version (models/selfplay-phase2.json)


def collect(runs: Path, root: Path) -> None:
    rows = []
    for run in RUNS:
        folder = runs / f"selfplay-{run}" / "eval_tmp_phase2_choice"
        for f in sorted(folder.glob("*_hard.json")):
            it = int(re.match(r"(\d+)_hard", f.stem).group(1))
            d = json.loads(f.read_text())
            rows += [{"run": run, "iteration": it, "deal": r["deal"], "score": r["score"]}
                     for r in d["rows"]]
    df = pd.DataFrame(rows).sort_values(["run", "iteration", "deal"])
    (root / RES).mkdir(parents=True, exist_ok=True)
    df.to_csv(root / RES / "checkpoint_deals.csv", index=False)
    print(df.groupby("run").iteration.agg(["min", "max", "nunique"]))


def load_deals(root: Path) -> pd.DataFrame:
    return pd.read_csv(root / RES / "checkpoint_deals.csv")


def candidates(df: pd.DataFrame) -> pd.DataFrame:
    """Stage 1: every checkpoint from iteration 50 on, with its mean over the 200 deals."""
    c = (df[df.iteration >= FIRST_ITER].groupby(["run", "iteration"]).score
         .agg(["mean", "count"]).reset_index().rename(columns={"mean": "net"}))
    return c.sort_values(["net", "iteration"], ascending=[False, False]).reset_index(drop=True)


def checkpoint_path(runs: str, run: str, it: int) -> str:
    return f"{runs}/selfplay-{run}/checkpoints/iter_{it:05d}.json"


def shortlist(root: Path, runs: str) -> None:
    c = candidates(load_deals(root)).head(5)
    out = [{"run": r.run, "iteration": int(r.iteration), "net_stage1": round(r.net, 4),
            "agent": f"{RUNS[r.run][0]}:{checkpoint_path(runs, r.run, int(r.iteration))}"}
           for r in c.itertuples()]
    (root / RES / "shortlist.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


def two_by_two(df: pd.DataFrame) -> tuple[dict, dict[str, pd.Series]]:
    """Each run's per-deal score averaged over the checkpoints all four reach."""
    last = min(LAST_ITER, *(df[df.run == r].iteration.max() for r in GRID.values()))
    its = list(range(FIRST_ITER, last - last % STEP + 1, STEP))
    per = {}
    for run in GRID.values():
        g = df[(df.run == run) & df.iteration.isin(its)]
        assert set(g.iteration) == set(its), (run, sorted(set(g.iteration)))
        per[run] = g.groupby("deal").score.mean()

    def summ(x: pd.Series) -> dict:
        lo, hi = interval(x.to_numpy(), 0.95)
        return {"mean": round(x.mean(), 3), "lo": round(lo, 3), "hi": round(hi, 3)}

    b, e, sb, sa = per["v2b"], per["v2e"], per["v3b"], per["v3a"]
    out = {"iterations": its, "deals": int(len(b)),
           "runs": {run: summ(per[run]) for run in GRID.values()},
           "start": None,
           "learning_rate_effect": summ((e + sa) / 2 - (b + sb) / 2),
           "opponent_effect": summ((b + e) / 2 - (sb + sa) / 2),
           "interaction": summ((e - b) - (sa - sb)),
           "lr_effect_with_opponents": summ(e - b),
           "lr_effect_self_play_only": summ(sa - sb)}
    start = df[(df.run == "v2b") & (df.iteration == 0)].set_index("deal").score
    if len(start):
        out["start"] = summ(start)
    return out, per


def stage2(root: Path) -> list[dict]:
    sl = json.loads((root / RES / "shortlist.json").read_text())
    df = load_deals(root)
    out = []
    for s in sl:
        f = root / RES / "stage2" / f"{s['run']}_{s['iteration']}.json"
        if not f.exists():
            continue
        s1 = df[(df.run == s["run"]) & (df.iteration == s["iteration"])].score.to_numpy()
        s2 = np.array([r["score"] for r in json.loads(f.read_text())["rows"]])
        both = np.concatenate([s1, s2])
        lo, hi = interval(both, 0.95)
        out.append({**s, "net_stage2": round(s2.mean(), 4), "deals": len(both),
                    "net_all": round(both.mean(), 4), "lo": round(lo, 4), "hi": round(hi, 4)})
    return sorted(out, key=lambda r: (r["net_all"], r["iteration"],
                                      (r["run"], r["iteration"]) == PHASE2), reverse=True)


def paired(a: Path, b: Path) -> dict:
    ra = {r["deal"]: r["score"] for r in json.loads(a.read_text())["rows"]}
    rb = {r["deal"]: r["score"] for r in json.loads(b.read_text())["rows"]}
    d = np.array([ra[k] - rb[k] for k in ra if k in rb])
    lo, hi = interval(d, 0.95)
    return {"deals": len(d), "gain": round(d.mean(), 3), "lo": round(lo, 3), "hi": round(hi, 3)}


def figure(df: pd.DataFrame, tbt: dict, figs: Path) -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 5.4), gridspec_kw={"width_ratios": [1.6, 1]})
    for (lr, opp), run in GRID.items():
        g = df[df.run == run].groupby("iteration").score.mean()
        ax.plot(g.index, g.values, "-" if opp.startswith("30%") else "--", marker="o", ms=3,
                color=ORANGE if lr == "5e-5" else BLUE, label=f"learning rate {lr}, {opp}")
    ax.axvspan(tbt["iterations"][0], tbt["iterations"][-1], color=GREY, alpha=0.08,
               label="iterations averaged for the effects")
    ax.axhline(0, color=GREY, lw=1, ls=":")
    ax.set_xlabel("iterations of further training from the Phase 1 network")
    ax.set_ylabel("net levels per hand vs Hard")
    ax.set_title("Each run's checkpoints on the 200 choice deals")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    names = [("learning_rate_effect", "learning rate\n5e-5 vs 3e-4"),
             ("opponent_effect", "opponents\n30% Hard/Expert\nvs self-play only"),
             ("interaction", "interaction")]
    y = np.arange(len(names))[::-1]
    for yi, (k, _) in zip(y, names):
        e = tbt[k]
        bx.errorbar(e["mean"], yi, xerr=[[e["mean"] - e["lo"]], [e["hi"] - e["mean"]]],
                    fmt="o", color="black", capsize=3)
    bx.set_yticks(y, [n for _, n in names], fontsize=8)
    bx.axvline(0, color=GREY, lw=1, ls=":")
    bx.set_xlabel("levels per hand (95% CI)")
    bx.set_title("Effects, averaged over iterations "
                 f"{tbt['iterations'][0]}\u2013{tbt['iterations'][-1]}")
    fig.suptitle("What made retraining work", fontweight="bold")
    fig.tight_layout()
    fig.savefig(figs / "p3_two_by_two.png", dpi=150)
    plt.close(fig)


def report(root: Path) -> None:
    style()
    df = load_deals(root)
    tbt, _ = two_by_two(df)
    summary = {"two_by_two": tbt}
    lines = [f"Two by two: each run's score averaged over iterations {tbt['iterations'][0]} to "
             f"{tbt['iterations'][-1]} on deals 600201 to 600400 against Hard.", "",
             "| Learning rate | Opponents in training | Run | Net levels/hand vs Hard (95% CI) |",
             "| --- | --- | --- | --- |"]
    for (lr, opp), run in GRID.items():
        r = tbt["runs"][run]
        lines.append(f"| {lr} | {opp} | {run} | {r['mean']:+.2f} ({r['lo']:+.2f} to {r['hi']:+.2f}) |")
    if tbt["start"]:
        r = tbt["start"]
        lines.append(f"| – | – | Phase 1 network, before retraining | {r['mean']:+.2f} ({r['lo']:+.2f} to {r['hi']:+.2f}) |")
    lines += ["", "| Effect | Levels/hand (95% CI) |", "| --- | --- |"]
    for k, label in [("learning_rate_effect", "Learning rate 5e-5 instead of 3e-4"),
                     ("opponent_effect", "30% of hands against Hard or Expert"),
                     ("interaction", "Interaction"),
                     ("lr_effect_with_opponents", "Learning rate, with 30% Hard/Expert"),
                     ("lr_effect_self_play_only", "Learning rate, self-play only")]:
        e = tbt[k]
        lines.append(f"| {label} | {e['mean']:+.2f} ({e['lo']:+.2f} to {e['hi']:+.2f}) |")
    figs = root / "figures"
    figs.mkdir(exist_ok=True)
    figure(df, tbt, figs)

    if (root / RES / "shortlist.json").exists():
        st = stage2(root)
        summary["choice"] = st
        lines += ["", "Two-stage choice: the five best checkpoints on deals 600201 to 600400, "
                  "then 600 more deals (600401 to 601000), against Hard.", "",
                  "| Version | Rule | 200 deals | 600 more deals | All 800 deals (95% CI) |",
                  "| --- | --- | --- | --- | --- |"]
        for r in st:
            lines.append(f"| {r['run']} iteration {r['iteration']} | {RULE_NAMES[RUNS[r['run']][0]]} "
                         f"| {r['net_stage1']:+.2f} | {r['net_stage2']:+.2f} "
                         f"| {r['net_all']:+.2f} ({r['lo']:+.2f} to {r['hi']:+.2f}) |")

    confirm = root / RES / "confirm"
    if confirm.exists() and any(confirm.glob("*.json")):
        cf = load_final(confirm)
        names = {"Self-play-3": "Self-play, Phase 3", "Self-play-2": "Self-play, Phase 2",
                 "Self-play": "Self-play, Phase 1", "Search": "Search"}
        order = {"A": list(names), "B": ["Hard", "Medium", "Expert", "Self-play-3", "Self-play-2"]}
        cf = cf.sort_values(["A", "B"], key=lambda c: c.map(order[c.name].index))
        lines += ["", "Confirmation: deals 40001 to 40500, level 2, each played twice with the "
                  "seats swapped.", "",
                  "| Matchup | Hands | Win rate (95% CI) | Net levels/hand (95% CI) |",
                  "| --- | --- | --- | --- |"]
        for _, r in cf.iterrows():
            b = names.get(r.B, OPP_NAMES.get(r.B, r.B))
            lines.append(f"| {names.get(r.A, r.A)} vs {b} | {r.hands} "
                         f"| {r.win_rate:.1%} ({r.win_lo:.1%} to {r.win_hi:.1%}) "
                         f"| {r.net:+.2f} ({r.net_lo:+.2f} to {r.net_hi:+.2f}) |")
        summary["confirm"] = json.loads(
            cf.drop(columns=["p_value", "net_bonf_lo", "net_bonf_hi"]).round(4).to_json(orient="records"))
        gains = {}
        for opp in ["Hard", "Medium", "Expert"]:
            a, b = confirm / f"Self-play-3_vs_{opp}_level-2.json", confirm / f"Self-play-2_vs_{opp}_level-2.json"
            if a.exists() and b.exists():
                gains[f"phase3_over_phase2_vs_{opp}"] = paired(a, b)
        a, b = confirm / "Self-play-3_vs_Hard_level-2.json", confirm / "Self-play_vs_Hard_level-2.json"
        if a.exists() and b.exists():
            gains["phase3_over_phase1_vs_Hard"] = paired(a, b)
        a = confirm / "Self-play-2_vs_Hard_level-2.json"
        if a.exists() and b.exists():
            gains["phase2_over_phase1_vs_Hard"] = paired(a, b)
        summary["paired_gains"] = gains
        if gains:
            lines += ["", "| Paired gain, same deals | Levels/hand (95% CI) |", "| --- | --- |"]
            for k, g in gains.items():
                lab = k.replace("_over_", " over ").replace("_vs_", " vs ").replace("phase", "Phase ")
                lines.append(f"| {lab} | {g['gain']:+.2f} ({g['lo']:+.2f} to {g['hi']:+.2f}) |")

    (root / RES / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (root / RES / "tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["collect", "shortlist", "report"])
    ap.add_argument("--runs", default="runs", help="folder holding the training runs")
    ap.add_argument("--out", type=Path, default=Path("."), help="repository root")
    args = ap.parse_args()
    if args.step == "collect":
        collect(Path(args.runs), args.out)
    elif args.step == "shortlist":
        shortlist(args.out, args.runs)
    else:
        report(args.out)


if __name__ == "__main__":
    main()
