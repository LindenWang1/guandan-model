"""Two descriptive checks named in PHASE4.md, on data already collected.

1. Duplicate dealing. Every matchup plays each deal twice with the seats
   swapped. From the per-hand results of the final evaluation (results/final/),
   compare the interval that duplicate deals give with the one that the same
   number of hands on independent deals would give.
2. The deal model. Does a gradient-boosted tree model see more in the dealt
   cards than the logistic regression of analysis A4? Same features (each the
   difference between the teams), same 5-fold split.

    python ml/analysis_validation.py --out .

Writes results/validation.json and results/validation.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).parent))
from analysis_eval import OPP_NAMES  # noqa: E402

FEATURES = ["bombs", "bigBombs", "bigJokers", "smallJokers", "wilds", "aces",
            "playsNeeded", "maxPlaysNeeded"]  # as in ml/analysis_deals.py, A4


def duplicate(root: Path) -> list[dict]:
    """Per matchup: the spread of single hands and of deal pairs."""
    out = []
    for f in sorted((root / "results" / "final").glob("*.json")):
        rows = json.loads(f.read_text())["rows"]
        first = np.array([r["hands"][0]["net"] for r in rows], float)
        second = np.array([r["hands"][1]["net"] for r in rows], float)
        hands = np.concatenate([first, second])
        deals = (first + second) / 2
        n = len(deals)
        se_dup = deals.std(ddof=1) / np.sqrt(n)
        se_indep = hands.std(ddof=1) / np.sqrt(2 * n)  # 2n hands on 2n deals
        a, b, level = f.stem.split("_vs_")[0], *f.stem.split("_vs_")[1].rsplit("_level-", 1)
        out.append({
            "matchup": f"{a} vs {OPP_NAMES.get(b.lower(), b)}", "level": level, "deals": n,
            "correlation_of_the_two_hands": float(np.corrcoef(first, second)[0, 1]),
            "se_duplicate": float(se_dup), "se_independent": float(se_indep),
            "hands_saved_factor": float((se_indep / se_dup) ** 2),
        })
    return out


def deal_model(root: Path) -> dict:
    df = pd.read_csv(root / "data" / "expert_selfplay.csv")
    X = pd.DataFrame({f: df[f + "0"] - df[f + "1"] for f in FEATURES})
    X["leadsFirst"] = np.where(df["leaderTeam"] == 0, 1, -1)
    y = (df["winner"] == 0).astype(int).values
    Xs = ((X - X.mean()) / X.std()).values
    models = {
        "Logistic regression (A4)": lambda: LogisticRegression(max_iter=1000),
        "Gradient-boosted trees": lambda: HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
            l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
            random_state=0),
    }
    res = {}
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(Xs, y))
    for name, make in models.items():
        pred = np.zeros(len(y))
        auc, acc, brier, ll = [], [], [], []
        for tr, te in folds:
            p = make().fit(Xs[tr], y[tr]).predict_proba(Xs[te])[:, 1]
            pred[te] = p
            auc.append(roc_auc_score(y[te], p))
            acc.append(accuracy_score(y[te], p > 0.5))
            brier.append(brier_score_loss(y[te], p))
            ll.append(log_loss(y[te], p))
        frac, mean_pred = calibration_curve(y, pred, n_bins=10, strategy="quantile")
        res[name] = {
            "auc": float(np.mean(auc)), "auc_sd": float(np.std(auc)),
            "accuracy": float(np.mean(acc)), "brier": float(np.mean(brier)),
            "log_loss": float(np.mean(ll)),
            "max_calibration_gap": float(np.max(np.abs(frac - mean_pred))),
            "_pred": pred,
        }
    # Paired difference in AUC over the five folds.
    names = list(models)
    preds = {k: res[k].pop("_pred") for k in names}
    diffs = [roc_auc_score(y[te], preds[names[1]][te]) - roc_auc_score(y[te], preds[names[0]][te])
             for _, te in folds]
    res["auc_gain_of_trees_by_fold"] = [round(float(d), 4) for d in diffs]
    res["hands"] = int(len(y))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("."), help="repository root")
    args = ap.parse_args()
    root = args.out
    dup = duplicate(root)
    dm = deal_model(root)
    (root / "results" / "validation.json").write_text(
        json.dumps({"duplicate_dealing": dup, "deal_model": dm}, indent=2) + "\n")

    lines = ["Duplicate dealing: the final evaluation's 500 deals per matchup, each played "
             "twice with the seats swapped.", "",
             "| Matchup | Level | Correlation of a deal's two hands | 95% CI half-width, duplicate | "
             "Same hands on independent deals | Hands saved |", "| --- | --- | --- | --- | --- | --- |"]
    for r in dup:
        lines.append(f"| {r['matchup']} | {r['level']} | {r['correlation_of_the_two_hands']:+.2f} "
                     f"| ±{1.96 * r['se_duplicate']:.2f} | ±{1.96 * r['se_independent']:.2f} "
                     f"| {r['hands_saved_factor']:.1f}x |")
    lines += ["", f"The deal model: {dm['hands']:,} Expert-vs-Expert hands, the features of "
              "analysis A4, 5-fold cross-validation.", "",
              "| Model | AUC (sd over folds) | Accuracy | Brier score | Log loss | Largest calibration gap |",
              "| --- | --- | --- | --- | --- | --- |"]
    for name, r in dm.items():
        if isinstance(r, dict):
            lines.append(f"| {name} | {r['auc']:.3f} ({r['auc_sd']:.3f}) | {r['accuracy']:.1%} "
                         f"| {r['brier']:.4f} | {r['log_loss']:.4f} | {r['max_calibration_gap']:.3f} |")
    lines += ["", "AUC gain of the trees over logistic regression, fold by fold: "
              + ", ".join(f"{d:+.3f}" for d in dm["auc_gain_of_trees_by_fold"]) + "."]
    (root / "results" / "validation.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
