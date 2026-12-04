"""Preliminary analyses of the game-log dataset (agents/loggen.mjs).

    python ml/analysis_deals.py --hands data/expert_selfplay.csv --out .

Writes figures to <out>/figures and numbers to <out>/results/deals.json:
  A1  How hands end: 1-2 / 1-3 / 1-4 finishes, hand length.
  A2  Which combinations are played, and when bombs come out.
  A3  First-lead advantage: does the team that leads first win more often?
  A4  Luck of the deal: how well the dealt cards alone predict the winner
      (logistic regression, inference + cross-validated prediction).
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
import statsmodels.api as sm  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from plot_style import BLUE, ORANGE, GREY, style  # noqa: E402


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hands", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("."))
    args = ap.parse_args()
    figs = args.out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    (args.out / "results").mkdir(parents=True, exist_ok=True)
    style()

    df = pd.read_csv(args.hands)
    moves_path = Path(str(args.hands).replace(".csv", ".moves.csv"))
    if not moves_path.exists():
        moves_path = Path(str(moves_path) + ".gz")
    mv = pd.read_csv(moves_path)
    n = len(df)
    res: dict = {"hands": n, "source": args.hands.name}

    # ---- A1: how hands end --------------------------------------------------
    finish = df["partnerPlace"].map({2: "1-2 (+3)", 3: "1-3 (+2)", 4: "1-4 (+1)"})
    shares = finish.value_counts().reindex(["1-2 (+3)", "1-3 (+2)", "1-4 (+1)"])
    res["A1_finish_share"] = {k: v / n for k, v in shares.items()}
    res["A1_mean_levels_per_hand"] = float(df["delta"].mean())
    res["A1_turns"] = {"mean": float(df["turns"].mean()), "median": float(df["turns"].median())}
    res["A1_plays"] = {"mean": float(df["playsMade"].mean())}
    res["A1_tricks"] = {"mean": float(df["tricks"].mean()), "median": float(df["tricks"].median())}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    lo_hi = [wilson(int(v), n) for v in shares.values]
    ax[0].bar(shares.index, shares.values / n, color=BLUE,
              yerr=np.array([[s / n - l, h - s / n] for s, (l, h) in zip(shares.values, lo_hi)]).T,
              capsize=4)
    ax[0].set_ylabel("share of hands")
    ax[0].set_title("How hands end (winner's partner place)")
    ax[1].hist(df["tricks"], bins=range(df["tricks"].min(), df["tricks"].max() + 2), color=BLUE)
    ax[1].set_xlabel("tricks (leads) per hand")
    ax[1].set_ylabel("hands")
    ax[1].set_title(f"Hand length (median {df['tricks'].median():.0f} tricks)")
    fig.tight_layout()
    fig.savefig(figs / "a1_outcomes.png", dpi=150)
    plt.close(fig)

    # ---- A2: combinations and bombs --------------------------------------------
    order = ["Single", "Pair", "Triple", "Full house", "Straight", "Tube", "Plate",
             "bomb", "Straight flush", "Four-joker bomb"]
    share_all = mv["type"].value_counts(normalize=True).reindex(order).fillna(0)
    share_lead = mv[mv["lead"] == 1]["type"].value_counts(normalize=True).reindex(order).fillna(0)
    res["A2_type_share_all_plays"] = share_all.round(4).to_dict()
    res["A2_type_share_leads"] = share_lead.round(4).to_dict()
    bombs = mv[mv["bomb"] > 0]  # every kind: 4-10 cards, straight flush, four jokers
    res["A2_bomb_share_all_plays"] = float((mv["bomb"] > 0).mean())
    res["A2_bomb_share_leads"] = float((mv[mv["lead"] == 1]["bomb"] > 0).mean())
    res["A2_bombs_per_hand"] = float(len(bombs) / n)
    res["A2_bomb_cards_left_median"] = float(bombs["cardsLeft"].median())
    # Does the team that plays more bombs win more often?
    diff = df["bombsPlayed0"] - df["bombsPlayed1"]
    res["A2_win_rate_when_team_played_more_bombs"] = float(
        ((diff > 0) & (df["winner"] == 0)).sum() + ((diff < 0) & (df["winner"] == 1)).sum()
    ) / float((diff != 0).sum())
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    y = np.arange(len(order))
    ax[0].barh(y - 0.2, share_all.values, 0.4, color=BLUE, label="all plays")
    ax[0].barh(y + 0.2, share_lead.values, 0.4, color=ORANGE, label="leads")
    ax[0].set_yticks(y, [o if o != "bomb" else "4-10 card bomb" for o in order])
    ax[0].invert_yaxis()
    ax[0].set_xlabel("share")
    ax[0].legend(frameon=False)
    ax[0].set_title("Which combinations are played")
    ax[1].hist(bombs["cardsLeft"], bins=range(0, 28), color=BLUE)
    ax[1].set_xlabel("cards left in the bomber's hand after the bomb")
    ax[1].set_ylabel("bombs")
    ax[1].set_title("Bombs are saved for the end")
    fig.tight_layout()
    fig.savefig(figs / "a2_combinations.png", dpi=150)
    plt.close(fig)

    # ---- A3: first-lead advantage -----------------------------------------------
    lead_wins = int((df["leaderTeam"] == df["winner"]).sum())
    lo, hi = wilson(lead_wins, n)
    p = stats.binomtest(lead_wins, n, 0.5).pvalue
    res["A3_leader_team_win_rate"] = {"rate": lead_wins / n, "ci95": [lo, hi], "p_value": p}

    # ---- A4: luck of the deal ---------------------------------------------------
    feats = ["bombs", "bigBombs", "bigJokers", "smallJokers", "wilds", "aces",
             "playsNeeded", "maxPlaysNeeded"]
    X = pd.DataFrame({f: df[f + "0"] - df[f + "1"] for f in feats})
    X["leadsFirst"] = np.where(df["leaderTeam"] == 0, 1, -1)
    yv = (df["winner"] == 0).astype(int).values
    Xs = (X - X.mean()) / X.std()
    logit = sm.Logit(yv, sm.add_constant(Xs)).fit(disp=0)
    ci = logit.conf_int()
    res["A4_logit"] = {
        f: {"coef_per_sd": float(logit.params[f]), "ci95": [float(ci.loc[f, 0]), float(ci.loc[f, 1])],
            "p": float(logit.pvalues[f]), "odds_ratio_per_sd": float(np.exp(logit.params[f]))}
        for f in X.columns
    }
    res["A4_pseudo_r2"] = float(logit.prsquared)
    # Cross-validated prediction from the deal alone.
    auc, acc, brier = [], [], []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, yv):
        m = LogisticRegression(max_iter=1000).fit(Xs.values[tr], yv[tr])
        pr = m.predict_proba(Xs.values[te])[:, 1]
        auc.append(roc_auc_score(yv[te], pr))
        acc.append(accuracy_score(yv[te], pr > 0.5))
        brier.append(brier_score_loss(yv[te], pr))
    res["A4_cv"] = {"auc": float(np.mean(auc)), "auc_sd": float(np.std(auc)),
                    "accuracy": float(np.mean(acc)), "brier": float(np.mean(brier))}
    # Win rate by dealt-hand advantage in "plays needed" (fewer is better).
    pdiff = (df["playsNeeded1"] - df["playsNeeded0"]).clip(-8, 8)
    grp = pd.DataFrame({"d": pdiff, "w": yv}).groupby("d")["w"].agg(["mean", "count"])
    res["A4_win_by_plays_advantage"] = {int(k): [float(v["mean"]), int(v["count"])] for k, v in grp.iterrows()}

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    errs = np.array([[grp.loc[d, "mean"] - wilson(int(grp.loc[d, "mean"] * grp.loc[d, "count"]), int(grp.loc[d, "count"]))[0],
                      wilson(int(grp.loc[d, "mean"] * grp.loc[d, "count"]), int(grp.loc[d, "count"]))[1] - grp.loc[d, "mean"]]
                     for d in grp.index]).T
    ax[0].errorbar(grp.index, grp["mean"], yerr=errs, fmt="o-", color=BLUE, capsize=3)
    ax[0].axhline(0.5, color=GREY, lw=1, ls="--")
    ax[0].set_xlabel("dealt advantage: opponents' plays needed minus ours")
    ax[0].set_ylabel("win rate")
    ax[0].set_title("A better-shaped deal wins more often")
    names = {"bombs": "bombs", "bigBombs": "6+ card bombs", "bigJokers": "big jokers",
             "smallJokers": "small jokers", "wilds": "wild hearts", "aces": "aces",
             "playsNeeded": "plays needed (team)", "maxPlaysNeeded": "plays needed (worse hand)",
             "leadsFirst": "leads first"}
    coefs = pd.Series({names[f]: res["A4_logit"][f]["odds_ratio_per_sd"] for f in X.columns}).sort_values()
    lows = pd.Series({names[f]: np.exp(res["A4_logit"][f]["ci95"][0]) for f in X.columns})[coefs.index]
    highs = pd.Series({names[f]: np.exp(res["A4_logit"][f]["ci95"][1]) for f in X.columns})[coefs.index]
    ax[1].errorbar(coefs.values, range(len(coefs)), xerr=[coefs - lows, highs - coefs], fmt="o",
                   color=BLUE, capsize=3)
    ax[1].axvline(1, color=GREY, lw=1, ls="--")
    ax[1].set_yticks(range(len(coefs)), coefs.index)
    ax[1].set_xscale("log")
    ax[1].set_xlabel("odds ratio of winning per 1 SD (team difference)")
    ax[1].set_title(f"Deal-only model: CV AUC {res['A4_cv']['auc']:.2f}")
    fig.tight_layout()
    fig.savefig(figs / "a4_luck_of_the_deal.png", dpi=150)
    plt.close(fig)

    (args.out / "results" / "deals.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ["hands", "A1_finish_share", "A3_leader_team_win_rate",
                                           "A4_cv", "A4_pseudo_r2"]}, indent=2))


if __name__ == "__main__":
    main()
