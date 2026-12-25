# A better endgame search, and Expert with a planned tribute return, on OpenGuanDan (written December 25, 2026)

Written after `ml/tune_search2.sh` had finished three of its seven versions and before any match below was played. The three:
the published search +0.29 levels per hand against Expert on the 400 tuning deals; dealt by the hand-guessing model with the
published gate +0.39; the same with step 5's gate (`z=1,margin=0`) +0.62.

## The agents
- **Expert, planned return** (`expert-planned`): the web game's Expert, handing back the tribute card its online bots choose
  instead of the weakest one. Nothing else differs from the Expert of the step 6 tables.
- **Endgame search 2**: the published endgame search with three changes. Hidden hands come from the step 5 hand-guessing model
  with the tribute fact, instead of a shuffle; a candidate replaces Expert's move when it is ahead by one standard error,
  instead of by the published gate; and the tribute return is planned.
- **How many cards it searches from** is taken from the tuning run: of `maxCards` 12, 20 and 27 with the learned hands, the
  one with the highest mean, unless a smaller one is within one standard error of the paired difference, which is then taken
  because it costs less. The choice is added below, in its own commit, before any match.

## The matches
The first 250 of the step 6 deals (seed 20261212), both sides, 500 matches per pairing, against ai2, ai3, ai7 and DanZero:
`benchmark/run_arms.sh` with `benchmark/returns.json` and `benchmark/search2.json`. The number of deals is set by time. Nothing was
tuned on these deals or against these opponents.

## Outcomes
- **Primary:** endgame search 2 minus the published endgame search, pooled over ai2, ai3 and ai7, paired by deal, 95% bootstrap
  interval. It is credited with a gain only if the interval is above 0.
- **Second:** Expert with the planned return minus Expert, the same way.
- Secondary: both against DanZero, and each bot on its own. All of them join the family in `ml/claims.py`.
- What the comparison cannot say: which of the three changes made a difference on these opponents. The tuning run compares the
  first two against Expert; the second outcome measures the third.

## Added December 25, 2026, before any match of endgame search 2
- If both 12 and 20 cards qualify, 12 is taken. The versions dealt without the hand-guessing model (`facts-20`, `shuffle-20`) show
  what the model adds and cannot be chosen; if one of them beat the learned versions, that would be reported.
- The primary and the second outcome stand on their own intervals and are not part of the Holm family in `ml/claims.py`. The
  secondary ones are.
- Matches that a bot's crash cuts off are dropped from both sides of their deal (`diff_rows` in ml/stats.py). Expert with the
  planned return plays the code of commit dba5801; the commit of endgame search 2 is added with its settings.

## The choice, December 25, 2026, before any match of endgame search 2
27 cards scored highest (+0.71 levels per hand against Expert), 20 cards +0.65 (0.07 behind, standard error 0.085: within one) and 12
cards +0.62 (0.094 behind, standard error 0.085: not within one). So the rule takes **20 cards**
(`results/tuning/search2/summary.md`, `benchmark/search2.json`). At 20 cards, uniform hands that keep the known facts scored only +0.33,
so the hand-guessing model carries most of the gain. The version with shuffled hands at 20 cards was cut off by the time limit
and is not reported. The matches play the code of the commit that adds this note.

## As it was played, December 25, 2026
- The order was ai3, ai7, DanZero, ai2, not the order written in `search2.json`. DanZero and ai2 were stopped once each to share the
  machine and carried on with `--resume`; every planned match was played.
- The rule for the case that both 12 and 20 cards qualify was written after the tuning results for both were in, and before those for 27.
  It made no difference, since 12 did not qualify.
- `facts-20` in the tuning run is plain uniform dealing: single hands have no tribute, so there are no facts to keep. The tribute fact
  itself was not tuned; the only test of it, on step 5's search, shows no gain (`ml/SEARCH.md`).
