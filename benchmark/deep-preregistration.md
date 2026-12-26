# An agent to beat DanZero, on OpenGuanDan (written December 25, 2026)

Written after all tuning and before any match below was played. Four trial matches against DanZero (table seeds 555001 and 555002,
all four won) only checked that the agent runs in the benchmark. They are not counted.

## The agents
- **Tuned Expert** (`deep:weights=models/deep/weights.json,worlds=0`): the web game's Expert with other numbers in its scoring and 46
  added terms, chosen by self-play (`agents/tune_expert.mjs`). No network and no search.
- **Deep search** (`deep:weights=models/deep/weights.json,belief=models/deep/belief.json`): search over the tuned Expert
  (`agents/deepsearch.mjs`), with its rollouts compiled, a hand-guessing model trained on the tuned Expert's games, deals weighed by
  how well they explain the plays so far, and results valued by the chance of winning the match.

Neither uses DanZero's network, its games or its code.

## What was tuned on what
- The scoring numbers: self-play only, on random hands of the compiled engine. DanZero took no
  part. (A first version of the tuner did score against DanZero; it was stopped after one round and nothing of it was kept.)
- The choice among finished versions and settings (which numbers, `z`, whether to weigh the deals): net levels per hand against
  DanZero's network on single practice hands, deals from 796001, all in `results/tuning/deep/practice`. So the agent was *chosen* against
  DanZero, though not trained on it, and its margin on the practice hands is partly luck of that choice.
- The hand-guessing model: picked by its loss on held-out games of the tuned Expert, not by results against DanZero.
- The deals below were used for none of this.

## The matches
Whole matches on OpenGuanDan, each deal from both sides, on the step 6 deals (seed 20261212), so every deal pairs with the earlier
agents and with DanZero's own matches:
- Deep search against DanZero: the first 250 deals, 500 matches. Against ai2, ai3 and ai7: the first 125 deals, 250 matches each.
- Tuned Expert against DanZero, ai2, ai3 and ai7: all 500 deals, 1,000 matches each.

The numbers of deals are set by time and do not depend on the results. Runs are cut into pieces of under two hours that carry on with
`--resume`; every planned match is played.

## Outcomes
- **Primary:** deep search's win rate against DanZero. It *beats DanZero* if the 95% interval (bootstrap over deals) lies above 50%.
- **Second:** the tuned Expert's win rate against DanZero, by the same rule.
- **Third:** deep search minus DanZero on the three hard bots pooled, paired by deal. It is *stronger there* if the 95% interval lies above 0.
- Secondary, in the family of `ml/claims.py`: the tuned Expert minus DanZero on the hard bots; deep search minus the tuned Expert and minus
  endgame search 2, on the hard bots and on DanZero.
- Reported with them: seconds per move for each agent. Deep search takes far more computation per move than DanZero, so a win for it is a
  win for the agent, not for equal thinking time. The tuned Expert takes less.
- What this cannot show: which part of deep search matters how much in whole matches. The practice hands give an indication for some
  parts; valuing results by the match was adopted from the rules alone and was not tested apart.

## Added December 25, 2026, after the tuned Expert's matches against DanZero and before any match of deep search

- "Self-play only" holds for how the numbers were set. When to stop and which version to keep were judged on practice hands against
  DanZero, as the second bullet says of finished versions.
- The three outcomes are three separate tests at 95%, without a correction between them.
- The two standard errors of the search's gate count the 128 deals as independent, which they are not quite (`ml/DEEP.md`).

## Added December 26, 2026, after the matches

- The practice hands of the two versions that weigh the deals had been played by an earlier version of the code, whose choices differ now and then from
  the planned agent's. Played again on the same deals, they come out within their error: +0.84 (0.06) instead of +0.78 (0.06), and +0.82 (0.06) instead
  of +0.86 (0.09). The scored matches are the planned agent's.
