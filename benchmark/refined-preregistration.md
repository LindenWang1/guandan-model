# A small network over the tuned Expert, on OpenGuanDan (written December 26, 2026)

Written after all training and tuning and before any match below was played. The tuned Expert's matches and deep search's 500 against DanZero
([deep-preregistration.md](deep-preregistration.md)) had been played by then; deep search's matches against the bots had not.
Two trial matches of each agent against DanZero (table seed 555001, all four won) only checked that they run in the benchmark and are not counted.

## The agents
- **Refined Expert** (`deep:weights=models/deep/weights.json,net=models/deep/refiner.json,worlds=0`): the tuned Expert with a network of
  8,929 numbers that adds to its score for each of the moves it considers. No search.
- **Refined search** (`deep:weights=models/deep/weights.json,net=models/deep/refiner.json,belief=models/deep/belief-refined.json,candidates=8`):
  deep search with the refined Expert in all four seats of its play-outs and of its reading of the plays, a hand-guessing model trained on
  the refined Expert's games, and as candidates the network's eight best moves instead of the twenty best plans. All else is as in deep search.

Neither uses DanZero's network, its games or its code. The network learned from self-play alone (`ml/refine_deep.sh`).

## What was tuned on what
- The network and the hand-guessing model: self-play only. Each training round and the hand-guessing model's epochs were judged on
  held-out self-play.
- When to stop training (after the fifth round, which gained nothing more against DanZero) and the number of deals (128 or 256): practice hands against
  DanZero, deals from 796001, all in `results/tuning/deep/practice`. So these agents too were chosen against DanZero, though not trained on it.
- The deals below were used for none of this. The results of the earlier agents on them were known, but nothing was chosen by them.

## The matches
Whole matches on OpenGuanDan, each deal from both sides, on the step 6 deals (seed 20261212), as for the tuned Expert and deep search:
- Refined search against DanZero: the first 250 deals, 500 matches. Against ai2, ai3 and ai7: the first 125 deals, 250 matches each.
- Refined Expert against DanZero, ai2, ai3 and ai7: all 500 deals, 1,000 matches each.

The numbers of deals are set by time and do not depend on the results. Runs are cut into pieces that carry on with `--resume`; every planned
match is played.

## Outcomes
Three main outcomes, tested together with Holm's correction at 5%:
1. **Refined Expert against DanZero:** its win rate is above 50%.
2. **Refined Expert minus tuned Expert, against DanZero,** paired by deal: above 0. Does the network help in whole matches?
3. **Refined search minus deep search, against DanZero,** paired by deal: above 0. Does it still help once there is search?

That refined search beats DanZero in more than half its matches is expected from deep search's 87% and is reported, not counted as a finding of its own.
Near 87% there is little room, so outcome 3 is also given in Elo; with 250 deals it can show a difference of about 5 points, not much less.

- Secondary, in the family of `ml/claims.py`: refined Expert minus DanZero, minus the tuned Expert and minus deep search on the hard bots; refined
  search minus deep search and minus DanZero on the hard bots.
- Reported with them: seconds per move.
