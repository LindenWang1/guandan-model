# Letting PPO choose among five moves instead of two (pre-registered Dec 25, 2026, before any of these runs starts)

Every PPO network in this project chooses between the two moves that the DMC network (`models/match/dmc.json`) ranks
highest, as DanZero+ did with a proposal network trained for 30 days. Ours trained for about an hour from a single-hand
network, and a review found that this caps the policy: DanZero's own network, limited to our DMC network's top 2 moves
and our pass rule, wins 25 of 200 matches against unrestricted DanZero; limited to the top 5, 64 of 200; with the pass
rule alone, 92 of 200 (`agents/proposal_limit.mjs`, `results/proposal-limit/`). Question: does the step 4 recipe do better
when the policy may choose among the top 5?

## The runs
- The step 4 PPO command as written in ml/MATCHES.md (from models/match/dmc.json, 2,807 iterations, official rules, 2
  actors x 4 matches), with one change, `--top-k 5` in place of 2, and three seeds no run has used: 88, 89 and 90.
- The code differs from step 4's in ways that do not change what is learned: the exact network kernel, a faster move
  generator with identical output, and a hand result being carried back when a team had no choice in a hand (never seen).

## What is scored
The final network of each run (iteration 2,807), with no checkpoint selection, against ai2, ai3, ai7 and DanZero on the
step 6 deals (500 deals, both sides), as in step 8. They are compared with ppo2, ppo12 and ppo13, the three networks of
the same recipe with top-k 2. Those three were each the best of their run's checkpoints, a small advantage to them.

## Outcomes
- Primary: the mean pooled win rate on ai2, ai3 and ai7 of the three top-5 networks minus that of the three top-2
  networks, with a 95% t interval over runs (4 degrees of freedom, `new_run_interval` in ml/stats.py). The wider choice
  is credited with a gain only if that interval is above 0.
- Secondary: the same against DanZero; the difference paired by deal, whose interval covers the deals only; each bot.
- If the primary is a gain, a longer run with top-k 5 is worth its cost and would be planned separately.

## Added December 25, 2026, about iteration 600 of 2,807, before any of these networks played a scored match
A reviewer pointed out that "one change" is not exact. ppo12 started from, and chooses among the moves of, a second DMC network
(`models/replicate/dmc11.json`); ppo2, ppo13 and the three new runs all use `dmc.json`. So the primary's interval mixes in the
luck of that DMC network on one side only. The primary stays as planned. Beside it, the same comparison without ppo12 (3
degrees of freedom) is reported, and if the two disagree about a gain, no gain is credited. The runs use the code of
commit cf1a687. A run that does not finish is reported with its last iteration and not scored; the primary then uses the runs
that did. Matches that a bot's crash cuts off are dropped from both sides of their deal, as everywhere (`diff_rows` in
ml/stats.py).

## Stopped, December 25, 2026
All three runs stopped at the workspace's time limit for one job, at iterations 782 (seed 88), 786 (89) and 768 (90) of 2,807, and were
not continued. None is scored, as planned, so the question is open. Their last saved states (iteration 750) resume with
`ml/train_ppo.py --resume`.
