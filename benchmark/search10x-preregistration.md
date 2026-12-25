# Step 5's search on the 10-times network (written December 25, 2026, before any of its matches)

Step 5's search was only ever run on `ppo2.json`. The network trained 10 times as long is 7.8 points better on the hard bots, and
search added 8.4 points to `ppo2.json` there, so the two together are the obvious strongest network agent and were never tried.

## The agent
`netsearch` with step 5's settings (budget 600, 2 candidates plus passing, z = 1, the step 5 hand-guessing model), two changes:
`weights=models/match/ppo-10x.json`, and `tributeTop=1`, so guessed hands keep the tribute fact. Nothing is tuned. The guessing model
was trained on `ppo2.json`'s matches and is not retrained.

## The matches
The first 250 step 6 deals, both sides, 500 matches per pairing, against ai2, ai3, ai7 and DanZero
(`benchmark/run_arms.sh` with `benchmark/search10x.json`).

## Outcomes
- **Primary:** this agent minus `ppo-10x.json` alone, pooled over ai2, ai3 and ai7, paired by deal, 95% bootstrap interval. Search is
  credited with a gain on this network only if the interval is above 0.
- **Second:** this agent minus the published endgame search over Expert, our best on those bots so far, the same way.
- Secondary: both against DanZero, and each bot. All join the family in `ml/claims.py`.

## Added December 25, 2026, before any of its matches
The primary and the second outcome stand on their own intervals and are not part of the Holm family in `ml/claims.py`; the secondary
ones are. Matches that a bot's crash cuts off are dropped from both sides of their deal (`diff_rows` in ml/stats.py).

## Not played, December 25, 2026
None of these matches was started; the machine's time went to endgame search 2. The plan stands for whoever runs it.
