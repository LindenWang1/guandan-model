# Does the missing tribute fact change step 5's result? (written December 25, 2026, before any of these matches)

After a tribute, everyone knows that the payer holds no card above the one it paid (wild cards aside). The samplers behind
step 5's search did not use that, so some of the hands they dealt were impossible. `tributeTop=1` adds the fact.

## What is played
Step 5's two comparisons again, on the same deal sequences (760,000 to 760,299, both sides, 600 matches each), with the
same settings and this one option added (`ml/run_tribute_fact.sh`):

- search with learned guessing against the network alone (recorded: 75.2%)
- search with uniform guessing against the network alone (recorded: 63.5%)

## What is reported
Each new win rate beside its recorded one, with the difference paired by deal sequence (`ml/compare.py`), and the gain of
learned over uniform guessing with the fact in both. No outcome replaces the recorded results, which describe the agent as
it was scored. No direction is predicted: uniform guessing broke the fact more often (46% of deals against 25%), so if the
fact matters, uniform guessing should gain more and the measured value of learned guessing should shrink.

Added December 25, 2026, while the first of them was being played: this is a description of what the fact changes. It has no
primary outcome, and nothing is credited or withdrawn by it.

Changed December 25, 2026, before any of these results was seen: the first comparison at full size was cut off by the workspace's
two-hour limit for one job and left no result. Both comparisons are now played at half size, on sequences 760,000 to 760,149 (300 matches
each), and compared with the recorded matches on those same sequences. The intervals will be wide, about 7 points either way.
