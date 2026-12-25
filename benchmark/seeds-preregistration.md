# Two more seeds of the 10-times-longer training run (pre-registered Dec 25, 2026, before either run starts)

Step 8 of the analysis round credited longer training with +7.8 points on the hard bots (+6.5 to +9.2), from one run
(seed 70). Its interval covers the luck of the deals, not the luck of training. Question: does the gain hold for other
training seeds, and how large is it across seeds?

## The runs
- The step 8 command, every setting as in results/training/ppo-10x/config.json (from models/match/dmc.json, 28,070
  iterations, official rules, 2 actors x 4 matches per iteration), with two new seeds: 76 (which takes the seed ranges of
  seeds 76 to 81) and 82 (82 to 87). No earlier run has used either range.
- The code differs from step 8's only in agents/kernel/, a WebAssembly kernel for the network that gives the same scores
  to the last bit (tests/kernel.test.mjs). With it, seed 70's first 8 iterations gave the log rows of step 8's run
  exactly, and one actor's 4 matches gave the same bytes.
- Both runs share this machine. Each is resumed from its last saved state after any stop (ml/train_ppo.py --resume),
  which trains exactly as an unbroken run would. Every resume is recorded.

## What is scored
For each run, fixed now with no checkpoint selection: the final network (iteration 28,070) and iteration 2,000, against
ai2, ai3, ai7 and DanZero on the step 6 deals (config seed 20261212, 500 deals each played from both sides), as step 8
scored seed 70. If either run cannot be finished, it is reported as unfinished with its last iteration, and is not
scored in place of a finished one.

## Outcomes
Differences are paired by deal and pooled over ai2, ai3 and ai7 with equal weight, as in step 8.
- Primary, for each new seed on its own: step 8's own rule. Its final network is credited with a gain only if the 95%
  bootstrap interval of its difference from the mean of ppo2, ppo12 and ppo13 is above 0 and its pooled win rate is
  above each of the three. The step 8 finding is called replicated if both seeds are credited, partly replicated if one
  is, and not replicated if neither is.
- Secondary: over the three runs (70, 76 and 82), the mean gain over the step 4 mean and the mean gain of the final
  network over the same run's iteration 2,000, each with a 95% t interval over runs (2 degrees of freedom), which covers
  training luck; the spread between runs; and every network against DanZero and each bot alone.
- Seed 70 was seen before this plan was written, so the secondary intervals over three runs are not independent of it.

## Added December 25, 2026, at about iteration 1,010 of both runs, before any of these networks played a scored match
- The gain over the step 4 mean takes its interval from `new_run_interval` in ml/stats.py (4 degrees of freedom), which counts
  the luck of the step 4 runs too; the interval with 2 degrees of freedom named above treats their mean as exact and would be
  too narrow. The gain over the same run's iteration 2,000 keeps 2 degrees of freedom.
- "Step 8's own rule" resampled the deals of each bot apart; ml/stats.py now resamples a deal across bots, since the bots share
  the deals. For seed 70 both give +6.5 to +9.2.
- The runs use the code of commit d4dda66. An unfinished run counts as neither credited nor not credited: "replicated", "partly"
  and "not" are said only if both finish.

## Stopped, December 25, 2026
Both runs stopped at the workspace's time limit for one job, at iterations 1,077 (seed 76) and 1,080 (seed 82) of 28,070, and were not
continued. Neither is scored, so whether step 8's gain holds for other training seeds is still open.
