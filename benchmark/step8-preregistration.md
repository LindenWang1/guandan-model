# Step 8 of the analysis round: the step 4 training run made 10 times as long (pre-registered Dec 23, 2026, before the run starts)

Question: does the step 4 network (models/match/ppo2.json) stop short of DanZero and the stronger bots because it trained too briefly?

## The run
- Code: a separate worktree, step8/, detached at f335519 (branch danzero-search), so later work on the
  branch cannot reach the run. Training, scoring and the analysis all run from it, and all three are committed there:
  ml/train_ppo.py (fc3629e), benchmark/step8-eval.json, benchmark/run_step8_eval.sh and ml/step8_analysis.py
  (f335519). Checked after the run with `git -C step8 status --short` (no changes to tracked files) and
  `git -C step8 rev-parse HEAD`. Its .cache is a link to the main clone's cache, which holds the
  OpenGuanDan clone and DanZero's weights; nothing in the run writes there.
- Command (train_step8.sh): the PPO command behind ppo2.json as written in ml/MATCHES.md (from models/match/dmc.json,
  sha256 dba2ceca...; ruleset official; 2 actors x 4 matches per iteration; every other setting the same) with four
  changes: 28,070 iterations (10 x the step 4 run's 2,807) in place of 2,807; seed 70 in place of 7 (a run past 5,000
  iterations needs a seed from 50; this one takes the seed ranges of seeds 70 to 75, which no run has used); its full
  state saved every 50 iterations; and --hours 200 in place of 100, so it never stops on time.
- Unchanged code: rules, game, fast, features2 and neural2 are as they were when ppo2.json was made (92defc4);
  matchplay.mjs only gained the danzero opponent and the "versus" counts, neither used without --mix; train_ppo.py
  gained --resume and the longer seed ranges, and a short run trains byte for byte as with the previous code. With the
  frozen code (checked at d5196c6, which differs from f335519 only in a docstring and the new scoring files),
  ppo2.json replayed 10 step 6 matches against ai3 and 10 against ai7, and ppo12.json and ppo13.json 6 each against
  ai3, exactly as recorded (every hand and decision count the same).
- Starts once the search-on-DanZero runs and the 2x budget test end. A machine restart stops it, and nothing restarts it
  by itself: rerunning train_step8.sh goes on with --resume from the last saved state (at most 50 iterations back), which
  plays and learns exactly as an unbroken run would. Every restart will be recorded in the results.

## What is scored
Three networks of this run, fixed now, with no checkpoint selection: the final network (checkpoints/iter_28070.json,
the same file as latest.json), iteration 14,030 (iter_14030.json, about half way) and iteration 2,000 (iter_02000.json).
run_step8_eval.sh copies them to models/match/ppo-10x.json, ppo-10x-i14030.json and ppo-10x-i2000.json and records
their sha256. The final network has 14 times the training of ppo2.json, which is iteration 2,000 of its run, and 10
times that of ppo12.json and ppo13.json, which are iteration 2,800 of theirs; iteration 2,000 matches ppo2.json's
length only.
Compared with the three step 4 networks trained by the same recipe: ppo2.json (seed 7) and the two replicates in
ml/MATCHES.md, ppo12.json (seed 12, from the replicate DMC network) and ppo13.json (seed 13, from dmc.json). Each of
the three was the best of its run's checkpoints against Expert on selection matches, a small advantage to them.
Benchmark: OpenGuanDan, step 6 seeds (config seed 20261212, 500 deals each played from both sides), vs ai2, ai3, ai7 and
DanZero, as in step 6 (benchmark/step8-eval.json in the frozen worktree). The step 4 networks' matches are the existing
files: results/benchmark/step6/network-{ai2,ai3,ai7}.json, results/benchmark/danzero/network-danzero.json and
results/benchmark/replicate/ppo12-*, ppo13-*; ppo12.json and ppo13.json are also scored against DanZero on the same
deals, as a secondary comparison.

## Outcomes
Paired differences are computed deal by deal: a deal counts only if both of its matches finished for every network
compared (an errored or drawn match drops that deal from the comparison, and the counts are reported); each deal's value
is wins out of 2. Pooling over ai2, ai3 and ai7 sums the deals of the three bots, so with every deal finished each bot
weighs a third. 95% intervals come from a bootstrap over deals with 20,000 resamples, resampling within each bot
, with each comparison's stream seeded by crc32 of its name as ml/step8_analysis.py prints it. That script computes
every outcome below; run on the step 4 networks' own matches as stand-ins, it reproduced their known pooled win rates
and differences.
- Primary: on each deal, the final network's wins minus the mean wins of the three step 4 networks, pooled over ai2,
  ai3 and ai7. The step 4 networks score 60.1% (ppo2), 60.1% (ppo12) and 62.6% (ppo13) pooled on these deals, so seeds
  alone moved this outcome by up to 2.6 points.
- Decision rule: credit the longer run with a gain only if the primary interval is above 0 and the final network's
  pooled win rate, on the primary's deals, is above that of each of the three step 4 networks. Call it worse under the mirror rule (interval below
  0 and below each of the three). Otherwise report no clear difference.
- Secondary, all reported: final minus iteration 2,000 of the same run (same seed, so only training length differs) and
  iteration 14,030 minus iteration 2,000, pooled the same way; iteration 2,000 minus the mean of the three step 4
  networks (is this run typical?); every network vs DanZero and on each bot alone, against the same comparators
  (single-opponent intervals that barely clear 0 are suggestive only); and the training log's self-play statistics.
- In our engine, as in step 4: the final network and iteration 2,000 vs Expert on step 4's test deals
  (agents/matcheval.mjs --matches 300 --first 720000, 600 matches) against ppo2's 26.3%, ppo12's 29.7% and ppo13's
  29.8%, and the final network head to head with ppo2.json on the same deals.

The training run, the replicate scoring (2 jobs, with DanZero's server) and any other work share the machine's 4 cores;
that changes only how long things take. Error and draw counts are reported for every pairing.
Caveats to state with the result: one long run (a second seed would take another 36 hours or so); checkpoints within a run
can differ by several points, and the final network is a single checkpoint; the run trains under the official rules and
is scored under OpenGuanDan's, as the step 4 networks were.

*Note, December 27, 2026:* the worktree's full path on the machine was shortened to `step8` in the first section. Nothing else
changed.
