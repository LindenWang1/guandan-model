# Step 6 of the analysis round: training against an opponent pool (pre-registered Dec 23, 2026, ~02:45 UTC, before any scoring)

Runs (dev worktree, branch danzero-search; code frozen from 26e0e16 until both runs end, checked with
`find agents rules ml fast game benchmark -newer runs/ppo-dz/config.json`):
- Pool: runs/ppo-dz, train_step6.sh: from models/match/ppo2.json (proposals models/match/dmc.json), step 4 recipe,
  ruleset openguandan, 2,807 iterations, seed 31, --mix 0.5 --opponents danzero,expert.
- Control: runs/ppo-dz-control, the same command with --mix 0 (self-play only), seed 31.
Scored: the final checkpoint of each (latest.json after 2,807 iterations); no checkpoint selection.
Benchmark: OpenGuanDan, step 6 seeds (500 deals x 2 sides), vs DanZero, ai2, ai3, ai7, paired by deal with ppo2.json (step 6 network files).
Primary outcome: pool final minus control final, paired by deal, pooled over ai2, ai3 and ai7 (equal weight), 95% bootstrap interval.
Secondary: pool minus control vs DanZero (in-distribution: DanZero is also a training opponent), and each run minus ppo2 on every opponent.
Decision rule: credit the pool with a gain only if the primary interval is above 0; with 4 opponents, report every comparison, and treat single-opponent intervals that barely clear 0 as suggestive only.
Wording: the second pool member is the web game's Expert AI, a stand-in for ai2 (which cannot run in our engine); ai2, ai3 and ai7 are never trained against.

Correction added Dec 23, 2026, after scoring: this file was written at 02:35 UTC (not ~02:45), 11 minutes after the pool run started at 02:24 UTC and before any scoring. Commit 26e0e16 was made at 02:35 UTC; its two changed files were last edited at 02:22 UTC, before the pool run started, so the code that ran is 26e0e16's.
