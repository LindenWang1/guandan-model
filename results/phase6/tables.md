Fresh deals: 55001 to 60000, level 2, each played twice with the seats swapped (search: the first 500).

| Matchup | Hands | Win rate (95% CI) | Net levels/hand (95% CI) |
| --- | --- | --- | --- |
| Self-play, Phase 6 (A3) vs Hard | 10,000 | 57.2% (56.3% to 58.0%) | +0.43 (+0.39 to +0.47) |
| Self-play, Phase 6 (A3) vs Medium | 10,000 | 78.8% (78.1% to 79.6%) | +1.57 (+1.53 to +1.60) |
| Self-play, Phase 6 (A3) vs Expert | 10,000 | 31.2% (30.4% to 32.1%) | -0.99 (-1.03 to -0.95) |
| Self-play, Phase 6 (A3) vs Self-play, Phase 4 | 10,000 | 60.6% (59.7% to 61.5%) | +0.59 (+0.55 to +0.63) |
| Self-play, Phase 4 vs Hard | 10,000 | 48.2% (47.3% to 49.1%) | -0.08 (-0.12 to -0.05) |
| Self-play, Phase 4 vs Medium | 10,000 | 70.3% (69.5% to 71.2%) | +1.11 (+1.07 to +1.14) |
| Self-play, Phase 4 vs Expert | 10,000 | 22.1% (21.3% to 22.8%) | -1.54 (-1.58 to -1.50) |
| Search (t1) vs Self-play, Phase 6 (A3) | 1,000 | 72.8% (70.3% to 75.3%) | +1.26 (+1.15 to +1.37) |

| A3 minus the Phase 4 version, same deals | Levels/hand (95% CI) |
| --- | --- |
| vs Hard | +0.51 (+0.46 to +0.57) |
| vs Medium | +0.46 (+0.41 to +0.51) |
| vs Expert | +0.55 (+0.50 to +0.60) |

Learning rates and seeds: each deal's score averaged over iterations 50 to 400 on deals 600201 to 600400 against Hard, always-pass rule.

| Learning rate | Seed 0 | Seed 1 | Seed 2 |
| --- | --- | --- | --- |
| 5e-6 | +0.37 (+0.26 to +0.47), v6c | +0.41 (+0.30 to +0.52), v6d | – |
| 1e-5 | +0.37 (+0.26 to +0.48), v4a | +0.36 (+0.25 to +0.47), v6a | +0.35 (+0.24 to +0.45), v6b |
| 5e-5 | -0.18 (-0.28 to -0.09), v3a | -0.19 (-0.28 to -0.09), v5a | -0.19 (-0.29 to -0.10), v5c |
| 1e-4 | -0.54 (-0.64 to -0.45), v4b | – | – |
| 3e-4 | -1.08 (-1.16 to -1.00), v3b | -1.07 (-1.16 to -0.98), v5b | -1.11 (-1.19 to -1.02), v5d |

| Paired difference | Seed | Runs | Levels/hand (95% CI) |
| --- | --- | --- | --- |
| 1e-5 minus 5e-5 | 0 | v4a minus v3a | +0.56 (+0.45 to +0.66) |
| 1e-5 minus 5e-5 | 1 | v6a minus v5a | +0.55 (+0.44 to +0.66) |
| 1e-5 minus 5e-5 | 2 | v6b minus v5c | +0.54 (+0.43 to +0.65) |
| 1e-5 minus 5e-5 | all 3 | mean of the runs | +0.55 (+0.48 to +0.62) |
| 5e-6 minus 1e-5 | 0 | v6c minus v4a | -0.01 (-0.11 to +0.10) |
| 5e-6 minus 1e-5 | 1 | v6d minus v6a | +0.05 (-0.06 to +0.16) |
| 5e-6 minus 1e-5 | all 2 | mean of the runs | +0.02 (-0.06 to +0.10) |

Standard deviation across seeds of 1e-5 minus 5e-5: 0.01 levels per hand.
Standard deviation across seeds of 5e-6 minus 1e-5: 0.04 levels per hand.
