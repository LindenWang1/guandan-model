Two by two: each run's score averaged over iterations 50 to 400 on deals 600201 to 600400 against Hard.

| Learning rate | Opponents in training | Run | Net levels/hand vs Hard (95% CI) |
| --- | --- | --- | --- |
| 3e-4 | 30% Hard/Expert | v2b | -1.21 (-1.29 to -1.12) |
| 5e-5 | 30% Hard/Expert | v2e | -0.24 (-0.35 to -0.13) |
| 3e-4 | self-play only | v3b | -1.08 (-1.16 to -1.00) |
| 5e-5 | self-play only | v3a | -0.18 (-0.28 to -0.09) |
| – | – | Phase 1 network, before retraining | -0.92 (-1.10 to -0.73) |

| Effect | Levels/hand (95% CI) |
| --- | --- |
| Learning rate 5e-5 instead of 3e-4 | +0.93 (+0.85 to +1.01) |
| 30% of hands against Hard or Expert | -0.09 (-0.16 to -0.02) |
| Interaction | +0.07 (-0.05 to +0.19) |
| Learning rate, with 30% Hard/Expert | +0.97 (+0.86 to +1.07) |
| Learning rate, self-play only | +0.90 (+0.80 to +1.00) |

Two-stage choice: the five best checkpoints on deals 600201 to 600400, then 600 more deals (600401 to 601000), against Hard.

| Version | Rule | 200 deals | 600 more deals | All 800 deals (95% CI) |
| --- | --- | --- | --- | --- |
| v3a iteration 300 | always pass | +0.08 | -0.08 | -0.04 (-0.14 to +0.06) |
| v3a iteration 50 | always pass | -0.09 | -0.14 | -0.13 (-0.23 to -0.03) |
| v3a iteration 100 | always pass | -0.09 | -0.17 | -0.15 (-0.25 to -0.05) |
| v2d iteration 503 | near-finish, k = 3 | -0.11 | -0.22 | -0.19 (-0.29 to -0.09) |
| v2d iteration 100 | near-finish, k = 3 | -0.08 | -0.27 | -0.22 (-0.32 to -0.13) |

Confirmation: deals 40001 to 40500, level 2, each played twice with the seats swapped.

| Matchup | Hands | Win rate (95% CI) | Net levels/hand (95% CI) |
| --- | --- | --- | --- |
| Self-play, Phase 3 vs Hard | 1000 | 50.4% (47.7% to 53.1%) | -0.01 (-0.14 to +0.11) |
| Self-play, Phase 3 vs Medium | 1000 | 70.1% (67.5% to 72.7%) | +1.10 (+0.98 to +1.23) |
| Self-play, Phase 3 vs Expert | 1000 | 21.3% (19.0% to 23.6%) | -1.53 (-1.65 to -1.42) |
| Self-play, Phase 2 vs Hard | 1000 | 48.0% (45.1% to 50.9%) | -0.17 (-0.29 to -0.04) |
| Self-play, Phase 2 vs Medium | 1000 | 69.6% (66.9% to 72.3%) | +1.00 (+0.87 to +1.12) |
| Self-play, Phase 2 vs Expert | 1000 | 19.4% (17.1% to 21.7%) | -1.65 (-1.76 to -1.55) |
| Self-play, Phase 1 vs Hard | 1000 | 31.9% (29.2% to 34.6%) | -0.96 (-1.08 to -0.84) |
| Search vs Self-play, Phase 3 | 1000 | 81.3% (79.0% to 83.6%) | +1.78 (+1.67 to +1.89) |

| Paired gain, same deals | Levels/hand (95% CI) |
| --- | --- |
| Phase 3 over Phase 2 vs Hard | +0.15 (-0.01 to +0.31) |
| Phase 3 over Phase 2 vs Medium | +0.11 (-0.05 to +0.27) |
| Phase 3 over Phase 2 vs Expert | +0.12 (-0.02 to +0.26) |
| Phase 3 over Phase 1 vs Hard | +0.95 (+0.78 to +1.11) |
| Phase 2 over Phase 1 vs Hard | +0.79 (+0.63 to +0.96) |
