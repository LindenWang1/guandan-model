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
