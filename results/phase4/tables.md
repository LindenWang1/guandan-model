Choice: 2,000 deals (620001 on) against Hard, level 2.

| Version | Net levels/hand (95% CI) | Paired gain over the Phase 3 version |
| --- | --- | --- |
| A1: average of v3a, iterations 50 to 572 (kept) | -0.06 (-0.13 to +0.00) | +0.11 (+0.03 to +0.19) |
| A2: average of v3a and v2e, iterations 50 on | -0.10 (-0.16 to -0.04) | +0.07 (-0.01 to +0.15) |
| Phase 3 version (v3a iteration 300) | -0.17 (-0.23 to -0.11) | – |

Step size: self-play-only runs, each deal's score averaged over iterations 50 to 400 on deals 600201 to 600400 against Hard.

| Learning rate | Run | Net levels/hand vs Hard (95% CI) |
| --- | --- | --- |
| 1e-05 | v4a | +0.37 (+0.26 to +0.48) |
| 5e-05 | v3a | -0.18 (-0.28 to -0.09) |
| 1e-04 | v4b | -0.54 (-0.64 to -0.45) |
| 3e-04 | v3b | -1.08 (-1.16 to -1.00) |
| – | Phase 1 network, before retraining | -0.92 (-1.10 to -0.73) |

| Paired difference | Levels/hand (95% CI) |
| --- | --- |
| 1e-05 minus 5e-05 | +0.56 (+0.45 to +0.66) |
| 5e-05 minus 1e-04 | +0.36 (+0.26 to +0.46) |
| 1e-04 minus 3e-04 | +0.54 (+0.44 to +0.63) |

Confirmation: deals 50001 to 55000, level 2, each played twice with the seats swapped (search: the first 500).

| Matchup | Hands | Win rate (95% CI) | Net levels/hand (95% CI) |
| --- | --- | --- | --- |
| Self-play, Phase 4 vs Hard | 10000 | 48.7% (47.8% to 49.6%) | -0.05 (-0.09 to -0.02) |
| Self-play, Phase 4 vs Medium | 10000 | 70.5% (69.7% to 71.4%) | +1.12 (+1.08 to +1.16) |
| Self-play, Phase 4 vs Expert | 10000 | 22.2% (21.4% to 22.9%) | -1.54 (-1.57 to -1.50) |
| Self-play, Phase 4 vs Self-play, Phase 2 | 10000 | 52.5% (51.6% to 53.4%) | +0.17 (+0.13 to +0.20) |
| Self-play, Phase 3 vs Hard | 10000 | 48.3% (47.4% to 49.2%) | -0.11 (-0.14 to -0.07) |
| Self-play, Phase 3 vs Medium | 10000 | 70.4% (69.6% to 71.3%) | +1.08 (+1.04 to +1.12) |
| Self-play, Phase 3 vs Expert | 10000 | 21.0% (20.3% to 21.8%) | -1.60 (-1.63 to -1.56) |
| Self-play, Phase 2 vs Hard | 10000 | 46.5% (45.6% to 47.4%) | -0.21 (-0.25 to -0.17) |
| Self-play, Phase 2 vs Medium | 10000 | 69.2% (68.3% to 70.0%) | +0.99 (+0.95 to +1.03) |
| Self-play, Phase 2 vs Expert | 10000 | 18.9% (18.2% to 19.6%) | -1.71 (-1.74 to -1.68) |
| Search vs Self-play, Phase 4 | 1000 | 84.0% (81.9% to 86.1%) | +1.93 (+1.83 to +2.03) |

| Paired gain, same deals | Levels/hand (95% CI) |
| --- | --- |
| Phase 4 over Phase 2 vs Hard | +0.15 (+0.10 to +0.20) |
| Phase 4 over Phase 2 vs Medium | +0.13 (+0.07 to +0.18) |
| Phase 4 over Phase 2 vs Expert | +0.17 (+0.13 to +0.22) |
| Phase 4 over Phase 3 vs Hard | +0.05 (-0.00 to +0.10) |
| Phase 4 over Phase 3 vs Medium | +0.04 (-0.01 to +0.09) |
| Phase 4 over Phase 3 vs Expert | +0.06 (+0.01 to +0.11) |
| Phase 3 over Phase 2 vs Hard | +0.10 (+0.05 to +0.15) |
| Phase 3 over Phase 2 vs Medium | +0.09 (+0.04 to +0.14) |
| Phase 3 over Phase 2 vs Expert | +0.11 (+0.07 to +0.16) |

Calibration: 209,317 choices of the kept version in its 5,000 deals against Hard (intervals resample deals).

| Statistic | Value (95% CI) |
| --- | --- |
| Correlation of prediction and result | +0.51 (+0.51 to +0.52) |
| Slope of result on prediction (1 = calibrated) | +0.95 (+0.93 to +0.96) |
| Mean prediction, levels per hand | -0.06 (-0.08 to -0.05) |
| Mean result, levels per hand | +0.02 (-0.03 to +0.06) |

| Cards in hand | Choices | Correlation | Slope | Mean prediction | Mean result |
| --- | --- | --- | --- | --- | --- |
| 21-27 | 53,120 | 0.25 | 0.79 | +0.03 | -0.07 |
| 14-20 | 48,976 | 0.41 | 0.90 | -0.21 | -0.12 |
| 7-13 | 64,402 | 0.59 | 0.97 | -0.18 | -0.00 |
| 1-6 | 42,819 | 0.72 | 0.99 | +0.16 | +0.30 |
