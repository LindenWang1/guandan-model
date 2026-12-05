Training seeds: each deal's score averaged over iterations 50 to 400 on deals 600201 to 600400 against Hard, always-pass rule.

| Seed | Learning rate 5e-05 | Learning rate 3e-04 | 5e-05 minus 3e-04, paired |
| --- | --- | --- | --- |
| 0 (Phase 3) | -0.18 (-0.28 to -0.09), v3a | -1.08 (-1.16 to -1.00), v3b | +0.90 (+0.80 to +1.00) |
| 1 | -0.19 (-0.28 to -0.09), v5a | -1.07 (-1.16 to -0.98), v5b | +0.88 (+0.78 to +0.98) |
| 2 | -0.19 (-0.29 to -0.10), v5c | -1.11 (-1.19 to -1.02), v5d | +0.91 (+0.81 to +1.01) |
| All 3 | – | – | +0.90 (+0.83 to +0.96) |

Standard deviation of the effect across seeds: 0.02 levels per hand.

Network-guided search against Expert: deals 60001 to 61000, level 2, each played twice with the seats swapped.

| Agent | Win rate (95% CI) | Net levels/hand vs Expert (95% CI) | Paired gain over t1 | Seconds per hand, one core |
| --- | --- | --- | --- | --- |
| Search t1 | 55.0% (53.7% to 56.3%) | +0.36 (+0.30 to +0.41) | – | 5.05 |
| S1: the network proposes two candidates | 54.9% (53.6% to 56.2%) | +0.35 (+0.30 to +0.41) | -0.00 (-0.02 to +0.01) | 5.10 |
| S2: the network finishes the simulated hands | 52.8% (51.6% to 54.1%) | +0.25 (+0.20 to +0.31) | -0.10 (-0.17 to -0.04) | 4.40 |

| Agent | Decisions | Searched | Left Expert's pick | For a move only the network proposed |
| --- | --- | --- | --- | --- |
| Search t1 | 72,511 | 19,822 | 1,506 | 0 |
| S1: the network proposes two candidates | 72,491 | 19,802 | 1,534 | 58 |
| S2: the network finishes the simulated hands | 72,787 | 19,848 | 1,787 | 0 |

Play style: Expert plays all four seats of deals 200001 to 200300; at each of its real choices every agent says what it would play. Intervals resample deals.

| Agent | Same choice as Expert | Plays over a partner who is winning the trick | Passes when following | Bombs when following | Leads a bomb |
| --- | --- | --- | --- | --- | --- |
| Expert | 100.0% (100.0% to 100.0%) | 0.0% (0.0% to 0.0%) | 58.1% (56.9% to 59.2%) | 5.9% (5.5% to 6.2%) | 0.1% (0.0% to 0.2%) |
| Hard | 48.2% (47.4% to 49.1%) | 0.0% (0.0% to 0.0%) | 23.7% (23.2% to 24.2%) | 28.5% (27.5% to 29.6%) | 0.3% (0.1% to 0.5%) |
| Search (t1) | 96.4% (96.0% to 96.8%) | 2.4% (1.8% to 3.1%) | 57.6% (56.4% to 58.6%) | 6.2% (5.9% to 6.6%) | 0.8% (0.5% to 1.2%) |
| Phase 1 network, as trained | 30.4% (29.4% to 31.3%) | 71.4% (69.5% to 73.2%) | 21.3% (20.4% to 22.3%) | 43.2% (41.6% to 44.8%) | 3.9% (3.1% to 4.8%) |
| Phase 1 network, always pass | 43.2% (42.4% to 44.0%) | 0.0% (0.0% to 0.0%) | 38.3% (37.4% to 39.2%) | 32.8% (31.5% to 34.0%) | 3.9% (3.1% to 4.8%) |
| Phase 2 version (near-finish rule) | 36.9% (36.0% to 37.9%) | 29.9% (27.7% to 32.0%) | 26.7% (25.7% to 27.6%) | 41.2% (39.6% to 42.6%) | 5.1% (4.2% to 6.0%) |
| Phase 3 version (always pass) | 43.1% (42.3% to 43.9%) | 0.0% (0.0% to 0.0%) | 33.4% (32.6% to 34.2%) | 35.9% (34.7% to 37.1%) | 4.2% (3.4% to 5.1%) |
| Phase 4 version (always pass) | 43.3% (42.6% to 44.1%) | 0.0% (0.0% to 0.0%) | 33.3% (32.6% to 34.1%) | 35.2% (34.0% to 36.4%) | 3.6% (2.8% to 4.4%) |

Phase 4 version minus the Phase 1 network, both always passing to a winning partner, on the same positions:

| Measure | Difference (95% CI) |
| --- | --- |
| Same choice as Expert | +0.1 (-0.6 to +0.7) points |
| Plays over a partner who is winning the trick | +0.0 (+0.0 to +0.0) points |
| Passes when following | -5.0 (-5.7 to -4.2) points |
| Bombs when following | +2.4 (+1.6 to +3.2) points |
| Leads a bomb | -0.3 (-1.1 to +0.5) points |
