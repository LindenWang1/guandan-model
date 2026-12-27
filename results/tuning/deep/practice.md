Single practice hands against DanZero's published network, net levels per hand (standard error).
Written by ml/practice_table.py, which says what these numbers are and are not, and which runs are left out.

| Version | Deals | Against DanZero | Minus | Paired difference |
|---|---:|---|---|---|
| Expert, the web game's own numbers | 200 | -0.76 (0.09) | | |
| Endgame search 2 (16 deals, last 20 cards) | 40 | -0.29 (0.24) | Expert, the web game's own numbers | +0.44 (0.26) over 40 |
| Endgame search 2 with 64 deals | 40 | -0.01 (0.21) | Endgame search 2 (16 deals, last 20 cards) | +0.28 (0.29) over 40 |
| Expert tuned, first round, 30 of 39 generations | 200 | -0.30 (0.11) | Expert, the web game's own numbers | +0.46 (0.14) over 200 |
| Expert tuned, second round, 31 generations | 300 | +0.04 (0.08) | Expert tuned, first round, 30 of 39 generations | +0.40 (0.13) over 200 |
| Expert tuned, second round, 55 generations | 1000 | +0.24 (0.04) | Expert tuned, second round, 31 generations | +0.14 (0.09) over 300 |
| **Tuned Expert**: third round, 53 generations | 1000 | +0.27 (0.04) | Expert tuned, second round, 55 generations | +0.03 (0.04) over 1000 |
| Compiled search over the plain Expert, 128 deals | 160 | +0.11 (0.12) | Expert, the web game's own numbers | +0.90 (0.16) over 160 |
| Compiled search over the plain Expert, 512 deals | 160 | +0.20 (0.10) | Compiled search over the plain Expert, 128 deals | +0.09 (0.15) over 160 |
| Search over the first round's Expert | 80 | +0.40 (0.14) | Compiled search over the plain Expert, 128 deals | +0.29 (0.20) over 80 |
| Search over the second round's, 31 generations | 120 | +0.22 (0.12) | Compiled search over the plain Expert, 128 deals | +0.12 (0.17) over 120 |
| Search over the second round's, 55 generations | 200 | +0.75 (0.10) | Compiled search over the plain Expert, 128 deals | +0.58 (0.15) over 160 |
| Search over the tuned Expert, leaving its pick at 1 standard error | 300 | +0.56 (0.07) | Tuned Expert: third round, 53 generations | +0.22 (0.10) over 300 |
| Search over the tuned Expert, leaving its pick for any higher mean | 300 | +0.14 (0.07) | Search over the tuned Expert, leaving its pick at 1 standard error | -0.42 (0.10) over 300 |
| Search over the tuned Expert, leaving its pick at 2 standard errors | 300 | +0.64 (0.08) | Search over the tuned Expert, leaving its pick at 1 standard error | +0.08 (0.10) over 300 |
| Search over the tuned Expert, leaving its pick at 1 standard error and 0.2 levels | 300 | +0.60 (0.07) | Search over the tuned Expert, leaving its pick at 1 standard error | +0.04 (0.07) over 300 |
| Search over the tuned Expert, leaving its pick at 2 standard errors, 512 deals | 300 | +0.65 (0.07) | Search over the tuned Expert, leaving its pick at 2 standard errors | +0.01 (0.09) over 300 |
| Deals weighed by the plays, weights as they come, at 1 standard error | 279 | -0.94 (0.08) | Search over the tuned Expert, leaving its pick at 1 standard error | -1.49 (0.11) over 279 |
| Deals weighed by the plays, weights evened out, at 2 standard errors | 400 | +0.84 (0.06) | Search over the tuned Expert, leaving its pick at 2 standard errors | +0.17 (0.10) over 300 |
| **Deep search**: the same with the new hand-guessing model | 400 | +0.82 (0.06) | Deals weighed by the plays, weights evened out, at 2 standard errors | -0.02 (0.08) over 400 |
| A small network over the tuned Expert, first training round, no search | 1000 | +0.49 (0.04) | Tuned Expert: third round, 53 generations | +0.22 (0.05) over 1000 |
| The network after the second training round | 1000 | +0.61 (0.04) | A small network over the tuned Expert, first training round, no search | +0.12 (0.05) over 1000 |
| The network after the third round, with more inputs | 1000 | +0.71 (0.04) | The network after the second training round | +0.09 (0.04) over 1000 |
| The network after the fourth round | 1000 | +0.80 (0.04) | The network after the third round, with more inputs | +0.09 (0.04) over 1000 |
| **Refined Expert**: fifth round | 1000 | +0.80 (0.04) | The network after the fourth round | -0.00 (0.04) over 1000 |
| Search over the third round's, with deep search's hand-guessing model | 120 | +1.11 (0.11) | Deep search: the same with the new hand-guessing model | +0.19 (0.15) over 120 |
| **Refined search**: over the fifth round's, with a hand-guessing model of its own | 240 | +1.24 (0.08) | Deep search: the same with the new hand-guessing model | +0.39 (0.10) over 240 |
| Refined search with 256 deals | 240 | +1.10 (0.08) | Refined search: over the fifth round's, with a hand-guessing model of its own | -0.13 (0.09) over 240 |
