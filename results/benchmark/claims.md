Head to head against DanZero, planned before the matches: a win rate whose 95% interval over deals lies above
50% beats it. For refined search the plan expected this and does not count it as a finding of its own.

| Agent | Matches | Won | Win rate | |
|---|---:|---:|---|---|
| Refined search: search over the refined Expert (250 deals; bots 125) | 500 | 476 | 95.2% (93.2 to 97.0) | beats DanZero |
| Refined Expert: a small network over the tuned Expert, no search | 1,000 | 842 | 84.2% (82.0 to 86.4) | beats DanZero |
| Deep search over the tuned Expert (250 deals; bots 125) | 500 | 435 | 87.0% (84.0 to 89.8) | beats DanZero |
| Tuned Expert, no search | 1,000 | 616 | 61.6% (58.8 to 64.3) | beats DanZero |

Comparisons fixed before their matches were played, paired by deal: points of win rate with a 95% interval
over deals. A gain counts only if its interval is above 0.

| Agent | Compared with | Opponents | Matches each | Win rates | Difference, points | Elo | p |
|---|---|---|---:|---|---|---:|---:|
| Deep search over the tuned Expert (250 deals; bots 125) | DanZero (published network) | ai2, ai3, ai7 | 750 | 98.5% and 92.0% | +6.5 (+4.7 to +8.4) | +307 | < 0.001 |
| Endgame search 2: learned hands, lighter gate, planned return (250 deals) | Search, the step 2 baseline (endgame search over Expert) | ai2, ai3, ai7 | 1,500 | 84.4% and 75.5% | +8.9 (+6.9 to +10.9) | +97 | < 0.001 |
| Expert with the planned return (250 deals) | Expert (web game) | ai2, ai3, ai7 | 1,500 | 71.5% and 64.6% | +6.9 (+4.6 to +9.3) | +56 | < 0.001 |

The three main outcomes of benchmark/refined-preregistration.md, against DanZero, with Holm's adjusted p-value
over the three. Points of win rate with a 95% interval over deals.

| Agent | Compared with | Matches each | Difference, points | Elo | Adjusted p | |
|---|---|---:|---|---:|---:|---|
| Refined Expert: a small network over the tuned Expert, no search | winning half its matches | 1,000 | +34.2 (+32.0 to +36.4) | +291 | < 0.001 | better |
| Refined Expert: a small network over the tuned Expert, no search | Tuned Expert, no search | 1,000 | +22.6 (+19.1 to +26.1) | +209 | < 0.001 | better |
| Refined search: search over the refined Expert (250 deals; bots 125) | Deep search over the tuned Expert (250 deals; bots 125) | 500 | +8.2 (+4.8 to +11.6) | +189 | < 0.001 | better |

50 other comparisons on the step 6 deals, paired by deal, most of them chosen after earlier results were
seen. Points of win rate with a 95% interval over deals; Holm's adjusted p-value over this table. Clear means
an adjusted p below 0.05. Win rates are on the deals both agents finished.

| Agent | Compared with | Opponents | Win rates | Difference, points | Elo | p | Adjusted p | |
|---|---|---|---|---|---:|---:|---:|---|
| Search on the network, budget 600 (step 6) | Network alone (step 4, ppo2) | ai2 | 21.2% and 14.5% | +6.7 (+3.8 to +9.5) | +80 | < 0.001 | < 0.001 | clear |
| Search on the network, budget 600 (step 6) | Network alone (step 4, ppo2) | ai3 | 92.6% and 78.1% | +14.5 (+11.7 to +17.3) | +218 | < 0.001 | < 0.001 | clear |
| Search on the network, budget 600 (step 6) | Network alone (step 4, ppo2) | ai7 | 91.7% and 87.6% | +4.1 (+1.6 to +6.6) | +78 | 0.001 | 0.023 | clear |
| Search on the network, budget 600 (step 6) | Network alone (step 4, ppo2) | DanZero | 4.0% and 2.2% | +1.8 (+0.3 to +3.3) | +107 | 0.019 | 0.256 | not clear |
| Search on the network, budget 1,200 | Search on the network, budget 600 (step 6) | ai2 | 19.2% and 21.2% | -2.0 (-5.2 to +1.2) | -22 | 0.213 | 1.000 | not clear |
| Search on the network, budget 1,200 | Search on the network, budget 600 (step 6) | ai3 | 95.3% and 92.6% | +2.7 (+0.8 to +4.6) | +84 | 0.005 | 0.077 | not clear |
| Search on the network, budget 2,400 | Search on the network, budget 600 (step 6) | ai2 | 28.1% and 21.2% | +6.9 (+3.5 to +10.4) | +65 | < 0.001 | 0.002 | clear |
| Search on the network, budget 2,400 | Search on the network, budget 600 (step 6) | ai3 | 97.6% and 92.6% | +5.0 (+3.2 to +6.8) | +205 | < 0.001 | < 0.001 | clear |
| Search on the network, budget 1,200 with budget 600's choice rule | Search on the network, budget 600 (step 6) | ai2 | 23.0% and 21.2% | +1.8 (-1.4 to +5.0) | +18 | 0.279 | 1.000 | not clear |
| Search on the network, budget 1,200 with budget 600's choice rule | Search on the network, budget 1,200 | ai2 | 23.0% and 19.2% | +3.8 (+0.7 to +7.0) | +40 | 0.018 | 0.256 | not clear |
| Search, the step 2 baseline (endgame search over Expert) | Expert (web game) | ai2, ai3, ai7 | 74.5% and 65.0% | +9.5 (+8.0 to +11.1) | +79 | < 0.001 | < 0.001 | clear |
| Search, the step 2 baseline (endgame search over Expert) | Expert (web game) | DanZero | 7.4% and 3.9% | +3.5 (+1.7 to +5.4) | +118 | < 0.001 | 0.005 | clear |
| Search, the step 2 baseline (endgame search over Expert) | Search on the network, budget 600 (step 6) | ai2, ai3, ai7 | 74.5% and 68.5% | +6.0 (+4.6 to +7.5) | +51 | < 0.001 | < 0.001 | clear |
| Search, the step 2 baseline (endgame search over Expert) | Search on the network, budget 600 (step 6) | DanZero | 7.4% and 4.0% | +3.4 (+1.5 to +5.4) | +113 | < 0.001 | 0.014 | clear |
| Search, the step 2 baseline (endgame search over Expert) | Network alone, the step 4 run made 10 times as long (analysis round, step 8) | ai2, ai3, ai7 | 74.5% and 68.8% | +5.7 (+4.2 to +7.2) | +49 | < 0.001 | < 0.001 | clear |
| Search, the step 2 baseline (endgame search over Expert) | Network alone, the step 4 run made 10 times as long (analysis round, step 8) | DanZero | 7.4% and 6.6% | +0.8 (-1.3 to +3.0) | +21 | 0.467 | 1.000 | not clear |
| Search, the step 2 baseline (endgame search over Expert) | Search on the network, budget 2,400 | ai2, ai3 | 63.7% and 62.8% | +0.9 (-1.3 to +3.0) | +6 | 0.433 | 1.000 | not clear |
| Expert (web game) | Search on the network, budget 600 (step 6) | ai2, ai3, ai7 | 65.0% and 68.5% | -3.5 (-5.2 to -1.8) | -27 | < 0.001 | 0.001 | clear |
| Expert (web game) | Network alone (step 4, ppo2) | ai2, ai3, ai7 | 65.0% and 60.1% | +4.9 (+3.2 to +6.7) | +37 | < 0.001 | < 0.001 | clear |
| Network alone, the step 4 run made 10 times as long (analysis round, step 8) | Search on the network, budget 600 (step 6) | ai2, ai3, ai7 | 68.8% and 68.5% | +0.3 (-1.4 to +1.9) | +2 | 0.750 | 1.000 | not clear |
| Network alone, the step 4 run made 10 times as long (analysis round, step 8) | Search on the network, budget 600 (step 6) | DanZero | 6.6% and 4.0% | +2.6 (+0.7 to +4.5) | +92 | 0.008 | 0.117 | not clear |
| Network trained on against DanZero and Expert (analysis round, step 6) | Network trained on against itself (analysis round, step 6 control) | ai2, ai3, ai7 | 59.4% and 61.3% | -1.9 (-3.7 to -0.1) | -14 | 0.039 | 0.386 | not clear |
| Network trained on against itself (analysis round, step 6 control) | Network alone (step 4, ppo2) | ai2, ai3, ai7 | 61.3% and 60.1% | +1.2 (-0.5 to +2.9) | +9 | 0.179 | 1.000 | not clear |
| Search on DanZero's network | DanZero (published network) | ai2 | 82.2% and 77.2% | +5.0 (+0.8 to +9.2) | +54 | 0.020 | 0.256 | not clear |
| DanZero (published network) | Search, the step 2 baseline (endgame search over Expert) | ai2, ai3, ai7 | 91.6% and 74.5% | +17.1 (+15.8 to +18.5) | +230 | < 0.001 | < 0.001 | clear |
| DanZero (published network) | Network alone, the step 4 run made 10 times as long (analysis round, step 8) | ai2, ai3, ai7 | 91.6% and 68.8% | +22.9 (+21.4 to +24.4) | +279 | < 0.001 | < 0.001 | clear |
| Endgame search 2: learned hands, lighter gate, planned return (250 deals) | Expert with the planned return (250 deals) | ai2, ai3, ai7 | 84.4% and 71.5% | +12.9 (+10.7 to +15.1) | +133 | < 0.001 | < 0.001 | clear |
| Endgame search 2: learned hands, lighter gate, planned return (250 deals) | Expert with the planned return (250 deals) | DanZero | 26.2% and 7.0% | +19.2 (+15.0 to +23.4) | +269 | < 0.001 | < 0.001 | clear |
| DanZero (published network) | Endgame search 2: learned hands, lighter gate, planned return (250 deals) | ai2, ai3, ai7 | 91.9% and 84.4% | +7.5 (+5.6 to +9.3) | +128 | < 0.001 | < 0.001 | clear |
| Expert with the planned return (250 deals) | Network alone, the step 4 run made 10 times as long (analysis round, step 8) | ai2, ai3, ai7 | 71.5% and 68.9% | +2.7 (+0.2 to +5.1) | +22 | 0.033 | 0.367 | not clear |
| Expert with the planned return (250 deals) | Search, the step 2 baseline (endgame search over Expert) | ai2, ai3, ai7 | 71.5% and 75.5% | -4.0 (-6.3 to -1.7) | -36 | < 0.001 | 0.017 | clear |
| Endgame search 2: learned hands, lighter gate, planned return (250 deals) | Search, the step 2 baseline (endgame search over Expert) | DanZero | 26.2% and 7.4% | +18.8 (+14.8 to +22.8) | +259 | < 0.001 | < 0.001 | clear |
| Expert with the planned return (250 deals) | Expert (web game) | DanZero | 7.0% and 3.4% | +3.6 (+1.2 to +6.0) | +132 | 0.003 | 0.054 | not clear |
| Tuned Expert, no search | DanZero (published network) | ai2, ai3, ai7 | 94.2% and 91.6% | +2.6 (+1.4 to +3.8) | +70 | < 0.001 | < 0.001 | clear |
| Deep search over the tuned Expert (250 deals; bots 125) | Tuned Expert, no search | ai2, ai3, ai7 | 98.5% and 93.1% | +5.5 (+3.6 to +7.5) | +280 | < 0.001 | < 0.001 | clear |
| Deep search over the tuned Expert (250 deals; bots 125) | Tuned Expert, no search | DanZero | 87.0% and 60.6% | +26.4 (+21.8 to +31.0) | +255 | < 0.001 | < 0.001 | clear |
| Deep search over the tuned Expert (250 deals; bots 125) | Endgame search 2: learned hands, lighter gate, planned return (250 deals) | ai2, ai3, ai7 | 98.5% and 82.8% | +15.7 (+13.7 to +17.9) | +458 | < 0.001 | < 0.001 | clear |
| Deep search over the tuned Expert (250 deals; bots 125) | Endgame search 2: learned hands, lighter gate, planned return (250 deals) | DanZero | 87.0% and 26.2% | +60.8 (+55.8 to +65.6) | +510 | < 0.001 | < 0.001 | clear |
| Refined Expert: a small network over the tuned Expert, no search | DanZero (published network) | ai2, ai3, ai7 | 98.4% and 91.6% | +6.7 (+5.8 to +7.7) | +296 | < 0.001 | < 0.001 | clear |
| Refined Expert: a small network over the tuned Expert, no search | Tuned Expert, no search | ai2, ai3, ai7 | 98.4% and 94.2% | +4.1 (+3.3 to +5.0) | +227 | < 0.001 | < 0.001 | clear |
| Refined Expert: a small network over the tuned Expert, no search | Deep search over the tuned Expert (250 deals; bots 125) | ai2, ai3, ai7 | 97.7% and 98.5% | -0.8 (-2.1 to +0.5) | -77 | 0.237 | 1.000 | not clear |
| Refined search: search over the refined Expert (250 deals; bots 125) | Deep search over the tuned Expert (250 deals; bots 125) | ai2, ai3, ai7 | 99.9% and 98.5% | +1.3 (+0.5 to +2.3) | +419 | 0.003 | 0.054 | not clear |
| Refined search: search over the refined Expert (250 deals; bots 125) | DanZero (published network) | ai2, ai3, ai7 | 99.9% and 92.0% | +7.9 (+6.3 to +9.5) | +726 | < 0.001 | < 0.001 | clear |
| Refined search: search over the refined Expert (250 deals; bots 125) | Refined Expert: a small network over the tuned Expert, no search | DanZero | 95.2% and 83.2% | +12.0 (+8.4 to +15.8) | +241 | < 0.001 | < 0.001 | clear |
| Endgame search 2: learned hands, lighter gate, planned return (250 deals) | Search, the step 2 baseline (endgame search over Expert) | ai2 | 57.2% and 35.8% | +21.4 (+16.0 to +26.8) | +152 | < 0.001 | < 0.001 | clear |
| Endgame search 2: learned hands, lighter gate, planned return (250 deals) | Search, the step 2 baseline (endgame search over Expert) | ai3 | 97.8% and 94.6% | +3.2 (+1.0 to +5.4) | +162 | 0.004 | 0.069 | not clear |
| Endgame search 2: learned hands, lighter gate, planned return (250 deals) | Search, the step 2 baseline (endgame search over Expert) | ai7 | 98.2% and 96.2% | +2.0 (+0.0 to +4.2) | +133 | 0.065 | 0.585 | not clear |
| Expert with the planned return (250 deals) | Expert (web game) | ai2 | 34.4% and 23.0% | +11.4 (+6.4 to +16.4) | +98 | < 0.001 | < 0.001 | clear |
| Expert with the planned return (250 deals) | Expert (web game) | ai3 | 88.0% and 79.8% | +8.2 (+4.6 to +11.8) | +107 | < 0.001 | < 0.001 | clear |
| Expert with the planned return (250 deals) | Expert (web game) | ai7 | 92.2% and 91.0% | +1.2 (-1.6 to +4.0) | +27 | 0.402 | 1.000 | not clear |

Training recipes on ai2, ai3 and ai7 pooled. The interval over runs treats every training run as one draw
from its recipe and assumes both recipes spread equally from run to run. With one new run that cannot be
checked, and if the new recipe spreads 1.5 times as much, the interval covers the truth 91% of the time, not 95%.

| Recipe | Runs, win rate | Compared runs | Each new run minus their mean, over deals | Mean difference, over runs |
|---|---|---|---|---|
| The step 4 recipe run 10 times as long, against the step 4 recipe | 68.8% | 60.1%, 60.1%, 62.6% | +7.8 (+6.5 to +9.2) | +7.8 (+0.6 to +15.1) |
| Trained on against DanZero and Expert, against self-play for as long | 59.4% | 61.3% | -1.9 (-3.7 to -0.1) | one run each: not known |
