Whole matches on the step 6 deals (500 deals, each played from both sides). Win rate with its
95% interval; the hard bots and ai1 and ai4 are pooled with equal weight per bot.

| Agent | vs DanZero | Hard bots (ai2, ai3, ai7) | ai2 | ai3 | ai7 | ai1 and ai4 | All nine bots |
|---|---|---|---|---|---|---|---|
| Search on DanZero's network | 60.0% (56.9 to 63.0) |  | 82.2% (78.6 to 85.3) |  |  |  |  |
| DanZero (published network) |  | 91.6% (90.8 to 92.5) | 76.2% (73.5 to 78.7) | 99.3% (98.6 to 99.7) | 99.4% (98.7 to 99.7) | 99.8% (99.6 to 100.0) | 97.2% (96.9 to 97.5) |
| Search on the network, budget 2,400 |  |  | 28.1% (25.4 to 31.0) | 97.6% (96.5 to 98.4) |  |  |  |
| Search on the network, budget 1,200 with budget 600's choice rule |  |  | 23.0% (20.5 to 25.7) |  |  |  |  |
| Search on the network, budget 1,200 |  |  | 19.2% (16.9 to 21.8) | 95.3% (93.8 to 96.4) |  |  |  |
| Search on the network, budget 600 (step 6) | 4.0% (3.0 to 5.4) | 68.5% (67.4 to 69.6) | 21.2% (18.8 to 23.8) | 92.6% (90.8 to 94.1) | 91.7% (89.8 to 93.3) | 96.4% (95.6 to 97.2) | 88.7% (88.3 to 89.1) |
| Search, the step 2 baseline (endgame search over Expert) | 7.4% (5.9 to 9.2) | 74.5% (73.4 to 75.6) | 33.5% (30.6 to 36.5) | 93.9% (92.2 to 95.2) | 96.1% (94.7 to 97.1) |  |  |
| Expert (web game) | 3.9% (2.9 to 5.3) | 65.0% (63.7 to 66.3) | 23.4% (20.9 to 26.1) | 80.9% (78.3 to 83.2) | 90.7% (88.7 to 92.3) | 90.0% (88.6 to 91.2) | 86.0% (85.5 to 86.5) |
| Network alone, the step 4 run made 10 times as long (analysis round, step 8) | 6.6% (5.2 to 8.3) | 68.8% (67.6 to 69.9) | 24.5% (21.9 to 27.3) | 88.1% (85.9 to 90.0) | 93.7% (92.0 to 95.0) |  |  |
| Network alone, that run at iteration 14,030 | 5.8% (4.5 to 7.4) | 66.0% (64.8 to 67.2) | 22.7% (20.2 to 25.4) | 83.2% (80.8 to 85.4) | 92.0% (90.2 to 93.5) |  |  |
| Network alone, that run at iteration 2,000 | 2.5% (1.7 to 3.7) | 60.8% (59.6 to 62.1) | 14.7% (12.6 to 17.0) | 79.8% (77.2 to 82.2) | 88.0% (85.8 to 89.9) |  |  |
| Network trained on against itself (analysis round, step 6 control) | 3.1% (2.2 to 4.4) | 61.3% (60.0 to 62.5) | 16.1% (14.0 to 18.5) | 79.1% (76.5 to 81.5) | 88.6% (86.5 to 90.4) |  |  |
| Network trained on against DanZero and Expert (analysis round, step 6) | 2.2% (1.5 to 3.3) | 59.4% (58.1 to 60.7) | 16.7% (14.5 to 19.1) | 73.5% (70.7 to 76.1) | 87.9% (85.7 to 89.8) |  |  |
| Network alone, PPO seed 13 | 3.9% (2.9 to 5.3) | 62.6% (61.4 to 63.9) | 18.5% (16.2 to 21.0) | 80.0% (77.4 to 82.4) | 89.4% (87.3 to 91.2) | 95.5% (94.6 to 96.4) | 86.5% (86.0 to 87.0) |
| Network alone, PPO seed 12 | 2.3% (1.5 to 3.4) | 60.1% (58.9 to 61.3) | 14.2% (12.2 to 16.5) | 79.0% (76.4 to 81.4) | 87.2% (85.0 to 89.1) | 95.0% (94.0 to 95.9) | 85.6% (85.1 to 86.0) |
| Network alone (step 4, ppo2) | 2.2% (1.5 to 3.3) | 60.1% (58.8 to 61.3) | 14.5% (12.5 to 16.8) | 78.1% (75.4 to 80.6) | 87.6% (85.4 to 89.5) | 94.4% (93.4 to 95.4) | 85.4% (85.0 to 85.9) |

Difference from search on the network, budget 600 (step 6), in points, paired by deal (95% interval):

| Agent | vs DanZero | Hard bots (ai2, ai3, ai7) | ai2 | ai3 | ai7 | ai1 and ai4 | All nine bots |
|---|---|---|---|---|---|---|---|
| Search on DanZero's network | +56.0 (+53.1 to +58.9) |  | +62.2 (+57.4 to +67.0) |  |  |  |  |
| DanZero (published network) |  | +23.1 (+21.8 to +24.5) | +55.0 (+51.5 to +58.4) | +6.7 (+5.1 to +8.4) | +7.7 (+6.0 to +9.5) | +3.4 (+2.6 to +4.2) | +8.5 (+8.0 to +9.0) |
| Search on the network, budget 2,400 |  |  | +6.9 (+3.5 to +10.3) | +5.0 (+3.2 to +6.8) |  |  |  |
| Search on the network, budget 1,200 with budget 600's choice rule |  |  | +1.8 (-1.5 to +5.0) |  |  |  |  |
| Search on the network, budget 1,200 |  |  | -2.0 (-5.1 to +1.1) | +2.7 (+0.8 to +4.6) |  |  |  |
| Search, the step 2 baseline (endgame search over Expert) | +3.4 (+1.4 to +5.4) | +6.0 (+4.4 to +7.6) | +12.3 (+8.6 to +15.9) | +1.3 (-0.8 to +3.4) | +4.4 (+2.3 to +6.5) |  |  |
| Expert (web game) | -0.1 (-1.7 to +1.5) | -3.5 (-5.1 to -1.8) | +2.2 (-1.1 to +5.6) | -11.7 (-14.5 to -9.0) | -1.0 (-3.4 to +1.3) | -6.5 (-7.9 to -5.0) | -2.7 (-3.4 to -2.1) |
| Network alone, the step 4 run made 10 times as long (analysis round, step 8) | +2.6 (+0.7 to +4.6) | +0.3 (-1.3 to +1.9) | +3.3 (-0.2 to +6.8) | -4.5 (-7.0 to -2.0) | +2.0 (-0.3 to +4.3) |  |  |
| Network alone, that run at iteration 14,030 | +1.8 (+0.0 to +3.6) | -2.5 (-4.1 to -0.9) | +1.5 (-1.8 to +4.8) | -9.4 (-12.0 to -6.8) | +0.3 (-2.0 to +2.6) |  |  |
| Network alone, that run at iteration 2,000 | -1.5 (-3.0 to +0.0) | -7.7 (-9.3 to -6.0) | -6.5 (-9.6 to -3.4) | -12.8 (-15.7 to -10.0) | -3.7 (-6.2 to -1.2) |  |  |
| Network trained on against itself (analysis round, step 6 control) | -0.9 (-2.5 to +0.6) | -7.2 (-8.9 to -5.6) | -5.1 (-8.1 to -2.1) | -13.5 (-16.3 to -10.6) | -3.1 (-5.6 to -0.5) |  |  |
| Network trained on against DanZero and Expert (analysis round, step 6) | -1.8 (-3.3 to -0.4) | -9.1 (-10.8 to -7.5) | -4.5 (-7.7 to -1.3) | -19.1 (-22.0 to -16.2) | -3.8 (-6.4 to -1.2) |  |  |
| Network alone, PPO seed 13 | -0.1 (-1.7 to +1.5) | -5.9 (-7.5 to -4.3) | -2.7 (-5.7 to +0.4) | -12.6 (-15.5 to -9.8) | -2.3 (-4.7 to +0.1) | -0.9 (-2.1 to +0.3) | -2.2 (-2.8 to -1.6) |
| Network alone, PPO seed 12 | -1.7 (-3.2 to -0.2) | -8.4 (-10.0 to -6.7) | -7.0 (-10.1 to -4.0) | -13.6 (-16.4 to -10.8) | -4.5 (-7.0 to -1.9) | -1.5 (-2.6 to -0.2) | -3.1 (-3.8 to -2.5) |
| Network alone (step 4, ppo2) | -1.8 (-3.3 to -0.3) | -8.4 (-10.0 to -6.9) | -6.7 (-9.6 to -3.8) | -14.5 (-17.3 to -11.6) | -4.1 (-6.6 to -1.7) | -2.0 (-3.2 to -0.8) | -3.3 (-3.9 to -2.7) |
